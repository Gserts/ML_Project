"""Targeted Attention architecture designed for CMI (140 frames):
1. ToFSpatial2x2 (165 sensor ch) + SEResPoolBlock(140 -> 70 steps) + pre-scaler
   physical IMU33 + 6D rotation.
2. Lightweight 1-layer RoPE (Rotary Position Embedding) Multi-Head Self-Attention
   + Depthwise Conv1d residual (Conformer-lite, no BiGRU) masked to valid frames.
3. 4-Stage Query Cross-Attention: 4 learnable stage prototype queries attend
   over valid frames with log(detached IMU stage prior) as additive bias,
   picking peak gesture frames inside each physical stage without gradient
   conflict.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

import cmi_2nd_place as p2
import cmi_clean_140 as c140_mod
import cmi_data as data
import cmi_fix_aug as fix
import cmi_fix_logic as fl
import cmi_public_cnn as base
import cmi_public_cnn_stage as stage_mod
import cmi_stage_improve as imp
from cmi_metric import TARGET_INDEX, hierarchical_f1, indices_to_names
from train_cmi import BATCH, SEED, seed_everything

OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_our_attn_140")
MAX_EPOCHS = 160
PATIENCE = 30
BIN_WEIGHT = 0.2


def apply_rope(x):
    # x: (B, H, T, D) with even D
    b, h, t, d = x.shape
    half = d // 2
    pos = torch.arange(t, device=x.device, dtype=x.dtype)
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=x.dtype) / half)
    angles = pos[:, None] * freqs[None, :]  # (T, half)
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RoPESelfAttentionBlock(nn.Module):
    def __init__(self, dim=256, n_heads=4, dropout=0.2):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.dw_conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Conv1d(dim, dim, kernel_size=1, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x, valid_mask_bool):
        # x: (B, T, D), valid_mask_bool: (B, T)
        b, t, d = x.shape
        h_in = self.norm1(x)
        qkv = self.qkv(h_in).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = apply_rope(qkv[0]), apply_rope(qkv[1]), qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~valid_mask_bool[:, None, None, :], -1e4)
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.drop(self.out_proj(out))
        x = x + self.dw_conv(self.norm2(x).transpose(1, 2)).transpose(1, 2)
        return x * valid_mask_bool.unsqueeze(-1).to(x.dtype)


class StageQueryCrossAttention(nn.Module):
    def __init__(self, dim=256, n_stages=4, dropout=0.2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_stages, dim) * 0.02)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.scale = 1.0 / math.sqrt(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h_seq, stage_probs, valid_bool):
        # h_seq: (B, T, D), stage_probs: (B, S, T) detached, valid_bool: (B, T)
        k = self.k_proj(h_seq)  # (B, T, D)
        v = self.v_proj(h_seq)  # (B, T, D)
        logits = torch.einsum("sd,btd->bst", self.queries, k) * self.scale
        prior_bias = torch.log(stage_probs.clamp(min=1e-4))
        logits = (logits + prior_bias).masked_fill(~valid_bool[:, None, :], -1e4)
        attn = self.drop(torch.softmax(logits, dim=-1))  # (B, S, T)
        out = torch.einsum("bst,btd->bsd", attn, v)  # (B, S, D)
        return out.reshape(h_seq.size(0), -1)


class OurAttn140Net(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = 15
        self.lpf_acc = nn.Conv1d(3, 3, kernel, padding=kernel // 2, groups=3, bias=False)
        self.lpf_gyro = nn.Conv1d(3, 3, kernel, padding=kernel // 2, groups=3, bias=False)
        nn.init.kaiming_normal_(self.lpf_acc.weight, mode="fan_out")
        nn.init.kaiming_normal_(self.lpf_gyro.weight, mode="fan_out")

        self.spatial = imp.ToFSpatial2x2()  # 5*8*4 = 160 -> +5 THM = 165
        self.imu_acc1 = c140_mod.MaskedSEResPoolBlock(21, 64, 3, dropout=0.25, pool_k=2)
        self.imu_acc2 = c140_mod.MaskedSEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.imu_rot1 = c140_mod.MaskedSEResPoolBlock(30, 64, 3, dropout=0.25, pool_k=2)
        self.imu_rot2 = c140_mod.MaskedSEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.tof_conv1 = c140_mod.MaskedSEResPoolBlock(imp.SENSOR_1D, 64, 3, dropout=0.25, pool_k=2)
        self.tof_conv2 = c140_mod.MaskedSEResPoolBlock(64, 128, 3, dropout=0.25, pool_k=1)

        self.gate_mlp = nn.Sequential(nn.Linear(imp.SENSOR_1D, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())

        self.fuse_conv = nn.Sequential(
            nn.Conv1d(384, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
        )
        self.rope_attn = RoPESelfAttentionBlock(dim=256, n_heads=4, dropout=0.2)

        self.segmenter = nn.Sequential(
            nn.Conv1d(33, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, stage_mod.N_STAGES, kernel_size=1),
        )
        self.stage_attn = StageQueryCrossAttention(dim=256, n_stages=stage_mod.N_STAGES, dropout=0.2)

        self.head = nn.Sequential(
            nn.Linear(256 * stage_mod.N_STAGES, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.45),
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Linear(128, fix.N_CLASSES)
        self.bin_head = nn.Linear(128, 1)

    def forward(self, imu_thm, tof_grids, lengths):
        steps = imu_thm.shape[1]
        pos = torch.arange(steps, device=imu_thm.device)
        valid = pos[None, :] >= (steps - lengths)[:, None]
        vm = valid[:, None, :].to(imu_thm.dtype)

        imu33 = imu_thm[:, :, :33].transpose(1, 2)
        rot6 = imu_thm[:, :, 33:39].transpose(1, 2)
        acc, gyro = imu33[:, 0:3, :], imu33[:, 15:18, :]
        acc_lpf, gyro_lpf = self.lpf_acc(acc), self.lpf_gyro(gyro)
        acc_in = torch.cat([imu33[:, :15, :], acc_lpf, acc - acc_lpf], dim=1) * vm
        rot_in = torch.cat([imu33[:, 15:33, :], gyro_lpf, gyro - gyro_lpf, rot6], dim=1) * vm

        thm = imu_thm[:, :, 39:44]
        tof_in = torch.where(tof_grids >= 0.0, tof_grids / 255.0, torch.zeros_like(tof_grids))
        sensor = torch.cat([thm, self.spatial(tof_in)], dim=-1).transpose(1, 2) * vm

        ha, vm_ds = self.imu_acc1(acc_in, vm)
        ha, _ = self.imu_acc2(ha, vm_ds)
        hr, _ = self.imu_rot2(*self.imu_rot1(rot_in, vm))
        hs, _ = self.tof_conv2(*self.tof_conv1(sensor, vm))

        gate_in = (sensor * vm).sum(dim=-1) / vm.sum(dim=-1).clamp(min=1.0)
        hs = hs * self.gate_mlp(gate_in).unsqueeze(-1)

        fused = (self.fuse_conv(torch.cat([ha, hr, hs], dim=1)) * vm_ds).transpose(1, 2)  # (B, 70, 256)
        valid_ds = vm_ds.squeeze(1) > 0.5
        h_seq = self.rope_attn(fused, valid_ds)

        stage_logits = self.segmenter(imu33)  # (B, 4, 70)
        stage_probs = torch.softmax(stage_logits.detach().masked_fill(~valid_ds[:, None, :], -1e4), dim=1) * vm_ds
        pooled = self.stage_attn(h_seq, stage_probs, valid_ds)

        feat = self.head(pooled)
        return self.classifier(feat), self.bin_head(feat).squeeze(-1), stage_logits


def main():
    fix._check_geometry()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True

    c140_mod.build_cache_140()
    c140 = np.load(c140_mod.CACHE_140, allow_pickle=False)
    base_cached, index = data.load_cache()
    pad_len = c140_mod.PAD_140

    labels_all = base_cached["gesture"].astype(np.int64)
    lengths_all = np.minimum(c140["lengths"].astype(np.int64), pad_len)
    subjects = c140["subject"].astype(str)
    hands = c140["handedness"].astype(np.int64)
    imu = np.array(c140["imu"], dtype=np.float32)
    thm = np.array(c140["thm"], dtype=np.float32)
    grids = np.array(c140["tof"], dtype=np.float32).reshape(-1, pad_len, 5, 8, 8)
    stages_all = np.array(c140["stages"], dtype=np.int64)

    imu, thm, grids, n_up, n_left = fix.correct(imu, thm, grids, subjects, hands)
    print(f"our_attn_140 corrected upside-down {n_up} left-handed {n_left}", flush=True)
    imu = fix.continue_quat(imu, lengths_all)

    orig_pad = data.PAD_LEN
    data.PAD_LEN = pad_len
    try:
        imu33 = fl.build_physical_imu39(imu, lengths_all)
        rot6d = p2.quat_to_rot6d(imu)
        imu_thm = np.concatenate([imu33, rot6d, thm], axis=-1).astype(np.float32)
        tr_idx = index["train"]
        parts = [imu_thm[i, pad_len - int(lengths_all[i]) :] for i in tr_idx]
        scaler = StandardScaler().fit(np.concatenate(parts, axis=0))
        mean, scale = scaler.mean_.astype(np.float32), np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype(np.float32)
    finally:
        data.PAD_LEN = orig_pad

    def apply_sc(arr, lens):
        out = np.zeros_like(arr)
        for i in range(len(lens)):
            sl = slice(pad_len - int(lens[i]), pad_len)
            out[i, sl] = (arr[i, sl] - mean) / scale
        return out

    x_it, x_tof, y, st, ln = {}, {}, {}, {}, {}
    for fold in ("train", "val", "test"):
        idx = index[fold]
        ln[fold] = lengths_all[idx]
        x_it[fold] = apply_sc(imu_thm[idx], ln[fold])
        x_tof[fold] = grids[idx]
        y[fold] = labels_all[idx]
        st[fold] = stages_all[idx]

    blank_it = x_it["test"].copy()
    blank_it[:, :, 39:44] = 0.0
    blank_tof = np.full_like(x_tof["test"], -1.0)

    def make_dl(it, tf, lb, s, l, shuf):
        ds = TensorDataset(torch.from_numpy(it), torch.from_numpy(tf), torch.from_numpy(lb), torch.from_numpy(s), torch.from_numpy(l))
        g = torch.Generator().manual_seed(SEED)
        return DataLoader(ds, batch_size=BATCH, shuffle=shuf, generator=g if shuf else None, num_workers=0, pin_memory=True)

    train_loader = make_dl(x_it["train"], x_tof["train"], y["train"], st["train"], ln["train"], True)
    val_loader = make_dl(x_it["val"], x_tof["val"], y["val"], st["val"], ln["val"], False)
    test_loader = make_dl(x_it["test"], x_tof["test"], y["test"], st["test"], ln["test"], False)
    blank_loader = make_dl(blank_it, blank_tof, y["test"], st["test"], ln["test"], False)

    device = torch.device("cuda")
    seed_everything(SEED)
    model = OurAttn140Net().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    stage_criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)
    target_set = torch.tensor(sorted(TARGET_INDEX), device=device)

    def eval_dl(dl):
        model.eval()
        truth, pred = [], []
        with torch.inference_mode():
            for bit, btof, by, _bs, bl in dl:
                lg, _, _ = model(bit.to(device, non_blocking=True), btof.to(device, non_blocking=True), bl.to(device, non_blocking=True))
                truth.append(by.numpy())
                pred.append(lg.argmax(1).cpu().numpy())
        yt, yp = np.concatenate(truth), np.concatenate(pred)
        m = hierarchical_f1(indices_to_names(yt), indices_to_names(yp))
        m["accuracy"] = float((yt == yp).mean())
        return m

    best_score = -1.0
    best_state = None
    best_epoch = 0
    stall = 0
    stopped = MAX_EPOCHS

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for bit, btof, by, bs, bl in train_loader:
            bit = bit.to(device, non_blocking=True)
            btof = btof.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bs = bs.to(device, non_blocking=True)
            bl = bl.to(device, non_blocking=True)

            drop = torch.rand(bit.shape[0], device=device) < base.MASK_PROB
            if drop.any():
                bit = bit.clone()
                btof = btof.clone()
                bit[drop, :, 39:44] = 0.0
                btof[drop] = -1.0

            if np.random.rand() < p2.MIXUP_PROB:
                perm = torch.arange(bit.size(0), device=device)
                for c in by.unique():
                    idx = torch.nonzero(by == c, as_tuple=False).squeeze(-1)
                    if len(idx) > 1:
                        perm[idx] = idx[torch.randperm(len(idx), device=device)]
                lam = float(np.random.beta(p2.MIXUP_ALPHA, p2.MIXUP_ALPHA))
                bit = lam * bit + (1.0 - lam) * bit[perm]
                btof_fb = btof if lam >= 0.5 else btof[perm]
                btof = torch.where((btof >= 0) & (btof[perm] >= 0), lam * btof + (1.0 - lam) * btof[perm], btof_fb)
                bl = torch.maximum(bl, bl[perm])
                if lam < 0.5:
                    bs = bs[perm]

            optimizer.zero_grad(set_to_none=True)
            logits, bin_logits, stage_logits = model(bit, btof, bl)
            y_bin = torch.isin(by, target_set).float()
            bs_ds = bs[:, 1::2]
            loss = (
                criterion(logits, by)
                + BIN_WEIGHT * F.binary_cross_entropy_with_logits(bin_logits, y_bin)
                + stage_mod.STAGE_WEIGHT * stage_criterion(
                    stage_logits.transpose(1, 2).reshape(-1, stage_mod.N_STAGES), bs_ds.reshape(-1)
                )
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        vm = eval_dl(val_loader)
        if vm["score"] > best_score:
            best_score = vm["score"]
            best_epoch = epoch
            stall = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stall += 1
        if epoch % 15 == 0 or stall >= PATIENCE:
            print(f"  our_attn epoch {epoch} val {vm['score']:.4f} macro {vm['macro_f1']:.4f} best {best_score:.4f} at {best_epoch} stall {stall}", flush=True)
        if stall >= PATIENCE:
            stopped = epoch
            break

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / "best.pth")
    model.load_state_dict(best_state)
    tm = eval_dl(test_loader)
    bm = eval_dl(blank_loader)
    row = {
        "name": "our_attn_140",
        "stopped_epoch": stopped,
        "best_epoch": best_epoch,
        "best_val": best_score,
        "test": tm["score"],
        "binary_f1": tm["binary_f1"],
        "macro_f1": tm["macro_f1"],
        "accuracy": tm["accuracy"],
        "blank": bm["score"],
        "blank_binary_f1": bm["binary_f1"],
        "blank_macro_f1": bm["macro_f1"],
        "blank_accuracy": bm["accuracy"],
    }
    (OUT / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"our_attn stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} macro {row['macro_f1']:.4f} blank {row['blank']:.4f} "
        f"50/50 {0.5*(row['test']+row['blank']):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
