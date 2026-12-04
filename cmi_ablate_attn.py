"""Queued module-by-module ablation study on top of our_attn_140_aug.

Variants:
1. no_lpf         : Remove learnable LPF (acc/gyro low-pass/high-pass split)
2. no_gate        : Remove sensor quality GateMLP on ToF/Thm branch
3. no_rope_attn   : Remove RoPESelfAttentionBlock (Conformer-lite)
4. no_stage_prior : Keep 4 learnable queries, remove log(stage_probs) bias
5. no_stage_attn  : Replace StageQueryCrossAttention with masked Mean+Max pool
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset

import cmi_2nd_place as p2
import cmi_clean_140 as c140_mod
import cmi_data as data
import cmi_fix_aug as fix
import cmi_fix_logic as fl
import cmi_our_attn_140 as attn_mod
import cmi_our_attn_140_aug as aug_mod
import cmi_public_cnn as base
import cmi_public_cnn_stage as stage_mod
import cmi_stage_improve as imp
from cmi_metric import TARGET_INDEX, hierarchical_f1, indices_to_names
from train_cmi import BATCH, SEED, seed_everything

OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_ablate_attn")
MASK_PROB = aug_mod.MASK_PROB
MAX_EPOCHS = aug_mod.MAX_EPOCHS
PATIENCE = aug_mod.PATIENCE


def _aug_sample_fast(it, tf, st, length, rng):
    """Vectorized version of aug_mod._aug_sample (mathematically identical)."""
    pad_len = it.shape[0]
    L = int(length)
    valid_start = pad_len - L

    it_v = it[valid_start:]
    tf_v = tf[valid_start:]
    st_v = st[valid_start:]

    if L >= 8 and rng.random() < 0.75:
        rate = rng.uniform(0.85, 1.15)
        new_L = max(4, min(pad_len, int(round(L * rate))))
        if new_L != L:
            pos = np.linspace(0.0, float(L - 1), new_L, dtype=np.float32)
            lo = np.floor(pos).astype(np.int64)
            hi = np.minimum(lo + 1, L - 1)
            w = (pos - lo)[:, None]
            it_v = ((1.0 - w) * it_v[lo] + w * it_v[hi]).astype(np.float32)
            nn_idx = np.clip(np.round(pos).astype(np.int64), 0, L - 1)
            tf_v = tf_v[nn_idx]
            st_v = st_v[nn_idx]
            L = new_L

    out_it = np.zeros_like(it)
    out_tf = np.full_like(tf, -1.0)
    out_st = np.full_like(st, -1)

    shift = int(round(rng.uniform(-0.15, 0.15) * L)) if (L >= 8 and rng.random() < 0.75) else 0
    dst_start = pad_len - L + shift
    src_start = max(0, -dst_start)
    dst_start_clamped = max(0, dst_start)
    copy_len = min(L - src_start, pad_len - dst_start_clamped)
    if copy_len > 0:
        out_it[dst_start_clamped : dst_start_clamped + copy_len] = it_v[src_start : src_start + copy_len]
        out_tf[dst_start_clamped : dst_start_clamped + copy_len] = tf_v[src_start : src_start + copy_len]
        out_st[dst_start_clamped : dst_start_clamped + copy_len] = st_v[src_start : src_start + copy_len]
        new_length = pad_len - dst_start_clamped
    else:
        out_it[pad_len - L :] = it_v
        out_tf[pad_len - L :] = tf_v
        out_st[pad_len - L :] = st_v
        new_length = L

    valid_sl = slice(pad_len - new_length, pad_len)

    if rng.random() < 0.5:
        out_it[valid_sl, :33] *= rng.uniform(0.95, 1.05, size=(1, 33)).astype(np.float32)
    if rng.random() < 0.5:
        out_it[valid_sl, :33] += rng.normal(0.0, 0.03, size=(new_length, 33)).astype(np.float32)

    if rng.random() < 0.4:
        dy = int(rng.choice([-1, 0, 1]))
        dx = int(rng.choice([-1, 0, 1]))
        if dy != 0 or dx != 0:
            shifted = np.full_like(out_tf[valid_sl], -1.0)
            y_src = slice(max(0, -dy), 8 - max(0, dy))
            y_dst = slice(max(0, dy), 8 - max(0, -dy))
            x_src = slice(max(0, -dx), 8 - max(0, dx))
            x_dst = slice(max(0, dx), 8 - max(0, -dx))
            shifted[:, :, y_dst, x_dst] = out_tf[valid_sl, :, y_src, x_src]
            out_tf[valid_sl] = shifted

    return out_it, out_tf, out_st, np.int64(new_length)


class FastAugDataset(Dataset):
    def __init__(self, it, tf, lb, st, ln, seed=SEED):
        self.it = it
        self.tf = tf
        self.lb = lb
        self.st = st
        self.ln = ln
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.lb)

    def __getitem__(self, idx):
        it, tf, st, ln = _aug_sample_fast(self.it[idx], self.tf[idx], self.st[idx], self.ln[idx], self.rng)
        return (
            torch.from_numpy(it),
            torch.from_numpy(tf),
            torch.tensor(self.lb[idx], dtype=torch.long),
            torch.from_numpy(st),
            torch.tensor(ln, dtype=torch.long),
        )


class AblatedOurAttn140Net(nn.Module):
    def __init__(self, use_lpf=True, use_gate=True, use_rope=True, use_stage_attn=True, use_stage_prior=True):
        super().__init__()
        self.use_lpf = use_lpf
        self.use_gate = use_gate
        self.use_rope = use_rope
        self.use_stage_attn = use_stage_attn
        self.use_stage_prior = use_stage_prior

        if use_lpf:
            kernel = 15
            self.lpf_acc = nn.Conv1d(3, 3, kernel, padding=kernel // 2, groups=3, bias=False)
            self.lpf_gyro = nn.Conv1d(3, 3, kernel, padding=kernel // 2, groups=3, bias=False)
            nn.init.kaiming_normal_(self.lpf_acc.weight, mode="fan_out")
            nn.init.kaiming_normal_(self.lpf_gyro.weight, mode="fan_out")
            acc_ch, rot_ch = 21, 30
        else:
            acc_ch, rot_ch = 15, 24

        self.spatial = imp.ToFSpatial2x2()
        self.imu_acc1 = c140_mod.MaskedSEResPoolBlock(acc_ch, 64, 3, dropout=0.25, pool_k=2)
        self.imu_acc2 = c140_mod.MaskedSEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.imu_rot1 = c140_mod.MaskedSEResPoolBlock(rot_ch, 64, 3, dropout=0.25, pool_k=2)
        self.imu_rot2 = c140_mod.MaskedSEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.tof_conv1 = c140_mod.MaskedSEResPoolBlock(imp.SENSOR_1D, 64, 3, dropout=0.25, pool_k=2)
        self.tof_conv2 = c140_mod.MaskedSEResPoolBlock(64, 128, 3, dropout=0.25, pool_k=1)

        if use_gate:
            self.gate_mlp = nn.Sequential(nn.Linear(imp.SENSOR_1D, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())

        self.fuse_conv = nn.Sequential(
            nn.Conv1d(384, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
        )
        if use_rope:
            self.rope_attn = attn_mod.RoPESelfAttentionBlock(dim=256, n_heads=4, dropout=0.2)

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

        if use_stage_attn:
            self.stage_attn = attn_mod.StageQueryCrossAttention(dim=256, n_stages=stage_mod.N_STAGES, dropout=0.2)
            head_in = 256 * stage_mod.N_STAGES
        else:
            head_in = 256 * 2  # masked mean + max

        self.head = nn.Sequential(
            nn.Linear(head_in, 256, bias=False),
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
        if self.use_lpf:
            acc, gyro = imu33[:, 0:3, :], imu33[:, 15:18, :]
            acc_lpf, gyro_lpf = self.lpf_acc(acc), self.lpf_gyro(gyro)
            acc_in = torch.cat([imu33[:, :15, :], acc_lpf, acc - acc_lpf], dim=1) * vm
            rot_in = torch.cat([imu33[:, 15:33, :], gyro_lpf, gyro - gyro_lpf, rot6], dim=1) * vm
        else:
            acc_in = imu33[:, :15, :] * vm
            rot_in = torch.cat([imu33[:, 15:33, :], rot6], dim=1) * vm

        thm = imu_thm[:, :, 39:44]
        tof_in = torch.where(tof_grids >= 0.0, tof_grids / 255.0, torch.zeros_like(tof_grids))
        sensor = torch.cat([thm, self.spatial(tof_in)], dim=-1).transpose(1, 2) * vm

        ha, vm_ds = self.imu_acc1(acc_in, vm)
        ha, _ = self.imu_acc2(ha, vm_ds)
        hr, _ = self.imu_rot2(*self.imu_rot1(rot_in, vm))
        hs, _ = self.tof_conv2(*self.tof_conv1(sensor, vm))

        if self.use_gate:
            gate_in = (sensor * vm).sum(dim=-1) / vm.sum(dim=-1).clamp(min=1.0)
            hs = hs * self.gate_mlp(gate_in).unsqueeze(-1)

        fused = (self.fuse_conv(torch.cat([ha, hr, hs], dim=1)) * vm_ds).transpose(1, 2)
        valid_ds = vm_ds.squeeze(1) > 0.5
        h_seq = self.rope_attn(fused, valid_ds) if self.use_rope else fused

        stage_logits = self.segmenter(imu33)
        if self.use_stage_attn:
            if self.use_stage_prior:
                stage_probs = torch.softmax(stage_logits.detach().masked_fill(~valid_ds[:, None, :], -1e4), dim=1) * vm_ds
                pooled = self.stage_attn(h_seq, stage_probs, valid_ds)
            else:
                k = self.stage_attn.k_proj(h_seq)
                v = self.stage_attn.v_proj(h_seq)
                logits = torch.einsum("sd,btd->bst", self.stage_attn.queries, k) * self.stage_attn.scale
                logits = logits.masked_fill(~valid_ds[:, None, :], -1e4)
                attn = self.stage_attn.drop(torch.softmax(logits, dim=-1))
                pooled = torch.einsum("bst,btd->bsd", attn, v).reshape(h_seq.size(0), -1)
        else:
            m_f = valid_ds.unsqueeze(-1).to(h_seq.dtype)
            mean_p = (h_seq * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
            max_p = h_seq.masked_fill(~valid_ds.unsqueeze(-1), -1e4).max(dim=1).values
            pooled = torch.cat([mean_p, max_p], dim=-1)

        feat = self.head(pooled)
        return self.classifier(feat), self.bin_head(feat).squeeze(-1), stage_logits


def prepare_data():
    fix._check_geometry()
    c140_mod.build_cache_140()
    cache = np.load(c140_mod.CACHE_140, allow_pickle=False)
    base_cached, index = data.load_cache()
    pad_len = c140_mod.PAD_140

    labels_all = base_cached["gesture"].astype(np.int64)
    lengths_all = np.minimum(cache["lengths"].astype(np.int64), pad_len)
    subjects = cache["subject"].astype(str)
    hands = cache["handedness"].astype(np.int64)
    imu = np.array(cache["imu"], dtype=np.float32)
    thm = np.array(cache["thm"], dtype=np.float32)
    grids = np.array(cache["tof"], dtype=np.float32).reshape(-1, pad_len, 5, 8, 8)
    stages_all = np.array(cache["stages"], dtype=np.int64)

    imu, thm, grids, n_up, n_left = fix.correct(imu, thm, grids, subjects, hands)
    print(f"ablation data corrected upside-down {n_up} left-handed {n_left}", flush=True)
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

    return x_it, x_tof, y, st, ln


def run_variant(name, kwargs, d):
    x_it, x_tof, y, st, ln = d
    device = torch.device("cuda")
    seed_everything(SEED)

    val_blank_it = x_it["val"].copy()
    val_blank_it[:, :, 39:44] = 0.0
    val_blank_tof = np.full_like(x_tof["val"], -1.0)

    blank_it = x_it["test"].copy()
    blank_it[:, :, 39:44] = 0.0
    blank_tof = np.full_like(x_tof["test"], -1.0)

    def make_eval_dl(it, tf, lb, s, l):
        ds = TensorDataset(torch.from_numpy(it), torch.from_numpy(tf), torch.from_numpy(lb), torch.from_numpy(s), torch.from_numpy(l))
        return DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)

    train_ds = FastAugDataset(x_it["train"], x_tof["train"], y["train"], st["train"], ln["train"], seed=SEED)
    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, generator=g, num_workers=0, pin_memory=True)
    val_loader = make_eval_dl(x_it["val"], x_tof["val"], y["val"], st["val"], ln["val"])
    val_blank_loader = make_eval_dl(val_blank_it, val_blank_tof, y["val"], st["val"], ln["val"])
    test_loader = make_eval_dl(x_it["test"], x_tof["test"], y["test"], st["test"], ln["test"])
    blank_loader = make_eval_dl(blank_it, blank_tof, y["test"], st["test"], ln["test"])

    model = AblatedOurAttn140Net(**kwargs).to(device)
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
    best_val_full = -1.0
    best_val_blank = -1.0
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

            drop = torch.rand(bit.shape[0], device=device) < MASK_PROB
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
                + attn_mod.BIN_WEIGHT * F.binary_cross_entropy_with_logits(bin_logits, y_bin)
                + stage_mod.STAGE_WEIGHT * stage_criterion(
                    stage_logits.transpose(1, 2).reshape(-1, stage_mod.N_STAGES), bs_ds.reshape(-1)
                )
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        vm = eval_dl(val_loader)
        vbm = eval_dl(val_blank_loader)
        sel = 0.7 * vm["score"] + 0.3 * vbm["score"]
        if sel > best_score:
            best_score = sel
            best_val_full = vm["score"]
            best_val_blank = vbm["score"]
            best_epoch = epoch
            stall = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stall += 1
        if epoch % 30 == 0 or stall >= PATIENCE:
            print(f"  [{name}] epoch {epoch} val {vm['score']:.4f} val_blank {vbm['score']:.4f} best {best_score:.4f}@{best_epoch} stall {stall}", flush=True)
        if stall >= PATIENCE:
            stopped = epoch
            break

    v_out = OUT / name
    v_out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, v_out / "best.pth")
    model.load_state_dict(best_state)
    tm = eval_dl(test_loader)
    bm = eval_dl(blank_loader)
    row = {
        "name": name,
        "stopped_epoch": stopped,
        "best_epoch": best_epoch,
        "best_sel": best_score,
        "best_val": best_val_full,
        "best_val_blank": best_val_blank,
        "test": tm["score"],
        "binary_f1": tm["binary_f1"],
        "macro_f1": tm["macro_f1"],
        "accuracy": tm["accuracy"],
        "blank": bm["score"],
        "blank_binary_f1": bm["binary_f1"],
        "blank_macro_f1": bm["macro_f1"],
        "blank_accuracy": bm["accuracy"],
        "avg_50_50": 0.5 * (tm["score"] + bm["score"]),
    }
    (v_out / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"DONE [{name}] stop {stopped} best {best_epoch} | TEST {row['test']:.4f} macro {row['macro_f1']:.4f} blank {row['blank']:.4f} 50/50 {row['avg_50_50']:.4f}", flush=True)
    return row


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True

    d = prepare_data()
    variants = [
        ("no_lpf", {"use_lpf": False}),
        ("no_gate", {"use_gate": False}),
        ("no_rope_attn", {"use_rope": False}),
        ("no_stage_prior", {"use_stage_prior": False}),
        ("no_stage_attn", {"use_stage_attn": False}),
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name, kwargs in variants:
        summary_file = OUT / name / "summary.json"
        if summary_file.exists():
            row = json.loads(summary_file.read_text(encoding="utf-8"))
            print(f"SKIP [{name}] loaded existing summary: TEST {row['test']:.4f} blank {row['blank']:.4f}", flush=True)
        else:
            row = run_variant(name, kwargs, d)
        results.append(row)
        (OUT / "ablation_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
