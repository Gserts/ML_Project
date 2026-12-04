"""Clean 140-frame 2nd-Place model fixing all 4 identified logical flaws:

1. PAD_LEN = 140 (cuts truncated sequences from 10.8% down to 3.7%), cached
   separately in cmi_cache/sequences_140.npz without touching sequences.npz.
2. No ToF bfill fabrication: ToF -1 (no return) is preserved as a dedicated
   binary valid_mask channel alongside distance/255.0 -> Conv2d(2, 16, k=2).
3. Pre-scaler physical kinematics: rot_angle, rot6d, and Euclidean norms are
   computed in physical space BEFORE StandardScaler.
4. Masked SEBlock, Masked Sensor Gate, and Masked 3-Phase Attention: left
   zero-padding is strictly masked out (-1e4 before softmax / masked mean).
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import cmi_2nd_place as p2
import cmi_data as data
import cmi_fix_aug as fix
import cmi_fix_logic as fl
import cmi_public_cnn as base
import cmi_public_cnn_stage as stage_mod
from cmi_metric import hierarchical_f1, indices_to_names
from train_cmi import BATCH, SEED, seed_everything

PAD_140 = 140
CACHE_140 = data.CACHE_DIR / "sequences_140.npz"
OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_clean_140")


def _pad_tail_len(values, pad_len):
    length = min(values.shape[0], pad_len)
    out = np.zeros((pad_len, values.shape[1]), dtype=np.float32)
    if values.shape[0] >= pad_len:
        out[:] = values[-pad_len:]
    else:
        out[-values.shape[0] :] = values
    return out, length


def _pad_tail_tof(values, pad_len):
    out = np.full((pad_len, values.shape[1]), -1.0, dtype=np.float32)
    if values.shape[0] >= pad_len:
        out[:] = values[-pad_len:]
    else:
        out[-values.shape[0] :] = values
    return out


def build_cache_140():
    if CACHE_140.exists():
        return
    print("building 140-frame cache (one-time)...", flush=True)
    usecols = ["sequence_id", "sequence_counter", "subject", "behavior"] + data.IMU_COLS + data.THM_COLS + data.TOF_COLS
    name_to_idx = {n: i for i, n in enumerate(stage_mod.STAGE_NAMES)}
    store = {}
    with zipfile.ZipFile(data.ZIP_PATH) as archive:
        demo = pd.read_csv(archive.open("train_demographics.csv"))
        handed = dict(zip(demo["subject"], demo["handedness"].astype(int)))
        with archive.open("train.csv") as handle:
            for ci, chunk in enumerate(pd.read_csv(handle, usecols=usecols, chunksize=40_000), start=1):
                if ci % 5 == 0:
                    print(f"  cache140 chunk {ci}", flush=True)
                imu = np.nan_to_num(chunk[data.IMU_COLS].to_numpy(np.float32), nan=0.0)
                thm = chunk[data.THM_COLS].to_numpy(np.float32)
                tof = np.nan_to_num(chunk[data.TOF_COLS].to_numpy(np.float32), nan=-1.0)
                beh = chunk["behavior"].map(name_to_idx).to_numpy(np.int64)
                cnt = chunk["sequence_counter"].to_numpy(np.int32)
                sids = chunk["sequence_id"].to_numpy()
                order = np.argsort(sids, kind="mergesort")
                sids_s = sids[order]
                cuts = np.flatnonzero(sids_s[1:] != sids_s[:-1]) + 1
                for st, en in zip(np.r_[0, cuts], np.r_[cuts, len(sids_s)]):
                    idx = order[st:en]
                    sid = str(sids_s[st])
                    rec = store.get(sid)
                    if rec is None:
                        rec = {
                            "imu": [], "thm": [], "tof": [], "beh": [], "cnt": [],
                            "subject": str(chunk.iloc[int(idx[0])]["subject"]),
                        }
                        store[sid] = rec
                    rec["imu"].append(imu[idx])
                    rec["thm"].append(thm[idx])
                    rec["tof"].append(tof[idx])
                    rec["beh"].append(beh[idx])
                    rec["cnt"].append(cnt[idx])

    sids_sorted = sorted(store)
    n = len(sids_sorted)
    imu_out = np.zeros((n, PAD_140, 7), dtype=np.float32)
    thm_out = np.zeros((n, PAD_140, 5), dtype=np.float32)
    tof_out = np.full((n, PAD_140, 320), -1.0, dtype=np.float32)
    stage_out = np.full((n, PAD_140), -1, dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int32)
    subjects, hands = [], []

    for i, sid in enumerate(sids_sorted):
        rec = store[sid]
        order = np.argsort(np.concatenate(rec["cnt"]), kind="mergesort")
        imu_seq = np.concatenate(rec["imu"], axis=0)[order]
        thm_seq = data._fill_time(np.concatenate(rec["thm"], axis=0)[order])
        tof_seq = np.concatenate(rec["tof"], axis=0)[order]
        beh_seq = np.concatenate(rec["beh"])[order]

        imu_out[i], ln = _pad_tail_len(imu_seq, PAD_140)
        thm_out[i], _ = _pad_tail_len(thm_seq, PAD_140)
        tof_out[i] = _pad_tail_tof(tof_seq, PAD_140)
        stage_out[i, -ln:] = beh_seq[-ln:]
        lengths[i] = ln
        subjects.append(rec["subject"])
        hands.append(int(handed[rec["subject"]]))

    np.savez_compressed(
        CACHE_140,
        sequence_id=np.asarray(sids_sorted),
        imu=imu_out,
        thm=thm_out,
        tof=tof_out,
        stages=stage_out,
        lengths=lengths,
        subject=np.asarray(subjects),
        handedness=np.asarray(hands, dtype=np.int64),
    )
    print(f"saved {CACHE_140}", flush=True)


class ToF2ChSpatial(nn.Module):
    """2-channel ToF spatial conv: ch0 = valid_dist/255, ch1 = valid_mask (1 if >=0 else 0)."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 16, kernel_size=2, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 16, kernel_size=2, bias=False)
        self.bn2 = nn.BatchNorm2d(16)

    def forward(self, raw_grids):
        # raw_grids: (B, T, 5, 8, 8) with -1 for missing
        b, t, s, h, w = raw_grids.shape
        valid = (raw_grids >= 0.0).to(raw_grids.dtype)
        dist = torch.where(raw_grids >= 0.0, raw_grids / 255.0, torch.zeros_like(raw_grids))
        x = torch.stack([dist, valid], dim=-3).reshape(b * t * s, 2, h, w)
        x = F.silu(self.bn1(self.conv1(x)))
        x = F.silu(self.bn2(self.conv2(x))).mean(dim=(2, 3))
        return x.reshape(b, t, s * 16)


class MaskedSEResPoolBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k, dropout, pool_k=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, k, padding=k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, k, padding=k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = fl.MaskedSEBlock(out_ch)
        self.shortcut = nn.Identity()
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, bias=False), nn.BatchNorm1d(out_ch))
        self.pool = nn.MaxPool1d(pool_k) if pool_k > 1 else nn.Identity()
        self.pool_k = pool_k
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid_mask):
        sc = self.shortcut(x)
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)), valid_mask)
        h = self.drop(F.silu(h + sc)) * valid_mask
        if self.pool_k > 1:
            h = self.pool(h)
            valid_mask = F.max_pool1d(valid_mask, self.pool_k)
        return h, valid_mask


class Clean140Net(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = 15
        self.lpf_acc = nn.Conv1d(3, 3, kernel, padding=kernel // 2, groups=3, bias=False)
        self.lpf_gyro = nn.Conv1d(3, 3, kernel, padding=kernel // 2, groups=3, bias=False)
        nn.init.kaiming_normal_(self.lpf_acc.weight, mode="fan_out")
        nn.init.kaiming_normal_(self.lpf_gyro.weight, mode="fan_out")

        self.spatial = ToF2ChSpatial()
        self.imu_acc1 = MaskedSEResPoolBlock(21, 64, 3, dropout=0.25, pool_k=2)
        self.imu_acc2 = MaskedSEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.imu_rot1 = MaskedSEResPoolBlock(30, 64, 3, dropout=0.25, pool_k=2)
        self.imu_rot2 = MaskedSEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.tof_conv1 = MaskedSEResPoolBlock(85, 64, 3, dropout=0.25, pool_k=2)
        self.tof_conv2 = MaskedSEResPoolBlock(64, 128, 3, dropout=0.25, pool_k=1)

        self.gate_mlp = nn.Sequential(nn.Linear(85, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())

        self.backbone = nn.Sequential(
            nn.Conv1d(384, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Conv1d(256, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
        )
        self.phase_head = nn.Conv1d(256, 3, kernel_size=1)
        self.attn_proj = nn.ModuleList(nn.Linear(256, 1) for _ in range(3))

        self.head = nn.Sequential(
            nn.Linear(256 * 3, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, fix.N_CLASSES),
        )

    def forward(self, imu_thm, tof_grids, lengths):
        # imu_thm: (B, 140, 44) = [imu33 (0:33), rot6d (33:39), thm (39:44)]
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
        sensor = torch.cat([thm, self.spatial(tof_grids)], dim=-1).transpose(1, 2) * vm

        ha, vm_ds = self.imu_acc1(acc_in, vm)
        ha, _ = self.imu_acc2(ha, vm_ds)
        hr, _ = self.imu_rot2(*self.imu_rot1(rot_in, vm))
        hs, _ = self.tof_conv2(*self.tof_conv1(sensor, vm))

        gate_in = (sensor * vm).sum(dim=-1) / vm.sum(dim=-1).clamp(min=1.0)
        hs = hs * self.gate_mlp(gate_in).unsqueeze(-1)

        hidden = self.backbone(torch.cat([ha, hr, hs], dim=1)) * vm_ds
        valid_ds = vm_ds.squeeze(1) > 0.5  # (B, 70)

        phase_logits = self.phase_head(hidden)
        phase_probs = torch.softmax(phase_logits.detach().masked_fill(~valid_ds[:, None, :], -1e4), dim=1) * vm_ds
        h_seq = hidden.transpose(1, 2)
        parts = []
        for p in range(3):
            raw_s = self.attn_proj[p](h_seq).squeeze(-1).masked_fill(~valid_ds, -1e4)
            w = torch.softmax(raw_s, dim=1) * phase_probs[:, p, :]
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
            parts.append(torch.einsum("btd,bt->bd", h_seq, w))
        return self.head(torch.cat(parts, dim=-1)), phase_logits


def main(pad_len=PAD_140):
    fix._check_geometry()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True

    build_cache_140()
    c140 = np.load(CACHE_140, allow_pickle=False)
    base_cached, index = data.load_cache()
    seq_ids_base = base_cached["sequence_id"].astype(str)
    seq_ids_140 = c140["sequence_id"].astype(str)
    if not np.array_equal(seq_ids_base, seq_ids_140):
        raise RuntimeError("sequence_id order mismatch")

    labels_all = base_cached["gesture"].astype(np.int64)
    lengths_all = np.minimum(c140["lengths"].astype(np.int64), pad_len)
    subjects = c140["subject"].astype(str)
    hands = c140["handedness"].astype(np.int64)
    imu = np.array(c140["imu"][:, -pad_len:], dtype=np.float32)
    thm = np.array(c140["thm"][:, -pad_len:], dtype=np.float32)
    grids = np.array(c140["tof"][:, -pad_len:], dtype=np.float32).reshape(-1, pad_len, 5, 8, 8)
    phases_all = p2.map_4stages_to_3phases(np.array(c140["stages"][:, -pad_len:], dtype=np.int64))

    imu, thm, grids, n_up, n_left = fix.correct(imu, thm, grids, subjects, hands)
    print(f"{pad_len}f corrected upside-down {n_up} left-handed {n_left}", flush=True)
    imu = fix.continue_quat(imu, lengths_all)

    # Pre-scaler physical IMU33 + 6D rotation (passing pad_len-step lengths)
    orig_pad = data.PAD_LEN
    data.PAD_LEN = pad_len
    try:
        imu33 = fl.build_physical_imu39(imu, lengths_all)
        rot6d = p2.quat_to_rot6d(imu)
        imu_thm = np.concatenate([imu33, rot6d, thm], axis=-1).astype(np.float32)  # 44 ch

        # Fit StandardScaler on train real frames only
        tr_idx = index["train"]
        parts = [imu_thm[i, pad_len - int(lengths_all[i]) :] for i in tr_idx]
        from sklearn.preprocessing import StandardScaler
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

    x_it, x_tof, y, ph, ln = {}, {}, {}, {}, {}
    for fold in ("train", "val", "test"):
        idx = index[fold]
        ln[fold] = lengths_all[idx]
        x_it[fold] = apply_sc(imu_thm[idx], ln[fold])
        x_tof[fold] = grids[idx]
        y[fold] = labels_all[idx]
        ph[fold] = phases_all[idx]

    blank_it = x_it["test"].copy()
    blank_it[:, :, 39:44] = 0.0
    blank_tof = np.full_like(x_tof["test"], -1.0)

    def make_dl(it, tf, lb, p, l, shuf):
        ds = TensorDataset(torch.from_numpy(it), torch.from_numpy(tf), torch.from_numpy(lb), torch.from_numpy(p), torch.from_numpy(l))
        g = torch.Generator().manual_seed(SEED)
        return DataLoader(ds, batch_size=BATCH, shuffle=shuf, generator=g if shuf else None, num_workers=0, pin_memory=True)

    train_loader = make_dl(x_it["train"], x_tof["train"], y["train"], ph["train"], ln["train"], True)
    val_loader = make_dl(x_it["val"], x_tof["val"], y["val"], ph["val"], ln["val"], False)
    test_loader = make_dl(x_it["test"], x_tof["test"], y["test"], ph["test"], ln["test"], False)
    blank_loader = make_dl(blank_it, blank_tof, y["test"], ph["test"], ln["test"], False)

    device = torch.device("cuda")
    seed_everything(SEED)
    model = Clean140Net().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    phase_criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=p2.MAX_EPOCHS, eta_min=1e-5)

    def eval_dl(dl):
        model.eval()
        truth, pred = [], []
        with torch.inference_mode():
            for bit, btof, by, _bp, bl in dl:
                logits, _ = model(bit.to(device, non_blocking=True), btof.to(device, non_blocking=True), bl.to(device, non_blocking=True))
                truth.append(by.numpy())
                pred.append(logits.argmax(1).cpu().numpy())
        yt, yp = np.concatenate(truth), np.concatenate(pred)
        m = hierarchical_f1(indices_to_names(yt), indices_to_names(yp))
        m["accuracy"] = float((yt == yp).mean())
        return m

    best_score = -1.0
    best_state = None
    best_epoch = 0
    stall = 0
    stopped = p2.MAX_EPOCHS

    for epoch in range(1, p2.MAX_EPOCHS + 1):
        model.train()
        for bit, btof, by, bp, bl in train_loader:
            bit = bit.to(device, non_blocking=True)
            btof = btof.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bp = bp.to(device, non_blocking=True)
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
                    bp = bp[perm]

            optimizer.zero_grad(set_to_none=True)
            logits, phase_logits = model(bit, btof, bl)
            bp_ds = bp[:, 1::2]
            loss = criterion(logits, by) + p2.PHASE_WEIGHT * phase_criterion(
                phase_logits.transpose(1, 2).reshape(-1, 3), bp_ds.reshape(-1)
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
        if epoch % 15 == 0 or stall >= p2.PATIENCE:
            print(f"  clean{pad_len} epoch {epoch} val {vm['score']:.4f} macro {vm['macro_f1']:.4f} best {best_score:.4f} at {best_epoch} stall {stall}", flush=True)
        if stall >= p2.PATIENCE:
            stopped = epoch
            break

    out_dir = Path(rf"C:\Users\qiu\Downloads\8403\runs\cmi_clean_{pad_len}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / "best.pth")
    model.load_state_dict(best_state)
    tm = eval_dl(test_loader)
    bm = eval_dl(blank_loader)
    row = {
        "name": f"clean_{pad_len}",
        "pad_len": pad_len,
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
    (out_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"clean{pad_len} stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} macro {row['macro_f1']:.4f} blank {row['blank']:.4f} "
        f"50/50 {0.5*(row['test']+row['blank']):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad", type=int, default=PAD_140)
    args = ap.parse_args()
    main(args.pad)
