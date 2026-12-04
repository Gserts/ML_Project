"""OurAttn140 with synchronous temporal/sensor augmentations and blank-aware checkpointing."""

from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

import cmi_2nd_place as p2
import cmi_clean_140 as c140
import cmi_data as data
import cmi_fix_aug as fix
import cmi_fix_logic as fl
import cmi_our_attn_140 as attn_mod
import cmi_public_cnn as base
import cmi_public_cnn_stage as stage_mod
from cmi_metric import TARGET_INDEX, hierarchical_f1, indices_to_names
from train_cmi import BATCH, SEED, seed_everything

OUT = Path("runs/cmi_our_attn_140_aug")
MASK_PROB = 0.30
MAX_EPOCHS = attn_mod.MAX_EPOCHS
PATIENCE = attn_mod.PATIENCE


def _aug_sample(it, tf, st, length, rng):
    """Apply synchronous temporal stretch/shift, IMU33 scale/noise, and ToF spatial shift."""
    pad_len = it.shape[0]
    L = int(length)
    valid_start = pad_len - L

    it_v = it[valid_start:]
    tf_v = tf[valid_start:]
    st_v = st[valid_start:]

    # 1. Synchronous time-stretch (0.85 .. 1.15)
    if L >= 8 and rng.random() < 0.75:
        rate = rng.uniform(0.85, 1.15)
        new_L = max(4, min(pad_len, int(round(L * rate))))
        if new_L != L:
            src_x = np.linspace(0.0, 1.0, L, dtype=np.float32)
            dst_x = np.linspace(0.0, 1.0, new_L, dtype=np.float32)
            it_v = np.stack([np.interp(dst_x, src_x, it_v[:, c]) for c in range(it_v.shape[1])], axis=1).astype(np.float32)
            nn_idx = np.clip(np.round(dst_x * (L - 1)).astype(np.int64), 0, L - 1)
            tf_v = tf_v[nn_idx]
            st_v = st_v[nn_idx]
            L = new_L

    # 2. Synchronous time-shift (-15% .. +15% of L) inside right-aligned buffer
    out_it = np.zeros_like(it)
    out_tf = np.full_like(tf, -1.0)
    out_st = np.full_like(st, -1)

    shift = int(round(rng.uniform(-0.15, 0.15) * L)) if (L >= 8 and rng.random() < 0.75) else 0
    # Right-aligned base start is (pad_len - L); shift < 0 moves earlier (leaves trailing zeros),
    # shift > 0 moves later (crops tail).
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

    # 3. Light IMU33 scale jitter & Gaussian noise (channels 0:33 only, before sensor masking)
    if rng.random() < 0.5:
        scale_j = rng.uniform(0.95, 1.05, size=(1, 33)).astype(np.float32)
        out_it[valid_sl, :33] *= scale_j
    if rng.random() < 0.5:
        out_it[valid_sl, :33] += rng.normal(0.0, 0.03, size=(new_length, 33)).astype(np.float32)

    # 4. Optional 1-pixel ToF spatial shift (preserving -1.0 missing mask)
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


class AugAttnDataset(Dataset):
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
        it, tf, st, ln = _aug_sample(self.it[idx], self.tf[idx], self.st[idx], self.ln[idx], self.rng)
        return (
            torch.from_numpy(it),
            torch.from_numpy(tf),
            torch.tensor(self.lb[idx], dtype=torch.long),
            torch.from_numpy(st),
            torch.tensor(ln, dtype=torch.long),
        )


def main():
    fix._check_geometry()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True

    c140.build_cache_140()
    cache = np.load(c140.CACHE_140, allow_pickle=False)
    base_cached, index = data.load_cache()
    pad_len = c140.PAD_140

    labels_all = base_cached["gesture"].astype(np.int64)
    lengths_all = np.minimum(cache["lengths"].astype(np.int64), pad_len)
    subjects = cache["subject"].astype(str)
    hands = cache["handedness"].astype(np.int64)
    imu = np.array(cache["imu"], dtype=np.float32)
    thm = np.array(cache["thm"], dtype=np.float32)
    grids = np.array(cache["tof"], dtype=np.float32).reshape(-1, pad_len, 5, 8, 8)
    stages_all = np.array(cache["stages"], dtype=np.int64)

    imu, thm, grids, n_up, n_left = fix.correct(imu, thm, grids, subjects, hands)
    print(f"our_attn_140_aug corrected upside-down {n_up} left-handed {n_left}", flush=True)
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

    val_blank_it = x_it["val"].copy()
    val_blank_it[:, :, 39:44] = 0.0
    val_blank_tof = np.full_like(x_tof["val"], -1.0)

    blank_it = x_it["test"].copy()
    blank_it[:, :, 39:44] = 0.0
    blank_tof = np.full_like(x_tof["test"], -1.0)

    def make_eval_dl(it, tf, lb, s, l):
        ds = TensorDataset(torch.from_numpy(it), torch.from_numpy(tf), torch.from_numpy(lb), torch.from_numpy(s), torch.from_numpy(l))
        return DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)

    train_ds = AugAttnDataset(x_it["train"], x_tof["train"], y["train"], st["train"], ln["train"], seed=SEED)
    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, generator=g, num_workers=0, pin_memory=True)
    val_loader = make_eval_dl(x_it["val"], x_tof["val"], y["val"], st["val"], ln["val"])
    val_blank_loader = make_eval_dl(val_blank_it, val_blank_tof, y["val"], st["val"], ln["val"])
    test_loader = make_eval_dl(x_it["test"], x_tof["test"], y["test"], st["test"], ln["test"])
    blank_loader = make_eval_dl(blank_it, blank_tof, y["test"], st["test"], ln["test"])

    device = torch.device("cuda")
    seed_everything(SEED)
    model = attn_mod.OurAttn140Net().to(device)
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
        if epoch % 15 == 0 or stall >= PATIENCE:
            print(
                f"  our_attn_aug epoch {epoch} val {vm['score']:.4f} val_blank {vbm['score']:.4f} "
                f"sel {sel:.4f} best {best_score:.4f} at {best_epoch} stall {stall}",
                flush=True,
            )
        if stall >= PATIENCE:
            stopped = epoch
            break

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / "best.pth")
    model.load_state_dict(best_state)
    tm = eval_dl(test_loader)
    bm = eval_dl(blank_loader)
    row = {
        "name": "our_attn_140_aug",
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
    }
    (OUT / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"our_attn_aug stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} macro {row['macro_f1']:.4f} blank {row['blank']:.4f} "
        f"50/50 {0.5*(row['test']+row['blank']):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
