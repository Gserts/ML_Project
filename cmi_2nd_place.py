"""2nd-Place Kaggle CMI style reproduction on our locked split.

Key 2nd-place ideas implemented cleanly:
1. 6D continuous rotation representation from quaternion (first two columns of R)
   to eliminate q / -q discontinuity.
2. 3-Phase-Aware Attention Pooling: explicitly predicts 3 temporal phases
   (0: moving to target, 1: hand at target, 2: performing gesture) and uses
   phase probabilities to weight 3 separate attention heads (preventing attention
   dilution across long sequences).
3. Same-class (target-aware) Mixup so temporal alignment is preserved.
4. ResidualSECNNBlock with MaxPool1d(2) + CosineAnnealingLR + 25% sensor dropout.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R

import cmi_data as data
import cmi_fix_aug as fix
import cmi_public_cnn as base
import cmi_public_cnn_341 as wide
import cmi_public_cnn_stage as stage_mod
import cmi_public_cnn_tof2d as tof
import cmi_top_public_arch as top_pub
from cmi_metric import hierarchical_f1, indices_to_names
from cmi_tof_conv import load_grids
from train_cmi import BATCH, SEED, seed_everything

OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_2nd_place")
MAX_EPOCHS = 160
PATIENCE = 30
PHASE_WEIGHT = 0.4
MIXUP_PROB = 0.5
MIXUP_ALPHA = 0.4


def quat_to_rot6d(imu):
    """imu (N, T, 7) with rot_w,x,y,z at 3:7 -> rot6d (N, T, 6)."""
    n, t, _ = imu.shape
    q_xyzw = imu[:, :, [4, 5, 6, 3]].reshape(-1, 4).astype(np.float64)
    norms = np.linalg.norm(q_xyzw, axis=-1)
    ok = norms > 1e-6
    rot6 = np.zeros((len(q_xyzw), 6), dtype=np.float32)
    rot6[~ok, 0] = 1.0
    rot6[~ok, 4] = 1.0
    if np.any(ok):
        mats = R.from_quat(q_xyzw[ok] / norms[ok, None]).as_matrix()  # (M, 3, 3)
        rot6[ok] = mats[:, :, :2].reshape(-1, 6).astype(np.float32)
    return rot6.reshape(n, t, 6)


def map_4stages_to_3phases(stages_4):
    """Merge stage 0 & 1 into phase 0 (moving), stage 2 -> 1 (at target), stage 3 -> 2 (gesture)."""
    out = stages_4.copy()
    out[stages_4 == 1] = 0
    out[stages_4 == 2] = 1
    out[stages_4 == 3] = 2
    return out


class SecondPlaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.imu_fe = wide.Imu16()
        self.spatial = tof.ToFSpatial()
        self.imu_acc1 = top_pub.SEResPoolBlock(21, 64, 3, dropout=0.25, pool_k=2)
        self.imu_acc2 = top_pub.SEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        # 24 original rot channels + 6 rot6d channels = 30
        self.imu_rot1 = top_pub.SEResPoolBlock(30, 64, 3, dropout=0.25, pool_k=2)
        self.imu_rot2 = top_pub.SEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.tof_conv1 = top_pub.SEResPoolBlock(tof.SENSOR_1D, 64, 3, dropout=0.25, pool_k=2)
        self.tof_conv2 = top_pub.SEResPoolBlock(64, 128, 3, dropout=0.25, pool_k=1)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dense1_gate = nn.Linear(data.PAD_LEN, 16)
        self.dense2_gate = nn.Linear(16, 1)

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
        # Phase-aware 3-head attention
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

    def forward(self, values):
        # values: [imu16 (0:16), rot6d (16:22), thm (22:27), tof (27:347)]
        imu = self.imu_fe(values[:, :, :16].transpose(1, 2))
        rot6 = values[:, :, 16:22].transpose(1, 2)
        rot_in = torch.cat([imu[:, 21:, :], rot6], dim=1)

        thermopile = values[:, :, 22:27]
        pixels = values[:, :, 27:].reshape(values.shape[0], values.shape[1], 5, 8, 8)
        sensor = torch.cat([thermopile, self.spatial(pixels)], dim=-1).transpose(1, 2)

        hidden_sensor = self.tof_conv2(self.tof_conv1(sensor))
        gate_input = self.pool(sensor.transpose(1, 2)).squeeze(-1)
        gate = torch.sigmoid(self.dense2_gate(F.silu(self.dense1_gate(gate_input))))
        hidden_sensor = hidden_sensor * gate.unsqueeze(-1)

        acc = self.imu_acc2(self.imu_acc1(imu[:, :21, :]))
        rot = self.imu_rot2(self.imu_rot1(rot_in))
        hidden = self.backbone(torch.cat([acc, rot, hidden_sensor], dim=1))  # (B, 256, 50)

        phase_logits = self.phase_head(hidden)  # (B, 3, 50)
        phase_probs = torch.softmax(phase_logits.detach(), dim=1)  # detached to prevent early collapse
        h_seq = hidden.transpose(1, 2)  # (B, 50, 256)
        parts = []
        for p in range(3):
            raw_score = self.attn_proj[p](h_seq).squeeze(-1)  # (B, 50)
            w = torch.softmax(raw_score, dim=1) * phase_probs[:, p, :]
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
            parts.append(torch.einsum("btd,bt->bd", h_seq, w))
        return self.head(torch.cat(parts, dim=-1)), phase_logits


def same_class_mixup(bx, by, bp):
    """Mix each sample only with another sample of the exact same gesture class."""
    perm = torch.arange(bx.size(0), device=bx.device)
    for c in by.unique():
        idx = torch.nonzero(by == c, as_tuple=False).squeeze(-1)
        if len(idx) > 1:
            perm[idx] = idx[torch.randperm(len(idx), device=bx.device)]
    lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
    bx_mix = lam * bx + (1.0 - lam) * bx[perm]
    return bx_mix, by, bp


def main():
    fix._check_geometry()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True
    cached, index = data.load_cache()
    seq_ids = cached["sequence_id"].astype(str)
    labels_all = cached["gesture"].astype(np.int64)
    lengths_all = cached["lengths"].astype(np.int64)
    subjects = cached["subject"].astype(str)
    hands = cached["handedness"].astype(np.int64)
    imu = np.array(cached["imu"], dtype=np.float32)
    thm = np.array(cached["thm"], dtype=np.float32)

    print("reading ToF grids & building 6D rotation", flush=True)
    grids = load_grids(seq_ids).reshape(-1, data.PAD_LEN, 5, 8, 8)
    imu, thm, grids, n_up, n_left = fix.correct(imu, thm, grids, subjects, hands)
    print(f"corrected upside-down {n_up} left-handed {n_left}", flush=True)
    imu = fix.continue_quat(imu, lengths_all)
    rot6d = quat_to_rot6d(imu)
    base_feat = fix.pack_features(imu, thm, grids, lengths_all)
    features = np.concatenate([base_feat[:, :, :16], rot6d, base_feat[:, :, 16:]], axis=-1).astype(np.float32)
    print(f"2nd_place feature dim: {features.shape[-1]}", flush=True)

    print("reading behavior stages -> 3 phases", flush=True)
    phases_all = map_4stages_to_3phases(stage_mod.load_stages(seq_ids))

    made, phases, labels, lengths = {}, {}, {}, {}
    for fold in ("train", "val", "test"):
        made[fold] = features[index[fold]]
        phases[fold] = phases_all[index[fold]]
        labels[fold] = labels_all[index[fold]]
        lengths[fold] = lengths_all[index[fold]]
    scaler = data._fit_scaler(made["train"], lengths["train"])
    scaled = {fold: data._apply_scaler(made[fold], lengths[fold], scaler) for fold in made}
    blank = scaled["test"].copy()
    blank[:, :, 22:] = 0.0

    train_loader = stage_mod.make_loader(scaled["train"], labels["train"], phases["train"], lengths["train"], True)
    val_loader = stage_mod.make_loader(scaled["val"], labels["val"], phases["val"], lengths["val"], False)
    test_loader = stage_mod.make_loader(scaled["test"], labels["test"], phases["test"], lengths["test"], False)
    blank_loader = stage_mod.make_loader(blank, labels["test"], phases["test"], lengths["test"], False)

    device = torch.device("cuda")
    seed_everything(SEED)
    model = SecondPlaceNet().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    phase_criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)

    def eval_loader(loader):
        model.eval()
        truth, pred = [], []
        with torch.inference_mode():
            for bx, by, _bp, _bl in loader:
                logits, _ = model(bx.to(device, non_blocking=True))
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
    stopped = MAX_EPOCHS

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for bx, by, bp, _bl in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bp = bp.to(device, non_blocking=True)
            drop = torch.rand(bx.shape[0], device=device) < base.MASK_PROB
            if drop.any():
                bx = bx.clone()
                bx[drop, :, 22:] = 0.0
            if np.random.rand() < MIXUP_PROB:
                bx, by, bp = same_class_mixup(bx, by, bp)
            optimizer.zero_grad(set_to_none=True)
            logits, phase_logits = model(bx)
            # Downsample phase labels by 2 to match MaxPool1d(2) -> T=50
            bp_ds = bp[:, 1::2]
            loss = criterion(logits, by) + PHASE_WEIGHT * phase_criterion(
                phase_logits.transpose(1, 2).reshape(-1, 3), bp_ds.reshape(-1)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        val_m = eval_loader(val_loader)
        if val_m["score"] > best_score:
            best_score = val_m["score"]
            best_epoch = epoch
            stall = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stall += 1
        if epoch % 15 == 0 or stall >= PATIENCE:
            print(f"  2nd_place epoch {epoch} val {val_m['score']:.4f} macro {val_m['macro_f1']:.4f} best {best_score:.4f} at {best_epoch} stall {stall}", flush=True)
        if stall >= PATIENCE:
            stopped = epoch
            break

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / "best.pth")
    model.load_state_dict(best_state)
    test_m = eval_loader(test_loader)
    blank_m = eval_loader(blank_loader)
    row = {
        "name": "2nd_place_repro",
        "stopped_epoch": stopped,
        "best_epoch": best_epoch,
        "best_val": best_score,
        "test": test_m["score"],
        "binary_f1": test_m["binary_f1"],
        "macro_f1": test_m["macro_f1"],
        "accuracy": test_m["accuracy"],
        "blank": blank_m["score"],
        "blank_binary_f1": blank_m["binary_f1"],
        "blank_macro_f1": blank_m["macro_f1"],
        "blank_accuracy": blank_m["accuracy"],
    }
    (OUT / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"2nd_place stop {stopped} best_epoch {best_epoch} TEST {row['test']:.4f} macro {row['macro_f1']:.4f} blank {row['blank']:.4f}", flush=True)


if __name__ == "__main__":
    main()
