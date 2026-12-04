"""Fix 3 genuine logical/mathematical flaws on top of soft_tof2x2 (0.8721):

1. Pre-scaler physical kinematics: compute rot_angle = 2*acos(rot_w), Euclidean
   norms (acc_mag, linear_acc_mag, angular_vel_mag, gyro_mag), jerks, and
   rot_angle_vel in physical space BEFORE StandardScaler (fixing the bug where
   StandardScaler distorted rot_w outside [-1, 1] and broke rotation-invariant norms).
2. Length-invariant Masked SEBlock & Masked Sensor Gate: mask out left zero-padding
   so short sequences (e.g. 29 frames + 71 pad frames) are never diluted by pad
   frames or bound to absolute frame indices in Linear(100, 16).
3. Per-stage Mean + Max pooling (via 256-d projection -> 256*2*4 = 2048-d) so
   burst gesture peaks inside a stage are preserved rather than smoothed out.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cmi_data as data
import cmi_fix_aug as fix
import cmi_public_cnn as base
import cmi_public_cnn_stage as stage_mod
import cmi_public_cnn_tof2d as tof
import cmi_stage_improve as imp
from cmi_physical_channels import _linear, features_for
from cmi_tof_conv import load_grids
from train_cmi import SEED, seed_everything

OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_fix_logic")
SPATIAL_CH = 8
SENSOR_1D = tof.THM_DIM + 5 * SPATIAL_CH * 4  # 165
PRE_IMU_DIM = 39  # 21 acc-side + 18 gyro/rot-side physical channels (before 6 LPF channels)


def build_physical_imu39(imu, lengths):
    """Compute all nonlinear physical magnitudes & angles BEFORE StandardScaler."""
    linear_acc = _linear(imu, lengths)
    jerk = features_for("jerk", imu, lengths)[:, :, 7:]
    ang_vel = features_for("ang", imu, lengths)[:, :, 7:]

    acc = imu[:, :, 0:3]
    rot_w = imu[:, :, 3:4]
    gyro = imu[:, :, 4:7]

    def diff_rep(arr):
        d = np.zeros_like(arr)
        d[:, 1:, :] = arr[:, 1:, :] - arr[:, :-1, :]
        d[:, 0, :] = d[:, 1, :]
        return d

    def diff_zero(arr):
        d = np.zeros_like(arr)
        d[:, 1:, :] = arr[:, 1:, :] - arr[:, :-1, :]
        return d

    acc_mag = np.linalg.norm(acc, axis=-1, keepdims=True)
    lin_mag = np.linalg.norm(linear_acc, axis=-1, keepdims=True)
    lin_mag_jerk = diff_rep(lin_mag)

    gyro_mag = np.linalg.norm(gyro, axis=-1, keepdims=True)
    gyro_delta = diff_zero(gyro)
    ang_mag = np.linalg.norm(ang_vel, axis=-1, keepdims=True)
    ang_mag_jerk = diff_rep(ang_mag)
    ang_dist = ang_mag.copy()

    rot_angle = 2.0 * np.arccos(np.clip(rot_w, -1.0, 1.0))
    rot_angle_vel = diff_rep(rot_angle)

    acc_side = [acc, acc_mag, jerk, acc ** 2, linear_acc, lin_mag, lin_mag_jerk]  # 3+1+3+3+3+1+1 = 15 (+6 LPF = 21)
    rot_side = [
        gyro, gyro_mag, gyro_delta, gyro ** 2, ang_vel, ang_mag, ang_mag_jerk, ang_dist, rot_angle, rot_angle_vel
    ]  # 3+1+3+3+3+1+1+1+1+1 = 18 (+6 LPF = 24)
    # Zero out padded frames cleanly
    out = np.concatenate(acc_side + rot_side, axis=-1).astype(np.float32)  # 15 + 18 = 33
    mask = data._real_mask(lengths)[:, :, None]
    return np.where(mask, out, 0.0).astype(np.float32)


class MaskedSEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, values, valid_mask):
        # values: (B, C, T), valid_mask: (B, 1, T)
        denom = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        sq = (values * valid_mask).sum(dim=-1) / denom.squeeze(-1)
        w = self.excitation(sq).unsqueeze(-1)
        return values * w


class MaskedResidualSECNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = MaskedSEBlock(out_channels)
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        self.dropout = nn.Dropout(dropout)

    def forward(self, values, valid_mask):
        shortcut = self.shortcut(values)
        hidden = F.silu(self.bn1(self.conv1(values)))
        hidden = self.bn2(self.conv2(hidden))
        hidden = self.se(hidden, valid_mask)
        hidden = F.silu(hidden + shortcut)
        return self.dropout(hidden) * valid_mask


class LogicFixedNet(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = 15
        self.lpf_acc = nn.Conv1d(3, 3, kernel, padding=kernel // 2, groups=3, bias=False)
        self.lpf_gyro = nn.Conv1d(3, 3, kernel, padding=kernel // 2, groups=3, bias=False)
        nn.init.kaiming_normal_(self.lpf_acc.weight, mode="fan_out")
        nn.init.kaiming_normal_(self.lpf_gyro.weight, mode="fan_out")

        self.spatial = imp.ToFSpatial2x2()
        self.imu_block11 = MaskedResidualSECNNBlock(21, 64, 3, dropout=0.3)
        self.imu_block12 = MaskedResidualSECNNBlock(64, 128, 5, dropout=0.3)
        self.imu_block21 = MaskedResidualSECNNBlock(24, 64, 3, dropout=0.3)
        self.imu_block22 = MaskedResidualSECNNBlock(64, 128, 5, dropout=0.3)
        self.tof_conv1 = MaskedResidualSECNNBlock(SENSOR_1D, 64, 3, dropout=0.3)
        self.tof_conv2 = MaskedResidualSECNNBlock(64, 128, 3, dropout=0.3)

        # Length-invariant Sensor Gate on valid-frame channel mean
        self.gate_mlp = nn.Sequential(nn.Linear(SENSOR_1D, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())

        self.cnn_backbone1 = nn.Sequential(
            nn.Conv1d(384, 256, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.4),
        )
        self.cnn_backbone2 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.4),
        )
        self.segmenter = nn.Sequential(
            nn.Conv1d(33, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, stage_mod.N_STAGES, kernel_size=1),
        )
        # 256 * 2 (Mean + Max) * 4 stages = 2048
        self.dense1 = nn.Linear(256 * 2 * stage_mod.N_STAGES, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.5)
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        self.classifier = nn.Linear(128, fix.N_CLASSES)

    def forward(self, values, lengths):
        # values: [33 precomputed IMU, 5 THM, 320 ToF] = 358 ch
        steps = values.shape[1]
        positions = torch.arange(steps, device=values.device)
        valid = positions[None, :] >= (steps - lengths)[:, None]
        valid_mask = valid[:, None, :].to(values.dtype)  # (B, 1, T)

        imu33 = values[:, :, :33].transpose(1, 2)  # (B, 33, T)
        acc = imu33[:, 0:3, :]
        gyro = imu33[:, 15:18, :]
        acc_lpf = self.lpf_acc(acc)
        gyro_lpf = self.lpf_gyro(gyro)
        acc_in = torch.cat([imu33[:, :15, :], acc_lpf, acc - acc_lpf], dim=1) * valid_mask  # 21
        rot_in = torch.cat([imu33[:, 15:33, :], gyro_lpf, gyro - gyro_lpf], dim=1) * valid_mask  # 24

        thm = values[:, :, 33:38]
        pixels = values[:, :, 38:].reshape(values.shape[0], steps, 5, 8, 8)
        sensor = torch.cat([thm, self.spatial(pixels)], dim=-1).transpose(1, 2) * valid_mask

        hidden_acc = self.imu_block12(self.imu_block11(acc_in, valid_mask), valid_mask)
        hidden_rot = self.imu_block22(self.imu_block21(rot_in, valid_mask), valid_mask)
        hidden_sen = self.tof_conv2(self.tof_conv1(sensor, valid_mask), valid_mask)

        denom = valid_mask.sum(dim=-1).clamp(min=1.0)
        gate_in = (sensor * valid_mask).sum(dim=-1) / denom  # (B, SENSOR_1D)
        gate = self.gate_mlp(gate_in).unsqueeze(-1)
        hidden_sen = hidden_sen * gate

        hidden = self.cnn_backbone2(self.cnn_backbone1(torch.cat([hidden_acc, hidden_rot, hidden_sen], dim=1)))
        hidden = hidden * valid_mask

        stage_logits = self.segmenter(imu33)
        probs = torch.softmax(stage_logits.detach(), dim=1) * valid_mask
        weights = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        parts = []
        for s in range(stage_mod.N_STAGES):
            w = weights[:, s, :]  # (B, T)
            s_mean = torch.einsum("bct,bt->bc", hidden, w)
            # Soft-weighted max over valid frames in stage
            s_max = (hidden * w.unsqueeze(1)).masked_fill(~valid[:, None, :], -1e4).max(dim=-1).values
            parts.extend([s_mean, s_max])

        pooled = torch.cat(parts, dim=-1)
        pooled = self.drop1(F.silu(self.bn_dense1(self.dense1(pooled))))
        pooled = self.drop2(F.silu(self.bn_dense2(self.dense2(pooled))))
        return self.classifier(pooled), stage_logits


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

    print("reading ToF grids & computing pre-scaler physical IMU33", flush=True)
    grids = load_grids(seq_ids).reshape(-1, data.PAD_LEN, 5, 8, 8)
    imu, thm, grids, n_up, n_left = fix.correct(imu, thm, grids, subjects, hands)
    print(f"corrected upside-down {n_up} left-handed {n_left}", flush=True)
    imu = fix.continue_quat(imu, lengths_all)
    imu33 = build_physical_imu39(imu, lengths_all)
    flat_tof = np.nan_to_num(grids.reshape(len(seq_ids), data.PAD_LEN, -1), nan=0.0).astype(np.float32)
    features = np.concatenate([imu33, thm, flat_tof], axis=-1).astype(np.float32)
    print(f"fix_logic feature dim: {features.shape[-1]}", flush=True)
    stages_all = stage_mod.load_stages(seq_ids)

    made, stages, labels, lengths = {}, {}, {}, {}
    for fold in ("train", "val", "test"):
        made[fold] = features[index[fold]]
        stages[fold] = stages_all[index[fold]]
        labels[fold] = labels_all[index[fold]]
        lengths[fold] = lengths_all[index[fold]]
    scaler = data._fit_scaler(made["train"], lengths["train"])
    scaled = {fold: data._apply_scaler(made[fold], lengths[fold], scaler) for fold in made}
    blank = scaled["test"].copy()
    blank[:, :, 33:] = 0.0

    device = torch.device("cuda")
    seed_everything(SEED)
    model = LogicFixedNet().to(device)
    criterion = nn.CrossEntropyLoss()
    stage_criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    train_loader = stage_mod.make_loader(scaled["train"], labels["train"], stages["train"], lengths["train"], True)
    val_loader = stage_mod.make_loader(scaled["val"], labels["val"], stages["val"], lengths["val"], False)
    test_loader = stage_mod.make_loader(scaled["test"], labels["test"], stages["test"], lengths["test"], False)
    blank_loader = stage_mod.make_loader(blank, labels["test"], stages["test"], lengths["test"], False)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    stall = 0
    stopped = base.MAX_EPOCHS
    for epoch in range(1, base.MAX_EPOCHS + 1):
        model.train()
        for batch_values, batch_labels, batch_stages, batch_lengths in train_loader:
            batch_values = batch_values.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            batch_stages = batch_stages.to(device, non_blocking=True)
            batch_lengths = batch_lengths.to(device, non_blocking=True)
            drop = torch.rand(batch_values.shape[0], device=device) < base.MASK_PROB
            if drop.any():
                batch_values = batch_values.clone()
                batch_values[drop, :, 33:] = 0.0
            optimizer.zero_grad(set_to_none=True)
            logits, stage_logits = model(batch_values, batch_lengths)
            loss = criterion(logits, batch_labels) + stage_mod.STAGE_WEIGHT * stage_criterion(
                stage_logits.transpose(1, 2).reshape(-1, stage_mod.N_STAGES), batch_stages.reshape(-1)
            )
            loss.backward()
            optimizer.step()
        val_metrics = stage_mod.predict(model, val_loader, device)
        if val_metrics["score"] > best_score:
            best_score = val_metrics["score"]
            best_epoch = epoch
            stall = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stall += 1
        if epoch % 15 == 0 or stall >= base.PATIENCE:
            print(
                f"  fix_logic epoch {epoch} val {val_metrics['score']:.4f} macro {val_metrics['macro_f1']:.4f} "
                f"stage {val_metrics['stage_accuracy']:.3f} best {best_score:.4f} at {best_epoch} stall {stall}",
                flush=True,
            )
        if stall >= base.PATIENCE:
            stopped = epoch
            break

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / "best.pth")
    model.load_state_dict(best_state)
    test_metrics = stage_mod.predict(model, test_loader, device)
    blank_metrics = stage_mod.predict(model, blank_loader, device)
    row = {
        "name": "fix_logic",
        "stopped_epoch": stopped,
        "best_epoch": best_epoch,
        "best_val": best_score,
        "test": test_metrics["score"],
        "binary_f1": test_metrics["binary_f1"],
        "macro_f1": test_metrics["macro_f1"],
        "accuracy": test_metrics["accuracy"],
        "stage_accuracy": test_metrics["stage_accuracy"],
        "blank": blank_metrics["score"],
        "blank_binary_f1": blank_metrics["binary_f1"],
        "blank_macro_f1": blank_metrics["macro_f1"],
        "blank_accuracy": blank_metrics["accuracy"],
        "blank_stage_accuracy": blank_metrics["stage_accuracy"],
    }
    (OUT / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"fix_logic stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} macro {row['macro_f1']:.4f} "
        f"blank {row['blank']:.4f} stage {row['stage_accuracy']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
