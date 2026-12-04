"""Faithful Kaggle CMI top-solution architecture & training recipe on our locked split.

Dataset split, preprocessing, and scaling are 100% identical to cmi_public_cnn_tof2d.py.
Changes ONLY the model architecture, training recipe, and loss:
- Multi-branch ResidualSECNNBlock with temporal MaxPool1d(2) downsampling (100 -> 25)
- Bidirectional GRU + Attention Pooling + Global Max Pooling temporal head
- Mixup (Beta(0.4, 0.4)) + Label Smoothing (0.05) + Binary-Target Auxiliary Loss
- CosineAnnealingLR + AdamW + gradient clipping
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
import cmi_public_cnn_341 as wide
import cmi_public_cnn_tof2d as tof
from cmi_metric import TARGET_INDEX, hierarchical_f1, indices_to_names
from cmi_tof_conv import load_grids
from train_cmi import SEED, seed_everything

OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_top_public_arch")
MAX_EPOCHS = 160
PATIENCE = 30
MIXUP_PROB = 0.5
MIXUP_ALPHA = 0.4
LABEL_SMOOTH = 0.05
BIN_LOSS_WEIGHT = 0.2


class SEResPoolBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k, dropout, pool_k=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, k, padding=k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, k, padding=k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = base.SEBlock(out_ch)
        self.shortcut = nn.Identity()
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        self.pool = nn.MaxPool1d(pool_k) if pool_k > 1 else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        sc = self.shortcut(x)
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        h = F.silu(h + sc)
        return self.drop(self.pool(h))


class AttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x):
        # x: (B, T, D)
        w = torch.softmax(self.attn(x).squeeze(-1), dim=1)
        return torch.einsum("btd,bt->bd", x, w)


class PublicTopNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.imu_fe = wide.Imu16()
        self.spatial = tof.ToFSpatial()
        self.imu_acc1 = SEResPoolBlock(21, 64, 3, dropout=0.25, pool_k=2)
        self.imu_acc2 = SEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=2)
        self.imu_rot1 = SEResPoolBlock(24, 64, 3, dropout=0.25, pool_k=2)
        self.imu_rot2 = SEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=2)
        self.tof_conv1 = SEResPoolBlock(tof.SENSOR_1D, 64, 3, dropout=0.25, pool_k=2)
        self.tof_conv2 = SEResPoolBlock(64, 128, 3, dropout=0.25, pool_k=2)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dense1_gate = nn.Linear(data.PAD_LEN, 16)
        self.dense2_gate = nn.Linear(16, 1)

        self.fuse_conv = nn.Sequential(
            nn.Conv1d(384, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
        )
        self.bigru = nn.GRU(256, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.attn_pool = AttentionPool(256)

        self.head = nn.Sequential(
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Linear(128, fix.N_CLASSES)
        self.bin_head = nn.Linear(128, 1)

    def forward(self, values):
        imu = self.imu_fe(values[:, :, : wide.IMU_DIM].transpose(1, 2))
        thermopile = values[:, :, wide.IMU_DIM : wide.IMU_DIM + tof.THM_DIM]
        pixels = values[:, :, wide.IMU_DIM + tof.THM_DIM :].reshape(values.shape[0], values.shape[1], 5, 8, 8)
        sensor = torch.cat([thermopile, self.spatial(pixels)], dim=-1).transpose(1, 2)

        hidden_sensor = self.tof_conv2(self.tof_conv1(sensor))
        gate_input = self.pool(sensor.transpose(1, 2)).squeeze(-1)
        gate = torch.sigmoid(self.dense2_gate(F.silu(self.dense1_gate(gate_input))))
        hidden_sensor = hidden_sensor * gate.unsqueeze(-1)

        acc = self.imu_acc2(self.imu_acc1(imu[:, :21, :]))
        rot = self.imu_rot2(self.imu_rot1(imu[:, 21:, :]))
        fused = self.fuse_conv(torch.cat([acc, rot, hidden_sensor], dim=1))  # (B, 256, 25)

        gru_out, _ = self.bigru(fused.transpose(1, 2))  # (B, 25, 256)
        attn_feat = self.attn_pool(gru_out)
        max_feat = gru_out.max(dim=1).values
        feat = self.head(torch.cat([attn_feat, max_feat], dim=-1))
        return self.classifier(feat), self.bin_head(feat).squeeze(-1)


def soft_cross_entropy(logits, targets):
    log_probs = F.log_softmax(logits, dim=-1)
    return -(targets * log_probs).sum(dim=-1).mean()


def main():
    fix._check_geometry()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True
    cached, index = data.load_cache()
    seq_ids = cached["sequence_id"].astype(str)
    labels = cached["gesture"].astype(np.int64)
    lengths = cached["lengths"].astype(np.int64)
    subjects = cached["subject"].astype(str)
    hands = cached["handedness"].astype(np.int64)
    imu = np.array(cached["imu"], dtype=np.float32)
    thm = np.array(cached["thm"], dtype=np.float32)

    print("reading ToF grids", flush=True)
    grids = load_grids(seq_ids).reshape(-1, data.PAD_LEN, 5, 8, 8)
    imu, thm, grids, n_up, n_left = fix.correct(imu, thm, grids, subjects, hands)
    print(f"corrected upside-down sequences {n_up} left-handed sequences {n_left}", flush=True)
    imu = fix.continue_quat(imu, lengths)
    features = fix.pack_features(imu, thm, grids, lengths)

    seed_everything(SEED)
    made, fold_lengths, y = {}, {}, {}
    for fold in ("train", "val", "test"):
        made[fold] = features[index[fold]]
        fold_lengths[fold] = lengths[index[fold]]
        y[fold] = labels[index[fold]]
    scaler = data._fit_scaler(made["train"], fold_lengths["train"])
    scaled = {fold: data._apply_scaler(made[fold], fold_lengths[fold], scaler) for fold in made}
    blank = scaled["test"].copy()
    blank[:, :, wide.IMU_DIM :] = 0

    device = torch.device("cuda")
    model = PublicTopNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)

    train_loader = base.loader(scaled["train"], y["train"], True)
    val_loader = base.loader(scaled["val"], y["val"], False)
    test_loader = base.loader(scaled["test"], y["test"], False)
    blank_loader = base.loader(blank, y["test"], False)

    target_set = torch.tensor(sorted(TARGET_INDEX), device=device)
    best_score = -1.0
    best_state = None
    best_epoch = 0
    stall = 0
    stopped = MAX_EPOCHS

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch_values, batch_labels in train_loader:
            batch_values = batch_values.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            drop = torch.rand(batch_values.shape[0], device=device) < base.MASK_PROB
            if drop.any():
                batch_values = batch_values.clone()
                batch_values[drop, :, wide.IMU_DIM :] = 0

            y_one = F.one_hot(batch_labels, fix.N_CLASSES).float()
            y_smooth = y_one * (1.0 - LABEL_SMOOTH) + LABEL_SMOOTH / fix.N_CLASSES
            y_bin = torch.isin(batch_labels, target_set).float()

            if np.random.rand() < MIXUP_PROB:
                lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                perm = torch.randperm(batch_values.size(0), device=device)
                batch_values = lam * batch_values + (1.0 - lam) * batch_values[perm]
                y_smooth = lam * y_smooth + (1.0 - lam) * y_smooth[perm]
                y_bin = lam * y_bin + (1.0 - lam) * y_bin[perm]

            optimizer.zero_grad(set_to_none=True)
            logits, bin_logits = model(batch_values)
            loss = soft_cross_entropy(logits, y_smooth) + BIN_LOSS_WEIGHT * F.binary_cross_entropy_with_logits(bin_logits, y_bin)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        val_metrics = base.predict(model, val_loader, device)
        if val_metrics["score"] > best_score:
            best_score = val_metrics["score"]
            best_epoch = epoch
            stall = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stall += 1
        if epoch % 15 == 0 or stall >= PATIENCE:
            print(
                f"  public_top epoch {epoch} val {val_metrics['score']:.4f} macro {val_metrics['macro_f1']:.4f} "
                f"best {best_score:.4f} at {best_epoch} stall {stall}",
                flush=True,
            )
        if stall >= PATIENCE:
            stopped = epoch
            break

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / "best.pth")
    model.load_state_dict(best_state)
    test_metrics = base.predict(model, test_loader, device)
    blank_metrics = base.predict(model, blank_loader, device)
    row = {
        "name": "top_public_arch",
        "stopped_epoch": stopped,
        "best_epoch": best_epoch,
        "best_val": best_score,
        "test": test_metrics["score"],
        "binary_f1": test_metrics["binary_f1"],
        "macro_f1": test_metrics["macro_f1"],
        "accuracy": test_metrics["accuracy"],
        "blank": blank_metrics["score"],
        "blank_binary_f1": blank_metrics["binary_f1"],
        "blank_macro_f1": blank_metrics["macro_f1"],
        "blank_accuracy": blank_metrics["accuracy"],
    }
    (OUT / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"public_top stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} macro {row['macro_f1']:.4f} blank {row['blank']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
