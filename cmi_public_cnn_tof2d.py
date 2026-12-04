"""341-channel two-branch CNN with a ToF 2D convolution.

The 320 pixels are five 8x8 images. They share one spatial stack, kernel 2
with no padding, two layers, 16 channels, then a mean over the remaining
map. Thermopiles stay five time series. Those 85 channels then enter the
same temporal convolution the 341-channel run used for all 325 channels.
Inertial path, cross-entropy, and the quarter-batch sensor mask are unchanged.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import cmi_data as data
import cmi_fix_aug as fix
import cmi_public_cnn as base
import cmi_public_cnn_341 as wide
from train_cmi import SEED, seed_everything

OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_public_cnn_tof2d")
THM_DIM = 5
SPATIAL = 16
SENSOR_1D = THM_DIM + 5 * SPATIAL


class ToFSpatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, SPATIAL, kernel_size=2, bias=False)
        self.bn1 = nn.BatchNorm2d(SPATIAL)
        self.conv2 = nn.Conv2d(SPATIAL, SPATIAL, kernel_size=2, bias=False)
        self.bn2 = nn.BatchNorm2d(SPATIAL)

    def forward(self, pixels):
        batch, steps, sensors, height, width = pixels.shape
        hidden = pixels.reshape(batch * steps * sensors, 1, height, width)
        hidden = F.silu(self.bn1(self.conv1(hidden)))
        hidden = F.silu(self.bn2(self.conv2(hidden)))
        hidden = hidden.mean(dim=(2, 3))
        return hidden.reshape(batch, steps, sensors * SPATIAL)


class TwoBranchToF2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.imu_fe = wide.Imu16()
        self.spatial = ToFSpatial()
        self.imu_block11 = base.ResidualSECNNBlock(21, 64, 3, dropout=0.3)
        self.imu_block12 = base.ResidualSECNNBlock(64, 128, 5, dropout=0.3)
        self.imu_block21 = base.ResidualSECNNBlock(24, 64, 3, dropout=0.3)
        self.imu_block22 = base.ResidualSECNNBlock(64, 128, 5, dropout=0.3)
        self.tof_conv1 = base.ResidualSECNNBlock(SENSOR_1D, 64, 3, dropout=0.3)
        self.tof_conv2 = base.ResidualSECNNBlock(64, 128, 3, dropout=0.3)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dense1_gate = nn.Linear(data.PAD_LEN, 16)
        self.dense2_gate = nn.Linear(16, 1)
        self.cnn_backbone1 = nn.Sequential(
            nn.Conv1d(384, 256, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.4),
        )
        self.cnn_backbone2 = nn.Sequential(
            nn.Conv1d(256, 512, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.5),
        )
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dense1 = nn.Linear(512, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.5)
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        self.classifier = nn.Linear(128, fix.N_CLASSES)

    def forward(self, values):
        imu = self.imu_fe(values[:, :, : wide.IMU_DIM].transpose(1, 2))
        thermopile = values[:, :, wide.IMU_DIM : wide.IMU_DIM + THM_DIM]
        pixels = values[:, :, wide.IMU_DIM + THM_DIM :].reshape(values.shape[0], values.shape[1], 5, 8, 8)
        sensor = torch.cat([thermopile, self.spatial(pixels)], dim=-1).transpose(1, 2)
        acc = self.imu_block12(self.imu_block11(imu[:, :21, :]))
        rot = self.imu_block22(self.imu_block21(imu[:, 21:, :]))
        hidden_sensor = self.tof_conv2(self.tof_conv1(sensor))
        gate_input = self.pool(sensor.transpose(1, 2)).squeeze(-1)
        gate = torch.sigmoid(self.dense2_gate(F.silu(self.dense1_gate(gate_input))))
        hidden_sensor = hidden_sensor * gate.unsqueeze(-1)
        hidden = self.cnn_backbone2(self.cnn_backbone1(torch.cat([acc, rot, hidden_sensor], dim=1)))
        pooled = torch.flatten(self.global_pool(hidden), 1)
        pooled = self.drop1(F.silu(self.bn_dense1(self.dense1(pooled))))
        pooled = self.drop2(F.silu(self.bn_dense2(self.dense2(pooled))))
        return self.classifier(pooled), gate, pooled


def main():
    fix._check_geometry()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True
    cached, index = data.load_cache()
    import numpy as np
    from cmi_tof_conv import load_grids

    labels = cached["gesture"].astype(np.int64)
    lengths = cached["lengths"].astype(np.int64)
    subjects = cached["subject"].astype(str)
    hands = cached["handedness"].astype(np.int64)
    imu = np.array(cached["imu"], dtype=np.float32)
    thm = np.array(cached["thm"], dtype=np.float32)
    print("reading ToF grids", flush=True)
    grids = load_grids(cached["sequence_id"].astype(str)).reshape(-1, data.PAD_LEN, 5, 8, 8)
    imu, thm, grids, n_up, n_left = fix.correct(imu, thm, grids, subjects, hands)
    print(f"corrected upside-down sequences {n_up} left-handed sequences {n_left}", flush=True)
    imu = fix.continue_quat(imu, lengths)
    features = fix.pack_features(imu, thm, grids, lengths)
    print(f"train tof2d channels {features.shape[-1]}", flush=True)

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
    model = TwoBranchToF2D().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    train_loader = base.loader(scaled["train"], y["train"], True)
    val_loader = base.loader(scaled["val"], y["val"], False)
    test_loader = base.loader(scaled["test"], y["test"], False)
    blank_loader = base.loader(blank, y["test"], False)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    stall = 0
    stopped = base.MAX_EPOCHS
    for epoch in range(1, base.MAX_EPOCHS + 1):
        model.train()
        for batch_values, batch_labels in train_loader:
            batch_values = batch_values.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            drop = torch.rand(batch_values.shape[0], device=device) < base.MASK_PROB
            if drop.any():
                batch_values = batch_values.clone()
                batch_values[drop, :, wide.IMU_DIM :] = 0
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_values)[0]
            criterion(logits, batch_labels).backward()
            optimizer.step()
        val_metrics = base.predict(model, val_loader, device)
        if val_metrics["score"] > best_score:
            best_score = val_metrics["score"]
            best_epoch = epoch
            stall = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stall += 1
        if epoch % 15 == 0 or stall >= base.PATIENCE:
            print(
                f"  epoch {epoch} val {val_metrics['score']:.4f} macro {val_metrics['macro_f1']:.4f} "
                f"best {best_score:.4f} at {best_epoch} stall {stall}",
                flush=True,
            )
        if stall >= base.PATIENCE:
            stopped = epoch
            break

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / "best.pth")
    model.load_state_dict(best_state)
    test_metrics = base.predict(model, test_loader, device)
    blank_metrics = base.predict(model, blank_loader, device)
    row = {
        "name": "public_cnn_tof2d",
        "channels": int(features.shape[-1]),
        "spatial_kernels": SPATIAL,
        "sensor_1d": SENSOR_1D,
        "upside_down_sequences": n_up,
        "left_handed_sequences": n_left,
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
        f"tof2d stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} binary {row['binary_f1']:.4f} "
        f"macro {row['macro_f1']:.4f} blank {row['blank']:.4f}",
        flush=True,
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
