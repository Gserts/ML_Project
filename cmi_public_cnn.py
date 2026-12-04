"""One two-branch 1D CNN, the public convolution used by the silver-medal code.

The network is the TwoBranchModel in that repository: 14 inertial channels go
through the same internal feature block, then residual convolutions with
channel weights. Thermopile and ToF statistics are a third branch with a
gate. There is no recurrent layer.

Input order matches that code. Inertial: acceleration, quaternion, linear
acceleration, angular velocity, angular distance. Then five thermopiles and,
for each ToF sensor, mean, standard deviation, minimum, and maximum.
Standardization is fit on the training people only, before the network.

Not copied from their training script: several models averaged together,
triplet loss, the cosine schedule, and label assignment. The head is the 18
gestures. Upside-down sequences stay in, rotated the same way as the current
runs. The gate is trained by clearing thermopile and ToF on a quarter of each
batch. Early stop is theirs: 160 epochs, patience 30. The test fold is scored
once, intact and with those sensor channels cleared.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import cmi_data as data
import cmi_fix_aug as fix
from cmi_metric import hierarchical_f1, indices_to_names
from cmi_physical_channels import _linear, features_for
from cmi_tof_conv import load_grids
from train_cmi import BATCH, SEED, seed_everything

MAX_EPOCHS = 160
PATIENCE = 30
LR = 1e-3
WEIGHT_DECAY = 3e-3
MASK_PROB = 0.25
GATE_WEIGHT = 0.2
OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_public_cnn")
IMU_DIM = 14
TOF_DIM = 25


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, values):
        batch, channels, _ = values.size()
        weights = self.squeeze(values).view(batch, channels)
        weights = self.excitation(weights).view(batch, channels, 1)
        return values * weights.expand_as(values)


class ResidualSECNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock(out_channels)
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        self.pool = nn.MaxPool1d(1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values):
        shortcut = self.shortcut(values)
        hidden = F.silu(self.bn1(self.conv1(values)))
        hidden = self.bn2(self.conv2(hidden))
        hidden = self.se(hidden)
        hidden = F.silu(hidden + shortcut)
        return self.dropout(self.pool(hidden))


class ImuFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = 15
        self.lpf_acc = nn.Conv1d(3, 3, kernel, padding=kernel // 2, groups=3, bias=False)
        self.lpf_gyro = nn.Conv1d(3, 3, kernel, padding=kernel // 2, groups=3, bias=False)
        nn.init.kaiming_normal_(self.lpf_acc.weight, mode="fan_out")
        nn.init.kaiming_normal_(self.lpf_gyro.weight, mode="fan_out")

    def forward(self, imu):
        acc = imu[:, 0:3, :]
        gyro = imu[:, 4:7, :]
        linear_acc = imu[:, 7:10, :]
        angular_vel = imu[:, 10:13, :]
        angular_distance = imu[:, 13:14, :]
        linear_acc_mag = torch.norm(linear_acc, dim=1, keepdim=True)
        linear_acc_mag_jerk = F.pad(linear_acc_mag[:, :, 1:] - linear_acc_mag[:, :, :-1], (1, 0), "replicate")
        angular_vel_mag = torch.norm(angular_vel, dim=1, keepdim=True)
        angular_vel_mag_jerk = F.pad(angular_vel_mag[:, :, 1:] - angular_vel_mag[:, :, :-1], (1, 0), "replicate")
        rot_angle = 2 * torch.acos(imu[:, 3, :].clamp(-1.0, 1.0)).unsqueeze(1)
        rot_angle_vel = F.pad(rot_angle[:, :, 1:] - rot_angle[:, :, :-1], (1, 0), "replicate")
        acc_mag = torch.norm(acc, dim=1, keepdim=True)
        gyro_mag = torch.norm(gyro, dim=1, keepdim=True)
        jerk = F.pad(acc[:, :, 1:] - acc[:, :, :-1], (1, 0))
        gyro_delta = F.pad(gyro[:, :, 1:] - gyro[:, :, :-1], (1, 0))
        acc_lpf = self.lpf_acc(acc)
        gyro_lpf = self.lpf_gyro(gyro)
        acc_features = [
            acc, acc_mag, jerk, acc ** 2, acc_lpf, acc - acc_lpf,
            linear_acc, linear_acc_mag, linear_acc_mag_jerk,
        ]
        gyro_features = [
            gyro, gyro_mag, gyro_delta, gyro ** 2, gyro_lpf, gyro - gyro_lpf,
            angular_vel, angular_vel_mag, angular_vel_mag_jerk, angular_distance,
            rot_angle, rot_angle_vel,
        ]
        return torch.cat(acc_features + gyro_features, dim=1)


class TwoBranchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.imu_fe = ImuFeatureExtractor()
        self.imu_block11 = ResidualSECNNBlock(21, 64, 3, dropout=0.3)
        self.imu_block12 = ResidualSECNNBlock(64, 128, 5, dropout=0.3)
        self.imu_block21 = ResidualSECNNBlock(24, 64, 3, dropout=0.3)
        self.imu_block22 = ResidualSECNNBlock(64, 128, 5, dropout=0.3)
        self.tof_conv1 = ResidualSECNNBlock(TOF_DIM, 64, 3, dropout=0.3)
        self.tof_conv2 = ResidualSECNNBlock(64, 128, 3, dropout=0.3)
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
        imu = self.imu_fe(values[:, :, :IMU_DIM].transpose(1, 2))
        tof = values[:, :, IMU_DIM:].transpose(1, 2)
        acc = self.imu_block12(self.imu_block11(imu[:, :21, :]))
        rot = self.imu_block22(self.imu_block21(imu[:, 21:, :]))
        sensor = self.tof_conv2(self.tof_conv1(tof))
        gate_input = self.pool(tof.transpose(1, 2)).squeeze(-1)
        gate = torch.sigmoid(self.dense2_gate(F.silu(self.dense1_gate(gate_input))))
        sensor = sensor * gate.unsqueeze(-1)
        hidden = self.cnn_backbone2(self.cnn_backbone1(torch.cat([acc, rot, sensor], dim=1)))
        pooled = torch.flatten(self.global_pool(hidden), 1)
        pooled = self.drop1(F.silu(self.bn_dense1(self.dense1(pooled))))
        pooled = self.drop2(F.silu(self.bn_dense2(self.dense2(pooled))))
        return self.classifier(pooled), gate, pooled


def tof_stats(grids):
    pixels = grids.reshape(grids.shape[0], grids.shape[1], 5, 64)
    mean = np.nanmean(pixels, axis=-1)
    std = np.nanstd(pixels, axis=-1, ddof=1)
    minimum = np.nanmin(pixels, axis=-1)
    maximum = np.nanmax(pixels, axis=-1)
    stats = np.stack([mean, std, minimum, maximum], axis=-1)
    return np.nan_to_num(stats.reshape(grids.shape[0], grids.shape[1], 20), nan=0.0).astype(np.float32)


def build_features(imu, thm, grids, lengths):
    angular = features_for("ang", imu, lengths)[:, :, 7:]
    distance = np.linalg.norm(angular, axis=-1, keepdims=True).astype(np.float32)
    inertial = np.concatenate([imu, _linear(imu, lengths), angular, distance], axis=-1)
    sensors = np.concatenate([thm, tof_stats(grids)], axis=-1)
    return np.concatenate([inertial, sensors], axis=-1).astype(np.float32)


def loader(features, labels, shuffle):
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(labels))
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=BATCH,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        pin_memory=True,
    )


def predict(model, batch_loader, device):
    model.eval()
    truth, predicted = [], []
    with torch.inference_mode():
        for values, labels in batch_loader:
            logits = model(values.to(device, non_blocking=True))[0]
            truth.append(labels.numpy())
            predicted.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(truth)
    y_pred = np.concatenate(predicted)
    metrics = hierarchical_f1(indices_to_names(y_true), indices_to_names(y_pred))
    metrics["accuracy"] = float((y_true == y_pred).mean())
    return metrics


def main():
    fix._check_geometry()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True
    cached, index = data.load_cache()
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
    features = build_features(imu, thm, grids, lengths)
    print(f"train public cnn channels {features.shape[-1]}", flush=True)
    if features.shape[-1] != IMU_DIM + TOF_DIM:
        raise RuntimeError(f"expected {IMU_DIM + TOF_DIM} channels, got {features.shape[-1]}")

    seed_everything(SEED)
    made, fold_lengths, y = {}, {}, {}
    for fold in ("train", "val", "test"):
        made[fold] = features[index[fold]]
        fold_lengths[fold] = lengths[index[fold]]
        y[fold] = labels[index[fold]]
    scaler = data._fit_scaler(made["train"], fold_lengths["train"])
    scaled = {fold: data._apply_scaler(made[fold], fold_lengths[fold], scaler) for fold in made}
    blank = scaled["test"].copy()
    blank[:, :, IMU_DIM:] = 0

    device = torch.device("cuda")
    model = TwoBranchModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train_loader = loader(scaled["train"], y["train"], True)
    val_loader = loader(scaled["val"], y["val"], False)
    test_loader = loader(scaled["test"], y["test"], False)
    blank_loader = loader(blank, y["test"], False)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    stall = 0
    stopped = MAX_EPOCHS
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch_values, batch_labels in train_loader:
            batch_values = batch_values.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            gate_target = torch.ones(batch_values.shape[0], device=device)
            drop = torch.rand(batch_values.shape[0], device=device) < MASK_PROB
            if drop.any():
                batch_values = batch_values.clone()
                batch_values[drop, :, IMU_DIM:] = 0
                gate_target[drop] = 0
            optimizer.zero_grad(set_to_none=True)
            logits, gate = model(batch_values)
            loss = criterion(logits, batch_labels)
            loss = loss + GATE_WEIGHT * F.binary_cross_entropy(gate.squeeze(-1), gate_target)
            loss.backward()
            optimizer.step()
        val_metrics = predict(model, val_loader, device)
        history.append({"epoch": epoch, "val": val_metrics["score"], "val_macro": val_metrics["macro_f1"]})
        if val_metrics["score"] > best_score:
            best_score = val_metrics["score"]
            best_epoch = epoch
            stall = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stall += 1
        if epoch % 15 == 0 or stall >= PATIENCE:
            print(
                f"  epoch {epoch} val {val_metrics['score']:.4f} macro {val_metrics['macro_f1']:.4f} "
                f"best {best_score:.4f} at {best_epoch} stall {stall}",
                flush=True,
            )
        if stall >= PATIENCE:
            stopped = epoch
            break

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / "best.pth")
    (OUT / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    model.load_state_dict(best_state)
    test_metrics = predict(model, test_loader, device)
    blank_metrics = predict(model, blank_loader, device)
    row = {
        "name": "public_cnn",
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
        f"public_cnn stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} binary {row['binary_f1']:.4f} "
        f"macro {row['macro_f1']:.4f} blank {row['blank']:.4f}",
        flush=True,
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
