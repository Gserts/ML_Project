"""Public two-branch CNN with the 341-channel input.

Channels are the earlier layout: raw IMU 7, linear acceleration 3, jerk 3,
angular velocity 3, thermopiles 5, and 320 ToF pixels. The inertial 16 are
expanded inside the network the same way as the 39-channel run, except the
stored jerk and angular velocity are used instead of recomputing them. The
325 sensor channels enter the third convolution directly. Loss is cross-entropy
only. A quarter of each batch still has the sensor channels cleared.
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
from cmi_tof_conv import load_grids
from train_cmi import SEED, seed_everything

OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_public_cnn_341")
IMU_DIM = 16
SENSOR_DIM = 325


class Imu16(nn.Module):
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
        jerk = imu[:, 10:13, :]
        angular_vel = imu[:, 13:16, :]
        angular_distance = torch.norm(angular_vel, dim=1, keepdim=True)
        linear_acc_mag = torch.norm(linear_acc, dim=1, keepdim=True)
        linear_acc_mag_jerk = F.pad(linear_acc_mag[:, :, 1:] - linear_acc_mag[:, :, :-1], (1, 0), "replicate")
        angular_vel_mag = torch.norm(angular_vel, dim=1, keepdim=True)
        angular_vel_mag_jerk = F.pad(angular_vel_mag[:, :, 1:] - angular_vel_mag[:, :, :-1], (1, 0), "replicate")
        rot_angle = 2 * torch.acos(imu[:, 3, :].clamp(-1.0, 1.0)).unsqueeze(1)
        rot_angle_vel = F.pad(rot_angle[:, :, 1:] - rot_angle[:, :, :-1], (1, 0), "replicate")
        acc_mag = torch.norm(acc, dim=1, keepdim=True)
        gyro_mag = torch.norm(gyro, dim=1, keepdim=True)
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


class TwoBranch341(nn.Module):
    def __init__(self):
        super().__init__()
        self.imu_fe = Imu16()
        self.imu_block11 = base.ResidualSECNNBlock(21, 64, 3, dropout=0.3)
        self.imu_block12 = base.ResidualSECNNBlock(64, 128, 5, dropout=0.3)
        self.imu_block21 = base.ResidualSECNNBlock(24, 64, 3, dropout=0.3)
        self.imu_block22 = base.ResidualSECNNBlock(64, 128, 5, dropout=0.3)
        self.tof_conv1 = base.ResidualSECNNBlock(SENSOR_DIM, 64, 3, dropout=0.3)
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
        imu = self.imu_fe(values[:, :, :IMU_DIM].transpose(1, 2))
        sensor = values[:, :, IMU_DIM:].transpose(1, 2)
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
    print(f"train 341 channels {features.shape[-1]}", flush=True)
    if features.shape[-1] != IMU_DIM + SENSOR_DIM:
        raise RuntimeError(f"expected {IMU_DIM + SENSOR_DIM} channels")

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
    model = TwoBranch341().to(device)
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
                batch_values[drop, :, IMU_DIM:] = 0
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
        "name": "public_cnn_341",
        "channels": int(features.shape[-1]),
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
        f"341 stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} binary {row['binary_f1']:.4f} "
        f"macro {row['macro_f1']:.4f} blank {row['blank']:.4f}",
        flush=True,
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
