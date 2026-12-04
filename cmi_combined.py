"""One model with every change that raised the holdout score.

Channels, in order:
- 7 raw IMU channels
- 3 gravity-removed acceleration channels
- 3 jerk channels: first difference of that acceleration
- 3 angular-velocity channels
- 5 thermopiles
- 320 ToF pixels, then a shared 2x2 convolution

The time model is the residual CNN. The loss uses the 9-way class weights.
Velocity and the shape statistics are left out; those runs did not gain.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

import cmi_data as data
from cmi_physical_channels import _linear, features_for
from cmi_tof_conv import TOF_KERNELS, load_grids
from train_cmi import LR, SEED, ResidualTemporalCNN, evaluate, make_loader, nine_class_weights, seed_everything

EPOCHS = 45
OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_combined45")
PREFIX = 7 + 3 + 3 + 3 + 5


class CombinedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(1, TOF_KERNELS, kernel_size=2, padding=0)
        self.temporal = ResidualTemporalCNN(PREFIX + 5 * TOF_KERNELS)

    def forward(self, values, lengths):
        head = values[:, :, :PREFIX]
        grids = values[:, :, PREFIX:].reshape(values.shape[0], values.shape[1], 5, 8, 8)
        batch, steps, sensors, height, width = grids.shape
        hidden = grids.reshape(batch * steps * sensors, 1, height, width)
        hidden = F.relu(self.spatial(hidden)).mean(dim=(2, 3))
        hidden = hidden.reshape(batch, steps, sensors * TOF_KERNELS)
        return self.temporal(torch.cat([head, hidden], dim=-1), lengths)


def build_features(imu, thm, grids, lengths):
    jerk = features_for("jerk", imu, lengths)[:, :, 7:]
    ang = features_for("ang", imu, lengths)[:, :, 7:]
    linear = _linear(imu, lengths)
    return np.concatenate([imu, linear, jerk, ang, thm, grids], axis=-1)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True
    cached, index = data.load_cache()
    labels = cached["gesture"].astype(np.int64)
    lengths = cached["lengths"].astype(np.int64)
    imu = np.array(cached["imu"], dtype=np.float32)
    thm = np.array(cached["thm"], dtype=np.float32)
    print("reading ToF grids", flush=True)
    grids = load_grids(cached["sequence_id"].astype(str))
    features = build_features(imu, thm, grids, lengths)
    print(f"train combined channels {features.shape[-1]}", flush=True)

    seed_everything(SEED)
    made, fold_lengths = {}, {}
    for fold in ("train", "val", "test"):
        made[fold] = features[index[fold]]
        fold_lengths[fold] = lengths[index[fold]]
    scaler = data._fit_scaler(made["train"], fold_lengths["train"])
    scaled = {fold: data._apply_scaler(made[fold], fold_lengths[fold], scaler) for fold in made}
    blank_raw = made["test"].copy()
    blank_raw[:, :, 16:] = 0
    blank = data._apply_scaler(blank_raw, fold_lengths["test"], scaler)
    y = {fold: labels[index[fold]] for fold in index}

    device = torch.device("cuda")
    model = CombinedCNN().to(device)
    weight = torch.tensor(nine_class_weights(y["train"]), device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0)
    scaler_amp = GradScaler("cuda")
    train_loader = make_loader(scaled["train"], y["train"], fold_lengths["train"], True)
    val_loader = make_loader(scaled["val"], y["val"], fold_lengths["val"], False)
    test_loader = make_loader(scaled["test"], y["test"], fold_lengths["test"], False)
    blank_loader = make_loader(blank, y["test"], fold_lengths["test"], False)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for values, batch_labels, batch_lengths in train_loader:
            values = values.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            batch_lengths = batch_lengths.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda"):
                logits = model(values, batch_lengths)
                loss = criterion(logits, batch_labels)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()
        val_metrics = evaluate(model, val_loader, device)
        if val_metrics["score"] > best_score:
            best_score = val_metrics["score"]
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch % 15 == 0 or epoch == EPOCHS:
            print(f"  combined epoch {epoch} val {val_metrics['score']:.4f} best {best_score:.4f}", flush=True)

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device)
    blank_metrics = evaluate(model, blank_loader, device)
    row = {
        "name": "combined",
        "channels_in": int(features.shape[-1]),
        "temporal_channels": PREFIX + 5 * TOF_KERNELS,
        "test": test_metrics["score"],
        "binary_f1": test_metrics["binary_f1"],
        "macro_f1": test_metrics["macro_f1"],
        "blank": blank_metrics["score"],
        "best_val": best_score,
        "best_epoch": best_epoch,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"combined TEST {row['test']:.4f} binary {row['binary_f1']:.4f} "
        f"macro {row['macro_f1']:.4f} blank {row['blank']:.4f}",
        flush=True,
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
