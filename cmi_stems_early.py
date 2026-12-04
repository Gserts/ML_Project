"""Combined features, with a separate temporal convolution for each group.

Groups: raw acceleration, quaternion, gravity-removed acceleration, jerk,
angular velocity, thermopiles, and each of the five ToF sensors. ToF still
uses the shared 2x2 spatial convolution. Each group then has its own residual
1D convolution of width 16. The pooled vectors are concatenated and classified.

Same early stop as the mixed model: 220 epochs, patience 30.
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
from cmi_combined import build_features
from cmi_tof_conv import TOF_KERNELS, load_grids
from train_cmi import LR, N_CLASSES, SEED, evaluate, make_loader, nine_class_weights, seed_everything

MAX_EPOCHS = 220
PATIENCE = 30
WIDTH = 16
OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_stems_early")
HEAD_WIDTHS = (3, 4, 3, 3, 3, 5)


class Stem(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, WIDTH, kernel_size=5, padding=2)
        self.skip1 = nn.Conv1d(channels, WIDTH, kernel_size=1)
        self.conv2 = nn.Conv1d(WIDTH, WIDTH, kernel_size=5, padding=2)
        self.skip2 = nn.Conv1d(WIDTH, WIDTH, kernel_size=1)

    def forward(self, values, mask):
        hidden = values.transpose(1, 2)
        hidden = F.relu(self.conv1(hidden) + self.skip1(hidden))
        hidden = F.relu(self.conv2(hidden) + self.skip2(hidden))
        return (hidden * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)


class SeparateStemCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(1, TOF_KERNELS, kernel_size=2, padding=0)
        self.heads = nn.ModuleList(Stem(width) for width in HEAD_WIDTHS)
        self.tofs = nn.ModuleList(Stem(TOF_KERNELS) for _ in range(5))
        self.fc = nn.Linear(WIDTH * (len(HEAD_WIDTHS) + 5), N_CLASSES)

    def forward(self, values, lengths):
        steps = values.shape[1]
        positions = torch.arange(steps, device=values.device)[None, :]
        mask = (positions >= (steps - lengths)[:, None]).to(values.dtype)[:, None, :]
        cursor = 0
        pooled = []
        for stem, width in zip(self.heads, HEAD_WIDTHS):
            pooled.append(stem(values[:, :, cursor : cursor + width], mask))
            cursor += width
        grids = values[:, :, cursor:].reshape(values.shape[0], steps, 5, 8, 8)
        batch, _, sensors, height, width = grids.shape
        hidden = grids.reshape(batch * steps * sensors, 1, height, width)
        hidden = F.relu(self.spatial(hidden)).mean(dim=(2, 3))
        hidden = hidden.reshape(batch, steps, sensors, TOF_KERNELS)
        for sensor, stem in enumerate(self.tofs):
            pooled.append(stem(hidden[:, :, sensor, :], mask))
        return self.fc(torch.cat(pooled, dim=-1))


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
    print(f"train stems channels {features.shape[-1]} max {MAX_EPOCHS} patience {PATIENCE}", flush=True)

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
    model = SeparateStemCNN().to(device)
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
    stall = 0
    stopped = MAX_EPOCHS
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch_values, batch_labels, batch_lengths in train_loader:
            batch_values = batch_values.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            batch_lengths = batch_lengths.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda"):
                logits = model(batch_values, batch_lengths)
                loss = criterion(logits, batch_labels)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()
        val_metrics = evaluate(model, val_loader, device)
        if val_metrics["score"] > best_score:
            best_score = val_metrics["score"]
            best_epoch = epoch
            stall = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stall += 1
        if epoch % 15 == 0 or stall >= PATIENCE:
            print(
                f"  epoch {epoch} val {val_metrics['score']:.4f} best {best_score:.4f} "
                f"at {best_epoch} stall {stall}",
                flush=True,
            )
        if stall >= PATIENCE:
            stopped = epoch
            break

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / "best.pth")
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device)
    blank_metrics = evaluate(model, blank_loader, device)
    row = {
        "name": "stems",
        "stopped_epoch": stopped,
        "best_epoch": best_epoch,
        "best_val": best_score,
        "test": test_metrics["score"],
        "binary_f1": test_metrics["binary_f1"],
        "macro_f1": test_metrics["macro_f1"],
        "blank": blank_metrics["score"],
    }
    (OUT / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"stems stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} binary {row['binary_f1']:.4f} "
        f"macro {row['macro_f1']:.4f} blank {row['blank']:.4f}",
        flush=True,
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
