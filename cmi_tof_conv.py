"""ToF spatial convolution, one change from the five per-sensor means.

Both runs use the residual temporal CNN, raw IMU, the five thermopiles,
45 epochs, and no class weight. tof_mean feeds the existing five means.
tof_conv replaces those means with one 3x3 convolution shared by the five
8x8 sensors: 4 kernels, ReLU, then a mean over the 8x8.

-1 is no return. It is set to missing, then each pixel is forward-filled,
back-filled, and the rest become 0, matching the other channels. The test
fold is also scored with thermopiles and ToF set back to raw 0.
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
from torch.amp import GradScaler, autocast

import cmi_data as data
from train_cmi import LR, SEED, ResidualTemporalCNN, evaluate, make_loader, seed_everything

EPOCHS = 45
OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_tof_conv45")
TOF_KERNELS = 4


class ToFSpatialCNN(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        padding = 1 if kernel_size == 3 else 0
        self.spatial = nn.Conv2d(1, TOF_KERNELS, kernel_size=kernel_size, padding=padding)
        self.temporal = ResidualTemporalCNN(7 + 5 + 5 * TOF_KERNELS)

    def forward(self, values, lengths):
        imu_thm = values[:, :, :12]
        grids = values[:, :, 12:].reshape(values.shape[0], values.shape[1], 5, 8, 8)
        batch, steps, sensors, height, width = grids.shape
        hidden = grids.reshape(batch * steps * sensors, 1, height, width)
        hidden = F.relu(self.spatial(hidden)).mean(dim=(2, 3))
        hidden = hidden.reshape(batch, steps, sensors * TOF_KERNELS)
        return self.temporal(torch.cat([imu_thm, hidden], dim=-1), lengths)


def load_grids(sequence_ids):
    id_to_i = {sid: i for i, sid in enumerate(sequence_ids)}
    store = {}
    with zipfile.ZipFile(data.ZIP_PATH) as archive:
        with archive.open("train.csv") as handle:
            reader = pd.read_csv(
                handle,
                usecols=["sequence_id", "sequence_counter", *data.TOF_COLS],
                chunksize=40_000,
            )
            for chunk_i, chunk in enumerate(reader, start=1):
                print(f"tof chunk {chunk_i}", flush=True)
                raw = chunk[data.TOF_COLS].to_numpy(np.float32).reshape(-1, 5, 8, 8)
                raw = np.where(raw < 0, np.nan, raw)
                counters = chunk["sequence_counter"].to_numpy(np.int32)
                sids = chunk["sequence_id"].to_numpy()
                order = np.argsort(sids, kind="mergesort")
                sids_sorted = sids[order]
                cuts = np.flatnonzero(sids_sorted[1:] != sids_sorted[:-1]) + 1
                starts = np.r_[0, cuts]
                ends = np.r_[cuts, len(sids_sorted)]
                for start, end in zip(starts, ends):
                    idx = order[start:end]
                    sid = str(sids_sorted[start])
                    rec = store.get(sid)
                    if rec is None:
                        rec = {"tof": [], "counter": []}
                        store[sid] = rec
                    rec["tof"].append(raw[idx])
                    rec["counter"].append(counters[idx])
    out = np.zeros((len(sequence_ids), data.PAD_LEN, 5 * 64), dtype=np.float32)
    for sid, rec in store.items():
        counter = np.concatenate(rec["counter"])
        order = np.argsort(counter, kind="mergesort")
        pixels = np.concatenate(rec["tof"], axis=0).reshape(-1, 5 * 64)[order]
        filled = data._fill_time(pixels)
        padded, _length = data._pad_tail(filled)
        out[id_to_i[sid]] = padded
    return out


def train_variant(name, build_model, features, labels, lengths, index, blank_from):
    seed_everything(SEED)
    model = build_model()
    made, fold_lengths = {}, {}
    for fold in ("train", "val", "test"):
        made[fold] = features[index[fold]]
        fold_lengths[fold] = lengths[index[fold]]
    scaler = data._fit_scaler(made["train"], fold_lengths["train"])
    scaled = {fold: data._apply_scaler(made[fold], fold_lengths[fold], scaler) for fold in made}
    blank_raw = made["test"].copy()
    blank_raw[:, :, blank_from:] = 0
    blank = data._apply_scaler(blank_raw, fold_lengths["test"], scaler)
    y = {fold: labels[index[fold]] for fold in index}
    device = torch.device("cuda")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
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
            print(f"  {name} epoch {epoch} val {val_metrics['score']:.4f} best {best_score:.4f}", flush=True)
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device)
    blank_metrics = evaluate(model, blank_loader, device)
    return {
        "channels_in": int(features.shape[-1]),
        "test": test_metrics["score"],
        "binary_f1": test_metrics["binary_f1"],
        "macro_f1": test_metrics["macro_f1"],
        "blank": blank_metrics["score"],
        "best_val": best_score,
        "best_epoch": best_epoch,
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True
    cached, index = data.load_cache()
    labels = cached["gesture"].astype(np.int64)
    lengths = cached["lengths"].astype(np.int64)
    imu = np.array(cached["imu"], dtype=np.float32)
    thm = np.array(cached["thm"], dtype=np.float32)
    means = np.array(cached["tof"], dtype=np.float32)
    print("reading ToF grids", flush=True)
    grids = load_grids(cached["sequence_id"].astype(str))
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [
        ("tof_mean", lambda: ResidualTemporalCNN(17), np.concatenate([imu, thm, means], axis=-1), 7),
        ("tof_conv", ToFSpatialCNN, np.concatenate([imu, thm, grids], axis=-1), 7),
    ]
    rows = []
    for name, build_model, features, blank_from in runs:
        print(f"train {name} channels {features.shape[-1]}", flush=True)
        row = {"name": name, **train_variant(name, build_model, features, labels, lengths, index, blank_from)}
        rows.append(row)
        print(
            f"{name} TEST {row['test']:.4f} binary {row['binary_f1']:.4f} "
            f"macro {row['macro_f1']:.4f} blank {row['blank']:.4f}",
            flush=True,
        )
        del features
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
