"""Physical IMU channels only, one family at a time.

Dropped from the previous channel sweep: quaternion differences and integrals,
integral of raw acceleration, variance, and the sequence-shape statistics
(std, skew, kurtosis, quartiles, zero crossings, dominant frequency).

Each run keeps the 7 raw channels and appends one physical family:
- jerk: first difference of gravity-removed acceleration
- ang: rotation vector between successive valid quaternions
- vel: cumulative sum of gravity-removed acceleration
"""

import sys

sys.argv = ["cmi_physical_channels.py"]

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation as R
from torch.amp import GradScaler, autocast

import cmi_data as data
from train_cmi import LR, ResidualTemporalCNN, SEED, evaluate, make_loader, seed_everything

EPOCHS = 45
OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_physical45")


def _linear(imu, lengths):
    quat_xyzw = imu[:, :, [4, 5, 6, 3]]
    return data.remove_gravity(imu[:, :, :3], quat_xyzw, data._real_mask(lengths))


def _unit_quat(xyzw):
    quat = np.asarray(xyzw, dtype=np.float64)
    norms = np.linalg.norm(quat, axis=-1)
    ok = norms > 1e-6
    unit = np.zeros_like(quat)
    unit[ok] = quat[ok] / norms[ok, None]
    return unit, ok


def _append(base, lengths, extra_real):
    """extra_real(i, real_slice) -> (length, K)."""
    width = extra_real(0, slice(-int(lengths[0]), None)).shape[1]
    out = np.zeros((len(base), base.shape[1], base.shape[2] + width), dtype=np.float32)
    out[:, :, : base.shape[2]] = base
    for i, length in enumerate(lengths):
        length = int(length)
        sl = slice(-length, None)
        out[i, sl, base.shape[2] :] = extra_real(i, sl)
    return out


def features_for(kind, imu, lengths):
    if kind == "jerk":
        lin = _linear(imu, lengths)

        def extra(i, sl):
            real = lin[i, sl]
            diff = np.zeros_like(real)
            diff[1:] = real[1:] - real[:-1]
            return diff

        return _append(imu, lengths, extra)
    if kind == "vel":
        lin = _linear(imu, lengths)

        def extra(i, sl):
            return np.cumsum(lin[i, sl], axis=0).astype(np.float32)

        return _append(imu, lengths, extra)
    if kind == "ang":
        unit, ok = _unit_quat(imu[:, :, [4, 5, 6, 3]])

        def extra(i, sl):
            q = unit[i, sl]
            good = ok[i, sl]
            ang = np.zeros((len(q), 3), dtype=np.float32)
            both = good[1:] & good[:-1]
            idx = np.flatnonzero(both)
            if len(idx):
                rel = R.from_quat(q[idx]).inv() * R.from_quat(q[idx + 1])
                ang[idx + 1] = rel.as_rotvec().astype(np.float32)
            return ang

        return _append(imu, lengths, extra)
    raise RuntimeError(kind)


def train_variant(name, features, labels, lengths, index):
    seed_everything(SEED)
    made, fold_lengths = {}, {}
    for fold in ("train", "val", "test"):
        made[fold] = features[index[fold]]
        fold_lengths[fold] = lengths[index[fold]]
    scaler = data._fit_scaler(made["train"], fold_lengths["train"])
    scaled = {fold: data._apply_scaler(made[fold], fold_lengths[fold], scaler) for fold in made}
    y = {fold: labels[index[fold]] for fold in index}
    device = torch.device("cuda")
    model = ResidualTemporalCNN(features.shape[-1]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0)
    scaler_amp = GradScaler("cuda")
    train_loader = make_loader(scaled["train"], y["train"], fold_lengths["train"], True)
    val_loader = make_loader(scaled["val"], y["val"], fold_lengths["val"], False)
    test_loader = make_loader(scaled["test"], y["test"], fold_lengths["test"], False)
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
    return {
        "channels": int(features.shape[-1]),
        "test": test_metrics["score"],
        "binary_f1": test_metrics["binary_f1"],
        "macro_f1": test_metrics["macro_f1"],
        "best_val": best_score,
        "best_epoch": best_epoch,
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    cached, index = data.load_cache()
    imu = np.array(cached["imu"], dtype=np.float32)
    labels = cached["gesture"].astype(np.int64)
    lengths = cached["lengths"].astype(np.int64)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in ("jerk", "ang", "vel"):
        features = features_for(kind, imu, lengths)
        print(f"train {kind} channels {features.shape[-1]}", flush=True)
        row = {"name": kind, **train_variant(kind, features, labels, lengths, index)}
        rows.append(row)
        print(
            f"{kind} C={row['channels']} TEST {row['test']:.4f} "
            f"binary {row['binary_f1']:.4f} macro {row['macro_f1']:.4f}",
            flush=True,
        )
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
