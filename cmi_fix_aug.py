"""Corrections, a deeper ToF image-then-time network, and matching augmentation.

Corrections, applied to every split before features are built:
- left-handed sequences are mirrored onto the right-wrist frame
- SUBJ_019262 and SUBJ_045235 are rotated 180 degrees about the device z axis

ToF: two 3x3 image convolutions, spatial mean, then the same per-sensor
temporal stem as the separate-convolution model.

Training augmentation only: time shift, time stretch, a one-pixel ToF shift,
small acceleration scaling, gaussian noise, and mixup. Early stop is unchanged:
220 epochs, patience 30.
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
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

import cmi_data as data
from cmi_physical_channels import _linear, features_for
from cmi_stems_early import HEAD_WIDTHS, WIDTH, Stem
from cmi_tof_conv import load_grids
from train_cmi import BATCH, LR, N_CLASSES, SEED, evaluate, nine_class_weights, seed_everything

MAX_EPOCHS = 220
PATIENCE = 30
OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_fix_aug")
UPSIDE_DOWN = ("SUBJ_019262", "SUBJ_045235")
Z180 = np.array([0.0, 0.0, 1.0, 0.0])
SENSOR_SWAP = np.array([0, 3, 4, 1, 2])


def _check_geometry():
    assert np.array_equal(SENSOR_SWAP[SENSOR_SWAP], np.arange(5))
    turned = R.from_quat(Z180) * R.from_quat(Z180)
    assert np.allclose(turned.as_quat(), np.array([0.0, 0.0, 0.0, 1.0])) or np.allclose(
        turned.as_quat(), np.array([0.0, 0.0, 0.0, -1.0])
    )


def continue_quat(imu, lengths):
    out = np.array(imu, dtype=np.float32, copy=True)
    for i, length in enumerate(lengths):
        quat = out[i, -int(length) :, 3:7]
        for step in range(1, len(quat)):
            if float(np.dot(quat[step], quat[step - 1])) < 0.0:
                quat[step] *= -1
    return out


def rot180_z(imu, thm, grids):
    imu = np.array(imu, dtype=np.float32, copy=True)
    imu[:, :, 0] *= -1
    imu[:, :, 1] *= -1
    quat = imu[:, :, [4, 5, 6, 3]].astype(np.float64)
    norms = np.linalg.norm(quat, axis=-1)
    ok = norms > 1e-6
    fixed = R.from_quat(quat[ok] / norms[ok, None]) * R.from_quat(Z180)
    quat[ok] = fixed.as_quat()
    imu[:, :, 3] = quat[:, :, 3]
    imu[:, :, 4] = quat[:, :, 0]
    imu[:, :, 5] = quat[:, :, 1]
    imu[:, :, 6] = quat[:, :, 2]
    thm = thm[:, :, SENSOR_SWAP]
    grids = np.rot90(grids, k=2, axes=(-2, -1))
    grids = np.ascontiguousarray(grids[:, :, SENSOR_SWAP])
    return imu, np.ascontiguousarray(thm), grids


def mirror_left(imu, thm, grids):
    imu = np.array(imu, dtype=np.float32, copy=True)
    imu[:, :, 0] *= -1
    imu[:, :, 5] *= -1
    imu[:, :, 6] *= -1
    swap = thm.copy()
    swap[:, :, [2, 4]] = swap[:, :, [4, 2]]
    grids = grids.copy()
    grids[:, :, [2, 4]] = grids[:, :, [4, 2]]
    grids = grids[:, :, :, :, ::-1]
    return imu, swap, np.ascontiguousarray(grids)


def correct(imu, thm, grids, subjects, hands):
    upside = np.isin(subjects, UPSIDE_DOWN)
    if upside.any():
        imu[upside], thm[upside], grids[upside] = rot180_z(imu[upside], thm[upside], grids[upside])
    left = hands == 0
    if left.any():
        imu[left], thm[left], grids[left] = mirror_left(imu[left], thm[left], grids[left])
    return imu, thm, grids, int(upside.sum()), int(left.sum())


def pack_features(imu, thm, grids, lengths):
    jerk = features_for("jerk", imu, lengths)[:, :, 7:]
    ang = features_for("ang", imu, lengths)[:, :, 7:]
    linear = _linear(imu, lengths)
    flat = grids.reshape(grids.shape[0], grids.shape[1], -1)
    return np.concatenate([imu, linear, jerk, ang, thm, flat], axis=-1).astype(np.float32)


def time_shift(feat, length):
    max_shift = int(0.25 * length)
    if max_shift < 1:
        return feat, length
    shift = int(np.random.randint(-max_shift, max_shift + 1))
    src = feat[-length:]
    out = np.zeros_like(feat)
    if shift > 0:
        kept = length - shift
        out[-kept:] = src[:kept]
        return out, kept
    gap = min(-shift, feat.shape[0] - length)
    if gap == 0:
        return feat, length
    out[-(length + gap) : -gap] = src
    return out, length + gap


def time_stretch(feat, length):
    new_length = int(np.clip(round(length * float(np.random.uniform(0.5, 1.5))), 8, feat.shape[0]))
    if new_length == length:
        return feat, length
    src = feat[-length:]
    pos = np.linspace(0, length - 1, new_length)
    left = np.floor(pos).astype(np.int64)
    right = np.minimum(left + 1, length - 1)
    weight = (pos - left).astype(np.float32)[:, None]
    stretched = src[left] * (1.0 - weight) + src[right] * weight
    out = np.zeros_like(feat)
    out[-new_length:] = stretched
    return out, new_length


def shift_tof(feat, length):
    grids = feat[-length:, 21:].reshape(length, 5, 8, 8)
    dy = int(np.random.randint(-1, 2))
    dx = int(np.random.randint(-1, 2))
    if dy == 0 and dx == 0:
        return feat
    moved = np.zeros_like(grids)
    y_src = slice(max(0, -dy), min(8, 8 - dy))
    y_dst = slice(max(0, dy), min(8, 8 + dy))
    x_src = slice(max(0, -dx), min(8, 8 - dx))
    x_dst = slice(max(0, dx), min(8, 8 + dx))
    moved[:, :, y_dst, x_dst] = grids[:, :, y_src, x_src]
    feat[-length:, 21:] = moved.reshape(length, -1)
    return feat


def augment_one(feat, length):
    if np.random.rand() < 0.35:
        feat, length = time_shift(feat, length)
    if np.random.rand() < 0.35:
        feat, length = time_stretch(feat, length)
    if np.random.rand() < 0.30:
        feat = shift_tof(feat, length)
    return feat, length


def scale_one(feat, length, mean, scale):
    out = np.zeros_like(feat)
    out[-length:] = (feat[-length:] - mean) / scale
    return out


class AugmentSet(Dataset):
    def __init__(self, features, labels, lengths, mean, scale, augment):
        self.features = features
        self.labels = labels
        self.lengths = lengths
        self.mean = mean
        self.scale = scale
        self.augment = augment

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, index):
        feat = self.features[index]
        length = int(self.lengths[index])
        if self.augment:
            feat, length = augment_one(feat.copy(), length)
        scaled = scale_one(feat, length, self.mean, self.scale)
        return (
            torch.from_numpy(np.ascontiguousarray(scaled)),
            int(self.labels[index]),
            int(length),
        )


def make_loader(features, labels, lengths, mean, scale, augment, shuffle):
    dataset = AugmentSet(features, labels, lengths, mean, scale, augment)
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


class ImageTimeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.img1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.img2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.heads = nn.ModuleList(Stem(width) for width in HEAD_WIDTHS)
        self.tofs = nn.ModuleList(Stem(16) for _ in range(5))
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
        hidden = F.relu(self.img1(hidden))
        hidden = F.relu(self.img2(hidden)).mean(dim=(2, 3))
        hidden = hidden.reshape(batch, steps, sensors, 16)
        for sensor, stem in enumerate(self.tofs):
            pooled.append(stem(hidden[:, :, sensor, :], mask))
        return self.fc(torch.cat(pooled, dim=-1))


def perturb(values):
    if torch.rand((), device=values.device) < 0.5:
        factor = 0.9 + 0.2 * torch.rand(values.shape[0], 1, 1, device=values.device)
        values = values.clone()
        for start, end in ((0, 3), (7, 10), (10, 13)):
            values[:, :, start:end] = values[:, :, start:end] * factor
    if torch.rand((), device=values.device) < 0.5:
        noise = torch.randn_like(values[:, :, :21]) * 0.05
        values = values.clone()
        values[:, :, :21] = values[:, :, :21] + noise
    return values


def main():
    _check_geometry()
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
    imu, thm, grids, n_up, n_left = correct(imu, thm, grids, subjects, hands)
    print(f"corrected upside-down sequences {n_up} left-handed sequences {n_left}", flush=True)
    imu = continue_quat(imu, lengths)
    features = pack_features(imu, thm, grids, lengths)
    print(f"train fix+aug channels {features.shape[-1]}", flush=True)

    seed_everything(SEED)
    made, fold_lengths, y = {}, {}, {}
    for fold in ("train", "val", "test"):
        made[fold] = features[index[fold]]
        fold_lengths[fold] = lengths[index[fold]]
        y[fold] = labels[index[fold]]
    scaler = data._fit_scaler(made["train"], fold_lengths["train"])
    mean = scaler.mean_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)
    scale = np.where(scale == 0, 1.0, scale)
    blank = made["test"].copy()
    blank[:, :, 16:] = 0

    device = torch.device("cuda")
    model = ImageTimeCNN().to(device)
    weight = torch.tensor(nine_class_weights(y["train"]), device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0)
    scaler_amp = GradScaler("cuda")
    train_loader = make_loader(made["train"], y["train"], fold_lengths["train"], mean, scale, True, True)
    val_loader = make_loader(made["val"], y["val"], fold_lengths["val"], mean, scale, False, False)
    test_loader = make_loader(made["test"], y["test"], fold_lengths["test"], mean, scale, False, False)
    blank_loader = make_loader(blank, y["test"], fold_lengths["test"], mean, scale, False, False)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    stall = 0
    stopped = MAX_EPOCHS
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch_values, batch_labels, batch_lengths in train_loader:
            batch_values = perturb(batch_values.to(device, non_blocking=True))
            batch_labels = batch_labels.to(device, non_blocking=True)
            batch_lengths = batch_lengths.to(device, non_blocking=True)
            mix = torch.rand((), device=device) < 0.5
            if mix:
                lam = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(batch_labels.shape[0], device=device)
                batch_values = lam * batch_values + (1.0 - lam) * batch_values[perm]
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda"):
                logits = model(batch_values, batch_lengths)
                loss = criterion(logits, batch_labels)
                if mix:
                    loss = lam * loss + (1.0 - lam) * criterion(logits, batch_labels[perm])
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
        "name": "fix_aug",
        "upside_down_sequences": n_up,
        "left_handed_sequences": n_left,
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
        f"fix_aug stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} binary {row['binary_f1']:.4f} "
        f"macro {row['macro_f1']:.4f} blank {row['blank']:.4f}",
        flush=True,
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
