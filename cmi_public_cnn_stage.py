"""Replace the single average with a pool for each behavior stage.

Two runs, same network otherwise. hard: a small convolution on the 16
inertial channels labels every real frame, and each stage is averaged on
its own. attn: a linear map on the 512-channel temporal features makes
four stage weights and pools with those weights. Pad frames are left out.
An empty stage falls back to the mean of the real frames. Stage loss
weight is 0.5. The rest matches the current ToF run: cross-entropy, a
quarter of each batch with sensors cleared, 160 epochs, patience 30.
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
from torch.utils.data import DataLoader, TensorDataset

import cmi_data as data
import cmi_fix_aug as fix
import cmi_public_cnn as base
import cmi_public_cnn_341 as wide
import cmi_public_cnn_tof2d as tof
from cmi_metric import hierarchical_f1, indices_to_names
from train_cmi import BATCH, SEED, seed_everything

OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_public_cnn_stage")
STAGE_NAMES = (
    "Relaxes and moves hand to target location",
    "Moves hand to target location",
    "Hand at target location",
    "Performs gesture",
)
STAGE_WEIGHT = 0.5
N_STAGES = len(STAGE_NAMES)


def load_stages(sequence_ids):
    name_to_index = {name: index for index, name in enumerate(STAGE_NAMES)}
    id_to_i = {sid: i for i, sid in enumerate(sequence_ids)}
    store = {}
    with zipfile.ZipFile(data.ZIP_PATH) as archive:
        with archive.open("train.csv") as handle:
            reader = pd.read_csv(
                handle,
                usecols=["sequence_id", "sequence_counter", "behavior"],
                chunksize=40_000,
            )
            for chunk_i, chunk in enumerate(reader, start=1):
                print(f"stage chunk {chunk_i}", flush=True)
                codes = chunk["behavior"].map(name_to_index)
                if codes.isna().any():
                    unknown = sorted(set(chunk.loc[codes.isna(), "behavior"]))
                    raise RuntimeError(f"unknown behavior {unknown}")
                counters = chunk["sequence_counter"].to_numpy(np.int32)
                coded = codes.to_numpy(np.int64)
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
                        rec = {"code": [], "counter": []}
                        store[sid] = rec
                    rec["code"].append(coded[idx])
                    rec["counter"].append(counters[idx])
    out = np.full((len(sequence_ids), data.PAD_LEN), -1, dtype=np.int64)
    for sid, rec in store.items():
        counter = np.concatenate(rec["counter"])
        order = np.argsort(counter, kind="mergesort")
        codes = np.concatenate(rec["code"])[order]
        length = min(codes.shape[0], data.PAD_LEN)
        out[id_to_i[sid], -length:] = codes[-length:]
    return out


class StageToF2D(tof.TwoBranchToF2D):
    def __init__(self, mode):
        super().__init__()
        if mode not in ("hard", "attn"):
            raise ValueError(mode)
        self.mode = mode
        self.segmenter = nn.Sequential(
            nn.Conv1d(wide.IMU_DIM, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, N_STAGES, kernel_size=1),
        )
        self.stage_score = nn.Conv1d(512, N_STAGES, kernel_size=1)
        self.dense1 = nn.Linear(512 * N_STAGES, 256, bias=False)

    def temporal(self, values):
        imu = self.imu_fe(values[:, :, : wide.IMU_DIM].transpose(1, 2))
        thermopile = values[:, :, wide.IMU_DIM : wide.IMU_DIM + tof.THM_DIM]
        pixels = values[:, :, wide.IMU_DIM + tof.THM_DIM :].reshape(values.shape[0], values.shape[1], 5, 8, 8)
        sensor = torch.cat([thermopile, self.spatial(pixels)], dim=-1).transpose(1, 2)
        hidden_sensor = self.tof_conv2(self.tof_conv1(sensor))
        gate_input = self.pool(sensor.transpose(1, 2)).squeeze(-1)
        gate = torch.sigmoid(self.dense2_gate(F.silu(self.dense1_gate(gate_input))))
        hidden_sensor = hidden_sensor * gate.unsqueeze(-1)
        acc = self.imu_block12(self.imu_block11(imu[:, :21, :]))
        rot = self.imu_block22(self.imu_block21(imu[:, 21:, :]))
        hidden = self.cnn_backbone2(self.cnn_backbone1(torch.cat([acc, rot, hidden_sensor], dim=1)))
        return hidden

    def forward(self, values, lengths):
        hidden = self.temporal(values)
        steps = hidden.shape[-1]
        positions = torch.arange(steps, device=hidden.device)
        valid = positions[None, :] >= (steps - lengths)[:, None]
        if self.mode == "hard":
            stage_logits = self.segmenter(values[:, :, : wide.IMU_DIM].transpose(1, 2))
            picked = stage_logits.argmax(dim=1)
            valid_weight = valid.to(hidden.dtype)
            fallback = torch.einsum("bct,bt->bc", hidden, valid_weight)
            fallback = fallback / valid_weight.sum(dim=-1).clamp(min=1).unsqueeze(1)
            parts = []
            for stage in range(N_STAGES):
                chosen = ((picked == stage) & valid).to(hidden.dtype)
                count = chosen.sum(dim=-1)
                pooled = torch.einsum("bct,bt->bc", hidden, chosen)
                pooled = pooled / count.clamp(min=1).unsqueeze(1)
                pooled = torch.where(count.unsqueeze(1) == 0, fallback, pooled)
                parts.append(pooled)
        else:
            stage_logits = self.stage_score(hidden)
            score = stage_logits.masked_fill(~valid[:, None, :], -1e4)
            weight = torch.softmax(score, dim=-1)
            parts = [torch.einsum("bct,bt->bc", hidden, weight[:, stage, :]) for stage in range(N_STAGES)]
        pooled = torch.cat(parts, dim=-1)
        pooled = self.drop1(F.silu(self.bn_dense1(self.dense1(pooled))))
        pooled = self.drop2(F.silu(self.bn_dense2(self.dense2(pooled))))
        return self.classifier(pooled), stage_logits


def make_loader(features, labels, stages, lengths, shuffle):
    dataset = TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(labels),
        torch.from_numpy(stages),
        torch.from_numpy(lengths.astype(np.int64)),
    )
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
    stage_correct = 0
    stage_seen = 0
    with torch.inference_mode():
        for batch_values, batch_labels, batch_stages, batch_lengths in batch_loader:
            logits, stage_logits = model(
                batch_values.to(device, non_blocking=True),
                batch_lengths.to(device, non_blocking=True),
            )
            truth.append(batch_labels.numpy())
            predicted.append(logits.argmax(1).cpu().numpy())
            stage_hat = stage_logits.argmax(dim=1).cpu()
            real = batch_stages >= 0
            stage_correct += int((stage_hat[real] == batch_stages[real]).sum())
            stage_seen += int(real.sum())
    y_true = np.concatenate(truth)
    y_pred = np.concatenate(predicted)
    metrics = hierarchical_f1(indices_to_names(y_true), indices_to_names(y_pred))
    metrics["accuracy"] = float((y_true == y_pred).mean())
    metrics["stage_accuracy"] = stage_correct / max(stage_seen, 1)
    return metrics


def train_one(mode, scaled, stages, labels, lengths, blank, device):
    seed_everything(SEED)
    model = StageToF2D(mode).to(device)
    criterion = nn.CrossEntropyLoss()
    stage_criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    train_loader = make_loader(scaled["train"], labels["train"], stages["train"], lengths["train"], True)
    val_loader = make_loader(scaled["val"], labels["val"], stages["val"], lengths["val"], False)
    test_loader = make_loader(scaled["test"], labels["test"], stages["test"], lengths["test"], False)
    blank_loader = make_loader(blank, labels["test"], stages["test"], lengths["test"], False)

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
                batch_values[drop, :, wide.IMU_DIM :] = 0
            optimizer.zero_grad(set_to_none=True)
            logits, stage_logits = model(batch_values, batch_lengths)
            loss = criterion(logits, batch_labels)
            loss = loss + STAGE_WEIGHT * stage_criterion(stage_logits.transpose(1, 2).reshape(-1, N_STAGES), batch_stages.reshape(-1))
            loss.backward()
            optimizer.step()
        val_metrics = predict(model, val_loader, device)
        if val_metrics["score"] > best_score:
            best_score = val_metrics["score"]
            best_epoch = epoch
            stall = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stall += 1
        if epoch % 15 == 0 or stall >= base.PATIENCE:
            print(
                f"  {mode} epoch {epoch} val {val_metrics['score']:.4f} macro {val_metrics['macro_f1']:.4f} "
                f"stage {val_metrics['stage_accuracy']:.3f} best {best_score:.4f} at {best_epoch} stall {stall}",
                flush=True,
            )
        if stall >= base.PATIENCE:
            stopped = epoch
            break

    run_dir = OUT / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, run_dir / "best.pth")
    model.load_state_dict(best_state)
    test_metrics = predict(model, test_loader, device)
    blank_metrics = predict(model, blank_loader, device)
    row = {
        "name": mode,
        "stage_weight": STAGE_WEIGHT,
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
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"{mode} stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} macro {row['macro_f1']:.4f} "
        f"blank {row['blank']:.4f} stage {row['stage_accuracy']:.3f}",
        flush=True,
    )
    return row


def main():
    fix._check_geometry()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True
    cached, index = data.load_cache()
    labels_all = cached["gesture"].astype(np.int64)
    lengths_all = cached["lengths"].astype(np.int64)
    subjects = cached["subject"].astype(str)
    hands = cached["handedness"].astype(np.int64)
    imu = np.array(cached["imu"], dtype=np.float32)
    thm = np.array(cached["thm"], dtype=np.float32)
    from cmi_tof_conv import load_grids

    print("reading ToF grids", flush=True)
    grids = load_grids(cached["sequence_id"].astype(str)).reshape(-1, data.PAD_LEN, 5, 8, 8)
    imu, thm, grids, n_up, n_left = fix.correct(imu, thm, grids, subjects, hands)
    print(f"corrected upside-down sequences {n_up} left-handed sequences {n_left}", flush=True)
    imu = fix.continue_quat(imu, lengths_all)
    features = fix.pack_features(imu, thm, grids, lengths_all)
    print("reading behavior stages", flush=True)
    stages_all = load_stages(cached["sequence_id"].astype(str))
    real = stages_all >= 0
    if int(real.sum(axis=1).min()) < 1:
        raise RuntimeError("a sequence has no stage labels")

    made, stages, labels, lengths = {}, {}, {}, {}
    for fold in ("train", "val", "test"):
        made[fold] = features[index[fold]]
        stages[fold] = stages_all[index[fold]]
        labels[fold] = labels_all[index[fold]]
        lengths[fold] = lengths_all[index[fold]]
    scaler = data._fit_scaler(made["train"], lengths["train"])
    scaled = {fold: data._apply_scaler(made[fold], lengths[fold], scaler) for fold in made}
    blank = scaled["test"].copy()
    blank[:, :, wide.IMU_DIM :] = 0

    device = torch.device("cuda")
    rows = [train_one(mode, scaled, stages, labels, lengths, blank, device) for mode in ("hard", "attn")]
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
