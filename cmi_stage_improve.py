"""Clean improvement on top of cmi_public_cnn_stage.py (hard, Test 0.8730).

Keeps the exact training recipe, optimizer, and loss of hard, and tests:
1. Soft-stage pooling from the detached IMU-only segmenter (eliminates argmax
   quantization at stage boundaries while preserving gradient isolation and
   blank-sensor invariance).
2. ToFSpatial2x2: AdaptiveAvgPool2d((2, 2)) with 8 channels (165 sensor channels)
   to preserve up/down/left/right spatial proximity cues.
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
import cmi_public_cnn_stage as stage_mod
import cmi_public_cnn_tof2d as tof
from cmi_tof_conv import load_grids
from train_cmi import SEED, seed_everything

OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_stage_improve")
SPATIAL_CH = 8
SENSOR_1D = tof.THM_DIM + 5 * SPATIAL_CH * 4  # 165


class ToFSpatial2x2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, SPATIAL_CH, kernel_size=2, bias=False)
        self.bn1 = nn.BatchNorm2d(SPATIAL_CH)
        self.conv2 = nn.Conv2d(SPATIAL_CH, SPATIAL_CH, kernel_size=2, bias=False)
        self.bn2 = nn.BatchNorm2d(SPATIAL_CH)

    def forward(self, pixels):
        batch, steps, sensors, height, width = pixels.shape
        hidden = pixels.reshape(batch * steps * sensors, 1, height, width)
        hidden = F.silu(self.bn1(self.conv1(hidden)))
        hidden = F.silu(self.bn2(self.conv2(hidden)))
        hidden = F.adaptive_avg_pool2d(hidden, (2, 2))
        return hidden.reshape(batch, steps, sensors * SPATIAL_CH * 4)


class SoftStageToF2x2(stage_mod.StageToF2D):
    def __init__(self):
        super().__init__("hard")
        self.spatial = ToFSpatial2x2()
        self.tof_conv1 = base.ResidualSECNNBlock(SENSOR_1D, 64, 3, dropout=0.3)

    def forward(self, values, lengths):
        hidden = self.temporal(values)
        steps = hidden.shape[-1]
        positions = torch.arange(steps, device=hidden.device)
        valid = positions[None, :] >= (steps - lengths)[:, None]
        stage_logits = self.segmenter(values[:, :, : wide.IMU_DIM].transpose(1, 2))
        probs = torch.softmax(stage_logits.detach(), dim=1) * valid[:, None, :].to(hidden.dtype)
        weights = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        parts = [torch.einsum("bct,bt->bc", hidden, weights[:, s, :]) for s in range(stage_mod.N_STAGES)]
        pooled = torch.cat(parts, dim=-1)
        pooled = self.drop1(F.silu(self.bn_dense1(self.dense1(pooled))))
        pooled = self.drop2(F.silu(self.bn_dense2(self.dense2(pooled))))
        return self.classifier(pooled), stage_logits


def main():
    fix._check_geometry()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = True
    cached, index = data.load_cache()
    seq_ids = cached["sequence_id"].astype(str)
    labels_all = cached["gesture"].astype(np.int64)
    lengths_all = cached["lengths"].astype(np.int64)
    subjects = cached["subject"].astype(str)
    hands = cached["handedness"].astype(np.int64)
    imu = np.array(cached["imu"], dtype=np.float32)
    thm = np.array(cached["thm"], dtype=np.float32)

    print("reading ToF grids", flush=True)
    grids = load_grids(seq_ids).reshape(-1, data.PAD_LEN, 5, 8, 8)
    imu, thm, grids, n_up, n_left = fix.correct(imu, thm, grids, subjects, hands)
    print(f"corrected upside-down sequences {n_up} left-handed sequences {n_left}", flush=True)
    imu = fix.continue_quat(imu, lengths_all)
    features = fix.pack_features(imu, thm, grids, lengths_all)
    print("reading behavior stages", flush=True)
    stages_all = stage_mod.load_stages(seq_ids)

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
    seed_everything(SEED)
    model = SoftStageToF2x2().to(device)
    criterion = nn.CrossEntropyLoss()
    stage_criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    train_loader = stage_mod.make_loader(scaled["train"], labels["train"], stages["train"], lengths["train"], True)
    val_loader = stage_mod.make_loader(scaled["val"], labels["val"], stages["val"], lengths["val"], False)
    test_loader = stage_mod.make_loader(scaled["test"], labels["test"], stages["test"], lengths["test"], False)
    blank_loader = stage_mod.make_loader(blank, labels["test"], stages["test"], lengths["test"], False)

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
            loss = loss + stage_mod.STAGE_WEIGHT * stage_criterion(
                stage_logits.transpose(1, 2).reshape(-1, stage_mod.N_STAGES), batch_stages.reshape(-1)
            )
            loss.backward()
            optimizer.step()
        val_metrics = stage_mod.predict(model, val_loader, device)
        if val_metrics["score"] > best_score:
            best_score = val_metrics["score"]
            best_epoch = epoch
            stall = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stall += 1
        if epoch % 15 == 0 or stall >= base.PATIENCE:
            print(
                f"  soft2x2 epoch {epoch} val {val_metrics['score']:.4f} macro {val_metrics['macro_f1']:.4f} "
                f"stage {val_metrics['stage_accuracy']:.3f} best {best_score:.4f} at {best_epoch} stall {stall}",
                flush=True,
            )
        if stall >= base.PATIENCE:
            stopped = epoch
            break

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / "best.pth")
    model.load_state_dict(best_state)
    test_metrics = stage_mod.predict(model, test_loader, device)
    blank_metrics = stage_mod.predict(model, blank_loader, device)
    row = {
        "name": "soft_stage_tof2x2",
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
    (OUT / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"soft2x2 stop {stopped} best_epoch {best_epoch} "
        f"TEST {row['test']:.4f} macro {row['macro_f1']:.4f} "
        f"blank {row['blank']:.4f} stage {row['stage_accuracy']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
