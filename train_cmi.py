"""CMI ablations on one locked subject split.

Baseline is a linear layer on the mean and standard deviation of the 7 raw IMU
channels. That is the frozen summary. The temporal run replaces it with a
two-layer 1D CNN and a masked mean. A GRU, a transformer, or the public
two-branch SE-CNN would change the head, the depth, and the stems at once.

Single-factor runs, each one change from the baseline:
- gravity: subtract gravity with the quaternion. Invalid quaternions keep raw acc.
- sensors: add 5 thermopiles and 5 ToF means. The same test sequences are also
  scored with those channels set to missing.
- class_weight: equal total weight on the 9 labels the official metric scores.
- temporal: the 1D CNN above.

imu_full was specified before looking at the test fold: temporal + gravity +
class_weight. Sensors stay out of it. The hidden test is half IMU-only, and
this training file is not.

GPU loop matches train_flowers.py. Budget: Adam 1e-3, no weight decay, batch 64,
15 epochs, seed 42. No early stop. Checkpoint by validation hierarchical F1.
"""

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cmi_data import materialize
from cmi_metric import N_CLASSES, TARGET_INDEX, hierarchical_f1, indices_to_names

ROOT = Path(r"C:\Users\qiu\Downloads\8403")
RUNS = ROOT / "runs" / "cmi"
SEED = 42
EPOCHS = 15
BATCH = 64
LR = 1e-3

RUN_LIST = [
    {"name": "baseline"},
    {"name": "gravity", "gravity": True},
    {"name": "sensors", "sensors": True},
    {"name": "class_weight", "class_weight": True},
    {"name": "temporal", "temporal": True},
    {"name": "imu_full", "temporal": True, "gravity": True, "class_weight": True},
    {"name": "temporal_res", "temporal": True, "residual": True},
    {"name": "imu_full_res", "temporal": True, "gravity": True, "class_weight": True, "residual": True},
]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def flags(cfg):
    return {
        "gravity": bool(cfg.get("gravity", False)),
        "sensors": bool(cfg.get("sensors", False)),
        "class_weight": bool(cfg.get("class_weight", False)),
        "temporal": bool(cfg.get("temporal", False)),
        "residual": bool(cfg.get("residual", False)),
    }


class SequenceSet(Dataset):
    def __init__(self, features, labels, lengths):
        self.features = torch.from_numpy(np.ascontiguousarray(features))
        self.labels = torch.from_numpy(labels.astype(np.int64))
        self.lengths = torch.from_numpy(lengths.astype(np.int64))

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, index):
        return self.features[index], self.labels[index], self.lengths[index]


def masked_mean_std(values, lengths):
    steps = values.shape[1]
    positions = torch.arange(steps, device=values.device)[None, :]
    mask = positions >= (steps - lengths)[:, None]
    mask = mask.unsqueeze(-1).to(values.dtype)
    count = mask.sum(dim=1).clamp(min=1.0)
    mean = (values * mask).sum(dim=1) / count
    centered = (values - mean[:, None, :]) * mask
    std = torch.sqrt((centered ** 2).sum(dim=1) / count + 1e-6)
    return torch.cat([mean, std], dim=1)


class PooledLinear(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fc = nn.Linear(channels * 2, N_CLASSES)

    def forward(self, values, lengths):
        return self.fc(masked_mean_std(values, lengths))


class TemporalCNN(nn.Module):
    """One stem over standardized channels.

    Acc and rotation are mixed in the first convolution. Separate stems are a
    later fusion change: medal models concat those stems only after each group
    has its own encoder. Attention over the stems did not beat that concat.
    """

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.fc = nn.Linear(64, N_CLASSES)

    def forward(self, values, lengths):
        hidden = values.transpose(1, 2)
        hidden = F.relu(self.conv1(hidden))
        hidden = F.relu(self.conv2(hidden))
        steps = hidden.shape[-1]
        positions = torch.arange(steps, device=hidden.device)[None, :]
        mask = positions >= (steps - lengths)[:, None]
        mask = mask[:, None, :].to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        return self.fc(pooled)


class ResidualTemporalCNN(TemporalCNN):
    """Same two convolutions, with a 1x1 projection added back at each layer.

    7 and 32 cannot be added directly, and neither can 32 and 64. The skip is
    a kernel-width-1 convolution so the widths match. Kernel width 5, the
    channel counts, and the masked mean stay as in TemporalCNN.
    """

    def __init__(self, channels):
        super().__init__(channels)
        self.skip1 = nn.Conv1d(channels, 32, kernel_size=1)
        self.skip2 = nn.Conv1d(32, 64, kernel_size=1)

    def forward(self, values, lengths):
        hidden = values.transpose(1, 2)
        hidden = F.relu(self.conv1(hidden) + self.skip1(hidden))
        hidden = F.relu(self.conv2(hidden) + self.skip2(hidden))
        steps = hidden.shape[-1]
        positions = torch.arange(steps, device=hidden.device)[None, :]
        mask = positions >= (steps - lengths)[:, None]
        mask = mask[:, None, :].to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        return self.fc(pooled)


def nine_class_weights(labels):
    """Equal total weight for each of the 8 targets and the collapsed non-target."""
    labels = np.asarray(labels)
    scored = np.where(np.isin(labels, list(TARGET_INDEX)), labels, len(TARGET_INDEX))
    counts = np.bincount(scored, minlength=len(TARGET_INDEX) + 1).astype(np.float64)
    inverse = 1.0 / np.maximum(counts, 1.0)
    weights = np.empty(N_CLASSES, dtype=np.float64)
    for class_index in range(len(TARGET_INDEX)):
        weights[class_index] = inverse[class_index]
    weights[len(TARGET_INDEX) :] = inverse[len(TARGET_INDEX)]
    sample_weights = weights[labels]
    weights *= len(labels) / sample_weights.sum()
    return weights.astype(np.float32)


def make_loader(features, labels, lengths, shuffle):
    dataset = SequenceSet(features, labels, lengths)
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


def evaluate(model, loader, device):
    model.eval()
    ce_sum = 0.0
    seen = 0
    truth, predicted = [], []
    with torch.inference_mode():
        for values, labels, lengths in loader:
            values = values.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                logits = model(values, lengths)
            logits = logits.float()
            ce_sum += F.cross_entropy(logits, labels, reduction="sum").item()
            seen += labels.size(0)
            truth.append(labels.cpu().numpy())
            predicted.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(truth)
    y_pred = np.concatenate(predicted)
    metrics = hierarchical_f1(indices_to_names(y_true), indices_to_names(y_pred))
    metrics["loss"] = ce_sum / max(seen, 1)
    metrics["accuracy"] = float((y_true == y_pred).mean())
    return metrics


def plot_history(history, path, title):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set_title(f"{title} loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_score"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_score"] for row in history], label="validation")
    axes[1].set_title(f"{title} hierarchical F1")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train_one(cfg, device):
    name = cfg["name"]
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    done = out / "test_metrics.json"
    if done.exists():
        print(f"skip {name}", flush=True)
        return json.loads(done.read_text(encoding="utf-8"))

    opt = flags(cfg)
    seed_everything(SEED)
    data = materialize(gravity=opt["gravity"], sensors=opt["sensors"], blank_sensors=opt["sensors"])
    train_loader = make_loader(data["x"]["train"], data["y"]["train"], data["lengths"]["train"], True)
    val_loader = make_loader(data["x"]["val"], data["y"]["val"], data["lengths"]["val"], False)
    test_loader = make_loader(data["x"]["test"], data["y"]["test"], data["lengths"]["test"], False)
    if opt["residual"]:
        model_cls = ResidualTemporalCNN
    elif opt["temporal"]:
        model_cls = TemporalCNN
    else:
        model_cls = PooledLinear
    model = model_cls(data["n_channels"]).to(device)
    weight = None
    if opt["class_weight"]:
        weight = torch.tensor(nine_class_weights(data["y"]["train"]), device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best_score = -1.0
    best_state = None
    best_val = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        truth, predicted = [], []
        for batch_idx, (values, labels, lengths) in enumerate(train_loader, start=1):
            values = values.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(values, lengths)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * labels.size(0)
            seen += labels.size(0)
            truth.append(labels.detach().cpu().numpy())
            predicted.append(logits.argmax(1).detach().cpu().numpy())
            if batch_idx % 20 == 0 or batch_idx == len(train_loader):
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"  {name} epoch {epoch}/{EPOCHS} batch {batch_idx}/{len(train_loader)} "
                    f"loss {loss.item():.3f} lr {lr:.6f}",
                    flush=True,
                )
        train_true = np.concatenate(truth)
        train_pred = np.concatenate(predicted)
        train_metrics = hierarchical_f1(indices_to_names(train_true), indices_to_names(train_pred))
        val_metrics = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(seen, 1),
            "train_score": train_metrics["score"],
            "train_binary_f1": train_metrics["binary_f1"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_score": val_metrics["score"],
            "val_binary_f1": val_metrics["binary_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"{name} epoch {epoch}: train_loss {row['train_loss']:.4f} train_score {row['train_score']:.4f} "
            f"val_loss {row['val_loss']:.4f} val_score {row['val_score']:.4f}",
            flush=True,
        )
        if val_metrics["score"] > best_score:
            best_score = val_metrics["score"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_val = val_metrics
            torch.save(best_state, out / "best.pth")

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device)
    payload = {
        "config": {"name": name, **opt, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "channels": data["n_channels"]},
        "best_val": best_val,
        "test": test_metrics,
    }
    if data["x_test_blank"] is not None:
        blank_loader = make_loader(data["x_test_blank"], data["y"]["test"], data["lengths"]["test"], False)
        payload["test_blanked"] = evaluate(model, blank_loader, device)
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "test_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_history(history, out / "curves.png", name)
    print(
        f"{name} TEST score {test_metrics['score']:.4f} "
        f"binary {test_metrics['binary_f1']:.4f} macro {test_metrics['macro_f1']:.4f}",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return payload


def write_summary():
    rows = []
    for cfg in RUN_LIST:
        path = RUNS / cfg["name"] / "test_metrics.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = {"name": cfg["name"], **payload["test"], "best_val_score": payload["best_val"]["score"]}
        if "test_blanked" in payload:
            row["blank_score"] = payload["test_blanked"]["score"]
        rows.append(row)
    (RUNS / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    header = f"{'run':<14} {'score':>7} {'binary':>7} {'macro':>7} {'acc':>7} {'val':>7}"
    print(header, flush=True)
    for row in rows:
        print(
            f"{row['name']:<14} {row['score']:7.4f} {row['binary_f1']:7.4f} "
            f"{row['macro_f1']:7.4f} {row['accuracy']:7.4f} {row['best_val_score']:7.4f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="Comma-separated run names")
    args = parser.parse_args()
    selected = RUN_LIST
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        selected = [cfg for cfg in RUN_LIST if cfg["name"] in wanted]
        missing = wanted - {cfg["name"] for cfg in selected}
        if missing:
            raise RuntimeError(f"unknown runs: {sorted(missing)}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    RUNS.mkdir(parents=True, exist_ok=True)
    print(f"device {torch.cuda.get_device_name(0)} torch {torch.__version__} runs {[c['name'] for c in selected]}", flush=True)
    for cfg in selected:
        train_one(cfg, device)
    write_summary()


if __name__ == "__main__":
    main()
