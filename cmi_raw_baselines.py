"""Train standard wearable baselines on raw 12-ch (7 IMU + 5 THM) + ToF means (140-frame, Fold 0, seed 42)
WITH Modality Dropout (p=0.30) for fair dual-mode evaluation,
WITHOUT our Physics-First Calibration, 39 derived kinematics, SyncAug, Valid-Frame Masking, 2D ToF Spatial CNN, or Stage-Query Attention.
"""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

import cmi_clean_140 as c140_mod
import cmi_data as data
import cmi_public_cnn as base
from cmi_metric import TARGET_INDEX, hierarchical_f1, indices_to_names
from train_cmi import BATCH, SEED, seed_everything

OUT = Path(r"C:\Users\qiu\Downloads\8403\runs\cmi_raw_baselines")
OUT.mkdir(parents=True, exist_ok=True)


def prepare_raw_data():
    c140_mod.build_cache_140()
    cache = np.load(c140_mod.CACHE_140, allow_pickle=False)
    base_cached, index = data.load_cache()
    pad_len = c140_mod.PAD_140

    labels_all = base_cached["gesture"].astype(np.int64)
    lengths_all = np.minimum(cache["lengths"].astype(np.int64), pad_len)
    imu = np.array(cache["imu"], dtype=np.float32)       # (N, 140, 7)
    thm = np.array(cache["thm"], dtype=np.float32)       # (N, 140, 5)
    grids = np.array(cache["tof"], dtype=np.float32).reshape(-1, pad_len, 5, 8, 8)

    # Standard ToF summary: per-sensor mean over valid (>=0) pixels, normalized by /255, -1 -> 0
    valid_px = grids >= 0
    tof_clean = np.where(valid_px, grids / 255.0, 0.0)
    cnt = np.maximum(valid_px.sum(axis=(-2, -1)), 1.0)
    tof_mean = (tof_clean.sum(axis=(-2, -1)) / cnt).astype(np.float32)  # (N, 140, 5)

    feats = np.concatenate([imu, thm, tof_mean], axis=-1).astype(np.float32)  # (N, 140, 17)
    # Standard global scaler across train frames (standard baseline practice)
    tr_idx = index["train"]
    scaler = StandardScaler().fit(feats[tr_idx].reshape(-1, 17))
    mean = scaler.mean_.astype(np.float32)
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype(np.float32)
    feats_sc = ((feats - mean) / scale).astype(np.float32)

    # For IMU-Only: zero THM (7..12) and set ToF means (12..17) to scaled 0.0
    blank_feats = feats.copy()
    blank_feats[:, :, 7:17] = 0.0
    blank_sc = ((blank_feats - mean) / scale).astype(np.float32)

    x_full, x_blank, y = {}, {}, {}
    for fold in ("train", "val", "test"):
        idx = index[fold]
        x_full[fold] = feats_sc[idx]
        x_blank[fold] = blank_sc[idx]
        y[fold] = labels_all[idx]

    zero_thm_tof = np.zeros(10, dtype=np.float32)
    drop_fill = ((zero_thm_tof - mean[7:17]) / scale[7:17]).astype(np.float32)
    return x_full, x_blank, y, drop_fill


class SEBlock1D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(ch, ch // r), nn.ReLU(), nn.Linear(ch // r, ch), nn.Sigmoid())

    def forward(self, x):
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class RawMLP(nn.Module):
    def __init__(self, in_ch=17, n_cls=18):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch * 2, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.cls = nn.Linear(128, n_cls)
        self.bin = nn.Linear(128, 1)

    def forward(self, x):
        # x: (B, T, C)
        feat = torch.cat([x.mean(dim=1), x.std(dim=1)], dim=-1)
        h = self.net(feat)
        return self.cls(h), self.bin(h).squeeze(-1)


class Raw1DSECNN(nn.Module):
    def __init__(self, in_ch=17, n_cls=18):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 64, 5, padding=2, bias=False), nn.BatchNorm1d(64), nn.SiLU(), SEBlock1D(64), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2, bias=False), nn.BatchNorm1d(128), nn.SiLU(), SEBlock1D(128), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1, bias=False), nn.BatchNorm1d(256), nn.SiLU(), SEBlock1D(256),
        )
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3))
        self.cls = nn.Linear(128, n_cls)
        self.bin = nn.Linear(128, 1)

    def forward(self, x):
        h = self.stem(x.transpose(1, 2)).mean(dim=-1)
        h = self.head(h)
        return self.cls(h), self.bin(h).squeeze(-1)


class RawCNNBiGRU(nn.Module):
    def __init__(self, in_ch=17, n_cls=18):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_ch, 64, 5, padding=2, bias=False), nn.BatchNorm1d(64), nn.SiLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1, bias=False), nn.BatchNorm1d(128), nn.SiLU(), nn.MaxPool1d(2),
        )
        self.gru = nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3))
        self.cls = nn.Linear(128, n_cls)
        self.bin = nn.Linear(128, 1)

    def forward(self, x):
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        h = self.head(h.mean(dim=1))
        return self.cls(h), self.bin(h).squeeze(-1)


class RawCNNBiLSTMTrans(nn.Module):
    def __init__(self, in_ch=17, n_cls=18):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_ch, 64, 5, padding=2, bias=False), nn.BatchNorm1d(64), nn.SiLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1, bias=False), nn.BatchNorm1d(128), nn.SiLU(), nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, 128, num_layers=1, batch_first=True, bidirectional=True)
        enc_layer = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=512, dropout=0.2, batch_first=True)
        self.trans = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3))
        self.cls = nn.Linear(128, n_cls)
        self.bin = nn.Linear(128, 1)

    def forward(self, x):
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        h = self.trans(h)
        h = self.head(h.mean(dim=1))
        return self.cls(h), self.bin(h).squeeze(-1)


class RawDilatedASPP(nn.Module):
    def __init__(self, in_ch=17, n_cls=18):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 128, 5, padding=2, bias=False), nn.BatchNorm1d(128), nn.SiLU(), nn.MaxPool1d(2),
        )
        self.b1 = nn.Sequential(nn.Conv1d(128, 64, 3, padding=1, dilation=1, bias=False), nn.BatchNorm1d(64), nn.SiLU())
        self.b2 = nn.Sequential(nn.Conv1d(128, 64, 3, padding=2, dilation=2, bias=False), nn.BatchNorm1d(64), nn.SiLU())
        self.b3 = nn.Sequential(nn.Conv1d(128, 64, 3, padding=4, dilation=4, bias=False), nn.BatchNorm1d(64), nn.SiLU())
        self.proj = nn.Sequential(nn.Conv1d(192, 256, 1, bias=False), nn.BatchNorm1d(256), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3))
        self.cls = nn.Linear(128, n_cls)
        self.bin = nn.Linear(128, 1)

    def forward(self, x):
        h = self.stem(x.transpose(1, 2))
        h = self.proj(torch.cat([self.b1(h), self.b2(h), self.b3(h)], dim=1)).mean(dim=-1)
        h = self.head(h)
        return self.cls(h), self.bin(h).squeeze(-1)


MODELS = {
    "raw_mlp": RawMLP,
    "raw_1d_secnn": Raw1DSECNN,
    "raw_cnn_bilstm_trans": RawCNNBiLSTMTrans,
    "raw_dilated_aspp": RawDilatedASPP,
    "raw_cnn_bigru": RawCNNBiGRU,
}


def train_one(name, x_full, x_blank, y, drop_fill, device):
    seed_everything(SEED)
    drop_t = torch.from_numpy(drop_fill).to(device)
    target_set = torch.tensor(sorted(TARGET_INDEX), device=device)

    def make_dl(x_arr, y_arr, shuffle=False):
        ds = TensorDataset(torch.from_numpy(x_arr), torch.from_numpy(y_arr))
        g = torch.Generator().manual_seed(SEED)
        return DataLoader(ds, batch_size=BATCH, shuffle=shuffle, generator=g if shuffle else None, num_workers=0, pin_memory=True)

    tr_dl = make_dl(x_full["train"], y["train"], shuffle=True)
    va_f = make_dl(x_full["val"], y["val"])
    va_b = make_dl(x_blank["val"], y["val"])
    te_f = make_dl(x_full["test"], y["test"])
    te_b = make_dl(x_blank["test"], y["test"])

    model = MODELS[name]().to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160, eta_min=1e-5)

    def eval_dl(dl):
        model.eval()
        ts, ps = [], []
        with torch.inference_mode():
            for bx, by in dl:
                lg, _ = model(bx.to(device, non_blocking=True))
                ts.append(by.numpy())
                ps.append(lg.argmax(1).cpu().numpy())
        return hierarchical_f1(indices_to_names(np.concatenate(ts)), indices_to_names(np.concatenate(ps)))

    best_s, best_state, stall = -1.0, None, 0
    for ep in range(1, 161):
        model.train()
        for bx, by in tr_dl:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            drop = torch.rand(bx.size(0), device=device) < 0.30
            if drop.any():
                bx = bx.clone()
                bx[drop, :, 7:17] = drop_t
            opt.zero_grad(set_to_none=True)
            lg, blg = model(bx)
            loss = crit(lg, by) + 0.2 * F.binary_cross_entropy_with_logits(blg, torch.isin(by, target_set).float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        mf = eval_dl(va_f)["score"]
        mb = eval_dl(va_b)["score"]
        sc = 0.7 * mf + 0.3 * mb
        if sc > best_s:
            best_s = sc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stall = 0
        else:
            stall += 1
            if stall >= 30:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    tf = eval_dl(te_f)
    tb = eval_dl(te_b)
    res = {
        "full_hf1": round(float(tf["score"]), 4),
        "macro_f1": round(float(tf["macro_f1"]), 4),
        "imu_hf1": round(float(tb["score"]), 4),
        "mean_hf1": round(0.5 * (float(tf["score"]) + float(tb["score"])), 4),
    }
    print(f"[{name}] {res}", flush=True)
    return res


def main():
    device = torch.device("cuda")
    x_full, x_blank, y, drop_fill = prepare_raw_data()
    all_res = {}
    for name in MODELS:
        all_res[name] = train_one(name, x_full, x_blank, y, drop_fill, device)
    (OUT / "summary.json").write_text(json.dumps(all_res, indent=2))
    print("DONE:", json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
