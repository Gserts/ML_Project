"""Self-contained Kaggle inference script for our 15-model StageAttn Ensemble:
- 5-fold StageAttn-CNN (44-ch)
- 5-fold StageAttn-World-CNN (53-ch with 9-d world-frame rigid-body physics)
- 5-fold Offline Self-Distilled IMU-Only StageAttn Student (for IMU-only sequences)
- OOF-calibrated ensemble weights + Non-Target probability multipliers

Zero local repo imports; runs offline (Internet OFF) with Kaggle's CMIInferenceServer.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R

PAD_LEN = 140
GESTURE_NAMES = [
    "Above ear - pull hair",
    "Cheek - pinch skin",
    "Drink from bottle/cup",
    "Eyebrow - pull hair",
    "Eyelash - pull hair",
    "Feel around in tray and pull out an object",
    "Forehead - pull hairline",
    "Forehead - scratch",
    "Glasses on/off",
    "Neck - pinch skin",
    "Neck - scratch",
    "Pinch knee/leg skin",
    "Pull air toward your face",
    "Scratch knee/leg skin",
    "Text on phone",
    "Wave hello",
    "Write name in air",
    "Write name on leg",
]
NON_TARGET_IDX = [2, 5, 8, 11, 12, 13, 14, 15, 16, 17]


class ToFSpatial2x2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=2, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 8, kernel_size=2, bias=False)
        self.bn2 = nn.BatchNorm2d(8)

    def forward(self, pixels):
        batch, steps, sensors, height, width = pixels.shape
        hidden = pixels.reshape(batch * steps * sensors, 1, height, width)
        hidden = F.silu(self.bn1(self.conv1(hidden)))
        hidden = F.silu(self.bn2(self.conv2(hidden)))
        hidden = F.adaptive_avg_pool2d(hidden, (2, 2))
        return hidden.reshape(batch, steps, sensors * 8 * 4)


class MaskedSEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, values, valid_mask):
        denom = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        sq = (values * valid_mask).sum(dim=-1) / denom.squeeze(-1)
        return values * self.excitation(sq).unsqueeze(-1)


class MaskedSEResPoolBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k, dropout, pool_k=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, k, padding=k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, k, padding=k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = MaskedSEBlock(out_ch)
        self.shortcut = nn.Identity()
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, bias=False), nn.BatchNorm1d(out_ch))
        self.pool = nn.MaxPool1d(pool_k) if pool_k > 1 else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.pool_k = pool_k

    def forward(self, x, vm):
        sc = self.shortcut(x)
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)), vm)
        h = self.drop(F.silu(h + sc)) * vm
        if self.pool_k > 1:
            h = self.pool(h)
            vm = F.max_pool1d(vm, self.pool_k)
        return h, vm


class StageQueryCrossAttention(nn.Module):
    def __init__(self, dim=256, n_stages=4, dropout=0.2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_stages, dim) * 0.02)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.scale = 1.0 / math.sqrt(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h_seq, stage_probs, valid_bool):
        k = self.k_proj(h_seq)
        v = self.v_proj(h_seq)
        logits = torch.einsum("sd,btd->bst", self.queries, k) * self.scale
        prior_bias = torch.log(stage_probs.clamp(min=1e-4))
        logits = (logits + prior_bias).masked_fill(~valid_bool[:, None, :], -1e4)
        attn = self.drop(torch.softmax(logits, dim=-1))
        return torch.einsum("bst,btd->bsd", attn, v).reshape(h_seq.shape[0], -1)


def _make_segmenter_and_head():
    segmenter = nn.Sequential(
        nn.Conv1d(33, 32, kernel_size=5, padding=2, bias=False),
        nn.BatchNorm1d(32),
        nn.SiLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(32, 32, kernel_size=5, padding=2, bias=False),
        nn.BatchNorm1d(32),
        nn.SiLU(),
        nn.Conv1d(32, 4, kernel_size=1),
    )
    stage_attn = StageQueryCrossAttention(dim=256, n_stages=4, dropout=0.2)
    head = nn.Sequential(
        nn.Linear(256 * 4, 256, bias=False),
        nn.BatchNorm1d(256),
        nn.SiLU(),
        nn.Dropout(0.45),
        nn.Linear(256, 128, bias=False),
        nn.BatchNorm1d(128),
        nn.SiLU(),
        nn.Dropout(0.25),
    )
    return segmenter, stage_attn, head


class StageAttnCNN(nn.Module):
    def __init__(self, use_world=False):
        super().__init__()
        self.use_world = use_world
        self.lpf_acc = nn.Conv1d(3, 3, 15, padding=7, groups=3, bias=False)
        self.lpf_gyro = nn.Conv1d(3, 3, 15, padding=7, groups=3, bias=False)
        self.spatial = ToFSpatial2x2()
        acc_ch = 27 if use_world else 21
        rot_ch = 33 if use_world else 30
        self.imu_acc1 = MaskedSEResPoolBlock(acc_ch, 64, 3, dropout=0.25, pool_k=2)
        self.imu_acc2 = MaskedSEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.imu_rot1 = MaskedSEResPoolBlock(rot_ch, 64, 3, dropout=0.25, pool_k=2)
        self.imu_rot2 = MaskedSEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.tof_conv1 = MaskedSEResPoolBlock(165, 64, 3, dropout=0.25, pool_k=2)
        self.tof_conv2 = MaskedSEResPoolBlock(64, 128, 3, dropout=0.25, pool_k=1)
        self.gate_mlp = nn.Sequential(nn.Linear(165, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())
        self.fuse_conv = nn.Sequential(
            nn.Conv1d(384, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
        )
        self.segmenter, self.stage_attn, self.head = _make_segmenter_and_head()
        self.classifier = nn.Linear(128, 18)
        self.bin_head = nn.Linear(128, 1)

    def forward(self, imu_thm, tof_grids, lengths):
        steps = imu_thm.shape[1]
        pos = torch.arange(steps, device=imu_thm.device)
        vm = (pos[None, :] >= (steps - lengths)[:, None])[:, None, :].to(imu_thm.dtype)

        imu33 = imu_thm[:, :, :33].transpose(1, 2)
        rot6 = imu_thm[:, :, 33:39].transpose(1, 2)
        acc, gyro = imu33[:, 0:3, :], imu33[:, 15:18, :]
        acc_lpf, gyro_lpf = self.lpf_acc(acc), self.lpf_gyro(gyro)

        acc_parts = [imu33[:, :15, :], acc_lpf, acc - acc_lpf]
        rot_parts = [imu33[:, 15:33, :], gyro_lpf, gyro - gyro_lpf, rot6]
        if self.use_world:
            w = imu_thm[:, :, 44:53].transpose(1, 2)
            acc_parts.extend([w[:, 0:3, :], w[:, 6:9, :]])
            rot_parts.append(w[:, 3:6, :])
        acc_in = torch.cat(acc_parts, dim=1) * vm
        rot_in = torch.cat(rot_parts, dim=1) * vm

        thm = imu_thm[:, :, 39:44]
        tof_in = torch.where(tof_grids >= 0.0, tof_grids / 255.0, torch.zeros_like(tof_grids))
        sensor = torch.cat([thm, self.spatial(tof_in)], dim=-1).transpose(1, 2) * vm

        ha, vm_ds = self.imu_acc1(acc_in, vm)
        ha, _ = self.imu_acc2(ha, vm_ds)
        hr, _ = self.imu_rot2(*self.imu_rot1(rot_in, vm))
        hs, _ = self.tof_conv2(*self.tof_conv1(sensor, vm))

        gate_in = (sensor * vm).sum(dim=-1) / vm.sum(dim=-1).clamp(min=1.0)
        hs = hs * self.gate_mlp(gate_in).unsqueeze(-1)

        h_seq = (self.fuse_conv(torch.cat([ha, hr, hs], dim=1)) * vm_ds).transpose(1, 2)
        valid_ds = vm_ds.squeeze(1) > 0.5
        stage_logits = self.segmenter(imu33)
        stage_probs = torch.softmax(stage_logits.detach().masked_fill(~valid_ds[:, None, :], -1e4), dim=1) * vm_ds
        pooled = self.stage_attn(h_seq, stage_probs, valid_ds)
        return self.classifier(self.head(pooled))


class IMUOnlyStageAttnStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.lpf_acc = nn.Conv1d(3, 3, 15, padding=7, groups=3, bias=False)
        self.lpf_gyro = nn.Conv1d(3, 3, 15, padding=7, groups=3, bias=False)
        self.imu_acc1 = MaskedSEResPoolBlock(27, 64, 3, dropout=0.25, pool_k=2)
        self.imu_acc2 = MaskedSEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.imu_rot1 = MaskedSEResPoolBlock(33, 64, 3, dropout=0.25, pool_k=2)
        self.imu_rot2 = MaskedSEResPoolBlock(64, 128, 5, dropout=0.25, pool_k=1)
        self.fuse_conv = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
        )
        self.segmenter, self.stage_attn, self.head = _make_segmenter_and_head()
        self.classifier = nn.Linear(128, 18)
        self.bin_head = nn.Linear(128, 1)

    def forward(self, imu_thm, lengths):
        steps = imu_thm.shape[1]
        pos = torch.arange(steps, device=imu_thm.device)
        vm = (pos[None, :] >= (steps - lengths)[:, None])[:, None, :].to(imu_thm.dtype)

        imu33 = imu_thm[:, :, :33].transpose(1, 2)
        rot6 = imu_thm[:, :, 33:39].transpose(1, 2)
        w = imu_thm[:, :, 44:53].transpose(1, 2)
        acc, gyro = imu33[:, 0:3, :], imu33[:, 15:18, :]
        acc_lpf, gyro_lpf = self.lpf_acc(acc), self.lpf_gyro(gyro)
        acc_in = torch.cat([imu33[:, :15, :], acc_lpf, acc - acc_lpf, w[:, 0:3, :], w[:, 6:9, :]], dim=1) * vm
        rot_in = torch.cat([imu33[:, 15:33, :], gyro_lpf, gyro - gyro_lpf, rot6, w[:, 3:6, :]], dim=1) * vm

        ha, vm_ds = self.imu_acc1(acc_in, vm)
        ha, _ = self.imu_acc2(ha, vm_ds)
        hr, _ = self.imu_rot2(*self.imu_rot1(rot_in, vm))

        h_seq = (self.fuse_conv(torch.cat([ha, hr], dim=1)) * vm_ds).transpose(1, 2)
        valid_ds = vm_ds.squeeze(1) > 0.5
        stage_logits = self.segmenter(imu33)
        stage_probs = torch.softmax(stage_logits.detach().masked_fill(~valid_ds[:, None, :], -1e4), dim=1) * vm_ds
        pooled = self.stage_attn(h_seq, stage_probs, valid_ds)
        return self.classifier(self.head(pooled))


def _mirror_left_handed(imu, thm, tof):
    imu[:, :, 0] *= -1.0
    imu[:, :, 5:7] *= -1.0
    thm[:, :, [2, 4]] = thm[:, :, [4, 2]]
    tof[:, :, [2, 4]] = tof[:, :, [4, 2]]
    tof = tof[:, :, :, :, ::-1].copy()
    return imu, thm, tof


def _continue_quat(imu, length):
    s = PAD_LEN - int(length)
    q = imu[0, s:, 3:7].copy()
    for t in range(1, len(q)):
        if float(np.dot(q[t], q[t - 1])) < 0.0:
            q[t] *= -1.0
    imu[0, s:, 3:7] = q
    return imu


def _build_features_53(imu, thm, length):
    n, t, _ = imu.shape
    mask = (np.arange(t)[None, :] >= (t - length))
    acc = imu[:, :, 0:3]
    q_xyzw = imu[:, :, [4, 5, 6, 3]].astype(np.float64)
    norms = np.linalg.norm(q_xyzw, axis=-1)
    ok = norms > 1e-6

    lin_acc = np.array(acc, dtype=np.float32, copy=True)
    ok_valid = mask & ok
    if np.any(ok_valid):
        unit_v = q_xyzw[ok_valid] / norms[ok_valid, None]
        grav = np.array([0.0, 0.0, 9.81], dtype=np.float64)
        lin_acc[ok_valid] = lin_acc[ok_valid] - R.from_quat(unit_v).apply(grav, inverse=True).astype(np.float32)

    jerk = np.zeros_like(lin_acc)
    sl = slice(t - int(length), t)
    if int(length) > 1:
        jerk[0, sl][1:] = lin_acc[0, sl][1:] - lin_acc[0, sl][:-1]

    unit_q = np.zeros_like(q_xyzw)
    unit_q[ok] = q_xyzw[ok] / norms[ok, None]
    ang_vel = np.zeros_like(acc)
    q_real = unit_q[0, sl]
    g_real = ok[0, sl]
    idx = np.flatnonzero(g_real[1:] & g_real[:-1])
    if len(idx):
        rel = R.from_quat(q_real[idx]).inv() * R.from_quat(q_real[idx + 1])
        ang_vel[0, sl][idx + 1] = rel.as_rotvec().astype(np.float32)

    def diff_rep(arr):
        d = np.zeros_like(arr)
        d[:, 1:, :] = arr[:, 1:, :] - arr[:, :-1, :]
        d[:, 0, :] = d[:, 1, :]
        return d

    def diff_zero(arr):
        d = np.zeros_like(arr)
        d[:, 1:, :] = arr[:, 1:, :] - arr[:, :-1, :]
        return d

    rot_w, gyro = imu[:, :, 3:4], imu[:, :, 4:7]
    acc_mag = np.linalg.norm(acc, axis=-1, keepdims=True)
    lin_mag = np.linalg.norm(lin_acc, axis=-1, keepdims=True)
    lin_mag_jerk = diff_rep(lin_mag)
    gyro_mag = np.linalg.norm(gyro, axis=-1, keepdims=True)
    gyro_delta = diff_zero(gyro)
    ang_mag = np.linalg.norm(ang_vel, axis=-1, keepdims=True)
    ang_mag_jerk = diff_rep(ang_mag)
    ang_dist = ang_mag.copy()
    rot_angle = 2.0 * np.arccos(np.clip(rot_w, -1.0, 1.0))
    rot_angle_vel = diff_rep(rot_angle)

    imu33 = np.concatenate([
        acc, acc_mag, jerk, acc ** 2, lin_acc, lin_mag, lin_mag_jerk,
        gyro, gyro_mag, gyro_delta, gyro ** 2, ang_vel, ang_mag, ang_mag_jerk, ang_dist, rot_angle, rot_angle_vel,
    ], axis=-1).astype(np.float32)
    imu33 = np.where(mask[:, :, None], imu33, 0.0).astype(np.float32)

    q_flat = q_xyzw.reshape(-1, 4)
    n_flat = norms.reshape(-1)
    ok_flat = n_flat > 1e-6
    rot_mats = np.broadcast_to(np.eye(3, dtype=np.float32), (len(q_flat), 3, 3)).copy()
    if np.any(ok_flat):
        rot_mats[ok_flat] = R.from_quat(q_flat[ok_flat] / n_flat[ok_flat, None]).as_matrix().astype(np.float32)
    rot6 = np.zeros((len(q_flat), 6), dtype=np.float32)
    rot6[~ok_flat, 0] = 1.0
    rot6[~ok_flat, 4] = 1.0
    if np.any(ok_flat):
        rot6[ok_flat] = rot_mats[ok_flat, :, :2].reshape(-1, 6)
    rot6d = rot6.reshape(n, t, 6)
    rot_mats = rot_mats.reshape(n, t, 3, 3)

    # 9-d world-frame physics (matches cmi_next_exp.build_world_physics)
    world_lin = np.einsum("ntij,ntj->nti", rot_mats, lin_acc)
    grav_local = rot_mats[:, :, 2, :]
    disp = np.zeros_like(world_lin)
    v = np.zeros((n, 3), dtype=np.float32)
    for step in range(t):
        m = mask[:, step : step + 1]
        v = np.where(m, 0.92 * v + world_lin[:, step, :], 0.0)
        disp[:, step, :] = v
    world9 = np.where(mask[:, :, None], np.concatenate([world_lin, grav_local, disp], axis=-1), 0.0).astype(np.float32)

    return np.concatenate([imu33, rot6d, thm, world9], axis=-1).astype(np.float32)


def _find_bundle_dir():
    for cand in [
        Path("/kaggle/input/cmi-stageattn-bundle"),
        Path("/kaggle/input/datasets/purefall0624/cmi-stageattn-bundle"),
        Path("kaggle_ensemble_bundle"),
        Path("kaggle_bundle_allsubj"),
    ]:
        if (cand / "ensemble_config.json").exists():
            return cand
    kinput = Path("/kaggle/input")
    if kinput.exists():
        found = next(kinput.rglob("ensemble_config.json"), None)
        if found is not None:
            return found.parent
    raise FileNotFoundError("Cannot find ensemble_config.json bundle directory.")


_BUNDLE = None
_DEVICE = None
_SUBJ_ACC = {}


def _resolve_file(bdir, name):
    p = bdir / name
    if p.exists():
        return p
    for root in (bdir.parent, Path("/kaggle/input")):
        if root.exists():
            found = next(root.rglob(name), None)
            if found is not None:
                return found
    raise FileNotFoundError(f"Cannot find {name} under {bdir} or /kaggle/input")


def _rot180_z(imu, thm, tof):
    imu = imu.copy()
    imu[:, :, 0] *= -1.0
    imu[:, :, 1] *= -1.0
    q = imu[:, :, [4, 5, 6, 3]].astype(np.float64)
    norms = np.linalg.norm(q, axis=-1)
    ok = norms > 1e-6
    if np.any(ok):
        z180 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        fixed = R.from_quat(q[ok] / norms[ok, None]) * R.from_quat(z180)
        q_rot = fixed.as_quat()
        imu[ok, 3] = q_rot[:, 3]
        imu[ok, 4] = q_rot[:, 0]
        imu[ok, 5] = q_rot[:, 1]
        imu[ok, 6] = q_rot[:, 2]
    swap = np.array([0, 3, 4, 1, 2])
    thm = np.ascontiguousarray(thm[:, :, swap])
    tof = np.ascontiguousarray(np.rot90(tof, k=2, axes=(-2, -1))[:, :, swap])
    return imu, thm, tof


def _ensure_loaded():
    global _BUNDLE, _DEVICE
    if _BUNDLE is not None:
        return
    bdir = _find_bundle_dir()
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads(_resolve_file(bdir, "ensemble_config.json").read_text(encoding="utf-8"))
    models = {"base": [], "world": [], "imu_stu": []}
    for f in range(5):
        mb = StageAttnCNN(use_world=False).to(_DEVICE)
        mb.load_state_dict(torch.load(_resolve_file(bdir, f"base_f{f}.pth"), map_location=_DEVICE, weights_only=True))
        mb.eval()
        models["base"].append((mb, np.load(_resolve_file(bdir, f"base_f{f}_mean.npy")), np.load(_resolve_file(bdir, f"base_f{f}_scale.npy"))))

        mw = StageAttnCNN(use_world=True).to(_DEVICE)
        mw.load_state_dict(torch.load(_resolve_file(bdir, f"world_f{f}.pth"), map_location=_DEVICE, weights_only=True))
        mw.eval()
        models["world"].append((mw, np.load(_resolve_file(bdir, f"world_f{f}_mean.npy")), np.load(_resolve_file(bdir, f"world_f{f}_scale.npy"))))

        ms = IMUOnlyStageAttnStudent().to(_DEVICE)
        ms.load_state_dict(torch.load(_resolve_file(bdir, f"imu_stu_f{f}.pth"), map_location=_DEVICE, weights_only=True))
        ms.eval()
        models["imu_stu"].append((ms, np.load(_resolve_file(bdir, f"imu_stu_f{f}_mean.npy")), np.load(_resolve_file(bdir, f"imu_stu_f{f}_scale.npy"))))
    _BUNDLE = (cfg, models)


def predict(sequence, demographics) -> str:
    _ensure_loaded()
    cfg, models = _BUNDLE
    if hasattr(sequence, "to_pandas"):
        sequence = sequence.to_pandas()
    if hasattr(demographics, "to_pandas"):
        demographics = demographics.to_pandas()
    if "sequence_counter" in sequence.columns:
        sequence = sequence.sort_values("sequence_counter")
    if len(sequence) > PAD_LEN:
        sequence = sequence.tail(PAD_LEN)
    L = len(sequence)

    imu_cols = ["acc_x", "acc_y", "acc_z", "rot_w", "rot_x", "rot_y", "rot_z"]
    thm_cols = [f"thm_{i}" for i in range(1, 6)]
    tof_cols = [f"tof_{s}_v{p}" for s in range(1, 6) for p in range(64)]

    imu_raw = np.nan_to_num(sequence[imu_cols].to_numpy(dtype=np.float32), nan=0.0)
    thm_raw = sequence[thm_cols].to_numpy(dtype=np.float32)
    thm_missing = bool(np.isnan(thm_raw).all())
    thm_raw = np.nan_to_num(thm_raw, nan=0.0)
    tof_raw = sequence[tof_cols].to_numpy(dtype=np.float32)
    tof_raw = np.where(np.isnan(tof_raw), -1.0, tof_raw).reshape(L, 5, 8, 8)
    is_imu_only = thm_missing and bool((tof_raw < 0).all())

    imu_buf = np.zeros((1, PAD_LEN, 7), dtype=np.float32)
    thm_buf = np.zeros((1, PAD_LEN, 5), dtype=np.float32)
    tof_buf = np.full((1, PAD_LEN, 5, 8, 8), -1.0, dtype=np.float32)
    sl = slice(PAD_LEN - L, PAD_LEN)
    imu_buf[0, sl] = imu_raw
    thm_buf[0, sl] = thm_raw
    tof_buf[0, sl] = tof_raw

    handed = int(demographics["handedness"].iloc[0]) if ("handedness" in demographics.columns and len(demographics) > 0) else 1
    if handed == 0:
        imu_buf, thm_buf, tof_buf = _mirror_left_handed(imu_buf, thm_buf, tof_buf)
    imu_buf = _continue_quat(imu_buf, L)
    feat53 = _build_features_53(imu_buf, thm_buf, L)

    tof_t = torch.from_numpy(tof_buf).to(_DEVICE)
    len_t = torch.tensor([L], dtype=torch.long, device=_DEVICE)

    def run_family(name, dim, zero_thm=False):
        probs = np.zeros(18, dtype=np.float64)
        for mod, mean, scale in models[name]:
            arr = feat53[:, :, :dim].copy()
            arr[0, sl] = (arr[0, sl] - mean) / scale
            if zero_thm:
                arr[0, :, 39:44] = 0.0
            xt = torch.from_numpy(arr).to(_DEVICE)
            with torch.inference_mode():
                lg = mod(xt, len_t) if name == "imu_stu" else mod(xt, tof_t, len_t)
                probs += torch.softmax(lg[0], dim=-1).cpu().numpy()
        return probs / len(models[name])

    if is_imu_only:
        p_b = run_family("base", 44, zero_thm=True)
        p_w = run_family("world", 53, zero_thm=True)
        p_s = run_family("imu_stu", 53, zero_thm=True)
        probs = cfg["blank_w_base"] * p_b + cfg["blank_w_world"] * p_w + cfg["blank_w_stu"] * p_s
        probs[NON_TARGET_IDX] *= cfg["blank_non_target_mult"]
    else:
        p_b = run_family("base", 44, zero_thm=False)
        p_w = run_family("world", 53, zero_thm=False)
        probs = cfg["full_w_base"] * p_b + cfg["full_w_world"] * p_w
        probs[NON_TARGET_IDX] *= cfg["full_non_target_mult"]

    return GESTURE_NAMES[int(np.argmax(probs))]


if __name__ == "__main__":
    import kaggle_evaluation.cmi_inference_server as srv
    inference_server = srv.CMIInferenceServer(predict)
    if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
        inference_server.serve()
    else:
        comp_dirs = [
            Path("/kaggle/input/competitions/cmi-detect-behavior-with-sensor-data"),
            Path("/kaggle/input/cmi-detect-behavior-with-sensor-data"),
        ]
        comp_dir = next((d for d in comp_dirs if (d / "test.csv").exists()), None)
        if comp_dir is None:
            found_test = next(Path("/kaggle/input").rglob("test.csv"), None)
            if found_test is None:
                raise FileNotFoundError("Cannot locate test.csv under /kaggle/input")
            comp_dir = found_test.parent
        inference_server.run_local_gateway(
            data_paths=(
                str(comp_dir / "test.csv"),
                str(comp_dir / "test_demographics.csv"),
            )
        )
