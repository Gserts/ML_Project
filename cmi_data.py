"""Sequence cache and the locked subject split for CMI.

Necessary handling, shared by every run. These are the failure modes in the
public scripts, not model choices:

- predict one gesture per sequence
- keep all 81 subjects; do not drop the two "upside down" subjects
- subject-disjoint split. Their 5-fold group split is the splitter; fold 0 is
  the test fold and is scored once, fold 1 only selects the checkpoint
- tail-align to 100 steps. The gesture is at the end of the sequence
- a zero quaternion is missing, not the identity rotation
- ToF -1 means no return. The sensors run uses one mean per sensor
- behavior, orientation, and sequence_type are not inputs
- the channel scaler is fit on training subjects only, after that run's features
"""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from cmi_metric import GESTURE_TO_INDEX, GESTURES, N_CLASSES, TARGET_INDEX

ROOT = Path(r"C:\Users\qiu\Downloads\8403")
ZIP_PATH = ROOT / "cmi-detect-behavior-with-sensor-data.zip"
CACHE_DIR = ROOT / "cmi_cache"
CACHE_NPZ = CACHE_DIR / "sequences.npz"
SPLIT_PATH = CACHE_DIR / "split.json"
AUDIT_PATH = CACHE_DIR / "audit.json"

PAD_LEN = 100
GRAVITY = np.array([0.0, 0.0, 9.81], dtype=np.float64)
N_TOF = 5
N_FOLDS = 5
SPLIT_SEED = 42

IMU_COLS = ["acc_x", "acc_y", "acc_z", "rot_w", "rot_x", "rot_y", "rot_z"]
THM_COLS = [f"thm_{i}" for i in range(1, 6)]
TOF_COLS = [f"tof_{s}_v{p}" for s in range(1, 6) for p in range(64)]
META_COLS = ["sequence_id", "sequence_counter", "subject", "gesture", "sequence_type"]


def _tof_mean(pixels):
    """Per-sensor mean. -1 is no return, not a distance. One number per sensor, not a stat stack."""
    x = pixels.astype(np.float32, copy=False).reshape(-1, N_TOF, 64)
    x = np.where(x < 0, np.nan, x)
    count = np.sum(~np.isnan(x), axis=2).astype(np.float32)
    mean = np.nansum(x, axis=2) / np.maximum(count, 1.0)
    mean[count == 0] = np.nan
    return mean.astype(np.float32)


def _fill_time(values):
    """Forward-fill, then back-fill, then remaining gaps become 0. values is (T, C)."""
    out = np.array(values, dtype=np.float32, copy=True)
    if not np.isnan(out).any():
        return out
    t_index = np.arange(out.shape[0], dtype=np.int32)[:, None]
    idx = np.where(np.isnan(out), 0, t_index)
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = np.take_along_axis(out, idx, axis=0)
    rev = out[::-1]
    idx = np.where(np.isnan(rev), 0, t_index)
    np.maximum.accumulate(idx, axis=0, out=idx)
    rev = np.take_along_axis(rev, idx, axis=0)
    out = rev[::-1]
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def _pad_tail(values):
    length = min(values.shape[0], PAD_LEN)
    out = np.zeros((PAD_LEN, values.shape[1]), dtype=np.float32)
    if values.shape[0] >= PAD_LEN:
        out[:] = values[-PAD_LEN:]
    else:
        out[-values.shape[0] :] = values
    return out, length


def _real_mask(lengths):
    positions = np.arange(PAD_LEN)[None, :]
    return positions >= (PAD_LEN - lengths.astype(np.int64)[:, None])


def remove_gravity(acc, quat_xyzw, valid):
    """acc (N, T, 3), quat xyzw (N, T, 4). Invalid quaternions keep the raw acceleration."""
    out = np.array(acc, dtype=np.float32, copy=True)
    quat = np.asarray(quat_xyzw, dtype=np.float64)
    norms = np.linalg.norm(quat, axis=-1)
    ok = valid & (norms > 1e-6)
    if not np.any(ok):
        return out
    unit = quat[ok] / norms[ok, None]
    gravity = R.from_quat(unit).apply(GRAVITY, inverse=True).astype(np.float32)
    out[ok] = out[ok] - gravity
    return out


def build_cache():
    if CACHE_NPZ.exists() and SPLIT_PATH.exists():
        cached = np.load(CACHE_NPZ, allow_pickle=False)
        current = int(cached["tof"].shape[-1]) == N_TOF
        cached.close()
        if current:
            return
        CACHE_NPZ.unlink()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    usecols = META_COLS + IMU_COLS + THM_COLS + TOF_COLS
    store = {}
    n_rows = 0
    with zipfile.ZipFile(ZIP_PATH) as archive:
        demo = pd.read_csv(archive.open("train_demographics.csv"))
        handed = dict(zip(demo["subject"], demo["handedness"].astype(int)))
        with archive.open("train.csv") as handle:
            reader = pd.read_csv(handle, usecols=usecols, chunksize=40_000)
            for chunk_i, chunk in enumerate(reader, start=1):
                n_rows += len(chunk)
                print(f"cache chunk {chunk_i} rows {n_rows}", flush=True)
                imu = chunk[IMU_COLS].to_numpy(np.float32)
                np.nan_to_num(imu, copy=False, nan=0.0)
                thm = chunk[THM_COLS].to_numpy(np.float32)
                tof = _tof_mean(chunk[TOF_COLS].to_numpy(np.float32))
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
                        row0 = chunk.iloc[int(idx[0])]
                        rec = {
                            "imu": [],
                            "thm": [],
                            "tof": [],
                            "counter": [],
                            "subject": str(row0["subject"]),
                            "gesture": str(row0["gesture"]),
                            "sequence_type": str(row0["sequence_type"]),
                        }
                        store[sid] = rec
                    rec["imu"].append(imu[idx])
                    rec["thm"].append(thm[idx])
                    rec["tof"].append(tof[idx])
                    rec["counter"].append(counters[idx])

    if len(store) != 8151 or n_rows != 574945:
        raise RuntimeError(f"unexpected train size: sequences {len(store)} rows {n_rows}")

    sequence_ids = sorted(store)
    imu_out = np.zeros((len(sequence_ids), PAD_LEN, 7), dtype=np.float32)
    thm_out = np.zeros((len(sequence_ids), PAD_LEN, 5), dtype=np.float32)
    tof_out = np.zeros((len(sequence_ids), PAD_LEN, N_TOF), dtype=np.float32)
    lengths = np.zeros(len(sequence_ids), dtype=np.int32)
    gestures = []
    subjects = []
    types = []
    hands = []
    for i, sid in enumerate(sequence_ids):
        rec = store[sid]
        counter = np.concatenate(rec["counter"])
        order = np.argsort(counter, kind="mergesort")
        if not np.array_equal(counter[order], np.arange(len(counter), dtype=np.int32)):
            raise RuntimeError(f"{sid} sequence_counter is not 0..T-1")
        imu = np.concatenate(rec["imu"], axis=0)[order]
        thm = _fill_time(np.concatenate(rec["thm"], axis=0)[order])
        tof = _fill_time(np.concatenate(rec["tof"], axis=0)[order])
        imu_pad, length = _pad_tail(imu)
        thm_pad, _ = _pad_tail(thm)
        tof_pad, _ = _pad_tail(tof)
        imu_out[i] = imu_pad
        thm_out[i] = thm_pad
        tof_out[i] = tof_pad
        lengths[i] = length
        if rec["gesture"] not in GESTURE_TO_INDEX:
            raise RuntimeError(f"unknown gesture {rec['gesture']}")
        gestures.append(GESTURE_TO_INDEX[rec["gesture"]])
        subjects.append(rec["subject"])
        types.append(rec["sequence_type"])
        if rec["subject"] not in handed:
            raise RuntimeError(f"subject {rec['subject']} missing from demographics")
        hands.append(int(handed[rec["subject"]]))

    gestures = np.asarray(gestures, dtype=np.int64)
    subjects = np.asarray(subjects)
    types = np.asarray(types)
    hands = np.asarray(hands, dtype=np.int64)
    np.savez_compressed(
        CACHE_NPZ,
        imu=imu_out,
        thm=thm_out,
        tof=tof_out,
        lengths=lengths,
        gesture=gestures,
        subject=subjects,
        sequence_type=types,
        handedness=hands,
        sequence_id=np.asarray(sequence_ids),
    )
    _write_split(np.asarray(sequence_ids), subjects, types, gestures, hands, lengths)
    print(f"cached {len(sequence_ids)} sequences -> {CACHE_NPZ}", flush=True)


def _write_split(sequence_ids, subjects, types, gestures, hands, lengths):
    if SPLIT_PATH.exists():
        return
    dummy = np.zeros(len(sequence_ids))
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    folds = [test_idx for _train_idx, test_idx in splitter.split(dummy, types, subjects)]
    test_idx = np.sort(folds[0])
    val_idx = np.sort(folds[1])
    train_idx = np.sort(np.concatenate(folds[2:]))
    groups = {
        "train": set(subjects[train_idx]),
        "val": set(subjects[val_idx]),
        "test": set(subjects[test_idx]),
    }
    if groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"]:
        raise RuntimeError("subject overlap across splits")
    ids = {
        "train": set(sequence_ids[train_idx]),
        "val": set(sequence_ids[val_idx]),
        "test": set(sequence_ids[test_idx]),
    }
    if ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]:
        raise RuntimeError("sequence overlap across splits")
    if len(ids["train"]) + len(ids["val"]) + len(ids["test"]) != len(sequence_ids):
        raise RuntimeError("split does not cover every sequence")
    payload = {
        "splitter": "StratifiedGroupKFold",
        "n_splits": N_FOLDS,
        "seed": SPLIT_SEED,
        "stratify": "sequence_type",
        "group": "subject",
        "test_fold": 0,
        "val_fold": 1,
        "pad_len": PAD_LEN,
        "train_sequences": sequence_ids[train_idx].tolist(),
        "val_sequences": sequence_ids[val_idx].tolist(),
        "test_sequences": sequence_ids[test_idx].tolist(),
    }
    SPLIT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_audit(payload, sequence_ids, subjects, types, gestures, hands, lengths)


def _write_audit(payload, sequence_ids, subjects, types, gestures, hands, lengths):
    id_to_i = {sid: i for i, sid in enumerate(sequence_ids)}
    audit = {"folds": {}, "imu_only_subjects_in_train_file": ["SUBJ_011323", "SUBJ_053217"]}
    for name in ("train", "val", "test"):
        idx = np.array([id_to_i[sid] for sid in payload[f"{name}_sequences"]])
        gest, counts = np.unique(gestures[idx], return_counts=True)
        audit["folds"][name] = {
            "sequences": int(len(idx)),
            "subjects": int(len(set(subjects[idx]))),
            "target_sequences": int(np.isin(gestures[idx], list(TARGET_INDEX)).sum()),
            "length_min": int(lengths[idx].min()),
            "length_max": int(lengths[idx].max()),
            "left_handed_sequences": int((hands[idx] == 0).sum()),
            "subjects_list": sorted(set(subjects[idx])),
            "gesture_counts": {GESTURES[int(g)]: int(c) for g, c in zip(gest, counts)},
        }
    for sid in audit["imu_only_subjects_in_train_file"]:
        where = [name for name in ("train", "val", "test") if sid in audit["folds"][name]["subjects_list"]]
        audit.setdefault("imu_only_subject_fold", {})[sid] = where[0] if where else "absent"
    # sequence_type balance, not a model feature
    for name in ("train", "val", "test"):
        idx = np.array([id_to_i[sid] for sid in payload[f"{name}_sequences"]])
        values, counts = np.unique(types[idx], return_counts=True)
        audit["folds"][name]["sequence_type"] = {str(v): int(c) for v, c in zip(values, counts)}
    AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")


def load_cache():
    build_cache()
    cached = np.load(CACHE_NPZ, allow_pickle=False)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    sequence_ids = cached["sequence_id"].astype(str)
    id_to_i = {sid: i for i, sid in enumerate(sequence_ids)}
    index = {}
    for name in ("train", "val", "test"):
        index[name] = np.array([id_to_i[sid] for sid in split[f"{name}_sequences"]], dtype=np.int64)
    covered = set(sequence_ids[index["train"]]) | set(sequence_ids[index["val"]]) | set(sequence_ids[index["test"]])
    if covered != set(sequence_ids):
        raise RuntimeError("locked split does not match the cache")
    return cached, index


def _real_slice(length):
    return slice(PAD_LEN - int(length), PAD_LEN)


def _features_for_index(cached, index, gravity, sensors):
    frame = np.array(cached["imu"][index], dtype=np.float32, copy=True)
    lengths = cached["lengths"][index].astype(np.int64)
    if gravity:
        # Columns are acc_x, acc_y, acc_z, rot_w, rot_x, rot_y, rot_z. scipy wants xyzw.
        quat = frame[:, :, [4, 5, 6, 3]]
        frame[:, :, :3] = remove_gravity(frame[:, :, :3], quat, _real_mask(lengths))
    columns = [frame]
    if sensors:
        columns.append(np.array(cached["thm"][index], dtype=np.float32, copy=True))
        columns.append(np.array(cached["tof"][index], dtype=np.float32, copy=True))
    return np.concatenate(columns, axis=-1), lengths


def _fit_scaler(features, lengths):
    parts = [features[i, _real_slice(lengths[i])] for i in range(len(lengths))]
    scaler = StandardScaler()
    scaler.fit(np.concatenate(parts, axis=0))
    return scaler


def _apply_scaler(features, lengths, scaler):
    out = np.zeros_like(features)
    mean = scaler.mean_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)
    scale = np.where(scale == 0, 1.0, scale)
    for i in range(len(lengths)):
        sl = _real_slice(lengths[i])
        out[i, sl] = (features[i, sl] - mean) / scale
    return out


def materialize(gravity=False, sensors=False, blank_sensors=False):
    """Return scaled train/val/test arrays for one ablation setting."""
    cached, index = load_cache()
    made = {}
    lengths = {}
    for name in ("train", "val", "test"):
        raw, length = _features_for_index(cached, index[name], gravity=gravity, sensors=sensors)
        made[name] = raw
        lengths[name] = length
    scaler = _fit_scaler(made["train"], lengths["train"])
    scaled = {name: _apply_scaler(made[name], lengths[name], scaler) for name in made}
    y = {name: cached["gesture"][index[name]].astype(np.int64) for name in index}
    blank = None
    if blank_sensors:
        if not sensors:
            raise RuntimeError("blank_sensors requires the sensor channels")
        raw = made["test"].copy()
        raw[:, :, 7:] = 0
        blank = _apply_scaler(raw, lengths["test"], scaler)
    return {
        "x": scaled,
        "y": y,
        "lengths": lengths,
        "n_channels": int(scaled["train"].shape[-1]),
        "x_test_blank": blank,
    }


if __name__ == "__main__":
    build_cache()
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    brief = {"imu_only_subject_fold": audit["imu_only_subject_fold"], "folds": {}}
    for name, fold in audit["folds"].items():
        brief["folds"][name] = {key: value for key, value in fold.items() if key not in ("gesture_counts", "subjects_list")}
    print(json.dumps(brief, indent=2))
