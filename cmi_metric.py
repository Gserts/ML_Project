"""Official CMI hierarchical F1.

Score = 0.5 * binary F1 (8 target gestures vs the rest)
      + 0.5 * macro F1 (those 8 gestures plus one collapsed non-target).
"""

import numpy as np
from sklearn.metrics import f1_score

TARGET_GESTURES = [
    "Above ear - pull hair",
    "Cheek - pinch skin",
    "Eyebrow - pull hair",
    "Eyelash - pull hair",
    "Forehead - pull hairline",
    "Forehead - scratch",
    "Neck - pinch skin",
    "Neck - scratch",
]
NON_TARGET_GESTURES = [
    "Write name on leg",
    "Wave hello",
    "Glasses on/off",
    "Text on phone",
    "Write name in air",
    "Feel around in tray and pull out an object",
    "Scratch knee/leg skin",
    "Pull air toward your face",
    "Drink from bottle/cup",
    "Pinch knee/leg skin",
]
GESTURES = TARGET_GESTURES + NON_TARGET_GESTURES
GESTURE_TO_INDEX = {name: i for i, name in enumerate(GESTURES)}
N_CLASSES = len(GESTURES)
TARGET_INDEX = set(range(len(TARGET_GESTURES)))


def hierarchical_f1(y_true, y_pred):
    """y_true and y_pred are gesture name arrays."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    unknown = set(np.unique(y_pred)) - set(GESTURES)
    if unknown:
        raise ValueError(f"prediction outside the 18 gestures: {sorted(unknown)}")
    true_bin = np.isin(y_true, TARGET_GESTURES)
    pred_bin = np.isin(y_pred, TARGET_GESTURES)
    binary = f1_score(true_bin, pred_bin, pos_label=True, average="binary", zero_division=0)
    true_mc = np.where(true_bin, y_true, "non_target")
    pred_mc = np.where(pred_bin, y_pred, "non_target")
    macro = f1_score(true_mc, pred_mc, average="macro", zero_division=0)
    return {
        "binary_f1": float(binary),
        "macro_f1": float(macro),
        "score": float(0.5 * binary + 0.5 * macro),
    }


def indices_to_names(indices):
    idx = np.asarray(indices, dtype=np.int64)
    return np.asarray(GESTURES, dtype=object)[idx]
