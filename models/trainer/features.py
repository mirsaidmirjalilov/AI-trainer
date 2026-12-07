"""Turn per-frame pose features (joint angles etc.) into per-window or per-rep samples.

Input CSV schema (one row per video frame):
    subject_id, video_id, frame, exercise, label, [rep_id], <numeric feature columns...>

Every numeric column that is not a meta column is treated as a per-frame feature
(e.g. angle_knee_l, angle_hip_r, knee_ankle_ratio).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

META_COLS = {
    "subject_id", "video_id", "frame", "exercise", "label",
    "time_ms", "min_visibility", "side", "time_source",
}
REQUIRED_COLS = {"subject_id", "video_id", "frame", "label"}
STAT_NAMES = ("mean", "std", "min", "max", "range", "vel_mean_abs", "vel_max_abs")


@dataclass
class Samples:
    X: pd.DataFrame          # one row per window / rep
    y: np.ndarray            # string labels
    groups: np.ndarray       # subject_id -> used for GroupKFold (no person leaks across folds)
    video: np.ndarray


def check_schema(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")


def select_feature_columns(df: pd.DataFrame, include: str | None = None,
                           exclude: str | None = None) -> list[str]:
    cols = [c for c in df.columns
            if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]
    if include:
        cols = [c for c in cols if re.search(include, c)]
    if exclude:
        cols = [c for c in cols if not re.search(exclude, c)]
    if not cols:
        raise ValueError("No feature columns selected - check --features / --exclude regex.")
    return cols


def window_stats(arr: np.ndarray, fps: float) -> np.ndarray:
    """(T, F) frames -> (F * len(STAT_NAMES),) feature vector. Same function is used live."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    mean, std = arr.mean(0), arr.std(0)
    mn, mx = arr.min(0), arr.max(0)
    if len(arr) > 1:
        vel = np.abs(np.diff(arr, axis=0)) * fps          # degrees (or units) per second
        vel_mean, vel_max = vel.mean(0), vel.max(0)
    else:
        vel_mean = vel_max = np.zeros(arr.shape[1])
    return np.concatenate([mean, std, mn, mx, mx - mn, vel_mean, vel_max])


def stat_feature_names(cols: list[str]) -> list[str]:
    return [f"{c}__{s}" for s in STAT_NAMES for c in cols]


def _clean(g: pd.DataFrame, cols: list[str]) -> np.ndarray:
    # MediaPipe drops frames sometimes -> interpolate inside one video only
    return g[cols].interpolate(limit_direction="both").to_numpy(dtype=float)


def build_windows(df: pd.DataFrame, cols: list[str], fps: float, window_s: float,
                  stride_s: float, min_purity: float = 0.8) -> Samples:
    w = max(2, int(round(window_s * fps)))
    s = max(1, int(round(stride_s * fps)))
    feats, ys, gs, vs = [], [], [], []
    for (subj, vid), g in df.groupby(["subject_id", "video_id"], sort=False):
        g = g.sort_values("frame")
        arr = _clean(g, cols)
        if np.isnan(arr).any():            # a whole column missing for this video
            continue
        labels = g["label"].astype(str).to_numpy()
        for start in range(0, len(g) - w + 1, s):
            lab, cnt = Counter(labels[start:start + w]).most_common(1)[0]
            if cnt / w < min_purity:       # window straddles two labels -> ambiguous, skip
                continue
            feats.append(window_stats(arr[start:start + w], fps))
            ys.append(lab); gs.append(subj); vs.append(vid)
    if not feats:
        raise ValueError("No windows built - videos shorter than the window? Check --fps/--window.")
    X = pd.DataFrame(np.vstack(feats), columns=stat_feature_names(cols))
    return Samples(X, np.array(ys), np.array(gs), np.array(vs))


def build_reps(df: pd.DataFrame, cols: list[str], fps: float) -> Samples:
    if "rep_id" not in df.columns:
        raise ValueError("--unit rep needs a rep_id column (use -1/empty for frames between reps).")
    feats, ys, gs, vs = [], [], [], []
    d = df[df["rep_id"].notna() & (df["rep_id"] >= 0)]
    for (subj, vid, _rep), g in d.groupby(["subject_id", "video_id", "rep_id"], sort=False):
        g = g.sort_values("frame")
        arr = _clean(g, cols)
        if len(g) < 2 or np.isnan(arr).any():
            continue
        feats.append(window_stats(arr, fps))
        ys.append(Counter(g["label"].astype(str)).most_common(1)[0][0])
        gs.append(subj); vs.append(vid)
    if not feats:
        raise ValueError("No reps built - check rep_id values.")
    X = pd.DataFrame(np.vstack(feats), columns=stat_feature_names(cols))
    return Samples(X, np.array(ys), np.array(gs), np.array(vs))
