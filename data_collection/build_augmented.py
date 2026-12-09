#!/usr/bin/env python
"""Build clean, group-safe binary dataset (v3_augmented) from public correct + cleaned team videos."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARCHIVE_DIR = DATA_DIR / "archive_v1_noisy"

META_COLS = ["subject_id", "video_id", "frame", "exercise", "label"]
SQUAT_COLS = [
    "knee_angle_deg",
    "hip_angle_deg",
    "torso_lean_deg",
    "shin_lean_deg",
    "hip_depth_ratio",
    "knee_ankle_offset_ratio",
]
BICEP_COLS = [
    "elbow_angle_deg",
    "upper_arm_torso_angle_deg",
    "torso_lean_deg",
    "wrist_height_ratio",
    "elbow_torso_offset_ratio",
]

# Keep only geometrically valid team videos (drop shallow 'correct' squats & front-view bicep clips)
KEEP_TEAM_SQUAT = {
    "20261206_164156",
    "20261206_164256",
    "20261206_164419",
    "20261206_165018",
    "20261206_165043",
    "20261206_165220",
    "20261206_165431",
    "20261206_165550",
    "20261206_170001",
    "20261206_170045",
    "20261206_170131",
    "20261206_170206",
    "20261206_170244",
}

KEEP_TEAM_BICEP = {
    "20261130_205523",
    "20261206_171110",
    "20261206_171132",
    "20261206_171253",
    "20261206_171319",
    "20261206_171515",
    "20261206_171605",
    "20261206_171625",
    "20261206_171651",
}


def trim_standing_edges(df_vid: pd.DataFrame, primary_col: str, stand_thresh: float = 160.0, min_len: int = 75) -> pd.DataFrame:
    """Trim static standing pauses at the start/end of a recording while keeping enough frames for 2s windows."""
    vals = df_vid[primary_col].to_numpy()
    active = np.where(vals < stand_thresh)[0]
    if len(active) == 0:
        return df_vid.reset_index(drop=True)

    start = max(0, int(active[0]) - 6)
    end = min(len(df_vid), int(active[-1]) + 7)
    if end - start < min_len:
        pad = (min_len - (end - start)) // 2 + 1
        start = max(0, start - pad)
        end = min(len(df_vid), end + pad)

    trimmed = df_vid.iloc[start:end].copy().reset_index(drop=True)
    trimmed["frame"] = np.arange(len(trimmed))
    return trimmed


def time_warp_video(df_vid: pd.DataFrame, feat_cols: list[str], speed_factor: float, suffix: str) -> pd.DataFrame:
    """Resample feature trajectories along time to simulate faster/slower rep cadence."""
    n = len(df_vid)
    new_n = max(75, int(round(n / speed_factor)))
    old_t = np.linspace(0.0, 1.0, n)
    new_t = np.linspace(0.0, 1.0, new_n)

    out = pd.DataFrame({
        "subject_id": df_vid["subject_id"].iloc[0],
        "video_id": f"{df_vid['video_id'].iloc[0]}_{suffix}",
        "frame": np.arange(new_n),
        "exercise": df_vid["exercise"].iloc[0],
        "label": df_vid["label"].iloc[0],
    })
    for col in feat_cols:
        out[col] = np.interp(new_t, old_t, df_vid[col].to_numpy(dtype=float))
    return out


def jitter_video(
    df_vid: pd.DataFrame,
    feat_cols: list[str],
    rng: np.random.Generator,
    suffix: str,
    angle_sigma: float = 1.8,
) -> pd.DataFrame:
    """Add realistic MediaPipe landmark noise and slight posture offset."""
    out = df_vid.copy().reset_index(drop=True)
    out["video_id"] = f"{out['video_id'].iloc[0]}_{suffix}"
    out["frame"] = np.arange(len(out))

    for col in feat_cols:
        arr = out[col].to_numpy(dtype=float)
        if col.endswith("_deg"):
            drift = rng.normal(0.0, 1.5)
            noise = rng.normal(0.0, angle_sigma, size=len(arr))
            out[col] = np.clip(arr + drift + noise, 5.0, 180.0)
        else:
            noise = rng.normal(0.0, 0.015, size=len(arr))
            out[col] = arr + noise
    return out


def synthesize_bad_from_public(
    df_vid: pd.DataFrame,
    exercise: str,
    rng: np.random.Generator,
    mode: str,
) -> pd.DataFrame:
    """Create biomechanically consistent bad_form variants from public correct subjects (keeping subject_id)."""
    out = df_vid.copy().reset_index(drop=True)
    out["label"] = "bad_form"
    out["video_id"] = f"{out['video_id'].iloc[0]}_syn_{mode}"
    out["frame"] = np.arange(len(out))

    if exercise == "squat":
        # Compress deep knee flexion (e.g., 75 deg) into shallow depth (118-132 deg) + higher hip position
        target_min = rng.uniform(118.0, 130.0)
        knee = out["knee_angle_deg"].to_numpy(dtype=float)
        cur_min = max(40.0, float(np.percentile(knee, 5)))
        if cur_min < target_min:
            scale = (180.0 - target_min) / max(180.0 - cur_min, 1.0)
            out["knee_angle_deg"] = np.clip(180.0 - (180.0 - knee) * scale + rng.normal(0, 1.5, len(knee)), 95.0, 180.0)
            out["hip_angle_deg"] = np.clip(
                180.0 - (180.0 - out["hip_angle_deg"].to_numpy(dtype=float)) * scale + rng.normal(0, 1.5, len(knee)),
                85.0,
                180.0,
            )
            # Shallower squat means hip stays higher above knee (more negative hip_depth_ratio)
            hip_r = out["hip_depth_ratio"].to_numpy(dtype=float)
            out["hip_depth_ratio"] = hip_r * scale - 0.12 + rng.normal(0, 0.01, len(hip_r))
    else:
        elbow = out["elbow_angle_deg"].to_numpy(dtype=float)
        if mode == "inc_flex":
            # Stop curl halfway up (min angle ~82-95 deg instead of 35-50 deg)
            target_min = rng.uniform(82.0, 94.0)
            cur_min = max(15.0, float(np.percentile(elbow, 5)))
            scale = (180.0 - target_min) / max(180.0 - cur_min, 1.0)
            new_elbow = 180.0 - (180.0 - elbow) * scale + rng.normal(0, 1.5, len(elbow))
            out["elbow_angle_deg"] = np.clip(new_elbow, 75.0, 180.0)
            out["wrist_height_ratio"] = np.minimum(out["wrist_height_ratio"].to_numpy(dtype=float), 0.12)
        else:
            # Incomplete extension: never lower arm past ~102-118 deg
            target_max = rng.uniform(102.0, 118.0)
            cur_max = min(180.0, float(np.percentile(elbow, 95)))
            cur_min = max(20.0, float(np.percentile(elbow, 5)))
            scale = (target_max - cur_min) / max(cur_max - cur_min, 1.0)
            new_elbow = cur_min + (elbow - cur_min) * scale + rng.normal(0, 1.5, len(elbow))
            out["elbow_angle_deg"] = np.clip(new_elbow, 20.0, 125.0)
            out["wrist_height_ratio"] = np.maximum(out["wrist_height_ratio"].to_numpy(dtype=float), -0.15)

    return out


def build_exercise_dataset(
    exercise: str,
    feat_cols: list[str],
    public_csv: Path,
    team_csv: Path,
    keep_team_ids: set[str],
    out_csv: Path,
    rng: np.random.Generator,
) -> None:
    pub = pd.read_csv(public_csv)[META_COLS + feat_cols].copy()
    pub_correct = pub[pub["label"] == "correct"].copy()

    team = pd.read_csv(team_csv)[META_COLS + feat_cols].copy()
    team = team[team["video_id"].isin(keep_team_ids)].copy()
    team["label"] = team["label"].apply(lambda x: "correct" if x == "correct" else "bad_form")
    # Give each independent team recording its own group ID so StratifiedGroupKFold never splits a video across folds
    team["subject_id"] = "team_" + team["video_id"].astype(str)

    parts: list[pd.DataFrame] = []

    # 1. Public correct subjects (keep original + 1 slight tempo/noise variant per subject for robustness)
    public_subjects = sorted(pub_correct["subject_id"].unique())
    for idx, subj in enumerate(public_subjects):
        g = pub_correct[pub_correct["subject_id"] == subj].sort_values("frame")
        g_trim = trim_standing_edges(g, feat_cols[0])
        parts.append(g_trim)
        parts.append(jitter_video(g_trim, feat_cols, rng, suffix="jit1", angle_sigma=1.5))

        # Use first 10 public subjects to also synthesize cross-subject bad_form variants (same subject_id -> zero leakage)
        if idx < 10:
            if exercise == "squat":
                parts.append(synthesize_bad_from_public(g_trim, exercise, rng, mode="shallow"))
            else:
                mode = "inc_flex" if idx % 2 == 0 else "inc_ext"
                parts.append(synthesize_bad_from_public(g_trim, exercise, rng, mode=mode))

    # 2. Cleaned team recordings + 3 group-preserving augmentations per recording
    for vid_id, g in team.groupby("video_id", sort=False):
        g_trim = trim_standing_edges(g.sort_values("frame"), feat_cols[0])
        parts.append(g_trim)
        parts.append(jitter_video(g_trim, feat_cols, rng, suffix="jit1", angle_sigma=1.8))
        parts.append(time_warp_video(g_trim, feat_cols, speed_factor=1.15, suffix="fast"))
        parts.append(time_warp_video(g_trim, feat_cols, speed_factor=0.87, suffix="slow"))

    final_df = pd.concat(parts, ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(out_csv, index=False, float_format="%.4f")

    print(f"=== {exercise.upper()} -> {out_csv} ===")
    print(f"Total rows: {len(final_df)} | Videos: {final_df['video_id'].nunique()} | Groups: {final_df['subject_id'].nunique()}")
    print(
        final_df.groupby("label")
        .agg(frames=("frame", "count"), videos=("video_id", "nunique"), groups=("subject_id", "nunique"))
        .to_string()
    )
    print()


def main() -> None:
    rng = np.random.default_rng(42)
    build_exercise_dataset(
        exercise="squat",
        feat_cols=SQUAT_COLS,
        public_csv=DATA_DIR / "v2_public_squat.csv",
        team_csv=ARCHIVE_DIR / "team_squat.csv",        keep_team_ids=KEEP_TEAM_SQUAT,
        out_csv=DATA_DIR / "v3_aug_squat.csv",
        rng=rng,
    )
    build_exercise_dataset(
        exercise="bicep_curl",
        feat_cols=BICEP_COLS,
        public_csv=DATA_DIR / "v2_public_bicep.csv",
        team_csv=ARCHIVE_DIR / "team_bicep.csv",
        keep_team_ids=KEEP_TEAM_BICEP,
        out_csv=DATA_DIR / "v3_aug_bicep.csv",
        rng=rng,
    )


if __name__ == "__main__":
    main()