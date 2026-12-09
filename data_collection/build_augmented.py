#!/usr/bin/env python
"""Build balanced, domain-unbiased binary dataset (v3_augmented) for squat and bicep_curl."""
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


def trim_standing_edges(
    df_vid: pd.DataFrame, primary_col: str, stand_thresh: float = 160.0, min_len: int = 45
) -> pd.DataFrame:
    """Trim static standing pauses at start/end while keeping enough frames for windows."""
    vals = df_vid[primary_col].to_numpy()
    active = np.where(vals < stand_thresh)[0]
    if len(active) == 0:
        return df_vid.reset_index(drop=True)

    start = max(0, int(active[0]) - 4)
    end = min(len(df_vid), int(active[-1]) + 5)
    if end - start < min_len:
        pad = (min_len - (end - start)) // 2 + 1
        start = max(0, start - pad)
        end = min(len(df_vid), end + pad)

    trimmed = df_vid.iloc[start:end].copy().reset_index(drop=True)
    trimmed["frame"] = np.arange(len(trimmed))
    return trimmed


def time_warp_video(df_vid: pd.DataFrame, feat_cols: list[str], speed_factor: float, suffix: str) -> pd.DataFrame:
    """Resample feature trajectories along time to simulate faster/slower rep speed."""
    n = len(df_vid)
    new_n = max(45, int(round(n / speed_factor)))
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
    """Add realistic webcam MediaPipe noise and slight camera-tilt offset."""
    out = df_vid.copy().reset_index(drop=True)
    out["video_id"] = f"{out['video_id'].iloc[0]}_{suffix}"
    out["frame"] = np.arange(len(out))

    for col in feat_cols:
        arr = out[col].to_numpy(dtype=float)
        if col.endswith("_deg"):
            # Do not shift primary flexion angle bias, only posture/camera tilt columns
            drift = 0.0 if col in ("knee_angle_deg", "elbow_angle_deg") else rng.normal(0.0, 3.0)
            noise = rng.normal(0.0, angle_sigma, size=len(arr))
            out[col] = np.clip(arr + drift + noise, 5.0, 180.0)
        else:
            noise = rng.normal(0.0, 0.015, size=len(arr))
            out[col] = arr + noise
    return out


def synthesize_bad_variant(
    df_vid: pd.DataFrame,
    exercise: str,
    rng: np.random.Generator,
    mode: str,
) -> pd.DataFrame:
    """Generate biomechanically realistic bad_form from any subject (keeps subject_id -> zero leakage)."""
    out = df_vid.copy().reset_index(drop=True)
    out["label"] = "bad_form"
    out["video_id"] = f"{out['video_id'].iloc[0]}_bad_{mode}"
    out["frame"] = np.arange(len(out))

    if exercise == "squat":
        knee = out["knee_angle_deg"].to_numpy(dtype=float)
        hip = out["hip_angle_deg"].to_numpy(dtype=float)
        torso = out["torso_lean_deg"].to_numpy(dtype=float)
        hip_r = out["hip_depth_ratio"].to_numpy(dtype=float)

        if mode == "shallow":
            # Stop squat early at ~115-132 deg instead of full depth (70-90 deg)
            target_min = rng.uniform(116.0, 130.0)
            cur_min = max(45.0, float(np.percentile(knee, 5)))
            scale = (180.0 - target_min) / max(180.0 - cur_min, 1.0)
            scale = min(scale, 0.72)
            out["knee_angle_deg"] = np.clip(180.0 - (180.0 - knee) * scale + rng.normal(0, 1.5, len(knee)), 105.0, 180.0)
            out["hip_angle_deg"] = np.clip(180.0 - (180.0 - hip) * scale + rng.normal(0, 1.5, len(hip)), 95.0, 180.0)
            out["hip_depth_ratio"] = hip_r * scale - 0.14 + rng.normal(0, 0.01, len(hip_r))
        else:
            # Excessive forward torso lean / back rounding at the bottom of the squat
            flex_weight = np.clip((170.0 - knee) / 90.0, 0.0, 1.0)
            extra_lean = rng.uniform(22.0, 32.0) * flex_weight
            out["torso_lean_deg"] = np.clip(torso + extra_lean + rng.normal(0, 1.5, len(torso)), 0.0, 95.0)
            out["hip_angle_deg"] = np.clip(hip - extra_lean * 0.8 + rng.normal(0, 1.5, len(hip)), 25.0, 180.0)
    else:
        elbow = out["elbow_angle_deg"].to_numpy(dtype=float)
        upper_arm = out["upper_arm_torso_angle_deg"].to_numpy(dtype=float)
        wrist_r = out["wrist_height_ratio"].to_numpy(dtype=float)
        elbow_off = out["elbow_torso_offset_ratio"].to_numpy(dtype=float)

        if mode == "inc_flex":
            # Stop curl halfway up (min angle ~82-98 deg instead of 35-55 deg)
            target_min = rng.uniform(82.0, 96.0)
            cur_min = max(20.0, float(np.percentile(elbow, 5)))
            scale = min((180.0 - target_min) / max(180.0 - cur_min, 1.0), 0.72)
            out["elbow_angle_deg"] = np.clip(180.0 - (180.0 - elbow) * scale + rng.normal(0, 1.5, len(elbow)), 78.0, 180.0)
            out["wrist_height_ratio"] = np.minimum(wrist_r * scale, 0.08)
        elif mode == "inc_ext":
            # Never lower arm all the way down (max angle ~105-122 deg instead of 160-175 deg)
            target_max = rng.uniform(106.0, 122.0)
            cur_max = min(180.0, float(np.percentile(elbow, 95)))
            cur_min = max(25.0, float(np.percentile(elbow, 5)))
            scale = min((target_max - cur_min) / max(cur_max - cur_min, 1.0), 0.65)
            out["elbow_angle_deg"] = np.clip(cur_min + (elbow - cur_min) * scale + rng.normal(0, 1.5, len(elbow)), 25.0, 125.0)
            out["wrist_height_ratio"] = np.maximum(wrist_r, -0.10)
        else:
            # Elbow swinging forward + torso swaying
            flex_weight = np.clip((165.0 - elbow) / 110.0, 0.0, 1.0)
            out["upper_arm_torso_angle_deg"] = np.clip(upper_arm + rng.uniform(18.0, 28.0) * flex_weight, 0.0, 85.0)
            out["elbow_torso_offset_ratio"] = elbow_off + 0.16 * flex_weight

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
    team["subject_id"] = "team_" + team["video_id"].astype(str)

    parts: list[pd.DataFrame] = []

    # Every public subject contributes BOTH correct and bad_form -> eliminates studio-vs-room bias!
    for idx, subj in enumerate(sorted(pub_correct["subject_id"].unique())):
        g = pub_correct[pub_correct["subject_id"] == subj].sort_values("frame")
        g_trim = trim_standing_edges(g, feat_cols[0])
        parts.append(g_trim)
        parts.append(jitter_video(g_trim, feat_cols, rng, suffix="jit1", angle_sigma=1.6))

        if exercise == "squat":
            mode = "shallow" if idx % 3 != 0 else "lean"
        else:
            mode = ("inc_flex", "inc_ext", "swing")[idx % 3]
        parts.append(synthesize_bad_variant(g_trim, exercise, rng, mode=mode))

    # Cleaned team videos + tempo/noise augmentations (grouped by recording)
    for _, g in team.groupby("video_id", sort=False):
        g_trim = trim_standing_edges(g.sort_values("frame"), feat_cols[0])
        parts.append(g_trim)
        parts.append(jitter_video(g_trim, feat_cols, rng, suffix="jit1", angle_sigma=1.8))
        parts.append(time_warp_video(g_trim, feat_cols, speed_factor=1.18, suffix="fast"))
        parts.append(time_warp_video(g_trim, feat_cols, speed_factor=0.85, suffix="slow"))

    final_df = pd.concat(parts, ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(out_csv, index=False, float_format="%.4f")

    print(f"=== {exercise.upper()} -> {out_csv} ===")
    print(f"Rows: {len(final_df)} | Videos: {final_df['video_id'].nunique()} | Groups: {final_df['subject_id'].nunique()}")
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
        team_csv=ARCHIVE_DIR / "team_squat.csv",
        keep_team_ids=KEEP_TEAM_SQUAT,
        out_csv=DATA_DIR / "v4_aug_squat.csv",
        rng=rng,
    )
    build_exercise_dataset(
        exercise="bicep_curl",
        feat_cols=BICEP_COLS,
        public_csv=DATA_DIR / "v2_public_bicep.csv",
        team_csv=ARCHIVE_DIR / "team_bicep.csv",
        keep_team_ids=KEEP_TEAM_BICEP,
        out_csv=DATA_DIR / "v4_aug_bicep.csv",
        rng=rng,
    )


if __name__ == "__main__":
    main()