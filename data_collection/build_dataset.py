#!/usr/bin/env python
"""Batch-process raw exercise videos into a single labeled feature CSV.

Supports both folder layouts automatically:
  1. Team layout:   raw_videos/<exercise>/<label>/<subject_id>_<video_name>.mp4
  2. Public layout: <raw_dir>/<exercise>/<good|bad>/<front|side|diagonal>/subject_001_...mp4

Example:
    python scripts/build_dataset.py --raw-dir "Dataset Exercise-wise" --out data/public_side_v2.csv
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from preprocessing.feature_engineering import (  # noqa: E402
    FEATURES_BY_EXERCISE,
    UnusableFrame,
    extract_features,
    named_landmarks,
)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
VIEW_FOLDERS = {"front", "side", "diagonal"}
LABEL_MAP = {"good": "correct", "bad": "bad_form"}

TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", default="raw_videos", help="Root video folder")
    p.add_argument("--out", default="data/public_side_v2.csv", help="Output CSV path")
    p.add_argument(
        "--view",
        default="side",
        help="Camera viewpoint subfolder to keep when view folders exist (default: side, or 'all')",
    )
    p.add_argument("--min-vis", type=float, default=0.5, help="Minimum joint visibility passed to extract_features")
    return p.parse_args()


def get_pose_task_asset() -> Path:
    """Locate or download the MediaPipe Tasks PoseLandmarker asset."""
    existing = list(ROOT_DIR.rglob("pose_landmarker*.task"))
    if existing:
        return existing[0]

    target_dir = ROOT_DIR / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / "pose_landmarker_lite.task"
    if not target_path.exists():
        print("Downloading pose_landmarker_lite.task...")
        urllib.request.urlretrieve(TASK_MODEL_URL, target_path)
    return target_path


def create_pose_detector(min_conf: float = 0.5):
    """Initialize MediaPipe Pose (supports both Tasks API and legacy Solutions API)."""
    if hasattr(mp, "solutions"):
        detector = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        return ("solutions", detector)

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    task_path = get_pose_task_asset()
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=min_conf,
        min_pose_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    detector = mp_vision.PoseLandmarker.create_from_options(options)
    return ("tasks", detector)


def detect_landmarks(pose_bundle, rgb_frame):
    """Return 33 pose landmarks or None."""
    api_type, detector = pose_bundle
    if api_type == "solutions":
        results = detector.process(rgb_frame)
        return results.pose_landmarks.landmark if results.pose_landmarks else None

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = detector.detect(mp_image)
    return results.pose_landmarks[0] if results.pose_landmarks else None


def parse_subject_id(video_stem: str) -> str:
    """Extract 'subject_001' for public dataset files or prefix before '_' for team files."""
    match = re.search(r"(subject_\d+)", video_stem, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return video_stem.split("_")[0] if "_" in video_stem else "P01"


def resolve_video_meta(rel_parts: tuple[str, ...], target_view: str) -> tuple[str, str] | None:
    """Return (exercise, normalized_label) or None if video should be skipped."""
    lower_parts = [p.lower() for p in rel_parts[:-1]]  # folder parts only
    if len(lower_parts) < 2:
        return None

    exercise_idx = next((i for i, p in enumerate(lower_parts) if p in FEATURES_BY_EXERCISE), None)
    if exercise_idx is None or exercise_idx + 1 >= len(lower_parts):
        return None

    exercise = lower_parts[exercise_idx]
    raw_label = lower_parts[exercise_idx + 1]

    # Filter by camera viewpoint only if a view folder (front/side/diagonal) is present
    present_views = [p for p in lower_parts[exercise_idx + 2 :] if p in VIEW_FOLDERS]
    if present_views and target_view.lower() != "all":
        if target_view.lower() not in present_views:
            return None

    label = LABEL_MAP.get(raw_label, raw_label)
    return exercise, label


def process_video(
    video_path: Path,
    subject_id: str,
    video_id: str,
    exercise: str,
    label: str,
    pose_bundle,
    min_vis: float,
) -> tuple[list[dict], int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[warn] Could not open {video_path}, skipping.")
        return [], 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    rows: list[dict] = []
    frame_idx = 0
    skipped = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        raw_landmarks = detect_landmarks(pose_bundle, rgb)

        if raw_landmarks:
            landmarks = named_landmarks(raw_landmarks)
            try:
                side, quality, feats = extract_features(
                    landmarks,
                    width,
                    height,
                    side="auto",
                    min_visibility=min_vis,
                    exercise=exercise,
                )
                rows.append({
                    "subject_id": subject_id,
                    "video_id": video_id,
                    "frame": frame_idx,
                    "time_ms": round((frame_idx / fps) * 1000.0, 2),
                    "min_visibility": round(float(quality), 4),
                    "side": side,
                    "exercise": exercise,
                    "label": label,
                    **feats,
                })
            except UnusableFrame:
                skipped += 1
        else:
            skipped += 1

        frame_idx += 1

    cap.release()
    return rows, skipped


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_dir)
    if not raw_root.exists():
        raise SystemExit(f"Input directory not found: {raw_root}")

    videos = sorted(p for p in raw_root.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f"No video files found under {raw_root}")

    pose_bundle = create_pose_detector(min_conf=0.5)
    all_rows: list[dict] = []
    total_skipped = 0

    try:
        for vid_path in videos:
            rel = vid_path.relative_to(raw_root)
            meta = resolve_video_meta(rel.parts, args.view)
            if meta is None:
                continue

            exercise, label = meta
            video_id = vid_path.stem
            subject_id = parse_subject_id(video_id)

            vid_rows, skipped = process_video(
                video_path=vid_path,
                subject_id=subject_id,
                video_id=video_id,
                exercise=exercise,
                label=label,
                pose_bundle=pose_bundle,
                min_vis=args.min_vis,
            )
            all_rows.extend(vid_rows)
            total_skipped += skipped
            print(
                f"[ok] {vid_path.name:34s} | subj={subject_id} | {exercise}/{label} "
                f"-> kept {len(vid_rows)} frames (skipped {skipped})"
            )
    finally:
        _, detector = pose_bundle
        if hasattr(detector, "close"):
            detector.close()

    if not all_rows:
        raise SystemExit("No valid frames extracted from any video.")

    df = pd.DataFrame(all_rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, float_format="%.4f")

    print(
        f"\nSaved {len(df)} rows (skipped {total_skipped} unusable frames) "
        f"from {df['video_id'].nunique()} videos, {df['subject_id'].nunique()} subjects -> {out_path}"
    )
    print("\nClass breakdown:")
    print(df.groupby(["exercise", "label"]).agg(frames=("frame", "count"), subjects=("subject_id", "nunique")).to_string())


if __name__ == "__main__":
    main()