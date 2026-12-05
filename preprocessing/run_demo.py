"""Download the open squat clip (or use a local video) and prepare its frame features."""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen

from .feature_engineering import FEATURES_BY_EXERCISE, named_landmarks
from .prepare_dataset import prepare
from .output_files import publish_outputs


ROOT = Path(__file__).resolve().parent
VIDEO_URL = ("https://upload.wikimedia.org/wikipedia/commons/5/5c/"
             "Squat_-_exercise_demonstration_video.webm")


def sample_video():
    dest = ROOT / "downloads" / "fitnessscape_squat.webm"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(exist_ok=True)
    request = Request(VIDEO_URL, headers={"User-Agent": "IUT-AI-Trainer/1.0 (educational demo)"})
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with urlopen(request, timeout=60) as response, tmp_path.open("wb") as output:
            shutil.copyfileobj(response, output)
            expected = response.headers.get("Content-Length")
            if expected is not None and output.tell() != int(expected):
                raise OSError("Incomplete video download. Run again to retry.")
        with tmp_path.open("rb") as check:
            if check.read(4) != bytes.fromhex("1a45dfa3"):
                raise OSError("Download did not return WebM video.")
        tmp_path.replace(dest)
    finally:
        tmp_path.unlink(missing_ok=True)
    return dest


def frame_time(decoder_ms, frame, fps, previous_ms):
    """Prefer the decoded position; if it stalls, advance by one nominal frame."""
    if math.isfinite(decoder_ms) and decoder_ms >= 0 and (previous_ms is None or decoder_ms > previous_ms):
        return decoder_ms, "decoder"
    if math.isfinite(fps) and fps > 0:
        step = 1000 / fps
        return (frame * step if previous_ms is None else previous_ms + step), "fps_estimate"
    return None, "unavailable"


def extract_video(video, target, video_id, subject_id, exercise="squat", side="auto"):
    import cv2
    import mediapipe as mp

    capture = cv2.VideoCapture(str(video))
    tmp = None
    try:
        if not capture.isOpened():
            raise OSError(f"OpenCV cannot open {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        total = 0
        previous_ms = None
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as f:
            tmp = Path(f.name)
            with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                        smooth_landmarks=True) as pose:
                while True:
                    ok, bgr = capture.read()
                    if not ok:
                        break
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    result = pose.process(rgb)
                    points = result.pose_landmarks.landmark if result.pose_landmarks else []
                    height, width = rgb.shape[:2]
                    time_ms, source = frame_time(capture.get(cv2.CAP_PROP_POS_MSEC), total, fps, previous_ms)
                    if time_ms is not None:
                        previous_ms = time_ms
                    row = dict(video_id=video_id, subject_id=subject_id, frame=total,
                               exercise=exercise, active_side=side,
                               time_ms=time_ms, time_source=source,
                               width=width, height=height, label="", landmarks=named_landmarks(points))
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                    total += 1
        if not total:
            raise OSError("Video produced zero decoded frames.")
        tmp.replace(target)
    finally:
        capture.release()
        if tmp:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path, help="local video; defaults to FitnessScape demo")
    parser.add_argument("--video-id", help="stable, unique identifier; default is video filename stem")
    parser.add_argument("--subject-id", default="", help="use a pseudonymous ID for team recordings")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--side", choices=("auto", "left", "right"), default="auto")
    parser.add_argument("--exercise", choices=FEATURES_BY_EXERCISE, default="squat")
    opts = parser.parse_args()
    if opts.exercise == "bicep_curl" and opts.video is None:
        parser.error("Supply the curl video as a positional argument.")
    video = opts.video or sample_video()
    out = opts.out or ROOT / "output" / video.stem
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp)
        raw = staged / "landmarks.jsonl"
        extract_video(video, raw, opts.video_id or video.stem, opts.subject_id, opts.exercise, opts.side)
        counts = prepare([raw], staged, opts.side, exercise=opts.exercise)
        publish_outputs(staged, out, ("landmarks.jsonl", "features.csv", "rejected_frames.csv"))
    print(f"Kept {counts['kept']} frames. Rejected {counts['rejected']}.")
    print(f"Features: {out / 'features.csv'}")
    if not counts["kept"]:
        raise RuntimeError("No usable frames. See rejected_frames.csv for reasons.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
