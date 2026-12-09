"""Streamlit real-time exercise form trainer (inference-only live demo)."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
for candidate in (ROOT_DIR, ROOT_DIR / "models"):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from preprocessing.feature_engineering import (  # noqa: E402
    UnusableFrame,
    extract_features,
    named_landmarks,
)
from trainer.predict import RealtimePredictor  # noqa: E402

TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

POSE_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]

MODEL_PRIORITY = {
    "xgb": 0,
    "torch_mlp": 1,
    "svm": 2,
    "rf": 3,
    "lgbm": 4,
    "mlp": 5,
    "logreg": 6,
    "knn": 7,
    "stump": 8,
    "dummy": 9,
}

st.set_page_config(page_title="AI Exercise Trainer", layout="wide")


def get_pose_task_asset() -> Path:
    existing = list(ROOT_DIR.rglob("pose_landmarker*.task"))
    if existing:
        return existing[0]
    target_dir = ROOT_DIR / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / "pose_landmarker_lite.task"
    if not target_path.exists():
        urllib.request.urlretrieve(TASK_MODEL_URL, target_path)
    return target_path


@st.cache_resource
def load_pose_detector(min_det_conf: float = 0.5, min_track_conf: float = 0.5):
    if hasattr(mp, "solutions"):
        detector = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=min_det_conf,
            min_tracking_confidence=min_track_conf,
        )
        return ("solutions", detector)

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    task_path = get_pose_task_asset()
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=min_det_conf,
        min_pose_presence_confidence=min_det_conf,
        min_tracking_confidence=min_track_conf,
    )
    detector = mp_vision.PoseLandmarker.create_from_options(options)
    return ("tasks", detector)


def detect_pose_landmarks(pose_bundle, rgb_frame):
    api_type, detector = pose_bundle
    if api_type == "solutions":
        results = detector.process(rgb_frame)
        return results.pose_landmarks.landmark if results.pose_landmarks else None

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = detector.detect(mp_image)
    return results.pose_landmarks[0] if results.pose_landmarks else None


def draw_skeleton(rgb_frame, raw_landmarks) -> None:
    h, w = rgb_frame.shape[:2]
    pts: dict[int, tuple[int, int]] = {}
    for idx, lm in enumerate(raw_landmarks):
        vis = getattr(lm, "visibility", 1.0)
        if vis is not None and vis < 0.4:
            continue
        cx, cy = int(lm.x * w), int(lm.y * h)
        if 0 <= cx < w and 0 <= cy < h:
            pts[idx] = (cx, cy)

    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx in pts and end_idx in pts:
            cv2.line(rgb_frame, pts[start_idx], pts[end_idx], (0, 220, 130), 2)

    for idx, center in pts.items():
        if idx in {0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28}:
            cv2.circle(rgb_frame, center, 4, (255, 80, 80), -1)


def draw_status_banner(rgb_frame, text: str, status: str = "info") -> None:
    colors = {
        "success": (34, 160, 75),
        "error": (210, 45, 45),
        "warning": (215, 145, 20),
        "info": (45, 95, 165),
    }
    bg = colors.get(status, colors["info"])
    h, w = rgb_frame.shape[:2]
    bar_h = max(44, int(h * 0.09))
    cv2.rectangle(rgb_frame, (0, 0), (w, bar_h), bg, -1)
    cv2.putText(
        rgb_frame,
        text,
        (16, int(bar_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


@st.cache_resource
def load_predictor(model_path: str, smoothing: int) -> RealtimePredictor:
    return RealtimePredictor(model_path, smoothing=smoothing)


def detect_model_meta(joblib_path: Path) -> tuple[str, str, str]:
    exercise = "unknown"
    model_name = "model"
    data_version = ""

    for meta_name in ("config.json", "metrics.json"):
        meta_file = joblib_path.parent / meta_name
        if meta_file.exists():
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    exercise = str(data.get("exercise") or exercise)
                    model_name = str(data.get("model") or model_name)
                    data_version = str(data.get("data_version") or data_version)
            except Exception:
                pass

    if exercise == "unknown":
        try:
            artifact = joblib.load(joblib_path)
            if isinstance(artifact, dict):
                cols = " ".join(map(str, artifact.get("feature_columns", [])))
                if "knee" in cols:
                    exercise = "squat"
                elif "elbow" in cols:
                    exercise = "bicep_curl"
        except Exception:
            pass

    return exercise, model_name, data_version


def find_saved_models(target_exercise: str) -> dict[str, str]:
    found: list[Path] = []
    for folder in (ROOT_DIR / "experiments", ROOT_DIR / "models"):
        if folder.exists():
            found.extend(folder.rglob("*.joblib"))

    entries: list[tuple[int, int, str, str]] = []
    for p in found:
        ex_tag, model_name, data_ver = detect_model_meta(p)
        if ex_tag not in (target_exercise, "unknown"):
            continue
        run_folder = p.parent.name
        digits = "".join(ch for ch in run_folder[:15] if ch.isdigit())
        ts_num = int(digits) if digits else 0
        prio = MODEL_PRIORITY.get(model_name, 50)
        ver_tag = f" | {data_ver}" if data_ver else ""
        label = f"[{ex_tag}] {model_name} ({run_folder}{ver_tag})"
        entries.append((-ts_num, prio, label, str(p)))

    entries.sort(key=lambda item: (item[0], item[1], item[2]))
    return {label: path for _, _, label, path in entries}


def update_rep_counter(features: dict[str, float], exercise: str, state: dict) -> bool:
    """Count full reps and return True when the user is actively moving (not standing idle)."""
    if exercise == "squat":
        raw_angle = features.get("knee_angle_deg")
        idle_thresh, flexed_thresh, extended_thresh = 160.0, 110.0, 155.0
    else:
        raw_angle = features.get("elbow_angle_deg")
        idle_thresh, flexed_thresh, extended_thresh = 156.0, 70.0, 148.0

    if raw_angle is None:
        return False

    prev = state.get("smooth_angle")
    angle = raw_angle if prev is None else (0.5 * raw_angle + 0.5 * prev)
    state["smooth_angle"] = angle

    if state["stage"] == "extended" and angle < flexed_thresh:
        state["stage"] = "flexed"
    elif state["stage"] == "flexed" and angle > extended_thresh:
        state["stage"] = "extended"
        state["reps"] += 1

    return angle < idle_thresh


def format_feedback(label: str) -> str:
    cues = {
        "correct": "GOOD FORM — KEEP GOING",
        "bad_form": "BAD FORM — CHECK TECHNIQUE",
        "shallow_depth": "GO LOWER (SHALLOW DEPTH)",
        "back_rounding": "KEEP YOUR BACK STRAIGHT",
        "incomplete_flexion": "CURL ALL THE WAY UP",
        "incomplete_extension": "LOWER ARM ALL THE WAY DOWN",
    }
    return cues.get(label, label.replace("_", " ").upper())


def main() -> None:
    st.title("AI Exercise Form Trainer")
    st.caption("Real-time biomechanical pose analysis & technique feedback (SOC4040)")

    # --- Sidebar ---
    st.sidebar.header("1. Exercise & Model")
    exercise = st.sidebar.selectbox("Exercise", ["squat", "bicep_curl"])
    working_side = st.sidebar.selectbox("Working Side", ["auto", "right", "left"])

    model_map = find_saved_models(exercise)
    model_labels = list(model_map.keys())
    selected_label = st.sidebar.selectbox(
        "Trained Model (.joblib)",
        options=model_labels if model_labels else [f"<No {exercise} .joblib found>"],
    )
    model_path_str = model_map.get(selected_label, "")

    st.sidebar.header("3. Video Source")
    source_mode = st.sidebar.radio("Input", ["Webcam", "Upload Video (.mp4)"])
    cam_index = 0
    uploaded_file = None
    if source_mode == "Webcam":
        cam_index = st.sidebar.selectbox("Camera index", [0, 1, 2], index=0)
    else:
        uploaded_file = st.sidebar.file_uploader("Choose video clip", type=["mp4", "mov", "avi"])

    st.sidebar.header("2. Settings")
    smoothing = st.sidebar.slider("Prediction smoothing (windows)", min_value=1, max_value=8, value=2)
    min_vis = st.sidebar.slider("Min joint visibility", min_value=0.3, max_value=0.9, value=0.5, step=0.05)

    st.sidebar.header("3. Video Source")
    source_mode = st.sidebar.radio(
        "Input",
        ["Webcam", "Upload Video (.mp4)"],
        key="video_source_radio",
    )
    cam_index = 0
    uploaded_file = None
    if source_mode == "Webcam":
        cam_index = st.sidebar.selectbox(
            "Camera index",
            [0, 1, 2],
            index=0,
            key="cam_index_select",
        )
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Choose video clip",
            type=["mp4", "mov", "avi"],
            key="video_uploader",
        )

    if "rep_state" not in st.session_state or st.session_state.get("last_exercise") != exercise:
        st.session_state["rep_state"] = {"stage": "extended", "reps": 0, "smooth_angle": None}
        st.session_state["last_exercise"] = exercise

    col_btn1, col_btn2 = st.sidebar.columns(2)
    run_stream = col_btn1.toggle("Start", value=False)
    if col_btn2.button("Reset Reps"):
        st.session_state["rep_state"] = {"stage": "extended", "reps": 0, "smooth_angle": None}

    predictor: RealtimePredictor | None = None
    if model_path_str and Path(model_path_str).exists():
        try:
            predictor = load_predictor(model_path_str, smoothing)
            st.sidebar.success(f"Loaded: {Path(model_path_str).name}")
        except Exception as exc:
            st.sidebar.error(f"Model load error: {exc}")
    else:
        st.sidebar.warning(f"No trained {exercise} .joblib found.")

    # --- Layout ---
    video_col, info_col = st.columns([3, 2])
    frame_slot = video_col.empty()

    with info_col:
        banner_slot = st.empty()
        m1, m2 = st.columns(2)
        reps_slot = m1.empty()
        side_slot = m2.empty()

        m3, m4 = st.columns(2)
        primary_angle_slot = m3.empty()
        torso_angle_slot = m4.empty()

        status_detail_slot = st.empty()
        fps_slot = st.empty()

    if not run_stream:
        if predictor is not None:
            predictor.reset()
        banner_slot.info("Select an exercise and toggle **Start** in the sidebar.")
        reps_slot.metric("Repetitions", st.session_state["rep_state"]["reps"])
        return

    # Always reset stale frames from previous runs when starting stream
    if predictor is not None:
        predictor.reset()

    temp_video_path = None
    if source_mode == "Webcam":
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(
            cam_index)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_index)
    else:
        if uploaded_file is None:
            banner_slot.warning("Upload an .mp4 video in the sidebar first.")
            return
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(uploaded_file.read())
        tmp.flush()
        temp_video_path = tmp.name
        cap = cv2.VideoCapture(temp_video_path)

    if not cap.isOpened():
        banner_slot.error("Could not open video source. Check webcam or file.")
        return

    with st.spinner("Loading MediaPipe pose detector..."):
        pose_bundle = load_pose_detector()

    prev_time = time.perf_counter()

    try:
        while run_stream and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                if source_mode == "Upload Video (.mp4)":
                    banner_slot.info("Video finished. Toggle Start off/on to replay.")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw_landmarks = detect_pose_landmarks(pose_bundle, rgb)
            h, w = rgb.shape[:2]

            banner_to_draw: tuple[str, str] | None = None

            if raw_landmarks:
                draw_skeleton(rgb, raw_landmarks)
                landmarks = named_landmarks(raw_landmarks)

                try:
                    side, _vis, feats = extract_features(
                        landmarks,
                        w,
                        h,
                        side=working_side,
                        min_visibility=min_vis,
                        exercise=exercise,
                    )
                    is_moving = update_rep_counter(feats, exercise, st.session_state["rep_state"])

                    reps_slot.metric("Repetitions", st.session_state["rep_state"]["reps"])
                    side_slot.metric("Tracked Side", side.upper())

                    if exercise == "squat":
                        primary_angle_slot.metric("Knee Angle", f"{feats['knee_angle_deg']:.1f}°")
                    else:
                        primary_angle_slot.metric("Elbow Angle", f"{feats['elbow_angle_deg']:.1f}°")
                    torso_angle_slot.metric("Torso Lean", f"{feats['torso_lean_deg']:.1f}°")

                    if predictor is not None:
                        pred = predictor.push(feats)
                        buf_len = len(predictor.buf)
                        win_len = predictor.window

                        if pred is None:
                            msg = f"BUFFERING: {buf_len}/{win_len} FRAMES..."
                            banner_slot.info(msg)
                            banner_to_draw = (msg, "info")
                            status_detail_slot.caption(f"Collecting initial {win_len}-frame window...")
                        elif not is_moving:
                            msg = "READY — PERFORM A REP"
                            banner_slot.info(msg)
                            banner_to_draw = (msg, "info")
                            status_detail_slot.caption(
                                f"Standing idle (last window: {pred.label}, raw: {pred.raw_label})"
                            )
                        else:
                            conf_txt = f" ({pred.confidence * 100:.0f}%)" if pred.confidence is not None else ""
                            msg = f"{format_feedback(pred.label)}{conf_txt}"
                            if pred.label == "correct":
                                banner_slot.success(msg)
                                banner_to_draw = (msg, "success")
                            else:
                                banner_slot.error(msg)
                                banner_to_draw = (msg, "error")
                            status_detail_slot.caption(
                                f"Smoothed: {pred.label} | Current window: {pred.raw_label}"
                            )
                    else:
                        banner_slot.info("Pose tracked — select a trained .joblib model in sidebar.")

                except UnusableFrame as exc:
                    hint = "STEP FULL BODY INTO SIDE VIEW" if exercise == "squat" else "SHOW HIP, SHOULDER, ELBOW & WRIST"
                    banner_slot.warning(f"{hint} ({exc})")
                    banner_to_draw = (hint, "warning")
            else:
                banner_slot.warning("No person detected in frame.")
                banner_to_draw = ("NO PERSON DETECTED", "warning")

            if source_mode == "Webcam":
                rgb = cv2.flip(rgb, 1)

            if banner_to_draw is not None:
                draw_status_banner(rgb, banner_to_draw[0], banner_to_draw[1])

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            fps_slot.caption(f"Processing speed: {fps:.1f} FPS")

            frame_slot.image(rgb, channels="RGB", use_container_width=True)
    finally:
        cap.release()
        if temp_video_path:
            Path(temp_video_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()