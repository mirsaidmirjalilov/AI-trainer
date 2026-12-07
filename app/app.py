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

try:
    from trainer.predict import RealtimePredictor
except ImportError:
    RealtimePredictor = None  # type: ignore[assignment,misc]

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

st.set_page_config(page_title="AI Exercise Trainer", layout="wide")


def get_pose_task_asset() -> Path:
    """Locate or download the MediaPipe Tasks PoseLandmarker asset."""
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
    """Initialize MediaPipe Pose (supports both Tasks API and legacy Solutions API)."""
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
    """Run pose estimation and return a 33-landmark list or None."""
    api_type, detector = pose_bundle
    if api_type == "solutions":
        results = detector.process(rgb_frame)
        return results.pose_landmarks.landmark if results.pose_landmarks else None

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = detector.detect(mp_image)
    return results.pose_landmarks[0] if results.pose_landmarks else None


def draw_skeleton(rgb_frame, raw_landmarks) -> None:
    """Draw pose keypoints and limb segments onto an RGB frame in-place."""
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
    """Draw a high-contrast status bar at the top of the video frame."""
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
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


@st.cache_resource
def load_predictor(model_path: str, smoothing: int):
    """Load pre-trained model weights from disk (no retraining during demo)."""
    if RealtimePredictor is None:
        raise RuntimeError("Could not import RealtimePredictor from trainer/predict.py")
    return RealtimePredictor(model_path, smoothing=smoothing)


def detect_model_exercise(joblib_path: Path) -> str:
    """Infer whether a .joblib checkpoint was trained on squat or bicep_curl."""
    for meta_name in ("config.json", "metrics.json"):
        meta_file = joblib_path.parent / meta_name
        if meta_file.exists():
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("exercise"):
                    return str(data["exercise"])
            except Exception:
                pass

    try:
        artifact = joblib.load(joblib_path)
        if isinstance(artifact, dict):
            if artifact.get("exercise"):
                return str(artifact["exercise"])
            cols = " ".join(map(str, artifact.get("feature_cols", []) or artifact.get("raw_cols", [])))
            if "knee" in cols:
                return "squat"
            if "elbow" in cols:
                return "bicep_curl"
    except Exception:
        pass

    return "unknown"


def find_saved_models() -> dict[str, str]:
    """Return {readable_label: full_path} for all saved .joblib checkpoints."""
    found: list[Path] = []
    for folder in (ROOT_DIR / "experiments", ROOT_DIR / "models"):
        if folder.exists():
            found.extend(sorted(folder.rglob("*.joblib"), reverse=True))

    labeled: dict[str, str] = {}
    for p in found:
        ex_tag = detect_model_exercise(p)
        run_folder = p.parent.name
        label = f"[{ex_tag}] {p.name} ({run_folder})"
        labeled[label] = str(p)
    return labeled


def update_rep_counter(features: dict[str, float], exercise: str, state: dict) -> None:
    """Simple finite-state machine counting full repetitions from primary joint angle."""
    if exercise == "squat":
        angle = features.get("knee_angle_deg")
        flexed_thresh, extended_thresh = 105.0, 155.0
    else:
        angle = features.get("elbow_angle_deg")
        flexed_thresh, extended_thresh = 65.0, 145.0

    if angle is None:
        return

    if state["stage"] == "extended" and angle < flexed_thresh:
        state["stage"] = "flexed"
    elif state["stage"] == "flexed" and angle > extended_thresh:
        state["stage"] = "extended"
        state["reps"] += 1


def format_feedback(label: str) -> str:
    """Turn snake_case class names into readable coaching cues."""
    cues = {
        "correct": "GOOD FORM — KEEP GOING",
        "shallow_depth": "GO LOWER (SHALLOW DEPTH)",
        "knees_caving": "KEEP KNEES ALIGNED",
        "back_rounding": "KEEP YOUR BACK STRAIGHT",
        "incomplete_flexion": "CURL ALL THE WAY UP",
        "incomplete_extension": "LOWER ARM ALL THE WAY DOWN",
    }
    return cues.get(label, label.replace("_", " ").upper())


def main() -> None:
    st.title("AI Exercise Form Trainer")
    st.caption("Real-time biomechanical pose analysis & technique feedback (SOC4040)")

    # --- Sidebar Controls ---
    st.sidebar.header("1. Exercise & Model")
    exercise = st.sidebar.selectbox("Exercise", ["bicep_curl", "squat"])
    working_side = st.sidebar.selectbox("Working Side", ["auto", "left", "right"])

    model_map = find_saved_models()
    model_labels = list(model_map.keys())
    selected_label = st.sidebar.selectbox(
        "Trained Model (.joblib)",
        options=model_labels if model_labels else ["<No .joblib found — preview mode>"],
    )
    custom_model_path = st.sidebar.text_input("Or custom model path", value="")
    model_path_str = custom_model_path.strip() or model_map.get(selected_label, "")

    st.sidebar.header("2. Inference Settings")
    smoothing = st.sidebar.slider("Prediction smoothing (frames)", min_value=1, max_value=15, value=1)
    min_vis = st.sidebar.slider("Min joint visibility", min_value=0.3, max_value=0.9, value=0.5, step=0.05)

    st.sidebar.header("3. Video Source")
    source_mode = st.sidebar.radio("Input", ["Webcam", "Upload Video (.mp4)"])
    uploaded_file = None
    if source_mode == "Upload Video (.mp4)":
        uploaded_file = st.sidebar.file_uploader("Choose video clip", type=["mp4", "mov", "avi"])

    if "rep_state" not in st.session_state or st.session_state.get("last_exercise") != exercise:
        st.session_state["rep_state"] = {"stage": "extended", "reps": 0}
        st.session_state["last_exercise"] = exercise

    model_sig = f"{exercise}:{model_path_str}"
    if st.session_state.get("model_sig") != model_sig:
        st.session_state["model_sig"] = model_sig
        st.session_state["last_pred"] = None

    col_btn1, col_btn2 = st.sidebar.columns(2)
    run_stream = col_btn1.toggle("Start", value=False)
    if col_btn2.button("Reset Reps"):
        st.session_state["rep_state"] = {"stage": "extended", "reps": 0}

    # --- Load Predictor ---
    predictor = None
    if model_path_str and Path(model_path_str).exists():
        try:
            predictor = load_predictor(model_path_str, smoothing)
            st.sidebar.success(f"Loaded: {Path(model_path_str).name}")
        except Exception as exc:
            st.sidebar.error(f"Model load error: {exc}")
    else:
        st.sidebar.warning("Running in angle/rep preview mode until a trained .joblib is selected.")

    # --- Main Layout ---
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

        fps_slot = st.empty()

    if not run_stream:
        banner_slot.info("Select an exercise and toggle **Start** in the sidebar to begin.")
        reps_slot.metric("Repetitions", st.session_state["rep_state"]["reps"])
        return

    # --- Open Video Capture ---
    temp_video_path = None
    if source_mode == "Webcam":
        cap = cv2.VideoCapture(0)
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
        banner_slot.error("Could not open video source. Check webcam permissions or file format.")
        return

    with st.spinner("Initializing MediaPipe pose detector..."):
        pose_bundle = load_pose_detector()

    prev_time = time.perf_counter()

    try:
        while run_stream and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                if source_mode == "Upload Video (.mp4)":
                    banner_slot.info("Video finished. Toggle Start off/on to replay.")
                break

            # Run MediaPipe on the unmirrored frame so LEFT/RIGHT match real anatomy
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
                    update_rep_counter(feats, exercise, st.session_state["rep_state"])

                    reps_slot.metric("Repetitions", st.session_state["rep_state"]["reps"])
                    side_slot.metric("Tracked Side", side.upper())

                    if exercise == "squat":
                        primary_angle_slot.metric("Knee Angle", f"{feats['knee_angle_deg']:.1f}°")
                    else:
                        primary_angle_slot.metric("Elbow Angle", f"{feats['elbow_angle_deg']:.1f}°")
                    torso_angle_slot.metric("Torso Lean", f"{feats['torso_lean_deg']:.1f}°")

                    if predictor is not None:
                        pred = predictor.push(feats)
                        if pred is not None:
                            st.session_state["last_pred"] = pred

                        active_pred = st.session_state.get("last_pred")
                        if active_pred is None:
                            msg = "BUFFERING FRAMES..."
                            banner_slot.info(msg)
                            banner_to_draw = (msg, "info")
                        else:
                            label = getattr(active_pred, "label", str(active_pred))
                            conf = getattr(active_pred, "confidence", None)
                            conf_txt = f" ({conf * 100:.0f}%)" if isinstance(conf, (int, float)) else ""
                            msg = f"{format_feedback(label)}{conf_txt}"
                            if label == "correct":
                                banner_slot.success(msg)
                                banner_to_draw = (msg, "success")
                            else:
                                banner_slot.error(msg)
                                banner_to_draw = (msg, "error")
                    else:
                        banner_slot.info("Pose tracked — attach a trained .joblib model for form classification.")

                except UnusableFrame as exc:
                    msg = f"Step fully into side view ({exc})"
                    banner_slot.warning(msg)
                    banner_to_draw = ("STEP FULLY INTO SIDE VIEW", "warning")
            else:
                banner_slot.warning("No person detected in frame.")
                banner_to_draw = ("NO PERSON DETECTED", "warning")

            # Mirror webcam image only for display, then draw status banner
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