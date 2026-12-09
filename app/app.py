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


def detect_model_meta(joblib_path: Path) -> tuple[str, str, str]:
    """Return (exercise, model_name, data_version) for a .joblib checkpoint."""
    exercise = "unknown"
    model_name = "model"
    data_version = ""

    for meta_name in ("config.json", "metrics.json"):
        meta_file = joblib_path.parent / meta_name
        if meta_file.exists():
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if data.get("exercise"):
                        exercise = str(data["exercise"])
                    if data.get("model"):
                        model_name = str(data["model"])
                    if data.get("data_version"):
                        data_version = str(data["data_version"])
            except Exception:
                pass

    if exercise == "unknown":
        try:
            artifact = joblib.load(joblib_path)
            if isinstance(artifact, dict):
                if artifact.get("exercise"):
                    exercise = str(artifact["exercise"])
                cols = " ".join(map(str, artifact.get("feature_cols", []) or artifact.get("raw_cols", [])))
                if "knee" in cols:
                    exercise = "squat"
                elif "elbow" in cols:
                    exercise = "bicep_curl"
        except Exception:
            pass

    return exercise, model_name, data_version


def find_saved_models(target_exercise: str) -> dict[str, str]:
    """Return {readable_label: full_path} filtered by exercise and sorted by newest run & best model."""
    found: list[Path] = []
    for folder in (ROOT_DIR / "experiments", ROOT_DIR / "models"):
        if folder.exists():
            found.extend(folder.rglob("*.joblib"))

    entries: list[tuple[str, int, str, str]] = []
    for p in found:
        ex_tag, model_name, data_ver = detect_model_meta(p)
        if ex_tag not in (target_exercise, "unknown"):
            continue
        run_folder = p.parent.name
        ts_prefix = run_folder[:15]
        prio = MODEL_PRIORITY.get(model_name, 50)
        ver_tag = f" | {data_ver}" if data_ver else ""
        label = f"[{ex_tag}] {model_name} ({run_folder}{ver_tag})"
        entries.append((ts_prefix, prio, label, str(p)))

    # Newest timestamp first, then highest-priority model (xgb, torch_mlp, svm...) first
    entries.sort(key=lambda item: (-int(item[0].replace("-", "") or 0) if item[0][:8].isdigit() else 0, item[1], item[2]))
    return {label: path for _, _, label, path in entries}


def get_buffer_progress(predictor) -> tuple[int, int | str]:
    """Read actual buffer length and target window size from RealtimePredictor."""
    attrs = vars(predictor) if hasattr(predictor, "__dict__") else {}
    cur_len = 0
    for k, v in attrs.items():
        if hasattr(v, "__len__") and not isinstance(v, (str, bytes, dict)) and "pred" not in k and "hist" not in k:
            cur_len = len(v)
            break
    win_len: int | str = "?"
    for k, v in attrs.items():
        if isinstance(v, int) and v > 1 and ("win" in k or "frame" in k or "len" in k or "size" in k):
            win_len = v
            break
    return cur_len, win_len


def push_30fps_aligned(
    predictor,
    prev_feats: dict[str, float] | None,
    curr_feats: dict[str, float],
    dt: float,
    target_fps: float = 30.0,
):
    """Interpolate frames when webcam FPS < 30 so 2.0s window duration & angular velocities match training."""
    steps = max(1, min(5, int(round(dt * target_fps))))
    if prev_feats is None or steps == 1:
        return predictor.push(curr_feats)

    latest_pred = None
    for s in range(1, steps + 1):
        alpha = s / steps
        interp = {
            k: prev_feats[k] + alpha * (curr_feats[k] - prev_feats[k])
            for k in curr_feats
            if k in prev_feats
        }
        out = predictor.push(interp)
        if out is not None:
            latest_pred = out
    return latest_pred


def extract_active_features(
    landmarks: dict,
    width: int,
    height: int,
    working_side: str,
    min_vis: float,
    exercise: str,
) -> tuple[str, float, dict[str, float]]:
    """Prefer the actively curling arm when working_side == 'auto' instead of a resting arm."""
    if working_side != "auto" or exercise != "bicep_curl":
        return extract_features(
            landmarks,
            width,
            height,
            side=working_side,
            min_visibility=min_vis,
            exercise=exercise,
        )

    candidates: list[tuple[str, float, dict[str, float]]] = []
    last_err: Exception | None = None
    for s in ("left", "right"):
        try:
            candidates.append(
                extract_features(
                    landmarks,
                    width,
                    height,
                    side=s,
                    min_visibility=min_vis,
                    exercise=exercise,
                )
            )
        except UnusableFrame as exc:
            last_err = exc

    if not candidates:
        raise last_err or UnusableFrame("no_usable_arm")
    if len(candidates) == 1:
        return candidates[0]

    left_res, right_res = candidates[0], candidates[1]
    left_ang = left_res[2]["elbow_angle_deg"]
    right_ang = right_res[2]["elbow_angle_deg"]
    if abs(left_ang - right_ang) > 12.0:
        return left_res if left_ang < right_ang else right_res
    return max(candidates, key=lambda item: item[1])


def new_rep_state() -> dict:
    return {
        "phase": "idle",        # "idle" -> "flexing" -> "extending"
        "reps": 0,
        "smooth_angle": None,
        "rest_angle": None,
        "min_angle": 180.0,
        "max_angle": 0.0,
        "stall_frames": 0,
        "rep_preds": [],        # predictions collected during active movement
        "last_verdict": None,   # (label, conf)
        "last_range": None,     # (min_angle, max_angle)
    }


def _finalize_rep(
    state: dict,
    exercise: str,
    fallback_label: str | None,
    fallback_conf: float | None,
) -> None:
    """Count full reps and lock in the ML prediction from the active movement phase."""
    min_a = state["min_angle"]
    max_a = state["max_angle"]
    state["last_range"] = (min_a, max_a)

    if exercise == "squat":
        if min_a < 115.0 and max_a > 152.0:
            state["reps"] += 1
    else:
        if min_a < 75.0 and max_a > 148.0:
            state["reps"] += 1

    rep_preds: list[tuple[str, float | None]] = state.get("rep_preds", [])
    if rep_preds:
        bad_preds = [(lbl, c) for lbl, c in rep_preds if lbl != "correct"]
        good_preds = [(lbl, c) for lbl, c in rep_preds if lbl == "correct"]
        # If >= 35% of windows during the active rep flagged bad_form, classify rep as bad_form
        if len(bad_preds) >= max(1, int(len(rep_preds) * 0.35)):
            best_bad = max(bad_preds, key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0.0)
            state["last_verdict"] = best_bad
        elif good_preds:
            best_good = max(good_preds, key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0.0)
            state["last_verdict"] = best_good
    elif fallback_label is not None:
        state["last_verdict"] = (fallback_label, fallback_conf)

    state["rep_preds"] = []


def update_rep_cycle(
    features: dict[str, float],
    exercise: str,
    state: dict,
    pred_label: str | None = None,
    pred_conf: float | None = None,
) -> bool:
    """Track rep cycles and collect ML predictions during active flexion/extension."""
    raw_angle = features.get("knee_angle_deg" if exercise == "squat" else "elbow_angle_deg")
    if raw_angle is None:
        return False

    prev = state.get("smooth_angle")
    angle = raw_angle if prev is None else (0.55 * raw_angle + 0.45 * prev)
    state["smooth_angle"] = angle

    if exercise == "squat":
        abs_flex_trigger = 152.0
        min_dip_req = 138.0
        reversal_margin = 12.0
        top_reset = 160.0
    else:
        abs_flex_trigger = 142.0
        min_dip_req = 122.0
        reversal_margin = 12.0
        top_reset = 158.0

    phase = state["phase"]

    if phase == "idle":
        if state["rest_angle"] is None:
            state["rest_angle"] = angle
        else:
            state["rest_angle"] = 0.85 * state["rest_angle"] + 0.15 * angle

        dynamic_trigger = min(abs_flex_trigger, state["rest_angle"] - 10.0)
        if angle < dynamic_trigger:
            state["phase"] = "flexing"
            state["min_angle"] = angle
            state["max_angle"] = state["rest_angle"]
            state["stall_frames"] = 0
            state["rep_preds"] = [(pred_label, pred_conf)] if pred_label is not None else []
            return True
        return False

    if pred_label is not None:
        state["rep_preds"].append((pred_label, pred_conf))

    if phase == "flexing":
        state["min_angle"] = min(state["min_angle"], angle)
        if state["min_angle"] < min_dip_req and angle > state["min_angle"] + reversal_margin:
            state["phase"] = "extending"
            state["max_angle"] = angle
            state["stall_frames"] = 0
        elif angle > top_reset:
            state["phase"] = "idle"
            state["rest_angle"] = angle
            state["min_angle"] = 180.0
            state["max_angle"] = 0.0
            state["rep_preds"] = []
            return False
        return True

    if phase == "extending":
        if angle > state["max_angle"] + 1.0:
            state["max_angle"] = angle
            state["stall_frames"] = 0
        else:
            state["stall_frames"] += 1

        extended_span = state["max_angle"] - state["min_angle"]
        full_lockout = angle >= top_reset
        started_next_rep = extended_span >= 22.0 and angle < state["max_angle"] - reversal_margin
        paused_short = extended_span >= 22.0 and angle < top_reset and state["stall_frames"] >= 8

        if full_lockout or started_next_rep or paused_short:
            _finalize_rep(state, exercise, pred_label, pred_conf)
            if started_next_rep:
                state["phase"] = "flexing"
                state["min_angle"] = angle
                state["max_angle"] = angle
                state["stall_frames"] = 0
                state["rep_preds"] = [(pred_label, pred_conf)] if pred_label is not None else []
                return True
            state["phase"] = "idle"
            state["rest_angle"] = angle
            state["min_angle"] = 180.0
            state["max_angle"] = 0.0
            state["stall_frames"] = 0
            return False
        return True

    return False


def format_feedback(label: str) -> str:
    """Turn snake_case class names into readable coaching cues."""
    cues = {
        "correct": "GOOD FORM — KEEP GOING",
        "bad_form": "BAD FORM — CHECK TECHNIQUE",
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
    exercise = st.sidebar.selectbox("Exercise", ["squat", "bicep_curl"])
    working_side = st.sidebar.selectbox("Working Side", ["auto", "right", "left"])

    model_map = find_saved_models(exercise)
    model_labels = list(model_map.keys())
    selected_label = st.sidebar.selectbox(
        "Trained Model (.joblib)",
        options=model_labels if model_labels else [f"<No {exercise} .joblib found>"],
    )
    custom_model_path = st.sidebar.text_input("Or custom model path", value="")
    model_path_str = custom_model_path.strip() or model_map.get(selected_label, "")

    st.sidebar.header("2. Inference Settings")
    feedback_mode = st.sidebar.radio(
        "Feedback timing",
        ["Continuous (every window)", "After each rep"],
        index=0,
    )
    smoothing = st.sidebar.slider("Prediction smoothing (windows)", min_value=1, max_value=10, value=2)
    min_vis = st.sidebar.slider("Min joint visibility", min_value=0.3, max_value=0.9, value=0.5, step=0.05)

    st.sidebar.header("3. Video Source")
    source_mode = st.sidebar.radio("Input", ["Webcam", "Upload Video (.mp4)"])
    uploaded_file = None
    if source_mode == "Upload Video (.mp4)":
        uploaded_file = st.sidebar.file_uploader("Choose video clip", type=["mp4", "mov", "avi"])

    model_sig = f"{exercise}:{model_path_str}"
    if "rep_state" not in st.session_state or st.session_state.get("model_sig") != model_sig:
        st.session_state["rep_state"] = new_rep_state()
        st.session_state["model_sig"] = model_sig
        st.session_state["last_pred"] = None

    col_btn1, col_btn2 = st.sidebar.columns(2)
    run_stream = col_btn1.toggle("Start", value=False)
    if col_btn2.button("Reset Reps"):
        st.session_state["rep_state"] = new_rep_state()
        st.session_state["last_pred"] = None

    # --- Load Predictor ---
    predictor = None
    if model_path_str and Path(model_path_str).exists():
        try:
            predictor = load_predictor(model_path_str, smoothing)
            st.sidebar.success(f"Loaded: {Path(model_path_str).name}")
        except Exception as exc:
            st.sidebar.error(f"Model load error: {exc}")
    else:
        st.sidebar.warning(f"No trained {exercise} .joblib selected.")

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

        range_slot = st.empty()
        raw_pred_slot = st.empty()
        fps_slot = st.empty()

    if not run_stream:
        banner_slot.info("Select an exercise and toggle **Start** in the sidebar to begin.")
        reps_slot.metric("Repetitions", st.session_state["rep_state"]["reps"])
        return

    # --- Open Video Capture ---
    temp_video_path = None
    video_fps = 30.0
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
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if not cap.isOpened():
        banner_slot.error("Could not open video source. Check webcam permissions or file format.")
        return

    with st.spinner("Initializing MediaPipe pose detector..."):
        pose_bundle = load_pose_detector()

    prev_time = time.perf_counter()
    prev_feats: dict[str, float] | None = None

    try:
        while run_stream and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                if source_mode == "Upload Video (.mp4)":
                    banner_slot.info("Video finished. Toggle Start off/on to replay.")
                break

            now = time.perf_counter()
            wall_dt = max(now - prev_time, 1e-6)
            prev_time = now
            fps = 1.0 / wall_dt
            effective_dt = wall_dt if source_mode == "Webcam" else (1.0 / video_fps)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw_landmarks = detect_pose_landmarks(pose_bundle, rgb)
            h, w = rgb.shape[:2]

            banner_to_draw: tuple[str, str] | None = None

            if raw_landmarks:
                draw_skeleton(rgb, raw_landmarks)
                landmarks = named_landmarks(raw_landmarks)

                try:
                    side, _vis, feats = extract_active_features(
                        landmarks,
                        w,
                        h,
                        working_side=working_side,
                        min_vis=min_vis,
                        exercise=exercise,
                    )

                    pred_label: str | None = None
                    pred_conf: float | None = None

                    if predictor is not None:
                        pred = push_30fps_aligned(predictor, prev_feats, feats, effective_dt)
                        if pred is not None:
                            st.session_state["last_pred"] = pred

                        active_pred = st.session_state.get("last_pred")
                        if active_pred is not None:
                            pred_label = getattr(active_pred, "label", str(active_pred))
                            pred_conf = getattr(active_pred, "confidence", None)

                    prev_feats = feats

                    rep_state = st.session_state["rep_state"]
                    in_rep = update_rep_cycle(
                        feats,
                        exercise,
                        rep_state,
                        pred_label=pred_label,
                        pred_conf=pred_conf,
                    )

                    reps_slot.metric("Repetitions", rep_state["reps"])
                    side_slot.metric("Tracked Side", side.upper())

                    if exercise == "squat":
                        primary_angle_slot.metric("Knee Angle", f"{feats['knee_angle_deg']:.1f}°")
                    else:
                        primary_angle_slot.metric("Elbow Angle", f"{feats['elbow_angle_deg']:.1f}°")
                    torso_angle_slot.metric("Torso Lean", f"{feats['torso_lean_deg']:.1f}°")

                    last_rng = rep_state.get("last_range")
                    if last_rng is not None:
                        range_slot.caption(f"Last rep angle range: {last_rng[0]:.0f}° – {last_rng[1]:.0f}°")

                    cur_b, win_b = get_buffer_progress(predictor) if predictor is not None else (0, "?")
                    conf_debug = f" ({pred_conf * 100:.0f}%)" if isinstance(pred_conf, (int, float)) else ""
                    raw_pred_slot.caption(
                        f"Phase: {rep_state['phase']} | Buffer: {cur_b}/{win_b} | Window: {pred_label or 'filling'}{conf_debug}"
                    )

                    if predictor is not None:
                        if feedback_mode == "Continuous (every window)":
                            if pred_label is None:
                                msg = f"BUFFERING: {cur_b}/{win_b} FRAMES..."
                                banner_slot.info(msg)
                                banner_to_draw = (msg, "info")
                            else:
                                conf_txt = f" ({pred_conf * 100:.0f}%)" if isinstance(pred_conf, (int, float)) else ""
                                msg = f"{format_feedback(pred_label)}{conf_txt}"
                                if pred_label == "correct":
                                    banner_slot.success(msg)
                                    banner_to_draw = (msg, "success")
                                else:
                                    banner_slot.error(msg)
                                    banner_to_draw = (msg, "error")
                        else:
                            if in_rep:
                                msg = "TRACKING REP..."
                                banner_slot.info(msg)
                                banner_to_draw = (msg, "info")
                            else:
                                verdict = rep_state.get("last_verdict")
                                if verdict is None:
                                    msg = "READY — PERFORM A REP"
                                    banner_slot.info(msg)
                                    banner_to_draw = (msg, "info")
                                else:
                                    v_label, v_conf = verdict
                                    conf_txt = f" ({v_conf * 100:.0f}%)" if isinstance(v_conf, (int, float)) else ""
                                    msg = f"LAST REP: {format_feedback(v_label)}{conf_txt}"
                                    if v_label == "correct":
                                        banner_slot.success(msg)
                                        banner_to_draw = (msg, "success")
                                    else:
                                        banner_slot.error(msg)
                                        banner_to_draw = (msg, "error")
                    else:
                        banner_slot.info("Pose tracked — attach a trained .joblib model for form classification.")

                except UnusableFrame as exc:
                    prev_feats = None
                    msg = f"Step fully into side view ({exc})"
                    banner_slot.warning(msg)
                    banner_to_draw = ("STEP FULLY INTO SIDE VIEW", "warning")
            else:
                prev_feats = None
                banner_slot.warning("No person detected in frame.")
                banner_to_draw = ("NO PERSON DETECTED", "warning")

            # Mirror webcam image only for display, then draw status banner
            if source_mode == "Webcam":
                rgb = cv2.flip(rgb, 1)

            if banner_to_draw is not None:
                draw_status_banner(rgb, banner_to_draw[0], banner_to_draw[1])

            fps_slot.caption(f"Processing speed: {fps:.1f} FPS")
            frame_slot.image(rgb, channels="RGB", use_container_width=True)
    finally:
        cap.release()
        if temp_video_path:
            Path(temp_video_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()