"""Frame-level geometry for side-view squats and biceps curls."""

import math


FEATURE_COLUMNS = (
    "knee_angle_deg", "hip_angle_deg", "torso_lean_deg",
    "shin_lean_deg", "hip_depth_ratio", "knee_ankle_offset_ratio",
)
CURL_COLUMNS = (
    "elbow_angle_deg", "upper_arm_torso_angle_deg", "torso_lean_deg",
    "wrist_height_ratio", "elbow_torso_offset_ratio",
)
FEATURES_BY_EXERCISE = {"squat": FEATURE_COLUMNS, "bicep_curl": CURL_COLUMNS}
REQUIRED_JOINTS = {"squat": ("shoulder", "hip", "knee", "ankle"),
                   "bicep_curl": ("hip", "shoulder", "elbow", "wrist")}
JOINTS = ("shoulder", "hip", "knee", "ankle", "elbow", "wrist")
SIDES = {"left": (11, 23, 25, 27, 13, 15), "right": (12, 24, 26, 28, 14, 16)}


class UnusableFrame(ValueError):
    """A measurement cannot be trusted for this frame."""


def finite_number(value):
    """Accept ordinary finite JSON numbers, excluding booleans and unrepresentable integers."""
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def angle(a, b, c):
    """Interior angle ABC in degrees. A straight joint measures 180 degrees."""
    ux, uy = a[0] - b[0], a[1] - b[1]
    vx, vy = c[0] - b[0], c[1] - b[1]
    if math.hypot(ux, uy) == 0 or math.hypot(vx, vy) == 0:
        raise UnusableFrame("coincident_joints")
    return math.degrees(math.atan2(abs(ux * vy - uy * vx), ux * vx + uy * vy))


def _measure(points, width, height, min_visibility, exercise):
    xy, scores = [], []
    for point in points:
        if point is None:
            raise UnusableFrame("missing_joint")
        if not isinstance(point, dict):
            raise UnusableFrame("invalid_landmark")
        x, y, vis = (point.get(k) for k in ("x", "y", "visibility"))
        if not all(finite_number(v) for v in (x, y, vis)):
            raise UnusableFrame("invalid_landmark")
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise UnusableFrame("outside_image")
        if not min_visibility <= vis <= 1:
            raise UnusableFrame("low_or_invalid_visibility")
        xy.append((x * width, y * height))
        scores.append(vis)
    lengths = [math.dist(a, b) for a, b in zip(xy, xy[1:])]
    # Undoing normalization can shift an exact pixel boundary by a few float ULPs.
    boundary_error = 4 * math.ulp(float(max(width, height)))
    if min(lengths) < 1 - boundary_error:
        raise UnusableFrame("segment_under_one_pixel")
    # The y axis points down the image. Both leans use the upward vertical.
    def lean(upper, lower):
        return math.degrees(math.atan2(abs(upper[0] - lower[0]), lower[1] - upper[1]))
    if exercise == "squat":
        shoulder, hip, knee, ankle = xy
        leg = lengths[1] + lengths[2]
        values = (angle(hip, knee, ankle), angle(shoulder, hip, knee),
                  lean(shoulder, hip), lean(knee, ankle),
                  (hip[1] - knee[1]) / leg, abs(knee[0] - ankle[0]) / leg)
    else:
        hip, shoulder, elbow, wrist = xy
        arm = lengths[1] + lengths[2]
        hx, hy = hip[0] - shoulder[0], hip[1] - shoulder[1]
        ex, ey = elbow[0] - shoulder[0], elbow[1] - shoulder[1]
        offset = abs(hx * ey - hy * ex) / lengths[0]
        values = (angle(shoulder, elbow, wrist), angle(hip, shoulder, elbow),
                  lean(shoulder, hip), (elbow[1] - wrist[1]) / arm, offset / arm)
    return min(scores), dict(zip(FEATURES_BY_EXERCISE[exercise], values))


def extract_features(landmarks, width, height, *, side="auto", min_visibility=0.5, exercise="squat"):
    """Accept a dict of named normalized image landmarks; return side, quality, features.

    Example key: left_shoulder -> {"x": 0.4, "y": 0.3, "visibility": 0.93}.
    Raises UnusableFrame for a frame that should be skipped, ValueError for bad options.
    """
    if exercise not in FEATURES_BY_EXERCISE:
        raise ValueError(f"Unknown exercise: {exercise}")
    if side not in ("auto", *SIDES) or not finite_number(min_visibility) or not 0 <= min_visibility <= 1:
        raise ValueError("Invalid side or min_visibility")
    # Raster dimensions are whole pixel counts, representable by OpenCV's signed int.
    if not all(finite_number(v) and 1 <= v <= 2**31 - 1 and int(v) == v
               for v in (width, height)):
        raise UnusableFrame("invalid_image_size")
    if landmarks is None or landmarks == {}:
        raise UnusableFrame("no_pose")
    if not isinstance(landmarks, dict):
        raise UnusableFrame("invalid_landmark_container")
    candidates, issues = [], []
    for name in (SIDES if side == "auto" else (side,)):
        points = [landmarks.get(name + "_" + joint) for joint in REQUIRED_JOINTS[exercise]]
        try:
            score, features = _measure(points, width, height, min_visibility, exercise)
            candidates.append((name, score, features))
        except UnusableFrame as exc:
            issues.append(f"{name}={exc}")
    if not candidates:
        raise UnusableFrame("|".join(issues))
    return max(candidates, key=lambda item: item[1])


def named_landmarks(pose):
    """Convert a MediaPipe list of 33 image landmarks into this module's input."""
    if not pose:
        return {}
    result = {}
    for side, indices in SIDES.items():
        for name, index in zip(JOINTS, indices):
            if index >= len(pose) or pose[index] is None:
                continue
            p = pose[index]
            values = {k: getattr(p, k, None) for k in ("x", "y", "visibility")}
            result[f"{side}_{name}"] = {
                k: float(v) if finite_number(v) else None
                for k, v in values.items()
            }
    return result
