"""Side-view features for the Spine Lamp.

The camera looks at the person's side. MediaPipe Pose Lite finds landmarks.
A 10 second upright calibration stores the person's own angles and ratios.
Later decisions use current value minus that baseline.

Features are relationships inside the body, so sliding the stool does not
look like a posture change. Absolute image coordinates, and how far the head
or shoulder moved from where it was at calibration, are not model inputs.

The main feature is the ear-shoulder angle from vertical. Positive means the
ear is in front of the shoulder (slouch). Negative means it is behind
(reclined slump). This is not a fixed 50 degree craniovertebral angle:
MediaPipe has no C7, tragus, or acromion, and that cutoff was measured mostly
while standing.

Keep mediapipe at 0.10.21.
"""
import math

import mediapipe as mp
import numpy as np

P = mp.solutions.pose.PoseLandmark
VIS_MIN = 0.5
MIN_SHOULDER_PX = 5.0
CALIB_SECONDS = 10.0
CALIB_MIN_FRAMES = 30
CALIB_MIN_VISIBLE = 0.9
CALIB_MAX_WIDTH_SPREAD = 0.05
POINT_MIN_VISIBLE = 0.5
HAND_FACE_MIN = 0.5
SETTLE_SECONDS = 1.0
MIN_USABLE_FRACTION = 0.5
SMOOTH_SECONDS = 3.0
ALERT_LOW = 0.4
ALERT_HIGH = 0.8
HAND_POINTS = (
    P.LEFT_WRIST,
    P.RIGHT_WRIST,
    P.LEFT_PINKY,
    P.RIGHT_PINKY,
    P.LEFT_INDEX,
    P.RIGHT_INDEX,
    P.LEFT_THUMB,
    P.RIGHT_THUMB,
)
FACE_POINTS = (P.NOSE, P.MOUTH_LEFT, P.MOUTH_RIGHT)


def _mad(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return math.nan
    return float(np.median(np.abs(values - np.median(values))))


def usable(geo):
    """Return (True, None) when the frame may vote, else (False, reason)."""
    if geo is None or not geo["valid"]:
        return False, "shoulders unclear"
    if geo["vis_nose"] < 0.5 or (geo["vis_near_ear"] < 0.5 and geo["vis_far_ear"] < 0.5):
        return False, "face hidden"
    if geo["hand_face"] < HAND_FACE_MIN:
        return False, "hand at face"
    return True, None


class FaceGate:
    """Block votes for SETTLE_SECONDS after a hand or a hidden face."""

    def __init__(self, settle=SETTLE_SECONDS):
        self.settle = settle
        self.last_blocked = None

    def reset(self):
        self.last_blocked = None

    def update(self, now, geo):
        ok, reason = usable(geo)
        if not ok:
            self.last_blocked = now
            return False, reason
        if self.last_blocked is not None and now - self.last_blocked < self.settle:
            return False, "settling"
        return True, None


class LampState:
    """Lamp position driven by decisions. unsure keeps the current position."""

    def __init__(self):
        self.bent = False

    def update(self, decision):
        if decision == "slouch":
            self.bent = True
        elif decision == "upright":
            self.bent = False
        return self.bent

FEATURE_NAMES = (
    "d_ear_shoulder_angle",
    "d_ear_horizontal",
    "d_ear_vertical",
    "d_head_pitch",
    "d_elbow_angle",
)
ANGLE_INDEX = FEATURE_NAMES.index("d_ear_shoulder_angle")
POSE_KEYS = (
    "ear_shoulder_angle",
    "ear_horizontal",
    "ear_vertical",
    "head_pitch",
    "elbow_angle",
)

# Stillness of the ear-shoulder angle during calibration, in degrees.
CALIB_MAX_ANGLE_SPREAD = 5.0
CALIB_MAX_LENGTH_SPREAD = CALIB_MAX_WIDTH_SPREAD

SIDE_PARTS = {
    "left": {
        "ear": P.LEFT_EAR,
        "shoulder": P.LEFT_SHOULDER,
        "eye": P.LEFT_EYE,
        "elbow": P.LEFT_ELBOW,
    },
    "right": {
        "ear": P.RIGHT_EAR,
        "shoulder": P.RIGHT_SHOULDER,
        "eye": P.RIGHT_EYE,
        "elbow": P.RIGHT_ELBOW,
    },
}


def _xy(point, width, height):
    return point.x * width, point.y * height


def _visible(landmarks, item):
    if landmarks is None or item.value >= len(landmarks):
        return None
    point = landmarks[item.value]
    if point is None or point.visibility < VIS_MIN:
        return None
    return point


def choose_side(landmarks):
    """Pick the side with the clearer ear, shoulder, eye and elbow. Tie goes to left."""
    scores = {}
    for name, parts in SIDE_PARTS.items():
        scores[name] = sum(1 for item in parts.values() if _visible(landmarks, item) is not None)
    if scores["right"] > scores["left"]:
        return "right", scores
    return "left", scores


def _angle_from_vertical(dx, dy):
    """Degrees. 0 when the ear is directly above the shoulder. Positive when it is forward."""
    return math.degrees(math.atan2(dx, -dy))


def side_geometry(landmarks, width, height):
    """Geometry of the near side. None when no landmarks were found.

    y grows downward. "forward" is the image direction from the ear toward the
    nose when both are visible; otherwise it stays unset and the origin facing
    is used later. Missing numbers are NaN. Visibility stays on this dict and
    is not copied into the model vector.
    """
    if landmarks is None:
        return None
    try:
        width = float(width)
        height = float(height)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    side, scores = choose_side(landmarks)
    parts = SIDE_PARTS[side]
    ear = _visible(landmarks, parts["ear"])
    shoulder = _visible(landmarks, parts["shoulder"])
    eye = _visible(landmarks, parts["eye"])
    elbow = _visible(landmarks, parts["elbow"])
    nose = _visible(landmarks, P.NOSE)
    geo = {
        "side": side,
        "side_score": scores[side],
        "valid": False,
        "vis_nose": 0.0 if nose is None else 1.0,
        "vis_near_ear": 0.0 if ear is None else 1.0,
        "vis_far_ear": 0.0,
        "eye_visible": eye is not None,
        "elbow_visible": elbow is not None,
        "hand_face": math.inf,
        "facing": math.nan,
        "ear_shoulder_angle": math.nan,
        "ear_horizontal": math.nan,
        "ear_vertical": math.nan,
        "head_pitch": math.nan,
        "elbow_angle": math.nan,
        "length": math.nan,
    }
    if ear is None or shoulder is None:
        return geo
    ear_x, ear_y = _xy(ear, width, height)
    sh_x, sh_y = _xy(shoulder, width, height)
    length = math.hypot(ear_x - sh_x, ear_y - sh_y)
    if length < MIN_SHOULDER_PX:
        return geo
    geo["valid"] = True
    geo["length"] = length
    geo["ear_x"] = ear_x
    geo["ear_y"] = ear_y
    geo["shoulder_x"] = sh_x
    geo["shoulder_y"] = sh_y
    facing = math.nan
    if nose is not None:
        nose_x, nose_y = _xy(nose, width, height)
        if nose_x != ear_x:
            facing = 1.0 if nose_x > ear_x else -1.0
        geo["facing"] = facing
    if not math.isfinite(facing):
        facing = 1.0
    dx = (ear_x - sh_x) * facing
    dy = ear_y - sh_y
    geo["ear_shoulder_angle"] = _angle_from_vertical(dx, dy)
    geo["ear_horizontal"] = dx / length
    geo["ear_vertical"] = (sh_y - ear_y) / length
    if nose is not None:
        geo["head_pitch"] = math.degrees(math.atan2(nose_y - ear_y, (nose_x - ear_x) * facing))
    if elbow is not None:
        elbow_x, elbow_y = _xy(elbow, width, height)
        geo["elbow_angle"] = _angle_from_vertical((elbow_x - sh_x) * facing, elbow_y - sh_y)
    face = [_visible(landmarks, item) for item in FACE_POINTS]
    hands = [_visible(landmarks, item) for item in HAND_POINTS]
    face = [_xy(point, width, height) for point in face if point is not None]
    hands = [_xy(point, width, height) for point in hands if point is not None]
    if face and hands:
        geo["hand_face"] = min(math.hypot(h[0] - f[0], h[1] - f[1]) for h in hands for f in face) / length
    return geo


def calibration_stats(geos):
    """Quality of one calibration window. Uses the ear-shoulder length, not the two-shoulder width."""
    n = len(geos)
    valid = [geo for geo in geos if geo is not None and geo["valid"]]
    visible = sum(
        1
        for geo in geos
        if geo is not None and geo["valid"] and geo["vis_nose"] >= 0.5 and geo["vis_near_ear"] >= 0.5
    )
    lengths = np.asarray([geo["length"] for geo in valid], dtype=np.float64)
    length_med = float(np.median(lengths)) if len(lengths) else math.nan
    angles = [geo["ear_shoulder_angle"] for geo in valid]
    hands = sum(1 for geo in valid if geo["hand_face"] < HAND_FACE_MIN)
    return {
        "n_frames": n,
        "visible_fraction": visible / n if n else 0.0,
        "hand_fraction": hands / n if n else 0.0,
        "head_spread": _mad(angles) if valid else math.nan,
        "width_spread": _mad(lengths) / length_med if len(lengths) and length_med > 0 else math.nan,
        "width_median_px": length_med,
    }


def calibration_problem(stats):
    """None when the window can be an origin. Angle spread is in degrees."""
    if stats["n_frames"] < CALIB_MIN_FRAMES:
        return f"too few frames ({stats['n_frames']})"
    if stats["visible_fraction"] < CALIB_MIN_VISIBLE:
        return f"keypoints unclear ({stats['visible_fraction'] * 100:.0f}% visible)"
    if stats["hand_fraction"] > 1.0 - CALIB_MIN_VISIBLE:
        return f"hand near the face ({stats['hand_fraction'] * 100:.0f}% of frames)"
    if not math.isfinite(stats["head_spread"]) or stats["head_spread"] > CALIB_MAX_ANGLE_SPREAD:
        return f"head moving too much (spread {stats['head_spread']:.1f} deg)"
    if not math.isfinite(stats["width_spread"]) or stats["width_spread"] > CALIB_MAX_LENGTH_SPREAD:
        return f"ear-shoulder length unstable (spread {stats['width_spread']:.3f})"
    return None


def build_origin(geos):
    valid = [geo for geo in geos if geo is not None and geo["valid"]]
    if not valid:
        return None
    keys = POSE_KEYS + ("length", "facing")
    origin = {"side": valid[-1]["side"]}
    for key in keys:
        values = np.asarray([geo[key] for geo in valid], dtype=np.float64)
        good = values[np.isfinite(values)]
        if key == "facing":
            origin[key] = float(np.sign(np.median(good))) if len(good) else 1.0
            if origin[key] == 0.0:
                origin[key] = 1.0
            continue
        need = POINT_MIN_VISIBLE * len(valid)
        origin[key] = float(np.median(good)) if len(good) >= need else math.nan
    if not math.isfinite(origin["length"]) or origin["length"] < MIN_SHOULDER_PX:
        return None
    if not math.isfinite(origin["ear_shoulder_angle"]):
        return None
    return origin


def calibrate(geos):
    """Return (origin or None, stats, problem or None)."""
    stats = calibration_stats(geos)
    problem = calibration_problem(stats)
    origin = None if problem else build_origin(geos)
    if problem is None and origin is None:
        problem = "no usable ear and shoulder"
    return origin, stats, problem


def _delta(current, base):
    if math.isfinite(current) and math.isfinite(base):
        return current - base
    return 0.0


def features(geo, origin):
    """Change from the upright baseline. None when the ear and shoulder are not usable.

    Every value is an angle difference in degrees, or a change in a ratio that
    is already divided by the ear-shoulder length. Shifting the whole body in
    the image does not change these numbers. A hidden elbow contributes 0.
    """
    if geo is None or origin is None or not geo["valid"]:
        return None
    if not math.isfinite(geo["ear_shoulder_angle"]):
        return None
    elbow = _delta(geo["elbow_angle"], origin["elbow_angle"]) if geo["elbow_visible"] and math.isfinite(origin["elbow_angle"]) else 0.0
    values = [
        _delta(geo["ear_shoulder_angle"], origin["ear_shoulder_angle"]),
        _delta(geo["ear_horizontal"], origin["ear_horizontal"]),
        _delta(geo["ear_vertical"], origin["ear_vertical"]),
        _delta(geo["head_pitch"], origin["head_pitch"]),
        elbow,
    ]
    return np.asarray(values, dtype=np.float64)


def rule_label(feature_row, threshold):
    """upright, slouch, or slump from the signed ear-shoulder angle change.

    Positive and past the threshold: head in front of the shoulder.
    Negative and past the threshold: head behind the shoulder.
    """
    if feature_row is None:
        return "upright"
    delta = float(feature_row[ANGLE_INDEX])
    limit = float(threshold)
    if delta >= limit:
        return "slouch"
    if delta <= -limit:
        return "slump"
    return "upright"


# Live thresholds after the 2026-11-14 test. A working slouch on camera was
# only +9.9 degrees, and the fitted 17.8 degree medium bar left the lamp upright.
# Recorded slump stays a positive ear-shoulder angle; the chin stays up, so
# pitch change separates it from slouch.
LIVE_THRESHOLDS = {"sensitive": 8.0, "medium": 9.0, "dull": 14.0}
PITCH_INDEX = FEATURE_NAMES.index("d_head_pitch")
SLUMP_PITCH = 0.0
SLUMP_ANGLE = 6.0


# Round 11 upright stayed under about 0.06 down and 0.09 back. 0.15 felt dull
# and 0.08 felt too quick, so the ear bars sat at 0.12. The backward bar then
# felt slightly dull, so only the ear-back bar moved to 0.10.
# Lengths are the calibration ear-shoulder length. Positive down is lower in
# the image. Positive back is toward the chair, opposite the nose.
SLUMP_EAR_DOWN = 0.12
SLUMP_EAR_BACK = 0.10
SLUMP_SHOULDER_DOWN = 0.08
SLUMP_SHOULDER_BACK = 0.10
# A clear head drop counts as slouch even when the ear-shoulder angle has not
# reached the full bar. Round 12 head-down stayed near 0.12 ear-lengths down.
# Recorded slouch was about 0.30 or more. The live miss was +5 degrees and 0.22 down.
SLOUCH_DROP_ANGLE = 5.0
SLOUCH_EAR_DOWN = 0.18


def place_origin(geos):
    """Median ear and shoulder image position from the upright calibration."""
    valid = [geo for geo in geos if geo is not None and geo.get("valid") and "ear_x" in geo]
    if not valid:
        return None
    facing_values = [geo["facing"] for geo in valid if math.isfinite(geo.get("facing", math.nan))]
    facing = float(np.sign(np.median(facing_values))) if facing_values else 1.0
    if facing == 0.0:
        facing = 1.0
    length = float(np.median([geo["length"] for geo in valid]))
    if not math.isfinite(length) or length <= 0:
        return None
    return {
        "ear_x": float(np.median([geo["ear_x"] for geo in valid])),
        "ear_y": float(np.median([geo["ear_y"] for geo in valid])),
        "shoulder_x": float(np.median([geo["shoulder_x"] for geo in valid])),
        "shoulder_y": float(np.median([geo["shoulder_y"] for geo in valid])),
        "length": length,
        "facing": facing,
    }


def body_shift(geo, place):
    """Ear and shoulder movement from the upright image position, in ear-shoulder lengths.

    Returns (ear_down, ear_back, shoulder_down, shoulder_back), or None.
    """
    if geo is None or place is None or not geo.get("valid") or "ear_x" not in geo:
        return None
    length = place["length"]
    facing = place["facing"]

    def one(x_now, y_now, x_base, y_base):
        down = (y_now - y_base) / length
        back = -((x_now - x_base) * facing) / length
        return down, back

    ear_down, ear_back = one(geo["ear_x"], geo["ear_y"], place["ear_x"], place["ear_y"])
    shoulder_down, shoulder_back = one(geo["shoulder_x"], geo["shoulder_y"], place["shoulder_x"], place["shoulder_y"])
    return ear_down, ear_back, shoulder_down, shoulder_back


def is_slouch(angle, ear_down, angle_limit, shoulder_back=None):
    """Forward head, or a smaller angle once the head has dropped.

    A stool slid backward can raise the ear-shoulder angle while the head
    stays at the same height. That is not a slouch.
    """
    dropped = (
        ear_down is not None
        and float(angle) >= SLOUCH_DROP_ANGLE
        and float(ear_down) >= SLOUCH_EAR_DOWN
    )
    if dropped:
        return True
    if float(angle) < float(angle_limit):
        return False
    if shoulder_back is not None and ear_down is not None:
        if float(shoulder_back) > 0.30 and float(ear_down) < SLOUCH_EAR_DOWN:
            return False
    return True


def leans_back(shift):
    """True when the ear and the shoulder have both dropped and moved back."""
    if shift is None:
        return False
    ear_down, ear_back, shoulder_down, shoulder_back = shift
    return (
        ear_down > SLUMP_EAR_DOWN
        and ear_back > SLUMP_EAR_BACK
        and shoulder_down > SLUMP_SHOULDER_DOWN
        and shoulder_back > SLUMP_SHOULDER_BACK
    )


def live_label(feature_row, threshold):
    """Slouch when the ear moves forward. Slump when the chin stays up.

    The negative ear-shoulder rule missed recorded slump, because that
    posture still left the ear in front of the shoulder.
    """
    if feature_row is None:
        return "upright"
    angle = float(feature_row[ANGLE_INDEX])
    pitch = float(feature_row[PITCH_INDEX])
    if pitch <= SLUMP_PITCH and angle >= SLUMP_ANGLE:
        return "slump"
    if angle >= float(threshold):
        return "slouch"
    return "upright"


def smooth_vote(labels):
    """3 second label. labels may contain None for frames that did not vote."""
    usable = [item for item in labels if item is not None]
    if not labels or len(usable) < MIN_USABLE_FRACTION * len(labels):
        return "unsure"
    count = len(usable)
    slouch = usable.count("slouch") / count
    slump = usable.count("slump") / count
    if slouch > ALERT_HIGH:
        return "slouch"
    if slump > ALERT_HIGH:
        return "slump"
    if slouch < ALERT_LOW and slump < ALERT_LOW:
        return "upright"
    return "unsure"


def landmarks_from_row(row):
    """Rebuild a MediaPipe-style landmark list from one CSV row. Missing points get visibility 0."""
    count = max(item.value for item in P) + 1
    points = [None] * count

    class _Point:
        def __init__(self, x, y, z, visibility):
            self.x = x
            self.y = y
            self.z = z
            self.visibility = visibility

    for item in P:
        name = item.name.lower()
        raw = row.get(f"{name}_visibility", "")
        if raw is None or raw == "":
            points[item.value] = _Point(0.0, 0.0, 0.0, 0.0)
            continue
        points[item.value] = _Point(
            float(row[f"{name}_x"]),
            float(row[f"{name}_y"]),
            float(row.get(f"{name}_z") or 0.0),
            float(raw),
        )
    return points


def _fake_landmarks(side, ear, shoulder, nose, eye=None, elbow=None, visibility=1.0):
    """Normalized landmarks for tests. Coordinates are fractions of the frame."""
    count = max(item.value for item in P) + 1
    points = []

    class _Point:
        def __init__(self, x, y, visible):
            self.x = x
            self.y = y
            self.z = 0.0
            self.visibility = visibility if visible else 0.0

    for _ in range(count):
        points.append(_Point(0.0, 0.0, False))
    parts = SIDE_PARTS[side]
    mapping = {parts["ear"]: ear, parts["shoulder"]: shoulder, P.NOSE: nose}
    if eye is not None:
        mapping[parts["eye"]] = eye
    if elbow is not None:
        mapping[parts["elbow"]] = elbow
    for item, xy in mapping.items():
        points[item.value] = _Point(xy[0], xy[1], True)
    return points


def self_test():
    upright = _fake_landmarks("left", ear=(0.40, 0.30), shoulder=(0.40, 0.55), nose=(0.55, 0.34), eye=(0.52, 0.31), elbow=(0.38, 0.70))
    geo_u = side_geometry(upright, 640, 480)
    origin, stats, problem = calibrate([geo_u] * 40)
    if problem is not None or origin is None:
        raise AssertionError(problem or "no origin")
    base = features(geo_u, origin)
    if base is None or abs(base[ANGLE_INDEX]) > 1e-6:
        raise AssertionError(f"upright should be the origin, got {base}")
    slouch = _fake_landmarks("left", ear=(0.48, 0.36), shoulder=(0.40, 0.55), nose=(0.62, 0.42), eye=(0.58, 0.38), elbow=(0.46, 0.72))
    feat = features(side_geometry(slouch, 640, 480), origin)
    if feat[ANGLE_INDEX] <= 5.0:
        raise AssertionError(f"slouch angle change too small: {feat[ANGLE_INDEX]}")
    if rule_label(feat, 5.0) != "slouch" or rule_label(base, 5.0) != "upright":
        raise AssertionError("forward head should be slouch")
    slump = _fake_landmarks("left", ear=(0.32, 0.36), shoulder=(0.48, 0.55), nose=(0.58, 0.34), elbow=(0.70, 0.62))
    slump_feat = features(side_geometry(slump, 640, 480), origin)
    if slump_feat[ANGLE_INDEX] >= -5.0 or rule_label(slump_feat, 5.0) != "slump":
        raise AssertionError(f"ear behind the shoulder should be slump, got {slump_feat[ANGLE_INDEX]}")
    mild = np.array([9.9, 0.2, -0.1, 8.0, 0.0])
    if live_label(mild, LIVE_THRESHOLDS["medium"]) != "slouch":
        raise AssertionError("a 9.9 degree forward head should be slouch at the medium bar")
    reclined = np.array([12.0, 0.2, -0.05, -3.0, 0.0])
    if live_label(reclined, LIVE_THRESHOLDS["medium"]) != "slump":
        raise AssertionError("chin up with the ear still forward should be slump")
    place = {"ear_x": 200.0, "ear_y": 100.0, "shoulder_x": 180.0, "shoulder_y": 280.0, "length": 100.0, "facing": -1.0}
    same = {"valid": True, "ear_x": 200.0, "ear_y": 100.0, "shoulder_x": 180.0, "shoulder_y": 280.0}
    if leans_back(body_shift(same, place)):
        raise AssertionError("the calibration pose is not a slump")
    sunk = {"valid": True, "ear_x": 240.0, "ear_y": 140.0, "shoulder_x": 210.0, "shoulder_y": 310.0}
    if not leans_back(body_shift(sunk, place)):
        raise AssertionError("down and back together should be a slump")
    if not is_slouch(5.0, 0.22, 9.0):
        raise AssertionError("a 5 degree change with the head lower should be slouch")
    if is_slouch(5.0, 0.12, 9.0):
        raise AssertionError("a slight head drop at 5 degrees should stay upright")
    if not is_slouch(9.0, 0.0, 9.0):
        raise AssertionError("the full angle bar should still be slouch")
    if is_slouch(10.4, -0.01, 9.0, shoulder_back=0.66):
        raise AssertionError("sliding the stool back without the head dropping is not slouch")
    if not is_slouch(10.4, 0.30, 9.0, shoulder_back=0.66):
        raise AssertionError("a dropped head still counts after the stool moves back")
    forward = {"valid": True, "ear_x": 150.0, "ear_y": 140.0, "shoulder_x": 180.0, "shoulder_y": 290.0}
    if leans_back(body_shift(forward, place)):
        raise AssertionError("a forward head must not count as leaning back")
    shifted = _fake_landmarks("left", ear=(0.55, 0.40), shoulder=(0.55, 0.65), nose=(0.70, 0.44), eye=(0.67, 0.41), elbow=(0.53, 0.80))
    moved = features(side_geometry(shifted, 640, 480), origin)
    if moved is None or abs(moved[ANGLE_INDEX]) > 1e-6:
        raise AssertionError(f"sliding the body must not change the angle, got {moved}")
    far = _fake_landmarks("right", ear=(0.60, 0.30), shoulder=(0.60, 0.55), nose=(0.45, 0.34))
    # Hide the left side by using only right points; left score is 0.
    chosen, _scores = choose_side(far)
    if chosen != "right":
        raise AssertionError(chosen)
    shaky = []
    for shift in (0.0, 0.12):
        shaky.append(side_geometry(_fake_landmarks("left", ear=(0.40 + shift, 0.30), shoulder=(0.40, 0.55), nose=(0.55, 0.34)), 640, 480))
    _origin, _stats, shaky_problem = calibrate(shaky * 20)
    if shaky_problem is None:
        raise AssertionError("a moving head should fail calibration")
    print("posture_side self-test passed. No camera was opened and no file was written.")


if __name__ == "__main__":
    self_test()
