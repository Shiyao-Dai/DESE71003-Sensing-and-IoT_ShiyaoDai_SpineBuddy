"""Train an upright / slouch classifier from saved pose landmarks.

Validation is leave-one-round-out: each full round is the test set once.
Frames from the same round are never split across train and test.
Does not connect to InfluxDB, MQTT, or the ESP32.

Usage (siot env):
    python posture_train.py
    python posture_train.py --rounds 1 2
    python posture_train.py --self-test

--self-test runs the pipeline on temporary fake data, then deletes it.
It does not write into posture_data or posture_model.
"""
import csv
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import mediapipe as mp
import numpy as np

TZ = ZoneInfo("Europe/London")
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "data" / "side_view"
MODEL_DIR = HERE / "posture_model"
P = mp.solutions.pose.PoseLandmark
LANDMARKS = sorted(P, key=lambda item: item.value)
LANDMARK_NAMES = [item.name.lower() for item in LANDMARKS]
VIS_MIN = 0.5
SMOOTH_SECONDS = 3.0
MIN_SHOULDER_PX = 5.0
UNCERTAIN_LOW = 0.4
UNCERTAIN_HIGH = 0.6
KEY_ORDER = ("nose", "left_ear", "right_ear", "left_shoulder", "right_shoulder")

FEATURE_NAMES = (
    "nose_x",
    "nose_y",
    "left_ear_x",
    "left_ear_y",
    "right_ear_x",
    "right_ear_y",
    "left_ear_shoulder",
    "right_ear_shoulder",
    "nose_shoulder",
    "shoulder_width_frac",
    "left_ear_shoulder_angle",
    "right_ear_shoulder_angle",
    "nose_z",
    "left_ear_z",
    "right_ear_z",
    "nose_frame_x",
    "nose_frame_y",
    "left_ear_frame_x",
    "left_ear_frame_y",
    "right_ear_frame_x",
    "right_ear_frame_y",
    "shoulder_mid_frame_x",
    "shoulder_mid_frame_y",
    "shoulder_line_angle",
    "mouth_line_angle",
    "mouth_vs_shoulder_tilt",
    "mouth_along_shoulder",
    "vis_mouth",
    "vis_nose",
    "vis_left_ear",
    "vis_right_ear",
    "vis_left_shoulder",
    "vis_right_shoulder",
)
ANGLE_FEATURES = ("left_ear_shoulder_angle", "right_ear_shoulder_angle")
Z_FEATURES = ("nose_z", "left_ear_z", "right_ear_z")
VIS_FEATURES = (
    "vis_nose",
    "vis_left_ear",
    "vis_right_ear",
    "vis_left_shoulder",
    "vis_right_shoulder",
)
MODEL_ORDER = ("logistic_regression", "decision_tree", "random_forest", "knn")
MODEL_TITLE = {
    "angle_threshold": "ear-shoulder angle",
    "logistic_regression": "logistic regression",
    "decision_tree": "decision tree",
    "random_forest": "random forest",
    "knn": "kNN",
}


class Landmark:
    def __init__(self, x, y, z, visibility):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


def _visible_points(landmarks):
    enums = {
        "nose": P.NOSE,
        "left_ear": P.LEFT_EAR,
        "right_ear": P.RIGHT_EAR,
        "left_shoulder": P.LEFT_SHOULDER,
        "right_shoulder": P.RIGHT_SHOULDER,
    }
    found = {}
    for name, item in enums.items():
        if landmarks is None or item.value >= len(landmarks) or landmarks[item.value] is None:
            found[name] = None
            continue
        point = landmarks[item.value]
        found[name] = point if point.visibility >= VIS_MIN else None
    return found


def features_from_landmarks(landmarks, width, height):
    """Return a feature vector, or None.

    A frame is kept if any of the nose, ears, or shoulders is visible.
    Hidden points contribute 0, plus a 0/1 visibility flag.
    The frame is dropped only when all five points are hidden.
    When both shoulders are visible, shoulder width is the ruler.
    If one shoulder is missing, geometric features stay 0 and the flags remain.
    Frame x is left-to-right (0 left edge, 1 right edge). Frame y is top-to-bottom
    (0 top, 1 bottom). These are not divided by shoulder width.
    Shoulder-line and mouth-line angles are degrees from horizontal.
    Positive means the right end sits lower in the image.
    mouth_along_shoulder is 0 at the left shoulder and 1 at the right shoulder.
    Angles use pixels so a 4:3 frame does not stretch them.
    MediaPipe z is only a coarse depth cue.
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
    found = _visible_points(landmarks)
    if all(point is None for point in found.values()):
        return None
    values = {name: 0.0 for name in FEATURE_NAMES}
    for name in KEY_ORDER:
        values[f"vis_{name}"] = 0.0 if found[name] is None else 1.0
    for name in ("nose", "left_ear", "right_ear"):
        if found[name] is not None:
            values[f"{name}_frame_x"] = found[name].x
            values[f"{name}_frame_y"] = found[name].y
    left_shoulder = found["left_shoulder"]
    right_shoulder = found["right_shoulder"]
    if left_shoulder is not None and right_shoulder is not None:
        values["shoulder_mid_frame_x"] = (left_shoulder.x + right_shoulder.x) * 0.5
        values["shoulder_mid_frame_y"] = (left_shoulder.y + right_shoulder.y) * 0.5
    if left_shoulder is not None and right_shoulder is not None:
        shoulder = math.hypot(
            (left_shoulder.x - right_shoulder.x) * width,
            (left_shoulder.y - right_shoulder.y) * height,
        )
        shoulder_norm = math.hypot(
            left_shoulder.x - right_shoulder.x,
            (left_shoulder.y - right_shoulder.y) * (height / width),
        )
        if shoulder >= MIN_SHOULDER_PX and shoulder_norm >= 1e-6:
            mid_x = (left_shoulder.x + right_shoulder.x) * 0.5 * width
            mid_y = (left_shoulder.y + right_shoulder.y) * 0.5 * height
            mid_z = (left_shoulder.z + right_shoulder.z) * 0.5
            values["shoulder_width_frac"] = shoulder / width

            def offset(point):
                return ((point.x * width - mid_x) / shoulder, (point.y * height - mid_y) / shoulder)

            def span(a, b):
                return math.hypot((a.x - b.x) * width, (a.y - b.y) * height) / shoulder

            def angle(ear, shoulder_point):
                dx = (ear.x - shoulder_point.x) * width
                dy = (ear.y - shoulder_point.y) * height
                if dx == 0 and dy == 0:
                    return 0.0
                return math.degrees(math.atan2(abs(dx), -dy))

            if found["nose"] is not None:
                values["nose_x"], values["nose_y"] = offset(found["nose"])
                values["nose_shoulder"] = math.hypot(
                    found["nose"].x * width - mid_x,
                    found["nose"].y * height - mid_y,
                ) / shoulder
                values["nose_z"] = (found["nose"].z - mid_z) / shoulder_norm
            if found["left_ear"] is not None:
                values["left_ear_x"], values["left_ear_y"] = offset(found["left_ear"])
                values["left_ear_shoulder"] = span(found["left_ear"], left_shoulder)
                values["left_ear_shoulder_angle"] = angle(found["left_ear"], left_shoulder)
                values["left_ear_z"] = (found["left_ear"].z - mid_z) / shoulder_norm
            if found["right_ear"] is not None:
                values["right_ear_x"], values["right_ear_y"] = offset(found["right_ear"])
                values["right_ear_shoulder"] = span(found["right_ear"], right_shoulder)
                values["right_ear_shoulder_angle"] = angle(found["right_ear"], right_shoulder)
                values["right_ear_z"] = (found["right_ear"].z - mid_z) / shoulder_norm
            values["shoulder_line_angle"] = _line_angle(left_shoulder, right_shoulder, width, height)
            mouth_left, mouth_right = _mouth_corners(landmarks)
            if mouth_left is not None and mouth_right is not None:
                values["vis_mouth"] = 1.0
                values["mouth_line_angle"] = _line_angle(mouth_left, mouth_right, width, height)
                values["mouth_vs_shoulder_tilt"] = values["mouth_line_angle"] - values["shoulder_line_angle"]
                values["mouth_along_shoulder"] = _along_line(
                    left_shoulder, right_shoulder, mouth_left, mouth_right, width, height
                )
    ordered = tuple(values[name] for name in FEATURE_NAMES)
    if len(ordered) != len(FEATURE_NAMES):
        raise RuntimeError("Feature count does not match feature names.")
    return np.asarray(ordered, dtype=np.float64)


def _line_angle(start, end, width, height):
    """Degrees from horizontal for the line start -> end. Positive when the end is lower in the image."""
    dx = (end.x - start.x) * width
    dy = (end.y - start.y) * height
    if dx == 0 and dy == 0:
        return 0.0
    return math.degrees(math.atan2(dy, dx))


def _mouth_corners(landmarks):
    found = []
    for item in (P.MOUTH_LEFT, P.MOUTH_RIGHT):
        if landmarks is None or item.value >= len(landmarks) or landmarks[item.value] is None:
            return None, None
        point = landmarks[item.value]
        if point.visibility < VIS_MIN:
            return None, None
        found.append(point)
    return found[0], found[1]


def _along_line(start, end, mouth_left, mouth_right, width, height):
    """Where the mouth midpoint falls on the shoulder line. 0 is the left shoulder, 1 is the right."""
    sx = (end.x - start.x) * width
    sy = (end.y - start.y) * height
    denom = sx * sx + sy * sy
    if denom < 1.0:
        return 0.0
    mid_x = (mouth_left.x + mouth_right.x) * 0.5
    mid_y = (mouth_left.y + mouth_right.y) * 0.5
    mx = (mid_x - start.x) * width
    my = (mid_y - start.y) * height
    return (mx * sx + my * sy) / denom


def _blank_landmarks():
    return [Landmark(0.0, 0.0, 0.0, 0.0) for _ in LANDMARKS]


def self_test():
    points = _blank_landmarks()
    for item in (P.NOSE, P.LEFT_EAR, P.RIGHT_EAR, P.LEFT_SHOULDER, P.RIGHT_SHOULDER):
        points[item.value] = Landmark(0.5, 0.5, 0.0, 1.0)
    points[P.LEFT_SHOULDER.value] = Landmark(0.40, 0.60, 0.0, 1.0)
    points[P.RIGHT_SHOULDER.value] = Landmark(0.60, 0.60, 0.0, 1.0)
    points[P.NOSE.value] = Landmark(0.50, 0.40, -0.2, 1.0)
    points[P.LEFT_EAR.value] = Landmark(0.45, 0.42, -0.1, 1.0)
    points[P.RIGHT_EAR.value] = Landmark(0.55, 0.42, -0.1, 1.0)
    first = features_from_landmarks(points, 640, 480)
    if first is None:
        raise SystemExit("Self-test failed: these points should produce features.")
    names = {name: first[i] for i, name in enumerate(FEATURE_NAMES)}
    if abs(names["shoulder_width_frac"] - 0.2) > 1e-6:
        raise SystemExit(f"Self-test failed: shoulder-width fraction should be 0.2, got {names['shoulder_width_frac']}")
    if abs(names["nose_x"]) > 1e-6:
        raise SystemExit("Self-test failed: the nose is centred between the shoulders, so nose_x should be 0.")
    if not names["nose_y"] < 0:
        raise SystemExit("Self-test failed: a nose above the shoulders should have a negative nose_y (image y grows downward).")
    expected_angle = math.degrees(math.atan2(32.0, 86.4))
    if abs(names["left_ear_shoulder_angle"] - expected_angle) > 0.05:
        raise SystemExit(
            f"Self-test failed: left ear-shoulder angle should be {expected_angle:.3f}, got {names['left_ear_shoulder_angle']:.3f}"
        )
    if abs(names["nose_frame_x"] - 0.50) > 1e-6 or abs(names["nose_frame_y"] - 0.40) > 1e-6:
        raise SystemExit("Self-test failed: nose frame position should be x=0.50, y=0.40.")
    if abs(names["shoulder_line_angle"]) > 0.05:
        raise SystemExit(f"Self-test failed: level shoulders should have angle 0, got {names['shoulder_line_angle']}")
    points[P.NOSE.value] = Landmark(0.50, 0.40, -0.2, 0.4)
    hidden_nose = features_from_landmarks(points, 640, 480)
    if hidden_nose is None:
        raise SystemExit("Self-test failed: hiding only the nose should not drop the frame.")
    hidden = {name: hidden_nose[i] for i, name in enumerate(FEATURE_NAMES)}
    if hidden["vis_nose"] != 0.0 or hidden["nose_x"] != 0.0 or hidden["nose_y"] != 0.0 or hidden["nose_frame_x"] != 0.0:
        raise SystemExit("Self-test failed: a hidden nose should be 0 and marked invisible.")
    if abs(hidden["left_ear_shoulder_angle"] - expected_angle) > 0.05:
        raise SystemExit("Self-test failed: hiding the nose should not clear the left ear-shoulder angle.")
    for item in (P.NOSE, P.LEFT_EAR, P.RIGHT_EAR, P.LEFT_SHOULDER, P.RIGHT_SHOULDER):
        points[item.value] = Landmark(0.5, 0.5, 0.0, 0.1)
    if features_from_landmarks(points, 640, 480) is not None:
        raise SystemExit("Self-test failed: the frame should be dropped only when all five points are hidden.")
    print("Feature self-test passed.")
    run_fake_training()


def parse_time(text):
    return datetime.fromisoformat(text).timestamp()


def landmarks_from_row(row):
    points = [None] * len(LANDMARKS)
    for item, name in zip(LANDMARKS, LANDMARK_NAMES):
        raw_v = row.get(f"{name}_visibility", "")
        raw_x = row.get(f"{name}_x", "")
        raw_y = row.get(f"{name}_y", "")
        raw_z = row.get(f"{name}_z", "")
        if raw_v == "" or raw_x == "" or raw_y == "" or raw_z == "":
            points[item.value] = Landmark(0.0, 0.0, 0.0, 0.0)
        else:
            points[item.value] = Landmark(float(raw_x), float(raw_y), float(raw_z), float(raw_v))
    return points


def round_key(value):
    text = str(value).strip()
    try:
        return str(int(float(text)))
    except ValueError:
        return text


def load_rounds(directory, only_rounds=None):
    paths = sorted(path for path in directory.glob("round_*.csv") if path.name.split("_")[1].isdigit())
    if not paths:
        raise SystemExit(f"No data found. Place side-view round CSVs in data/side_view. Directory: {directory}")
    rounds = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            print(f"Empty file, skipped: {path.name}")
            continue
        missing = [f"{name}_x" for name in LANDMARK_NAMES if f"{name}_x" not in rows[0]]
        if missing:
            raise SystemExit(f"{path.name} is missing raw landmark columns, for example {missing[0]}")
        usable_x = []
        usable_y = []
        usable_t = []
        views = []
        occluded_flags = []
        n_low_visibility = 0
        for row in rows:
            if row_visibility_low(row):
                n_low_visibility += 1
            posture = row.get("posture", "")
            if posture not in ("upright", "slouch"):
                code = row.get("label", "")
                posture = {"1": "upright", "2": "slouch"}.get(code, "")
            if posture not in ("upright", "slouch"):
                continue
            features = features_from_landmarks(
                landmarks_from_row(row),
                row.get("frame_width", ""),
                row.get("frame_height", ""),
            )
            if features is None:
                continue
            usable_x.append(features)
            usable_y.append(posture)
            usable_t.append(parse_time(row["timestamp"]))
            views.append(row.get("view", ""))
            occlusion = (row.get("occlusion") or "none").strip().lower()
            occluded_flags.append(occlusion not in ("", "none") or row_visibility_low(row))
        view = rows[0].get("view", "")
        light = rows[0].get("light", "")
        round_id = rows[0].get("round_id", path.stem)
        X = np.vstack(usable_x) if usable_x else np.zeros((0, len(FEATURE_NAMES)))
        y = np.asarray(usable_y, dtype=object)
        t = np.asarray(usable_t, dtype=np.float64)
        view_arr = np.asarray(views, dtype=object)
        occluded = np.asarray(occluded_flags, dtype=bool)
        if len(t) > 1:
            order = np.argsort(t, kind="mergesort")
            X, y, t, view_arr, occluded = X[order], y[order], t[order], view_arr[order], occluded[order]
        rounds.append(
            {
                "round_id": str(round_id),
                "view": view,
                "light": light,
                "occlusion": (rows[0].get("occlusion") or "none").strip().lower() or "none",
                "path": path,
                "started": rows[0].get("timestamp", ""),
                "n_raw": len(rows),
                "n_low_visibility": n_low_visibility,
                "n_upright_raw": sum(1 for row in rows if row.get("posture") == "upright" or row.get("label") == "1"),
                "n_slouch_raw": sum(1 for row in rows if row.get("posture") == "slouch" or row.get("label") == "2"),
                "X": X,
                "y": y,
                "t": t,
                "views": view_arr,
                "occluded": occluded,
            }
        )
        print(
            f"Loaded round {round_id} {view} {light} occlusion {rounds[-1]['occlusion']}: "
            f"{len(rows)} saved, {len(usable_y)} kept, {int(np.sum(occluded))} occluded"
        )
    if only_rounds is not None:
        wanted = {round_key(item) for item in only_rounds}
        present = {round_key(item["round_id"]) for item in rounds}
        missing = sorted(wanted - present, key=lambda item: int(item) if item.isdigit() else item)
        if missing:
            raise SystemExit(f"These rounds were not found: {', '.join(missing)}")
        rounds = [item for item in rounds if round_key(item["round_id"]) in wanted]
    if len(rounds) < 2:
        raise SystemExit("Need at least 2 rounds for leave-one-round-out. Not enough data, so nothing was trained.")
    return rounds


def row_visibility_low(row):
    for name in ("nose", "left_ear", "right_ear", "left_shoulder", "right_shoulder"):
        raw = row.get(f"{name}_visibility", "")
        if raw == "":
            return True
        try:
            if float(raw) < VIS_MIN:
                return True
        except ValueError:
            return True
    return False


def loss_rate(item):
    if item["n_raw"] == 0:
        return None
    return item["n_low_visibility"] / item["n_raw"]


def rolling_mean(times, values, window):
    out = np.empty(len(values), dtype=np.float64)
    start = 0
    for index, stamp in enumerate(times):
        limit = stamp - window
        while start < index and times[start] < limit:
            start += 1
        out[index] = float(np.mean(values[start : index + 1]))
    return out


def binary_rates(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    total = len(y_true)
    accuracy = None if total == 0 else float(np.mean(y_true == y_pred))
    slouch = y_true == "slouch"
    upright = y_true == "upright"
    recall = None if not np.any(slouch) else float(np.mean(y_pred[slouch] == "slouch"))
    false_rate = None if not np.any(upright) else float(np.mean(y_pred[upright] == "slouch"))
    return {
        "accuracy": accuracy,
        "slouch_recall": recall,
        "upright_fpr": false_rate,
        "n": int(total),
        "n_slouch": int(np.sum(slouch)),
        "n_upright": int(np.sum(upright)),
    }


def per_view(views, y_true, y_pred):
    found = {}
    for view in sorted(set(views.tolist())):
        mask = views == view
        found[str(view)] = binary_rates(y_true[mask], y_pred[mask])
    return found


def worst_view(view_metrics):
    ranked = [(name, item["accuracy"], item["n"]) for name, item in view_metrics.items() if item["accuracy"] is not None]
    if not ranked:
        return None, None
    worst = min(item[1] for item in ranked)
    names = [item[0] for item in ranked if item[1] == worst]
    return ", ".join(names), worst


def fit_angle_threshold(angles, y):
    y_slouch = np.asarray(y) == "slouch"
    lo = float(np.min(angles))
    hi = float(np.max(angles))
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise RuntimeError("Angle values are not finite.")
    grid = np.array([lo]) if hi == lo else np.linspace(lo, hi, 201)
    best = None
    for direction in ("above", "below"):
        for threshold in grid:
            if direction == "above":
                pred = np.where(angles >= threshold, "slouch", "upright")
            else:
                pred = np.where(angles <= threshold, "slouch", "upright")
            rates = binary_rates(y, pred)
            rank = (
                -1 if rates["accuracy"] is None else rates["accuracy"],
                -1 if rates["slouch_recall"] is None else rates["slouch_recall"],
                1 if rates["upright_fpr"] is None else -rates["upright_fpr"],
            )
            if best is None or rank > best[0]:
                best = (rank, direction, float(threshold))
    return {"direction": best[1], "threshold": best[2], "train_accuracy": best[0][0]}


def apply_angle_threshold(angles, spec):
    if spec["direction"] == "above":
        return np.where(angles >= spec["threshold"], "slouch", "upright")
    return np.where(angles <= spec["threshold"], "slouch", "upright")


def reliable_angle(X):
    """Mean ear-shoulder angle. A side is skipped when its ear or shoulder is hidden. NaN if neither side is usable."""
    left = X[:, FEATURE_NAMES.index("left_ear_shoulder_angle")]
    right = X[:, FEATURE_NAMES.index("right_ear_shoulder_angle")]
    left_ok = (X[:, FEATURE_NAMES.index("vis_left_ear")] > 0.5) & (
        X[:, FEATURE_NAMES.index("vis_left_shoulder")] > 0.5
    )
    right_ok = (X[:, FEATURE_NAMES.index("vis_right_ear")] > 0.5) & (
        X[:, FEATURE_NAMES.index("vis_right_shoulder")] > 0.5
    )
    angle = np.full(len(X), np.nan, dtype=np.float64)
    both = left_ok & right_ok
    angle[both] = (left[both] + right[both]) / 2.0
    only_left = left_ok & ~right_ok
    only_right = right_ok & ~left_ok
    angle[only_left] = left[only_left]
    angle[only_right] = right[only_right]
    return angle


def rolling_mean_nan(times, values, window):
    out = np.full(len(values), np.nan, dtype=np.float64)
    start = 0
    for index, stamp in enumerate(times):
        limit = stamp - window
        while start < index and times[start] < limit:
            start += 1
        good = values[start : index + 1]
        good = good[np.isfinite(good)]
        if len(good):
            out[index] = float(np.mean(good))
    return out


def accuracy_on(y_true, y_pred, mask):
    if not np.any(mask):
        return None
    chosen = mask & (np.asarray(y_pred) != "unsure")
    if not np.any(chosen):
        return None
    return float(np.mean(np.asarray(y_pred)[chosen] == np.asarray(y_true)[chosen]))


def unsure_rate(y_pred, mask):
    if not np.any(mask):
        return None
    return float(np.mean(np.asarray(y_pred)[mask] == "unsure"))


def new_sklearn_model(name, n_train):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    if name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=4000, class_weight="balanced", random_state=0),
                ),
            ]
        )
    if name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=0,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=30,
            max_depth=4,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=0,
            n_jobs=1,
        )
    if name == "knn":
        k = min(15, max(1, n_train // 4))
        if k % 2 == 0 and k > 1:
            k -= 1
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=k, weights="distance")),
            ]
        )
    raise KeyError(name)


def slouch_probability(model, X):
    classes = [str(item) for item in model.classes_]
    if "slouch" not in classes:
        raise RuntimeError(f"Model classes do not include slouch: {classes}")
    return model.predict_proba(X)[:, classes.index("slouch")]


def time_predict(predict_one, n):
    if n <= 0:
        return None
    predict_one(0)
    import time

    start = time.perf_counter()
    for index in range(n):
        predict_one(index)
    return (time.perf_counter() - start) / n * 1000.0


def pool_metrics(folds, pred_key, view_key="views"):
    y_true = np.concatenate([fold["y"] for fold in folds]) if folds else np.asarray([])
    y_pred = np.concatenate([fold[pred_key] for fold in folds]) if folds else np.asarray([])
    views = np.concatenate([fold[view_key] for fold in folds]) if folds else np.asarray([])
    rates = binary_rates(y_true, y_pred)
    views_metrics = per_view(views, y_true, y_pred) if len(y_true) else {}
    worst_name, worst_acc = worst_view(views_metrics)
    rates["per_view"] = views_metrics
    rates["worst_view"] = worst_name
    rates["worst_view_accuracy"] = worst_acc
    return rates


def leave_one_round_out(rounds):
    results = {name: [] for name in ("angle_threshold",) + MODEL_ORDER}
    timings = {name: [] for name in results}
    for hold in rounds:
        train = [item for item in rounds if item["path"] != hold["path"]]
        if hold["X"].shape[0] == 0:
            print(f"Round {hold['round_id']} has no usable frames. Skipping this fold.")
            continue
        X_train = np.vstack([item["X"] for item in train])
        y_train = np.concatenate([item["y"] for item in train])
        if len(set(y_train.tolist())) < 2:
            print(f"Holding out round {hold['round_id']} leaves only one posture in training. Skipping this fold.")
            continue
        X_test = hold["X"]
        y_test = hold["y"]
        angles_train = reliable_angle(X_train)
        train_ok = np.isfinite(angles_train)
        sample_n = min(80, len(y_test))
        if int(np.sum(train_ok)) >= 2 and len(set(y_train[train_ok].tolist())) >= 2:
            spec = fit_angle_threshold(angles_train[train_ok], y_train[train_ok])
            angles_test = reliable_angle(X_test)
            pred = np.full(len(y_test), "miss", dtype=object)
            ok = np.isfinite(angles_test)
            if np.any(ok):
                pred[ok] = apply_angle_threshold(angles_test[ok], spec)
            smooth_angles = rolling_mean_nan(hold["t"], angles_test, SMOOTH_SECONDS)
            pred_smooth = np.full(len(y_test), "miss", dtype=object)
            ok_smooth = np.isfinite(smooth_angles)
            if np.any(ok_smooth):
                pred_smooth[ok_smooth] = apply_angle_threshold(smooth_angles[ok_smooth], spec)
            pred_band = pred_smooth.copy()
            pred_band[~ok_smooth] = "unsure"

            def predict_angle(index, spec=spec, angles=angles_test):
                if not np.isfinite(angles[index]):
                    return
                apply_angle_threshold(angles[index : index + 1], spec)

            results["angle_threshold"].append(
                {
                    "round_id": hold["round_id"],
                    "view": hold["view"],
                    "y": y_test,
                    "views": hold["views"],
                    "occluded": hold["occluded"],
                    "pred": pred,
                    "pred_smooth": pred_smooth,
                    "pred_band": pred_band,
                    "detail": spec,
                }
            )
            timings["angle_threshold"].append(time_predict(predict_angle, sample_n))
        else:
            print(f"Round {hold['round_id']}: training angles are not reliable. Skipping the angle baseline for this fold.")

        for name in MODEL_ORDER:
            model = new_sklearn_model(name, len(y_train))
            try:
                model.fit(X_train, y_train)
            except ValueError as exc:
                print(f"{MODEL_TITLE[name]} failed while holding out round {hold['round_id']}: {exc}")
                continue
            pred = model.predict(X_test)
            probability = slouch_probability(model, X_test)
            smooth_probability = rolling_mean(hold["t"], probability, SMOOTH_SECONDS)
            pred_smooth = np.where(smooth_probability >= 0.5, "slouch", "upright")
            pred_band = np.full(len(y_test), "unsure", dtype=object)
            pred_band[smooth_probability > UNCERTAIN_HIGH] = "slouch"
            pred_band[smooth_probability < UNCERTAIN_LOW] = "upright"
            fitted = model

            def predict_model(index, fitted=fitted, X_test=X_test):
                fitted.predict(X_test[index : index + 1])

            detail = {"n_train": int(len(y_train))}
            if name == "knn":
                detail["n_neighbors"] = int(model.get_params()["clf__n_neighbors"])
            results[name].append(
                {
                    "round_id": hold["round_id"],
                    "view": hold["view"],
                    "y": y_test,
                    "views": hold["views"],
                    "occluded": hold["occluded"],
                    "pred": pred,
                    "pred_smooth": pred_smooth,
                    "pred_band": pred_band,
                    "detail": detail,
                }
            )
            timings[name].append(time_predict(predict_model, sample_n))
        print(f"Held out round {hold['round_id']} ({hold['view']} / {hold['light']}).")
    summaries = {}
    for name, folds in results.items():
        if not folds:
            continue
        frame = pool_metrics(folds, "pred")
        smooth = pool_metrics(folds, "pred_smooth")
        y_all = np.concatenate([fold["y"] for fold in folds])
        occluded = np.concatenate([fold["occluded"] for fold in folds])
        pred_smooth = np.concatenate([fold["pred_smooth"] for fold in folds])
        pred_band = np.concatenate([fold["pred_band"] for fold in folds])
        measured = [item for item in timings[name] if item is not None]
        summaries[name] = {
            "frame": frame,
            "smooth": smooth,
            "clear_accuracy": accuracy_on(y_all, pred_smooth, ~occluded),
            "occluded_accuracy": accuracy_on(y_all, pred_band, occluded),
            "occluded_uncertain_rate": unsure_rate(pred_band, occluded),
            "infer_ms": None if not measured else float(np.mean(measured)),
            "folds": [
                {
                    "round_id": fold["round_id"],
                    "view": fold["view"],
                    "frame": binary_rates(fold["y"], fold["pred"]),
                    "smooth": binary_rates(fold["y"], fold["pred_smooth"]),
                    "detail": fold["detail"],
                }
                for fold in folds
            ],
        }
    return summaries


def selection_rank(summary):
    smooth = summary["smooth"]["accuracy"]
    recall = summary["smooth"]["slouch_recall"]
    false_rate = summary["smooth"]["upright_fpr"]
    return (
        -1 if smooth is None else smooth,
        -1 if recall is None else recall,
        1 if false_rate is None else -false_rate,
    )


def choose_model(summaries):
    names = [name for name in MODEL_ORDER if name in summaries]
    if not names:
        return None
    return max(names, key=lambda name: selection_rank(summaries[name]))


def refit_winner(name, rounds):
    X = np.vstack([item["X"] for item in rounds if item["X"].shape[0]])
    y = np.concatenate([item["y"] for item in rounds if item["X"].shape[0]])
    if name == "angle_threshold":
        angles = reliable_angle(X)
        ok = np.isfinite(angles)
        spec = fit_angle_threshold(angles[ok], y[ok])
        return {"kind": "angle_threshold", **spec}
    model = new_sklearn_model(name, len(y))
    model.fit(X, y)
    payload = {"kind": "sklearn", "model": model}
    if name == "knn":
        payload["n_neighbors"] = int(model.get_params()["clf__n_neighbors"])
    return payload


def plain(value):
    if value is None:
        return None
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def pct(value):
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def ms(value):
    if value is None:
        return "n/a"
    return f"{value:.3f} ms"


def view_text(summary):
    name = summary["worst_view"]
    if name is None:
        return "n/a"
    parts = []
    for one in str(name).split(", "):
        item = summary["per_view"].get(one, {})
        n = item.get("n")
        suffix = "" if n is None else f" ({n} frames)"
        parts.append(f"{one} {pct(item.get('accuracy'))}{suffix}")
    return ", ".join(parts)


def result_order(summaries):
    return ["angle_threshold"] + [name for name in MODEL_ORDER if name in summaries]


def markdown_table(summaries):
    lines = [
        "| model | accuracy | slouch recall | upright false-alarm rate | worst view | ms per frame | smoothed 3s accuracy | occluded accuracy |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in result_order(summaries):
        item = summaries[name]
        frame = item["frame"]
        lines.append(
            "| {title} | {acc} | {recall} | {fpr} | {worst} | {infer} | {smooth} | {occluded} |".format(
                title=MODEL_TITLE[name],
                acc=pct(frame["accuracy"]),
                recall=pct(frame["slouch_recall"]),
                fpr=pct(frame["upright_fpr"]),
                worst=view_text(frame),
                infer=ms(item["infer_ms"]),
                smooth=pct(item["smooth"]["accuracy"]),
                occluded=pct(item["occluded_accuracy"]),
            )
        )
    return "\n".join(lines)


def results_frame(summaries):
    import pandas as pd

    rows = []
    for name in result_order(summaries):
        item = summaries[name]
        frame = item["frame"]
        rows.append(
            {
                "model": MODEL_TITLE[name],
                "accuracy": pct(frame["accuracy"]),
                "slouch_recall": pct(frame["slouch_recall"]),
                "upright_false_alarm_rate": pct(frame["upright_fpr"]),
                "worst_view": view_text(frame),
                "ms_per_frame": ms(item["infer_ms"]),
                "smoothed_3s_accuracy": pct(item["smooth"]["accuracy"]),
                "unoccluded_accuracy": pct(item["clear_accuracy"]),
                "occluded_accuracy": pct(item["occluded_accuracy"]),
                "occluded_uncertain_rate": pct(item["occluded_uncertain_rate"]),
            }
        )
    return pd.DataFrame(rows)


def write_report(rounds, summaries, winner, trained_at, out_path):
    counts = []
    for item in rounds:
        rate = loss_rate(item)
        counts.append(
            f"| {item['round_id']} | {item['view']} | {item['light']} | {item.get('occlusion', 'none')} | "
            f"{item['n_upright_raw']} | {item['n_slouch_raw']} | {pct(rate)} | {item['started']} |"
        )
    feature_lines = [
        "- Nose, left ear, and right ear position relative to the shoulder midpoint, divided by shoulder width. Image y grows downward, so a nose above the shoulders has a negative y. Hidden points are 0.",
        "- Left ear-to-shoulder and right ear-to-shoulder distance, divided by shoulder width. 0 if a point is hidden.",
        "- Nose-to-shoulder-midpoint distance, divided by shoulder width.",
        "- Shoulder width as a fraction of the frame width. It grows when the person leans toward the camera. 0 if both shoulders are not visible.",
        "- Left and right ear-to-shoulder angle from vertical, in degrees. 0 means the ear is directly above the shoulder. This is the baseline feature. Hidden sides are 0, and the baseline does not treat that 0 as upright.",
        "- nose_z, left_ear_z, right_ear_z: MediaPipe z relative to the shoulder midpoint, divided by shoulder width. Depth is coarse and only a reference.",
        "- Frame x/y of the nose, ears, and shoulder midpoint. x is left to right, y is top to bottom, 0 is the top or left edge, 1 is the bottom or right edge. Not divided by shoulder width. y grows when the person drops in the frame. Seat height shifts these y values.",
        "- shoulder_line_angle and mouth_line_angle: degrees from horizontal. 0 is level. Positive means the right end is lower in the image.",
        "- mouth_vs_shoulder_tilt: extra tilt of the mouth line relative to the shoulder line. mouth_along_shoulder: where the mouth midpoint sits on the shoulder line, 0 at the left shoulder and 1 at the right.",
        "- vis_nose, vis_left_ear, vis_right_ear, vis_left_shoulder, vis_right_shoulder: 1 if that point is visible, else 0.",
        "- Positions and distances are divided by shoulder width so they do not depend on how far the person is from the camera or how large they are in the frame.",
    ]
    warning = []
    if len(rounds) < 4:
        warning.append(f"Only {len(rounds)} rounds, fewer than the suggested 4. Treat the scores as preliminary.")
    views = {}
    for item in rounds:
        views.setdefault(item["view"], []).append(item["round_id"])
    repeated = [f"{view} (rounds {', '.join(ids)})" for view, ids in views.items() if len(ids) > 1]
    if repeated:
        warning.append(
            "These views were recorded more than once: "
            + "; ".join(repeated)
            + ". Leave-one-round-out still trains on the other rounds of the same view, so that view's accuracy is not a fully unseen angle."
        )
    used = sum(len(item["y"]) for item in rounds)
    raw = sum(item["n_raw"] for item in rounds)
    lines = [
        f"Trained (London): {trained_at}",
        "Validation: leave-one-round-out. Each full round is tested once. Frames from one round are not split into train and test.",
        "Smoothing: last 3 seconds. Classifiers average the slouch probability; at least 0.5 means slouch. The angle baseline averages the reliable angle over 3 seconds, then applies the threshold fit on that fold's training rounds.",
        "Occlusion: the round label is not none, or any of nose/ears/shoulders has visibility < 0.5. Occluded accuracy counts only decided frames: slouch probability > 0.6 is slouch, < 0.4 is upright, and 0.4 to 0.6 is unsure and is left out of the denominator. The angle baseline has no probability; no reliable angle in the last 3 seconds counts as unsure.",
        "Per-frame time: mean of single-row predict calls on each fold's test frames. MediaPipe landmark time is not included.",
        "Model choice: logistic regression, decision tree, random forest, and kNN. Rank by 3-second smoothed accuracy, then slouch recall, then a lower upright false-alarm rate. The angle threshold is a baseline and is not selected.",
        f"Selected: {MODEL_TITLE.get(winner, winner)}. The saved model is refit on every usable frame. The accuracies above are leave-one-round-out, not this refit's score on its own training frames.",
        f"Usable frames {used} / saved frames {raw}. A frame is dropped only when nose, both ears, and both shoulders are all invisible. Hidden points are stored as 0 with a visibility flag.",
        "",
        "Data",
        "",
        "| round | view | light | occlusion | upright frames | slouch frames | keypoint loss | time (London) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *counts,
        "",
        "Keypoint loss is the share of frames in that round where at least one of nose, ears, or shoulders has visibility < 0.5, or no person was found. Those frames are still used unless all five points are missing.",
        "",
        "Accuracy by view (leave-one-round-out, single frame)",
        "",
    ]
    for name in result_order(summaries):
        lines.append(f"{MODEL_TITLE[name]}")
        lines.append("")
        lines.append("| view | accuracy | frames |")
        lines.append("| --- | --- | --- |")
        for view, item in summaries[name]["frame"]["per_view"].items():
            lines.append(f"| {view} | {pct(item['accuracy'])} | {item['n']} |")
        lines.append("")
        lines.append(
            f"unoccluded accuracy {pct(summaries[name]['clear_accuracy'])}; "
            f"occluded accuracy {pct(summaries[name]['occluded_accuracy'])}; "
            f"occluded unsure {pct(summaries[name]['occluded_uncertain_rate'])}."
        )
        lines.append("")
    lines.extend(
        [
        "Features",
        "",
        *feature_lines,
        "",
        "Results",
        "",
        markdown_table(summaries),
        "",
        "Other metrics after 3-second smoothing",
        "",
        "| model | accuracy | slouch recall | upright false-alarm rate | worst view |",
        "| --- | --- | --- | --- | --- |",
        ]
    )
    for name in ["angle_threshold"] + [item for item in MODEL_ORDER if item in summaries]:
        if name not in summaries:
            continue
        smooth = summaries[name]["smooth"]
        lines.append(
            f"| {MODEL_TITLE[name]} | {pct(smooth['accuracy'])} | {pct(smooth['slouch_recall'])} | "
            f"{pct(smooth['upright_fpr'])} | {view_text(smooth)} |"
        )
    if warning:
        lines.extend(["", "Notes", ""])
        lines.extend(f"- {item}" for item in warning)
    lines.append("")
    text = "\n".join(lines)
    out_path.write_text(text + "\n", encoding="utf-8")
    return text


def save_outputs(rounds, summaries, winner, trained_at, model_dir, quiet=False):
    import joblib

    model_dir.mkdir(parents=True, exist_ok=True)
    fitted = refit_winner(winner, rounds)
    bundle = {
        "model_name": winner,
        "model_title": MODEL_TITLE.get(winner, winner),
        "trained_at": trained_at,
        "feature_names": list(FEATURE_NAMES),
        "z_features_are_reference_only": list(Z_FEATURES),
        "smooth_seconds": SMOOTH_SECONDS,
        "decision_threshold": 0.5,
        "uncertain_low": UNCERTAIN_LOW,
        "uncertain_high": UNCERTAIN_HIGH,
        "classes": ["upright", "slouch"],
        "kind": fitted["kind"],
        "validation": "leave_one_round_out",
        "normalization": "Pixel distance between the shoulders. Positions and distances are divided by shoulder width. Angles use pixels and are not divided by shoulder width.",
    }
    if fitted["kind"] == "sklearn":
        bundle["model"] = fitted["model"]
        if "n_neighbors" in fitted:
            bundle["n_neighbors"] = fitted["n_neighbors"]
    else:
        bundle["angle_features"] = list(ANGLE_FEATURES)
        bundle["direction"] = fitted["direction"]
        bundle["threshold"] = fitted["threshold"]
    model_path = model_dir / "best_model.joblib"
    joblib.dump(bundle, model_path)
    feature_path = model_dir / "feature_list.json"
    feature_path.write_text(
        json.dumps(
            {
                "trained_at": trained_at,
                "model_name": winner,
                "feature_names": list(FEATURE_NAMES),
                "z_features_are_reference_only": list(Z_FEATURES),
                "normalization": bundle["normalization"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    metrics_path = model_dir / "metrics.json"
    payload = {
        "trained_at": trained_at,
        "validation": "leave_one_round_out",
        "smooth_seconds": SMOOTH_SECONDS,
        "selected_model": winner,
        "selection_rule": "3-second smoothed accuracy, then slouch recall, then a lower upright false-alarm rate. The angle threshold is not eligible.",
        "rounds": [
            {
                "round_id": item["round_id"],
                "view": item["view"],
                "light": item["light"],
                "started_london": item["started"],
                "n_raw": item["n_raw"],
                "n_upright_raw": item["n_upright_raw"],
                "n_slouch_raw": item["n_slouch_raw"],
                "n_used": int(len(item["y"])),
                "loss_rate_any_keypoint": loss_rate(item),
            }
            for item in rounds
        ],
        "models": plain(summaries),
    }
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = model_dir / "report.txt"
    table = results_frame(summaries)
    table_path = model_dir / "results.csv"
    table.to_csv(table_path, index=False, encoding="utf-8-sig")
    report_text = write_report(rounds, summaries, winner, trained_at, report_path)
    if quiet:
        return
    print("\n" + report_text)
    print("\n" + table.to_string(index=False))
    print(f"Results table: {table_path}")
    print(f"\nModel: {model_path}")
    print(f"Features: {feature_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Report: {report_path}")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--rounds", nargs="+", default=None, help="round ids to train on, for example 1 2")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    try:
        import joblib  # noqa: F401
        import sklearn  # noqa: F401
        import pandas  # noqa: F401
    except ModuleNotFoundError:
        raise SystemExit(
            "scikit-learn or pandas is not installed in the siot env. Do not train yet. "
            "Do not upgrade mediapipe, and do not upgrade numpy to 2.x."
        )
    rounds = load_rounds(args.data, args.rounds)
    if len(rounds) < 4:
        print(f"Only {len(rounds)} rounds, fewer than the suggested 4. Training anyway; treat the scores as preliminary.")
    summaries = leave_one_round_out(rounds)
    winner = choose_model(summaries)
    if winner is None:
        raise SystemExit("No model finished leave-one-round-out. Nothing was saved.")
    trained_at = datetime.now(TZ).isoformat(timespec="seconds")
    save_outputs(rounds, summaries, winner, trained_at, args.model_dir)


def listed_files(directory):
    if not directory.exists():
        return set()
    return {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}


def write_fake_csv(directory, round_id, view, light, occlusion, seed):
    rng = np.random.default_rng(seed)
    path = directory / f"round_{round_id:02d}_{view}_{light}_{occlusion}_fake.csv"
    fields = [
        "timestamp",
        "label",
        "posture",
        "round_id",
        "view",
        "light",
        "occlusion",
        "frame_width",
        "frame_height",
    ]
    for name in LANDMARK_NAMES:
        fields.extend((f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_visibility"))
    start = datetime(2026, 11, 8, 12, 0, tzinfo=TZ)
    frame_index = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        plan = [("upright", "1", False)] * 40 + [("slouch", "2", True)] * 40 + [("upright", "1", False)] * 3
        for posture, label, slouch in plan:
            row = {name: "" for name in fields}
            row["timestamp"] = (start + timedelta(milliseconds=40 * frame_index)).isoformat(timespec="milliseconds")
            row["label"] = label
            row["posture"] = posture
            row["round_id"] = round_id
            row["view"] = view
            row["light"] = light
            row["occlusion"] = occlusion
            row["frame_width"] = 640
            row["frame_height"] = 480
            hide_all = frame_index >= 80
            ear_y = 0.50 if slouch else 0.42
            ear_x_shift = 0.04 if slouch else 0.0
            points = {
                "left_shoulder": (0.40, 0.60, 0.0, 0.99),
                "right_shoulder": (0.60, 0.60, 0.0, 0.99),
                "nose": (0.50, 0.36 if not slouch else 0.48, -0.2, 0.99),
                "left_ear": (0.45 - ear_x_shift, ear_y, -0.1, 0.99),
                "right_ear": (0.55 + ear_x_shift, ear_y, -0.1, 0.99),
            }
            if occlusion == "hand" and frame_index % 2 == 0:
                points["left_ear"] = (0.45, ear_y, -0.1, 0.2)
            for name, (x, y, z, visibility) in points.items():
                jitter = 0.0 if hide_all else float(rng.normal(0, 0.002))
                row[f"{name}_x"] = f"{x + jitter:.6f}"
                row[f"{name}_y"] = f"{y + jitter:.6f}"
                row[f"{name}_z"] = f"{z:.6f}"
                row[f"{name}_visibility"] = "0.0500" if hide_all else f"{visibility:.4f}"
            for name in LANDMARK_NAMES:
                if f"{name}_visibility" not in row or row[f"{name}_visibility"] == "":
                    row[f"{name}_x"] = "0"
                    row[f"{name}_y"] = "0"
                    row[f"{name}_z"] = "0"
                    row[f"{name}_visibility"] = "0"
            writer.writerow(row)
            frame_index += 1
    return path


def run_fake_training():
    import tempfile

    before_data = listed_files(DATA_DIR)
    before_model = listed_files(MODEL_DIR)
    with tempfile.TemporaryDirectory(prefix="posture_fake_") as temp_name:
        root = Path(temp_name)
        data_dir = root / "data"
        model_dir = root / "model"
        data_dir.mkdir()
        rounds = (
            (1, "left", "bright", "none", 1),
            (2, "right", "bright", "none", 2),
            (3, "left", "bright", "none", 3),
            (4, "left", "bright", "hand", 4),
        )
        for round_id, view, light, occlusion, seed in rounds:
            write_fake_csv(data_dir, round_id, view, light, occlusion, seed)
        loaded = load_rounds(data_dir)
        summaries = leave_one_round_out(loaded)
        winner = choose_model(summaries)
        if winner is None:
            raise SystemExit("Self-test failed: fake data did not produce a model.")
        trained_at = datetime.now(TZ).isoformat(timespec="seconds")
        save_outputs(loaded, summaries, winner, trained_at, model_dir, quiet=True)
        table = (model_dir / "results.csv").read_text(encoding="utf-8-sig")
        if "occluded_accuracy" not in table:
            raise SystemExit("Self-test failed: results table has no occluded_accuracy column.")
        if not (model_dir / "best_model.joblib").exists():
            raise SystemExit("Self-test failed: model file was not written.")
    if listed_files(DATA_DIR) != before_data or listed_files(MODEL_DIR) != before_model:
        raise SystemExit("Self-test failed: fake files were left in posture_data or posture_model.")
    print("Fake-data pipeline passed. Temporary files were deleted. posture_data and posture_model were not changed.")
    print("Those numbers were random fake data, not a posture result.")


if __name__ == "__main__":
    main()
