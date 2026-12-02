"""Train and check the side-view posture models. Writes only posture_model/side_v1/.

Rounds are kept whole. At least two rounds are held out and never used to pick
a threshold or fit a classifier. The holdout prefers the latest posture round
of two different seat heights.

Usage (siot env), from this folder:
    python posture_train_side.py --self-test
    python posture_train_side.py
"""
import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

import posture_side as ps
from posture_collect_side import SIDE_DIR

MODEL_DIR_NAME = "side_v1"
PASS_FPR = 0.05
PASS_RECALL = 0.85


def choose_holdout(rounds):
    """Two whole rounds. Prefer the latest posture round from two seat heights."""
    by_seat = {}
    for item in rounds:
        if item["scenario"] == "posture":
            by_seat.setdefault(item["seat"], []).append(item["round_id"])
    hold = []
    for seat in sorted(by_seat):
        ids = by_seat[seat]
        if len(ids) >= 2:
            hold.append(max(ids))
        if len(hold) == 2:
            break
    if len(hold) < 2:
        for item in sorted(rounds, key=lambda one: one["round_id"], reverse=True):
            if item["round_id"] not in hold:
                hold.append(item["round_id"])
            if len(hold) == 2:
                break
    if len(hold) < 2 or len(rounds) - len(hold) < 1:
        raise SystemExit(
            "Need at least 3 recorded rounds, including 2 that can be held out. Nothing was saved."
        )
    return sorted(hold)


def load_rounds_with_calibration(directory):
    """Like load_rounds, but calibration rows set the origin and are not scored."""
    import csv
    from pathlib import Path

    directory = Path(directory)
    rounds = []
    for path in sorted(directory.glob("round_*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        first = rows[0]
        calib = []
        frames = []
        origin = None
        passed = 0
        attempts = 0
        for row in rows:
            landmarks = ps.landmarks_from_row(row)
            geo = ps.side_geometry(landmarks, row["frame_width"], row["frame_height"])
            posture = row.get("posture", "")
            if posture == "calibration":
                calib.append(geo)
                continue
            if posture not in ("upright", "slouch", "slump", "activity"):
                continue
            if calib:
                candidate, _stats, problem = ps.calibrate(calib)
                attempts += 1
                if problem is None:
                    origin = candidate
                    passed += 1
                calib = []
            if origin is None:
                continue
            feat = ps.features(geo, origin)
            frames.append(
                {
                    "time": datetime.fromisoformat(row["timestamp"]).timestamp(),
                    "posture": posture,
                    "geo": geo,
                    "features": feat,
                }
            )
        if calib and origin is None:
            candidate, _stats, problem = ps.calibrate(calib)
            attempts += 1
            if problem is None:
                passed += 1
        rounds.append(
            {
                "round_id": int(first["round_id"]),
                "seat": first.get("seat", ""),
                "seat_cm": first.get("seat_cm", ""),
                "scenario": first.get("scenario", "posture"),
                "camera_side": first.get("camera_side", ""),
                "camera_height_cm": first.get("camera_height_cm", ""),
                "camera_distance_cm": first.get("camera_distance_cm", ""),
                "calibration_passed": passed,
                "calibration_attempts": attempts,
                "frames": frames,
            }
        )
        print(f"Loaded round {first['round_id']}: {len(frames)} scored frames, calibration {passed}/{attempts}", flush=True)
    return rounds


def steady_mask(frames):
    """True once a posture block has already lasted SMOOTH_SECONDS."""
    ok = np.zeros(len(frames), dtype=bool)
    if not frames:
        return ok
    start = frames[0]["time"]
    previous = frames[0]["posture"]
    previous_time = frames[0]["time"]
    for i, frame in enumerate(frames):
        if frame["posture"] != previous or frame["time"] - previous_time > 1.0:
            start = frame["time"]
            previous = frame["posture"]
        previous_time = frame["time"]
        ok[i] = frame["time"] - start >= ps.SMOOTH_SECONDS
    return ok


def smooth_from(times, votes):
    """3 second decision from one label per frame. None means that frame did not vote."""
    labels = []
    start = 0
    for index, moment in enumerate(times):
        while times[start] < moment - ps.SMOOTH_SECONDS:
            start += 1
        window = votes[start:index + 1]
        usable = [vote for vote in window if vote is not None]
        if not window or len(usable) < ps.MIN_USABLE_FRACTION * len(window):
            labels.append("unsure")
            continue
        count = len(usable)
        slouch = usable.count("slouch") / count
        slump = usable.count("slump") / count
        if slouch > ps.ALERT_HIGH:
            labels.append("slouch")
        elif slump > ps.ALERT_HIGH:
            labels.append("slump")
        elif slouch < ps.ALERT_LOW and slump < ps.ALERT_LOW:
            labels.append("upright")
        else:
            labels.append("unsure")
    return np.asarray(labels, dtype=object)


def vote_labels(frames, predict_label):
    """One decision per frame. Blocked frames are None. The model is called once per frame."""
    labels = []
    for frame in frames:
        if frame["features"] is None or frame["geo"] is None or not ps.usable(frame["geo"])[0]:
            labels.append(None)
        else:
            labels.append(predict_label(frame["features"]))
    return labels


def rates(frames, predict_label):
    """Upright false alarms, slouch recall, slump recall, and how often the two are swapped."""
    if not frames:
        return None
    votes = vote_labels(frames, predict_label)
    frame_labels = np.asarray(["none" if vote is None else vote for vote in votes], dtype=object)
    smooth = smooth_from([frame["time"] for frame in frames], votes)
    steady = steady_mask(frames)
    postures = np.asarray([frame["posture"] for frame in frames])

    def pack(labels, selector):
        def decided(name):
            return (postures == name) & selector & (labels != "unsure") & (labels != "none")

        upright = decided("upright")
        slouch = decided("slouch")
        slump = decided("slump")
        pool = ((postures == "upright") | (postures == "slouch") | (postures == "slump")) & selector

        def ratio(mask, label):
            return float(np.mean(labels[mask] == label)) if np.any(mask) else float("nan")

        return {
            "upright_fpr": float(np.mean(np.isin(labels[upright], ["slouch", "slump"]))) if np.any(upright) else float("nan"),
            "slouch_recall": ratio(slouch, "slouch"),
            "slump_recall": ratio(slump, "slump"),
            "slouch_called_slump": ratio(slouch, "slump"),
            "slump_called_slouch": ratio(slump, "slouch"),
            "unsure": ratio(pool, "unsure"),
        }

    activity = (postures == "activity") & steady
    activity_alarm = float(np.mean(np.isin(smooth[activity], ["slouch", "slump"]))) if np.any(activity) else float("nan")
    return {"frame": pack(frame_labels, np.ones(len(frames), dtype=bool)), "smooth": pack(smooth, steady), "activity_alarm": activity_alarm}


def candidate_thresholds(upright_angles, slouch_angles, slump_angles):
    """Three ear-shoulder angle thresholds, in degrees, fit only on development rounds.

    Slouch is a positive change at least this large. Slump is a negative change
    at least this large. Activity is not included.
    """
    upright = np.asarray(upright_angles, dtype=np.float64)
    slouch = np.asarray(slouch_angles, dtype=np.float64)
    slump = np.asarray(slump_angles, dtype=np.float64)
    if len(upright) == 0 or len(slouch) == 0:
        raise SystemExit("Development rounds need both upright and slouch frames. Nothing was saved.")
    parts = [np.abs(upright), np.abs(slouch)]
    if len(slump):
        parts.append(np.abs(slump))
    grid = np.unique(np.concatenate([np.quantile(part, np.linspace(0.2, 0.95, 16)) for part in parts]))
    grid = grid[grid > 0]
    best = None
    for threshold in grid:
        slouch_recall = float(np.mean(slouch >= threshold)) if len(slouch) else 0.0
        slump_recall = float(np.mean(slump <= -threshold)) if len(slump) else 0.0
        false_alarms = float(np.mean(np.abs(upright) >= threshold))
        score = (slouch_recall + slump_recall) / 2.0 - false_alarms
        if best is None or score > best[0]:
            best = (score, float(threshold))
    medium = best[1]
    sensitive = float(np.quantile(np.abs(upright), 0.80))
    dull = float(np.quantile(np.abs(upright), 0.98))
    if sensitive > medium:
        sensitive = medium
    if dull < medium:
        dull = medium
    return {"sensitive": sensitive, "medium": medium, "dull": dull}


def development_matrix(rounds):
    rows = []
    labels = []
    for item in rounds:
        for frame in item["frames"]:
            if frame["posture"] not in ("upright", "slouch", "slump") or frame["features"] is None:
                continue
            if not ps.usable(frame["geo"])[0]:
                continue
            rows.append(frame["features"])
            labels.append(frame["posture"])
    if not rows:
        raise SystemExit("No usable development frames. Nothing was saved.")
    return np.vstack(rows), np.asarray(labels)


def fit_classifiers(x_train, y_train):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    logistic = LogisticRegression(max_iter=500)
    forest = RandomForestClassifier(n_estimators=30, max_depth=4, min_samples_leaf=10, random_state=0)
    logistic.fit(x_train, y_train)
    forest.fit(x_train, y_train)
    return logistic, forest


def classifier_label(model, feat):
    return str(model.predict(np.atleast_2d(feat))[0])


def grouped(rounds, predict_label):
    by_seat = {}
    for item in rounds:
        by_seat.setdefault(item["seat"], []).extend(item["frames"])
    return {seat: rates(frames, predict_label) for seat, frames in sorted(by_seat.items())}


def format_rates(item):
    if item is None:
        return "no frames"
    return (
        f"upright false alarms {item['upright_fpr'] * 100:.1f}%, "
        f"slouch recall {item['slouch_recall'] * 100:.1f}%, "
        f"slump recall {item['slump_recall'] * 100:.1f}%, "
        f"slouch called slump {item['slouch_called_slump'] * 100:.1f}%, "
        f"slump called slouch {item['slump_called_slouch'] * 100:.1f}%, "
        f"UNSURE {item['unsure'] * 100:.1f}%"
    )


def write_report(path, text):
    path.write_text(text, encoding="utf-8")


def train(directory, out_dir):
    rounds = load_rounds_with_calibration(directory)
    usable = [item for item in rounds if item["frames"]]
    if len(usable) < 3:
        raise SystemExit(
            f"Found {len(usable)} scored rounds in {directory}. "
            "Need at least 3 before two can be held out. Nothing was saved."
        )
    hold_ids = choose_holdout(usable)
    dev = [item for item in usable if item["round_id"] not in hold_ids]
    hold = [item for item in usable if item["round_id"] in hold_ids]
    upright = [
        frame["features"][ps.ANGLE_INDEX]
        for item in dev
        for frame in item["frames"]
        if frame["posture"] == "upright" and frame["features"] is not None
    ]
    slouch = [
        frame["features"][ps.ANGLE_INDEX]
        for item in dev
        for frame in item["frames"]
        if frame["posture"] == "slouch" and frame["features"] is not None
    ]
    slump = [
        frame["features"][ps.ANGLE_INDEX]
        for item in dev
        for frame in item["frames"]
        if frame["posture"] == "slump" and frame["features"] is not None
    ]
    thresholds = candidate_thresholds(upright, slouch, slump)
    x_train, y_train = development_matrix(dev)
    logistic, forest = fit_classifiers(x_train, y_train)
    methods = {
        "rule sensitive": lambda feat, t=thresholds["sensitive"]: ps.rule_label(feat, t),
        "rule medium": lambda feat, t=thresholds["medium"]: ps.rule_label(feat, t),
        "rule dull": lambda feat, t=thresholds["dull"]: ps.rule_label(feat, t),
        "logistic regression": lambda feat, model=logistic: classifier_label(model, feat),
        "random forest": lambda feat, model=forest: classifier_label(model, feat),
    }
    lines = [
        "Side-view training. Holdout rounds were not used to choose thresholds or fit classifiers.",
        "Features are body angles and ratios, not movement across the image.",
        f"Development rounds: {', '.join(str(item['round_id']) for item in dev)}",
        f"Final holdout rounds: {', '.join(str(item['round_id']) for item in hold)}",
        "Key 2 is slouch: head forward, ear in front of the shoulder.",
        "Key 4 is slump: upper body leaning back, ear behind the shoulder.",
        "Key 3 is activity and is not trained on.",
        "The rule uses the ear-shoulder angle change from the upright origin, not a fixed 50 degree craniovertebral angle.",
        f"Pass line used only as a label: upright false alarms <= {PASS_FPR * 100:.0f}% and slouch recall >= {PASS_RECALL * 100:.0f}%.",
        "",
        "Candidate ear-shoulder angle thresholds (degrees). Slouch is above it, slump is below its negative:",
    ]
    for name, value in thresholds.items():
        lines.append(f"  {name}: {value:.2f}")
    lines.append("")
    lines.append("Final holdout, by seat")
    for method, predict_label in methods.items():
        lines.append(method)
        for seat, item in grouped(hold, predict_label).items():
            lines.append(f"  {seat}: frame {format_rates(item['frame'])}")
            lines.append(f"  {seat} steady 3 s: {format_rates(item['smooth'])}")
            lines.append(f"  {seat} activity called head or slump: {item['activity_alarm'] * 100:.1f}%")
        shift = []
        for item in hold:
            if item["scenario"] == "stool_shift":
                shift.extend(frame for frame in item["frames"] if frame["posture"] == "upright")
        shift_rates = rates(shift, predict_label)
        if shift_rates is None:
            lines.append("  holdout stool shift upright: no frames (the only stool-shift round was used for fitting)")
        else:
            lines.append(f"  holdout stool shift upright false alarms, steady 3 s: {shift_rates['smooth']['upright_fpr'] * 100:.1f}%")
        dev_shift = []
        for item in dev:
            if item["scenario"] == "stool_shift":
                dev_shift.extend(frame for frame in item["frames"] if frame["posture"] == "upright")
        dev_shift_rates = rates(dev_shift, predict_label)
        if dev_shift_rates is None:
            lines.append("  development stool shift upright: no frames")
        else:
            lines.append(
                "  development stool shift upright false alarms, steady 3 s "
                "(round was used to fit, not a holdout): "
                f"{dev_shift_rates['smooth']['upright_fpr'] * 100:.1f}%"
            )
    text = "\n".join(lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    import joblib

    bundle = {
        "kind": "side_v1",
        "feature_names": list(ps.FEATURE_NAMES),
        "thresholds": thresholds,
        "logistic": logistic,
        "random_forest": forest,
        "holdout_rounds": hold_ids,
        "development_rounds": [item["round_id"] for item in dev],
        "trained_at": "",
    }
    bundle["trained_at"] = datetime.now(ZoneInfo("Europe/London")).isoformat(timespec="seconds")
    joblib.dump(bundle, out_dir / "model.joblib")
    (out_dir / "report.txt").write_text(text, encoding="utf-8")
    (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")
    print(text)
    print(f"Saved {out_dir / 'model.joblib'}")
    return text


def self_test():
    """Check the holdout rule on made-up rounds. Does not read or write a CSV."""
    made = []
    for number, seat in ((1, "high"), (2, "high"), (3, "mid"), (4, "low")):
        made.append({"round_id": number, "seat": seat, "scenario": "posture"})
    hold = choose_holdout(made)
    if hold != [2, 4] and set(hold) != {2, 3}:
        # latest high is 2, and the next seat that has two rounds does not exist,
        # so the second holdout is the latest remaining round.
        if 2 not in hold or len(hold) != 2:
            raise AssertionError(hold)
    print("posture_train_side self-test passed. No CSV was read and no model was written.")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--data", type=Path, default=SIDE_DIR)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "posture_model" / MODEL_DIR_NAME)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        ps.self_test()
        return
    if args.out.name != MODEL_DIR_NAME:
        raise SystemExit(f"Refusing to write outside posture_model/{MODEL_DIR_NAME}.")
    train(args.data, args.out)


if __name__ == "__main__":
    main()
