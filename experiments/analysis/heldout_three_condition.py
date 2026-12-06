"""Score the held-out probes with the live three-condition rule.

Predicted slouch on a 1 s window is:
relative ear-shoulder angle >= 13.0
AND seat pressed
AND backrest empty.

The angle windows, labels, 13.0 degree margin, and 3 s edge trim match
eval_accuracy.py and experiments/results/tables/heldout_rounds_table_I.csv.
Seat and backrest use the live hysteresis: off until raw > 800, then on
until raw < 500. Both channels start off, as the seat firmware does.

The chair series is experiments/data/seat_influx_20261123_1730.csv, an export
of the InfluxDB seat measurement for 23 Nov 17:30-18:00 UTC. It has no 24 Nov
rows. --clock picks the chair time column matched to the camera ts_ms:
timestamp_ms is the stored point time, as eval_accuracy.load_seat uses it;
rx_ms is the laptop receive time written by the bridge.
A round with no chair series, or with any scored frame more than 1 s from
the nearest chair sample, is not scored. Missing samples are not filled.

Usage:
    python experiments/analysis/heldout_three_condition.py --raw <camera raw dir>
"""

import argparse
import bisect
import csv
import statistics
import sys
from datetime import datetime
from pathlib import Path

import eval_accuracy as ea

MARGIN_DEG = 13.0
THRESHOLD_ON = 800
THRESHOLD_OFF = 500
MAX_GAP_MS = 1000
PROBES = (
    "probe_20261123_173319",
    "probe_20261123_174504",
    "probe_20261124_222606",
    "probe_20261124_223906",
)
SCORED_LABELS = ea.UPRIGHT + ea.SLOUCH
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TABLE_I = REPO / "experiments" / "results" / "tables" / "heldout_rounds_table_I.csv"
OUT_PATH = REPO / "experiments" / "results" / "tables" / "heldout_rounds_three_condition.csv"
CHAIR_PATH = REPO / "experiments" / "data" / "seat_influx_20261123_1730.csv"
CLOCK_FIELDS = ("pc_recv_ms", "rx_ms", "pc_ms")

COLUMNS = (
    "probe",
    "angle_only_accuracy",
    "angle_only_false_alarm",
    "angle_only_recall",
    "angle_only_n",
    "angle_only_tn",
    "angle_only_fp",
    "angle_only_fn",
    "angle_only_tp",
    "three_condition_scored",
    "stop_reason",
    "chair_source",
    "chair_samples",
    "influx_status",
    "frames_in_scored_windows",
    "frames_within_1s",
    "min_gap_ms",
    "median_gap_ms",
    "max_gap_ms",
    "chair_spacing_min_ms",
    "chair_spacing_max_ms",
    "accuracy",
    "upright_false_alarm",
    "slouch_recall",
    "tn",
    "fp",
    "fn",
    "tp",
    "pct_frames_seat_pressed",
    "pct_frames_backrest_empty",
    "angle_only_fp_removed_by_backrest",
    "n_upright_back",
    "accuracy_upright_back",
    "false_alarm_upright_back",
    "n_upright_noback",
    "accuracy_upright_noback",
    "false_alarm_upright_noback",
    "n_slouch",
    "accuracy_slouch",
    "recall_slouch",
)


def apply_hysteresis(currently_on, raw):
    if not currently_on and raw > THRESHOLD_ON:
        return True
    if currently_on and raw < THRESHOLD_OFF:
        return False
    return currently_on


def replay_hysteresis(points):
    """Return (seat_on, back_on) for each point, starting from both off."""
    seat_on = False
    back_on = False
    flags = []
    for _rx_ms, seat_raw, back_raw in points:
        seat_on = apply_hysteresis(seat_on, seat_raw)
        back_on = apply_hysteresis(back_on, back_raw)
        flags.append((seat_on, back_on))
    return flags


def check_hysteresis():
    points = [(0, 100, 100), (1, 801, 100), (2, 600, 100), (3, 499, 900)]
    flags = replay_hysteresis(points)
    if flags != [(False, False), (True, False), (True, False), (False, True)]:
        raise SystemExit("hysteresis check failed")


def blank_row(probe):
    row = {column: "" for column in COLUMNS}
    row["probe"] = probe
    row["three_condition_scored"] = 0
    return row


def scoring_frames(events, camera_rows):
    """Counted frames inside the same trimmed 1 s windows as Table I."""
    grouped = {}
    for row in camera_rows:
        if row["counted"] != "1" or not row["es_angle_deg"].strip():
            continue
        grouped.setdefault(row["label"], []).append((int(row["ts_ms"]), float(row["es_angle_deg"])))
    frames = []
    for name, start_ms, stop_ms in ea.segment_bounds(events):
        if name not in SCORED_LABELS:
            continue
        inner_start = start_ms + 3000
        inner_stop = stop_ms - 3000
        if inner_stop <= inner_start:
            continue
        for ts_ms, angle in grouped.get(name, []):
            if ts_ms < inner_start or ts_ms > inner_stop:
                continue
            frames.append(
                {
                    "label": name,
                    "segment_start": start_ms,
                    "second": (ts_ms - inner_start) // 1000,
                    "ts_ms": ts_ms,
                    "angle": angle,
                }
            )
    return frames


def angle_only(events, camera_rows):
    baseline, _source = ea.baseline_reference(events, camera_rows)
    windows = ea.relative_windows(ea.windows_for_probe(events, camera_rows, []), baseline)
    return baseline, ea.score(windows, MARGIN_DEG)


def expected_angle_only():
    found = {}
    with TABLE_I.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["probe"] in PROBES and "13.0" in row["rule"]:
                found[row["probe"]] = row
    missing = [probe for probe in PROBES if probe not in found]
    if missing:
        raise SystemExit("Table I is missing %s" % ", ".join(missing))
    return found


def nearest_gap(times, ts_ms):
    index = bisect.bisect_left(times, ts_ms)
    best = None
    for candidate in (index - 1, index):
        if candidate < 0 or candidate >= len(times):
            continue
        gap = abs(times[candidate] - ts_ms)
        if best is None or gap < best:
            best = gap
    return best


def gap_summary(points, frames):
    times = [item[0] for item in points]
    gaps = [nearest_gap(times, frame["ts_ms"]) for frame in frames]
    gaps = [gap for gap in gaps if gap is not None]
    if not gaps:
        return {"frames_within_1s": 0, "min_gap_ms": "", "median_gap_ms": "", "max_gap_ms": ""}
    ordered = sorted(gaps)
    return {
        "frames_within_1s": sum(1 for gap in gaps if gap <= MAX_GAP_MS),
        "min_gap_ms": ordered[0],
        "median_gap_ms": ordered[len(ordered) // 2],
        "max_gap_ms": ordered[-1],
    }


def spacing_summary(points):
    if len(points) < 2:
        return "", ""
    gaps = [points[index + 1][0] - points[index][0] for index in range(len(points) - 1)]
    return min(gaps), max(gaps)


def clock_value(row, field_names):
    for field in CLOCK_FIELDS:
        if field in field_names and row.get(field, "").strip():
            return int(float(row[field]))
    if "ts_ms" in field_names and row.get("ts_ms", "").strip():
        value = int(float(row["ts_ms"]))
        if value > 10**12:
            return value
    return None


def series_in_dir(raw_dir, start_ms, stop_ms):
    best_name = ""
    best_points = []
    for path in sorted(raw_dir.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                continue
            fields = set(reader.fieldnames)
            if "seat_raw" not in fields or "back_raw" not in fields:
                continue
            points = []
            for row in reader:
                rx_ms = clock_value(row, fields)
                if rx_ms is None or rx_ms < start_ms or rx_ms > stop_ms:
                    continue
                if not row.get("seat_raw", "").strip() or not row.get("back_raw", "").strip():
                    continue
                points.append((rx_ms, float(row["seat_raw"]), float(row["back_raw"])))
        if len(points) > len(best_points):
            best_name = path.name
            best_points = points
    best_points.sort()
    return best_name, best_points


def read_env(path):
    values = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def influx_points(env, start_ms, stop_ms):
    if env is None:
        return [], "not_configured"
    try:
        points = ea.load_seat(env, start_ms, stop_ms)
    except Exception as exc:
        return [], type(exc).__name__
    return sorted(points), "ok" if points else "empty"


def snapshot_points(path, probe):
    if path is None or not path.exists():
        return []
    points = []
    for row in ea.read_csv(path):
        if row.get("round_id") != probe:
            continue
        if not row.get("timestamp", "").strip():
            continue
        if not row.get("seat_fsr", "").strip() or not row.get("back_fsr", "").strip():
            continue
        rx_ms = int(datetime.fromisoformat(row["timestamp"]).timestamp() * 1000)
        points.append((rx_ms, float(row["seat_fsr"]), float(row["back_fsr"])))
    points.sort()
    return points


def load_chair(path, clock):
    if path is None or not path.exists():
        return []
    points = []
    for row in ea.read_csv(path):
        points.append((int(row[clock]), float(row["seat_raw"]), float(row["back_raw"])))
    points.sort()
    return points


def source_name(path):
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return path.name


def choose_chair(chair, raw_dir, snapshots, env, probe, events):
    stamps = [int(row["ts_ms"]) for row in events]
    start_ms = min(stamps) - 1000
    stop_ms = max(stamps) + 1000
    chair_name, chair_points = chair
    points = [item for item in chair_points if start_ms <= item[0] <= stop_ms]
    if points:
        return chair_name, points, "not_needed"
    name, points = series_in_dir(raw_dir, start_ms, stop_ms)
    if points:
        return name, points, "not_needed"
    points, status = influx_points(env, start_ms, stop_ms)
    if points:
        return "influx", points, status
    snaps = snapshot_points(snapshots, probe)
    if snaps:
        return "snapshots", snaps, status
    return "", [], status


def window_records(frames, points):
    flags = replay_hysteresis(points)
    times = [item[0] for item in points]

    def nearest(ts_ms):
        index = bisect.bisect_left(times, ts_ms)
        best = None
        for candidate in (index - 1, index):
            if candidate < 0 or candidate >= len(points):
                continue
            gap = abs(times[candidate] - ts_ms)
            if best is None or gap < best[0]:
                best = (gap, candidate)
        return best

    buckets = {}
    for frame in frames:
        found = nearest(frame["ts_ms"])
        if found is None or found[0] > MAX_GAP_MS:
            raise RuntimeError("frame gap exceeded the stop rule")
        seat_on, back_on = flags[found[1]]
        key = (frame["segment_start"], frame["second"], frame["label"])
        bucket = buckets.setdefault(key, {"label": frame["label"], "angles": [], "seat": [], "back": []})
        bucket["angles"].append(frame["angle"])
        bucket["seat"].append(1 if seat_on else 0)
        bucket["back"].append(1 if back_on else 0)
    records = []
    for key in sorted(buckets):
        bucket = buckets[key]
        records.append(
            {
                "label": bucket["label"],
                "angle": statistics.median(bucket["angles"]),
                "seat_pressed": statistics.median(bucket["seat"]) == 1,
                "back_empty": statistics.median(bucket["back"]) == 0,
            }
        )
    return records


def frame_rates(frames, points):
    flags = replay_hysteresis(points)
    times = [item[0] for item in points]
    pressed = 0
    empty = 0
    for frame in frames:
        index = bisect.bisect_left(times, frame["ts_ms"])
        best = None
        for candidate in (index - 1, index):
            if candidate < 0 or candidate >= len(points):
                continue
            gap = abs(times[candidate] - frame["ts_ms"])
            if best is None or gap < best[0]:
                best = (gap, candidate)
        seat_on, back_on = flags[best[1]]
        pressed += int(seat_on)
        empty += int(not back_on)
    total = len(frames)
    return pressed / total, empty / total


def class_rates(records, labels):
    chosen = [record for record in records if record["label"] in labels]
    total = len(chosen)
    if not total:
        return 0, "", ""
    predicted = sum(1 for record in chosen if record["pred"])
    if labels == ea.SLOUCH or set(labels) <= set(ea.SLOUCH):
        rate = predicted / total
        return total, rate, rate
    false_alarm = predicted / total
    return total, 1.0 - false_alarm, false_alarm


def score_three(records):
    def predicts(record):
        return record["angle"] >= MARGIN_DEG and record["seat_pressed"] and record["back_empty"]

    for record in records:
        record["pred"] = predicts(record)
    upright = [record for record in records if record["label"] in ea.UPRIGHT]
    slouch = [record for record in records if record["label"] in ea.SLOUCH]
    tp = sum(1 for record in slouch if record["pred"])
    fn = len(slouch) - tp
    fp = sum(1 for record in upright if record["pred"])
    tn = len(upright) - fp
    total = tp + tn + fp + fn
    removed = sum(
        1
        for record in upright
        if record["angle"] >= MARGIN_DEG and not record["back_empty"]
    )
    n_back, acc_back, fa_back = class_rates(records, ("upright_back",))
    n_noback, acc_noback, fa_noback = class_rates(records, ("upright_noback",))
    n_slouch, acc_slouch, recall_slouch = class_rates(records, ea.SLOUCH)
    return {
        "accuracy": (tp + tn) / total if total else "",
        "upright_false_alarm": fp / (fp + tn) if (fp + tn) else "",
        "slouch_recall": tp / (tp + fn) if (tp + fn) else "",
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "angle_only_fp_removed_by_backrest": removed,
        "n_upright_back": n_back,
        "accuracy_upright_back": acc_back,
        "false_alarm_upright_back": fa_back,
        "n_upright_noback": n_noback,
        "accuracy_upright_noback": acc_noback,
        "false_alarm_upright_noback": fa_noback,
        "n_slouch": n_slouch,
        "accuracy_slouch": acc_slouch,
        "recall_slouch": recall_slouch,
    }


def fill_angle(row, scored):
    row["angle_only_accuracy"] = scored["accuracy"]
    row["angle_only_false_alarm"] = scored["false_alarm"]
    row["angle_only_recall"] = scored["recall"]
    row["angle_only_n"] = scored["n"]
    row["angle_only_tn"] = scored["tn"]
    row["angle_only_fp"] = scored["fp"]
    row["angle_only_fn"] = scored["fn"]
    row["angle_only_tp"] = scored["tp"]


def check_angle_match(probe, scored, expected):
    pairs = (
        ("accuracy", "accuracy"),
        ("false_alarm", "false_alarm"),
        ("recall", "recall"),
        ("n", "n"),
        ("tn", "tn"),
        ("fp", "fp"),
        ("fn", "fn"),
        ("tp", "tp"),
    )
    for got_key, expected_key in pairs:
        if float(scored[got_key]) != float(expected[expected_key]):
            raise SystemExit("%s angle-only %s does not match Table I" % (probe, got_key))


def evaluate_probe(chair, raw_dir, snapshots, env, probe, expected):
    events = ea.read_csv(raw_dir / ("events_%s.csv" % probe))
    camera_rows = ea.read_csv(raw_dir / ("camera_%s.csv" % probe))
    _baseline, scored = angle_only(events, camera_rows)
    check_angle_match(probe, scored, expected)
    row = blank_row(probe)
    fill_angle(row, scored)
    frames = scoring_frames(events, camera_rows)
    row["frames_in_scored_windows"] = len(frames)
    source, points, influx_status = choose_chair(chair, raw_dir, snapshots, env, probe, events)
    row["chair_source"] = source
    row["chair_samples"] = len(points)
    row["influx_status"] = influx_status
    if not points:
        row["stop_reason"] = "no_chair_series"
        return row
    row.update(gap_summary(points, frames))
    row["chair_spacing_min_ms"], row["chair_spacing_max_ms"] = spacing_summary(points)
    aligned = int(row["frames_within_1s"]) == len(frames) and frames
    if not aligned or row["max_gap_ms"] > MAX_GAP_MS:
        row["stop_reason"] = "alignment_gap_gt_1s"
        return row
    relative = []
    baseline, _source = ea.baseline_reference(events, camera_rows)
    for record in window_records(frames, points):
        copied = dict(record)
        copied["angle"] = record["angle"] - baseline
        relative.append(copied)
    seat_rate, empty_rate = frame_rates(frames, points)
    row.update(score_three(relative))
    row["pct_frames_seat_pressed"] = seat_rate
    row["pct_frames_backrest_empty"] = empty_rate
    row["three_condition_scored"] = 1
    row["stop_reason"] = ""
    return row


def write_table(rows, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, default=None)
    parser.add_argument("--env", type=Path, default=None)
    parser.add_argument("--chair", type=Path, default=CHAIR_PATH)
    parser.add_argument("--clock", choices=("timestamp_ms", "rx_ms"), default="timestamp_ms")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    check_hysteresis()
    expected = expected_angle_only()
    chair = (source_name(args.chair), load_chair(args.chair, args.clock))
    env = None
    if args.env is not None and args.env.exists():
        env = read_env(args.env)
    elif ea.ENV_PATH.exists():
        env = read_env(ea.ENV_PATH)
    rows = [evaluate_probe(chair, args.raw, args.snapshots, env, probe, expected[probe]) for probe in PROBES]
    write_table(rows, args.out)
    for row in rows:
        print(
            "%s scored=%s reason=%s samples=%s max_gap_ms=%s angle_acc=%s"
            % (
                row["probe"],
                row["three_condition_scored"],
                row["stop_reason"],
                row["chair_samples"],
                row["max_gap_ms"],
                row["angle_only_accuracy"],
            )
        )


if __name__ == "__main__":
    sys.exit(main())
