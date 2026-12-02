"""Score ear-shoulder angle thresholds on formal probe days.

Usage:
    python experiments/analysis/eval_accuracy.py --train-days 2026-11-21
    python experiments/analysis/eval_accuracy.py --train-days 2026-11-21,2026-11-22 --test-day 2026-11-24

Only labelled seated segments are scored. The first and last 3 seconds of
each segment are dropped. Remaining counted frames with an angle are reduced
to 1 second median windows. upright_back and upright_noback are upright.
slouch_mild and mild_slouch are mild slouch. slouch_severe and severe_slouch
are severe slouch. baseline and other are reported and not scored.
A recording before 06:00 London time belongs to the previous calendar day.
"""

import argparse
import bisect
import csv
import math
import statistics
import urllib.request
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LONDON = ZoneInfo("Europe/London")
UPRIGHT = ("upright_back", "upright_noback")
MILD = ("slouch_mild", "mild_slouch")
SEVERE = ("slouch_severe", "severe_slouch")
SLOUCH = MILD + SEVERE
SEATED = UPRIGHT + SLOUCH + ("other",)
Z95 = 1.959963984540054
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RAW_DIR = REPO / "data" / "raw"
EVAL_DIR = REPO / "experiments" / "results" / "eval"
ENV_PATH = REPO / "system" / "pc_pipeline" / ".env.readonly"
SATURATION = 4095


def parse_london(text):
    return datetime.fromisoformat(text).astimezone(LONDON)


def collection_day(moment):
    if moment.timetz().replace(tzinfo=None) < time(6, 0):
        return (moment.date() - timedelta(days=1)).isoformat()
    return moment.date().isoformat()


def wilson(successes, total):
    if total <= 0:
        return (float("nan"), float("nan"))
    proportion = successes / total
    z2 = Z95 * Z95
    denom = 1.0 + z2 / total
    centre = (proportion + z2 / (2.0 * total)) / denom
    margin = Z95 * math.sqrt(proportion * (1.0 - proportion) / total + z2 / (4.0 * total * total)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_probes(raw_dir, day):
    probes = []
    for event_path in sorted(raw_dir.glob("events_probe_*.csv")):
        events = read_csv(event_path)
        if not events or not any(row["event"] == "probe_end" for row in events):
            continue
        if collection_day(parse_london(events[0]["london_time"])) != day:
            continue
        key = event_path.name.replace("events_", "").replace(".csv", "")
        camera_path = event_path.with_name("camera_%s.csv" % key)
        if not camera_path.exists():
            continue
        probes.append((key, events, read_csv(camera_path)))
    return probes


def segment_bounds(events):
    open_at = {}
    finished = []
    for row in events:
        if row["event"] != "segment" or row["label"] not in SEATED:
            continue
        name = row["label"]
        stamp = int(row["ts_ms"])
        if row["state"] == "start":
            open_at[name] = stamp
        elif row["state"] == "stop" and name in open_at:
            finished.append((name, open_at.pop(name), stamp))
    return finished


def windows_for_probe(events, camera_rows, seat_points):
    grouped = {}
    for row in camera_rows:
        if row["counted"] != "1" or not row["es_angle_deg"].strip():
            continue
        grouped.setdefault(row["label"], []).append((int(row["ts_ms"]), float(row["es_angle_deg"])))
    seat_times = [item[0] for item in seat_points]

    def nearest_back(ts_ms):
        if not seat_times:
            return None
        index = bisect.bisect_left(seat_times, ts_ms)
        best = None
        for candidate in (index - 1, index):
            if candidate < 0 or candidate >= len(seat_points):
                continue
            gap = abs(seat_points[candidate][0] - ts_ms)
            if best is None or gap < best[0]:
                best = (gap, seat_points[candidate][2])
        if best is None or best[0] > 500:
            return None
        return best[1]

    found = []
    for name, start_ms, stop_ms in segment_bounds(events):
        inner_start = start_ms + 3000
        inner_stop = stop_ms - 3000
        if inner_stop <= inner_start:
            continue
        buckets = {}
        for ts_ms, angle in grouped.get(name, []):
            if ts_ms < inner_start or ts_ms > inner_stop:
                continue
            second = (ts_ms - inner_start) // 1000
            buckets.setdefault(second, []).append((angle, nearest_back(ts_ms)))
        for second in sorted(buckets):
            angles = [item[0] for item in buckets[second]]
            backs = [item[1] for item in buckets[second] if item[1] is not None]
            found.append(
                {
                    "label": name,
                    "angle": statistics.median(angles),
                    "back": statistics.median(backs) if backs else None,
                }
            )
    return found


def segment_second_medians(events, camera_rows, label):
    """1 s median angles for one segment, with 3 s trimmed from each end."""
    open_at = None
    bounds = None
    for row in events:
        if row["event"] != "segment" or row["label"] != label:
            continue
        if row["state"] == "start":
            open_at = int(row["ts_ms"])
        elif row["state"] == "stop" and open_at is not None:
            bounds = (open_at, int(row["ts_ms"]))
            open_at = None
    if bounds is None:
        return []
    start_ms, stop_ms = bounds
    inner_start = start_ms + 3000
    inner_stop = stop_ms - 3000
    if inner_stop <= inner_start:
        return []
    buckets = {}
    for row in camera_rows:
        if row["label"] != label or row["counted"] != "1" or not row["es_angle_deg"].strip():
            continue
        ts_ms = int(row["ts_ms"])
        if ts_ms < inner_start or ts_ms > inner_stop:
            continue
        second = (ts_ms - inner_start) // 1000
        buckets.setdefault(second, []).append(float(row["es_angle_deg"]))
    return [statistics.median(bucket) for bucket in buckets.values()]


def baseline_reference(events, camera_rows):
    """Median of the baseline segment. D1 has no baseline, so upright_back is used."""
    medians = segment_second_medians(events, camera_rows, "baseline")
    if medians:
        return statistics.median(medians), "baseline"
    medians = segment_second_medians(events, camera_rows, "upright_back")
    if medians:
        return statistics.median(medians), "upright_back"
    return None, "missing"


def relative_windows(windows, baseline):
    shifted = []
    for record in windows:
        copied = dict(record)
        copied["angle"] = record["angle"] - baseline
        shifted.append(copied)
    return shifted


def relative_grid():
    return [step / 2.0 for step in range(0, 51)]


def score(samples, threshold, back_threshold=None):
    def predicts_slouch(record):
        by_angle = record["angle"] >= threshold
        if back_threshold is None or record["back"] is None:
            return by_angle
        return by_angle or record["back"] < back_threshold

    upright = [record for record in samples if record["label"] in UPRIGHT]
    slouch = [record for record in samples if record["label"] in SLOUCH]
    mild = [record for record in samples if record["label"] in MILD]
    severe = [record for record in samples if record["label"] in SEVERE]
    tp = sum(1 for record in slouch if predicts_slouch(record))
    fn = len(slouch) - tp
    fp = sum(1 for record in upright if predicts_slouch(record))
    tn = len(upright) - fp
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else float("nan")
    false_alarm = fp / (fp + tn) if (fp + tn) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    mild_hit = sum(1 for record in mild if predicts_slouch(record))
    severe_hit = sum(1 for record in severe if predicts_slouch(record))
    acc_lo, acc_hi = wilson(tp + tn, total)
    fa_lo, fa_hi = wilson(fp, fp + tn)
    rec_lo, rec_hi = wilson(tp, tp + fn)
    mild_lo, mild_hi = wilson(mild_hit, len(mild))
    severe_lo, severe_hi = wilson(severe_hit, len(severe))
    return {
        "threshold": threshold,
        "back_threshold": "" if back_threshold is None else back_threshold,
        "n": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": accuracy,
        "accuracy_lo": acc_lo,
        "accuracy_hi": acc_hi,
        "false_alarm": false_alarm,
        "false_alarm_lo": fa_lo,
        "false_alarm_hi": fa_hi,
        "recall": recall,
        "recall_lo": rec_lo,
        "recall_hi": rec_hi,
        "mild_n": len(mild),
        "mild_recall": (mild_hit / len(mild)) if mild else float("nan"),
        "mild_recall_lo": mild_lo,
        "mild_recall_hi": mild_hi,
        "severe_n": len(severe),
        "severe_recall": (severe_hit / len(severe)) if severe else float("nan"),
        "severe_recall_lo": severe_lo,
        "severe_recall_hi": severe_hi,
    }


def choose_threshold(sweep):
    """Highest slouch recall among false-alarm rates under 5 percent.

    If no threshold is under 5 percent, use the lowest false-alarm rate.
    Ties break toward the lower angle threshold, then the lower back threshold.
    """
    usable = [row for row in sweep if row["n"] and row["false_alarm"] == row["false_alarm"]]
    if not usable:
        return None
    eligible = [row for row in usable if row["false_alarm"] < 0.05]
    if eligible:
        note = "highest_recall_under_5pct"
        pool = eligible
        best_recall = max(row["recall"] for row in pool)
        pool = [row for row in pool if row["recall"] == best_recall]
    else:
        note = "none_under_5pct_lowest_false_alarm"
        lowest = min(row["false_alarm"] for row in usable)
        pool = [row for row in usable if row["false_alarm"] == lowest]
        best_recall = max(row["recall"] for row in pool)
        pool = [row for row in pool if row["recall"] == best_recall]
    lowest_false_alarm = min(row["false_alarm"] for row in pool)
    pool = [row for row in pool if row["false_alarm"] == lowest_false_alarm]

    def back_key(row):
        value = row.get("back_threshold", "")
        if value == "" or value is None:
            return -1
        return value

    chosen = max(pool, key=lambda row: (back_key(row), -row["threshold"]))
    chosen = dict(chosen)
    chosen["selection"] = note
    return chosen


def other_summary(samples):
    angles = [record["angle"] for record in samples if record["label"] == "other"]
    if not angles:
        return {"n": 0, "median": float("nan")}
    return {"n": len(angles), "median": statistics.median(angles)}


def gap_text(row):
    if row is None or row["n"] == 0:
        return "no windows"
    false_alarm_gap = row["false_alarm"] - 0.05
    recall_gap = 0.85 - row["recall"]
    return "false-alarm gap %+.1f pp, slouch-recall gap %+.1f pp" % (
        100.0 * false_alarm_gap,
        100.0 * recall_gap,
    )


def write_metrics(path, rows):
    fields = [
        "split",
        "probe",
        "partial",
        "rule",
        "threshold",
        "back_threshold",
        "selection",
        "chosen",
        "n",
        "tp",
        "fp",
        "tn",
        "fn",
        "accuracy",
        "accuracy_lo",
        "accuracy_hi",
        "false_alarm",
        "false_alarm_lo",
        "false_alarm_hi",
        "recall",
        "recall_lo",
        "recall_hi",
        "mild_n",
        "mild_recall",
        "mild_recall_lo",
        "mild_recall_hi",
        "severe_n",
        "severe_recall",
        "severe_recall_lo",
        "severe_recall_hi",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def plot_confusion(path, row, title):
    matrix = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], ["pred upright", "pred slouch"])
    axis.set_yticks([0, 1], ["true upright", "true slouch"])
    axis.set_title(title)
    for i in range(2):
        for j in range(2):
            axis.text(j, i, str(matrix[i][j]), ha="center", va="center")
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_sweep(path, sweep, chosen):
    thresholds = [row["threshold"] for row in sweep]
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.plot(thresholds, [100.0 * row["false_alarm"] for row in sweep], label="false alarm")
    axis.plot(thresholds, [100.0 * row["recall"] for row in sweep], label="slouch recall")
    axis.axhline(5.0, color="gray", linestyle="--", linewidth=1, label="false alarm 5%")
    axis.axhline(85.0, color="gray", linestyle=":", linewidth=1, label="recall 85%")
    if chosen is not None:
        axis.axvline(chosen["threshold"], color="black", linewidth=1, label="chosen %.1f°" % chosen["threshold"])
    axis.set_xlabel("threshold (degrees)")
    axis.set_ylabel("percent")
    axis.set_ylim(0, 100)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def print_row(label, row):
    if row is None:
        print("%s: no threshold" % label)
        return
    back = row.get("back_threshold", "")
    back_text = "" if back == "" or back is None else " back<%s" % back
    selection = row.get("selection", "")
    print(
        "%s%s threshold %.1f%s n=%d acc=%.3f [%.3f, %.3f] FA=%.3f [%.3f, %.3f] recall=%.3f [%.3f, %.3f] mild=%.3f [%.3f, %.3f] (n=%d) severe=%.3f [%.3f, %.3f] (n=%d) %s"
        % (
            label,
            (" partial" if row.get("partial") else ""),
            row["threshold"],
            back_text,
            row["n"],
            row["accuracy"],
            row["accuracy_lo"],
            row["accuracy_hi"],
            row["false_alarm"],
            row["false_alarm_lo"],
            row["false_alarm_hi"],
            row["recall"],
            row["recall_lo"],
            row["recall_hi"],
            row["mild_recall"],
            row["mild_recall_lo"],
            row["mild_recall_hi"],
            row["mild_n"],
            row["severe_recall"],
            row["severe_recall_lo"],
            row["severe_recall_hi"],
            row["severe_n"],
            selection,
        )
    )
    print("  confusion tn=%d fp=%d fn=%d tp=%d" % (row["tn"], row["fp"], row["fn"], row["tp"]))


def tagged(row, split, probe, partial, chosen):
    copied = dict(row)
    copied["split"] = split
    copied["probe"] = probe
    copied["partial"] = int(bool(partial))
    copied["rule"] = "angle_or_back" if row.get("back_threshold") not in ("", None) else "angle"
    angle_match = row["threshold"] == chosen.get("threshold")
    back_match = row.get("back_threshold", "") == chosen.get("back_threshold", "")
    copied["chosen"] = int(angle_match and back_match)
    copied["selection"] = chosen.get("selection", "")
    return copied


def load_env():
    values = {}
    if not ENV_PATH.exists():
        raise SystemExit("Missing system/pc_pipeline/.env.readonly")
    for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def query_influx(env, flux):
    request = urllib.request.Request(
        env["INFLUX_URL"] + "/api/v2/query?org=" + urllib.request.quote(env["INFLUX_ORG"]),
        data=flux.encode("utf-8"),
        method="POST",
    )
    request.add_header("Authorization", "Token %s" % env["INFLUX_TOKEN"])
    request.add_header("Content-Type", "application/vnd.flux")
    request.add_header("Accept", "application/csv")
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read().decode("utf-8")


def load_seat(env, start_ms, stop_ms):
    start = datetime.fromtimestamp(start_ms / 1000.0, tz=ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    stop = datetime.fromtimestamp((stop_ms + 1000) / 1000.0, tz=ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    text = query_influx(
        env,
        """
from(bucket: "spine_buddy")
  |> range(start: %s, stop: %s)
  |> filter(fn: (r) => r._measurement == "seat" and (r._field == "seat_raw" or r._field == "back_raw"))
  |> keep(columns: ["_time", "_field", "_value"])
"""
        % (start, stop),
    )
    grouped = {}
    for line in text.splitlines():
        if not line or line.startswith("#") or line.startswith(",result") and "_time" in line:
            continue
        parts = line.split(",")
        stamp = next((part for part in parts if "T" in part and part.endswith("Z")), None)
        if stamp is None:
            continue
        # annotated csv ends with field,value or value after field
        try:
            value = float(parts[-2])
        except ValueError:
            continue
        field = parts[-1]
        ms = int(datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() * 1000)
        slot = grouped.setdefault(ms, {})
        slot[field] = value
    points = []
    for ms in sorted(grouped):
        slot = grouped[ms]
        if "seat_raw" in slot and "back_raw" in slot:
            points.append((ms, slot["seat_raw"], slot["back_raw"]))
    return points


def event_intervals(events):
    names = ("fsr_check", "sync_tap", "baseline") + SEATED
    open_at = {}
    finished = []
    for row in events:
        name = row["label"]
        if name not in names:
            continue
        if row["event"] not in ("fsr_check", "sync_tap", "segment"):
            continue
        stamp = int(row["ts_ms"])
        if row["state"] == "start":
            open_at[name] = stamp
        elif row["state"] == "stop" and name in open_at:
            finished.append((name, open_at.pop(name), stamp))
    return finished


def saturation_rows(probe, events, seat_points):
    times = [item[0] for item in seat_points]
    rows = []
    for name, start_ms, stop_ms in event_intervals(events):
        left = bisect.bisect_left(times, start_ms)
        right = bisect.bisect_right(times, stop_ms)
        sample = seat_points[left:right]
        total = len(sample)
        saturated = sum(1 for _ms, seat, _back in sample if seat >= SATURATION)
        rows.append(
            {
                "probe": probe,
                "partial": int("003615" in probe),
                "label": name,
                "n": total,
                "saturated": saturated,
                "rate": (saturated / total) if total else float("nan"),
            }
        )
    return rows


def angle_grid():
    return [step / 2.0 for step in range(50, 91)]


def back_grid(samples):
    observed = sorted({int(round(record["back"])) for record in samples if record["back"] is not None})
    return observed


def combined_sweep(samples):
    rows = []
    backs = back_grid(samples)
    for angle in angle_grid():
        for back in backs:
            row = score(samples, angle, back)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-days", required=True, help="Comma-separated YYYY-MM-DD")
    parser.add_argument("--test-day", default="", help="Optional held-out YYYY-MM-DD")
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    args = parser.parse_args()
    train_days = [item.strip() for item in args.train_days.split(",") if item.strip()]
    env = load_env() if ENV_PATH.exists() else None
    by_probe = []
    for day in train_days:
        for key, events, camera_rows in load_probes(args.raw, day):
            stamps = [int(row["ts_ms"]) for row in events]
            seat_path = args.raw / ("seat_%s.csv" % key)
            if seat_path.exists():
                seat_points = [(int(r["ts_ms"]), float(r["seat_raw"]), float(r["back_raw"])) for r in read_csv(seat_path)]
            elif env is not None:
                seat_points = load_seat(env, min(stamps) - 2000, max(stamps) + 2000)
            else:
                print("%s: no seat CSV and no .env.readonly, scoring the angle only" % key)
                seat_points = []
            windows = windows_for_probe(events, camera_rows, seat_points)
            for record in windows:
                record["probe"] = key
                record["partial"] = "003615" in key
            by_probe.append((day, key, "003615" in key, windows, saturation_rows(key, events, seat_points)))
    pooled = [record for _day, _key, _partial, windows, _h3 in by_probe for record in windows]
    angle_sweep = [score(pooled, threshold) for threshold in angle_grid()]
    angle_chosen = choose_threshold(angle_sweep)
    both_sweep = combined_sweep(pooled)
    both_chosen = choose_threshold(both_sweep)
    others = other_summary(pooled)
    missing_back = sum(1 for record in pooled if record["back"] is None and record["label"] != "other")

    stem = train_days[-1]
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    output_rows = []

    def add_result(split, probe, partial, row, chosen):
        if row is None:
            return
        output_rows.append(tagged(row, split, probe, partial, chosen))

    def windows_for(day):
        found = []
        for item_day, _key, _partial, windows, _h3 in by_probe:
            if day is None or item_day == day:
                found.extend(windows)
        return found

    add_result("pooled", "D1+D2", False, angle_chosen, angle_chosen)
    for day in train_days:
        day_windows = windows_for(day)
        if angle_chosen is not None and day_windows:
            add_result("pooled", day, False, score(day_windows, angle_chosen["threshold"]), angle_chosen)
    for item_day, key, partial, windows, _h3 in by_probe:
        if angle_chosen is not None:
            add_result("round", key, partial, score(windows, angle_chosen["threshold"]), angle_chosen)
    for row in angle_sweep:
        output_rows.append(tagged(row, "angle_sweep", "all", False, angle_chosen or {"threshold": -1, "back_threshold": ""}))
    for row in both_sweep:
        output_rows.append(tagged(row, "combined_sweep", "all", False, both_chosen or {"threshold": -1, "back_threshold": ""}))

    metrics_path = out_dir / ("%s_metrics.csv" % stem)
    write_metrics(metrics_path, output_rows)
    if angle_chosen is not None:
        plot_confusion(
            out_dir / ("%s_confusion.png" % stem),
            angle_chosen,
            "Angle >= %.1f°" % angle_chosen["threshold"],
        )
    plot_sweep(out_dir / ("%s_threshold_sweep.png" % stem), angle_sweep, angle_chosen)
    if both_chosen is not None:
        plot_confusion(
            out_dir / ("%s_combined_confusion.png" % stem),
            both_chosen,
            "Angle >= %.1f° or back < %s" % (both_chosen["threshold"], both_chosen["back_threshold"]),
        )

    h3_path = out_dir / ("%s_h3_saturation.csv" % stem)
    with h3_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["probe", "partial", "label", "n", "saturated", "rate"])
        writer.writeheader()
        for _day, _key, _partial, _windows, rows in by_probe:
            writer.writerows(rows)

    print("scored windows %d other %d other_median %s missing_back %d" % (
        sum(1 for record in pooled if record["label"] != "other"),
        others["n"],
        "%.2f" % others["median"] if others["n"] else "none",
        missing_back,
    ))
    print("ANGLE")
    print_row("D1+D2", angle_chosen)
    for day in train_days:
        day_windows = windows_for(day)
        row = score(day_windows, angle_chosen["threshold"]) if angle_chosen and day_windows else None
        print_row(day, row)
    for _day, key, partial, windows, _h3 in by_probe:
        row = score(windows, angle_chosen["threshold"]) if angle_chosen else None
        if row is not None:
            row["partial"] = partial
        print_row(key, row)
    print("ANGLE_OR_BACK")
    print_row("pooled", both_chosen)
    for _day, key, partial, windows, _h3 in by_probe:
        row = score(windows, both_chosen["threshold"], both_chosen["back_threshold"]) if both_chosen else None
        if row is not None:
            row["partial"] = partial
        print_row(key, row)
    print("H3 seat_raw >= %d" % SATURATION)
    print("probe label n saturated rate partial")
    for _day, key, partial, _windows, rows in by_probe:
        for row in rows:
            print("%s %s %d %d %.3f %s" % (key, row["label"], row["n"], row["saturated"], row["rate"], "partial" if partial else ""))
    print(metrics_path)
    print(h3_path)


if __name__ == "__main__":
    main()
