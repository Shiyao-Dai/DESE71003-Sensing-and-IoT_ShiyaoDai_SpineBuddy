"""Daily quality check for formal probe recordings.

Usage:
    python experiments/analysis/daily_qa.py --date 2026-11-21

Reads camera_probe_*.csv and events_probe_*.csv. A recording that starts
before 06:00 London time is counted as the previous calendar day, so an
evening session that runs past midnight stays on the day it was planned.
Probes without probe_end are listed as incomplete and are not scored.
"""

import argparse
import csv
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

LONDON = ZoneInfo("Europe/London")
SLOTS = (
    ("baseline", ("baseline",)),
    ("upright_back", ("upright_back",)),
    ("upright_noback", ("upright_noback",)),
    ("mild_slouch", ("mild_slouch", "slouch_mild")),
    ("severe_slouch", ("severe_slouch", "slouch_severe")),
    ("other", ("other",)),
)
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RAW_DIR = REPO / "data" / "raw"
QA_DIR = REPO / "experiments" / "results" / "qa"


def parse_london(text):
    return datetime.fromisoformat(text).astimezone(LONDON)


def collection_day(moment):
    if moment.timetz().replace(tzinfo=None) < time(6, 0):
        return (moment.date() - timedelta(days=1)).isoformat()
    return moment.date().isoformat()


def read_events(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_camera(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def session_pairs(raw_dir):
    events = {path.name.replace("events_", "").replace(".csv", ""): path for path in raw_dir.glob("events_probe_*.csv")}
    pairs = []
    for camera_path in sorted(raw_dir.glob("camera_probe_*.csv")):
        key = camera_path.name.replace("camera_", "").replace(".csv", "")
        event_path = events.get(key)
        if event_path is None:
            continue
        pairs.append((key, camera_path, event_path))
    return pairs


def segments_from(events):
    open_at = {}
    finished = []
    for row in events:
        if row["event"] != "segment":
            continue
        name = row["label"]
        stamp = int(row["ts_ms"])
        if row["state"] == "start":
            open_at[name] = stamp
        elif row["state"] == "stop" and name in open_at:
            finished.append((name, open_at.pop(name), stamp))
    return finished


def analyse(camera_rows, events):
    finished = segments_from(events)
    by_label = {}
    for row in camera_rows:
        by_label.setdefault(row["label"], []).append(row)

    segment_rows = []
    seated_counted = 0
    seated_valid = 0
    seated_span_ms = 0
    seated_captured = 0
    for slot, aliases in SLOTS:
        match = [item for item in finished if item[0] in aliases]
        if not match:
            segment_rows.append(
                {
                    "name": slot,
                    "present": False,
                    "captured": 0,
                    "counted": 0,
                    "valid": 0,
                    "partial": True,
                    "note": "missing",
                }
            )
            continue
        name, start_ms, stop_ms = match[0]
        frames = [
            row
            for alias in aliases
            for row in by_label.get(alias, [])
            if start_ms <= int(row["ts_ms"]) <= stop_ms
        ]
        captured = len(frames)
        counted = sum(1 for row in frames if row["counted"] == "1")
        valid = sum(1 for row in frames if row["counted"] == "1" and row["es_angle_deg"].strip())
        ratio = (counted / captured) if captured else 0.0
        partial = captured == 0 or ratio < 0.8
        note = "%d/%d counted" % (counted, captured)
        if name != slot:
            note += ", recorded as %s" % name
        if partial:
            note += ", partial"
        segment_rows.append(
            {
                "name": slot,
                "present": True,
                "captured": captured,
                "counted": counted,
                "valid": valid,
                "partial": partial,
                "note": note,
                "start_ms": start_ms,
                "stop_ms": stop_ms,
            }
        )
        seated_captured += captured
        seated_counted += counted
        seated_valid += valid
        seated_span_ms += max(0, stop_ms - start_ms)

    timestamps = [int(row["ts_ms"]) for row in camera_rows]
    if len(timestamps) >= 2:
        span_s = max(0.001, (max(timestamps) - min(timestamps)) / 1000.0)
        fps = (len(timestamps) - 1) / span_s
    else:
        fps = 0.0
    seated_minutes = (seated_counted / fps / 60.0) if fps else 0.0
    valid_pct = (100.0 * seated_valid / seated_counted) if seated_counted else 0.0
    seat_zero_pct = (100.0 * (seated_captured - seated_counted) / seated_captured) if seated_captured else 0.0
    complete = sum(1 for row in segment_rows if row["present"] and not row["partial"])
    failing = complete < len(SLOTS)
    return {
        "fps": fps,
        "seated_minutes": seated_minutes,
        "valid_pct": valid_pct,
        "seat_zero_pct": seat_zero_pct,
        "complete_segments": complete,
        "expected_segments": len(SLOTS),
        "failing": failing,
        "segments": segment_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True, help="Collection day, YYYY-MM-DD")
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    args = parser.parse_args()

    included = []
    ignored = []
    for key, camera_path, event_path in session_pairs(args.raw):
        events = read_events(event_path)
        if not events:
            ignored.append((key, "empty event file"))
            continue
        day = collection_day(parse_london(events[0]["london_time"]))
        if day != args.date:
            continue
        ended = any(row["event"] == "probe_end" for row in events)
        if not ended:
            ignored.append((key, "no probe_end"))
            continue
        included.append((key, analyse(read_camera(camera_path), events)))

    QA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = QA_DIR / ("%s.md" % args.date)
    lines = [
        "# Daily QA %s" % args.date,
        "",
        "Evening recordings that start before 06:00 London time are kept on the previous calendar day.",
        "A segment is partial when fewer than 80 percent of its frames were counted.",
        "Seat FSR zero is the share of baseline and posture frames whose seat reading was 0.",
        "A round fails when any of the six labels is missing or partial.",
        "",
        "| Probe | Seated minutes | Camera fps | Valid ear-shoulder while seated | Seat FSR zero | Complete segments | Flag |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, result in included:
        lines.append(
            "| %s | %.2f | %.1f | %.1f%% | %.1f%% | %d/%d | %s |"
            % (
                key,
                result["seated_minutes"],
                result["fps"],
                result["valid_pct"],
                result["seat_zero_pct"],
                result["complete_segments"],
                result["expected_segments"],
                "FAIL" if result["failing"] else "ok",
            )
        )
    lines.append("")
    lines.append("## Segments")
    lines.append("")
    for key, result in included:
        lines.append("### %s" % key)
        lines.append("")
        lines.append("| Segment | Captured | Counted | Valid | Flag |")
        lines.append("| --- | --- | --- | --- | --- |")
        for segment in result["segments"]:
            flag = segment["note"]
            lines.append(
                "| %s | %d | %d | %d | %s |"
                % (segment["name"], segment["captured"], segment["counted"], segment["valid"], flag)
            )
        lines.append("")
    if ignored:
        lines.append("## Ignored")
        lines.append("")
        for key, reason in ignored:
            lines.append("- %s: %s" % (key, reason))
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(out_path)
    for line in lines:
        if line.startswith("|") or line.startswith("#") or line.startswith("-"):
            print(line)


if __name__ == "__main__":
    main()
