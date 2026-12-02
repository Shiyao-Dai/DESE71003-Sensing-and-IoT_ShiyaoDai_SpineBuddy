"""Recount the 19 Nov 2026 seat-gating test at a fixed absolute 35 degree cutoff.

Inputs are the labelled camera and seat trials of the three 19 Nov sessions
(camera_trial_20261119_<id>.csv and seat_trial_20261119_<id>.csv).
Each camera frame is matched to the seat message whose laptop receive time
(pc_recv_ms) is nearest to the frame time. The seat counts as off when seat_on is 0.

Stand-up false alarms: frames labelled stand or stand up with angle >= 35.
Slouch suppression: frames labelled slouch with angle >= 35 that the seat gate
removes, over all slouch frames. spreader_20261119_220811 is the only session
recorded after the spreader card was added.
"""

import argparse
import bisect
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RAW_DIR = REPO / "data" / "raw"
OUT = REPO / "experiments" / "results" / "eval" / "seat_gating_recount.json"

SESSIONS = ["204925", "210901", "220811"]
AFTER_SPREADER = {"220811"}
CUTOFF_DEG = 35.0


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def count_session(raw, session):
    camera = read(raw / ("camera_trial_20261119_%s.csv" % session))
    seat = read(raw / ("seat_trial_20261119_%s.csv" % session))
    order = sorted((float(r["pc_recv_ms"]), k) for k, r in enumerate(seat))
    times = [t for t, _ in order]
    c = {"stand_alarms": 0, "stand_alarms_removed": 0, "slouch_frames": 0, "slouch_alarms_removed": 0}
    for row in camera:
        t = float(row["ts_ms"])
        i = bisect.bisect_right(times, t)
        j = min(range(max(i - 1, 0), min(i + 1, len(times))), key=lambda k: abs(times[k] - t))
        seat_off = seat[order[j][1]]["seat_on"] == "0"
        angle = row["es_angle_deg"]
        alarm = bool(angle) and float(angle) >= CUTOFF_DEG
        if row["label"] in ("stand", "stand up") and alarm:
            c["stand_alarms"] += 1
            c["stand_alarms_removed"] += seat_off
        if row["label"] == "slouch":
            c["slouch_frames"] += 1
            c["slouch_alarms_removed"] += alarm and seat_off
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    per = {s: count_session(args.raw, s) for s in SESSIONS}
    total = {k: sum(p[k] for p in per.values()) for k in next(iter(per.values()))}
    before = sum(p["slouch_alarms_removed"] for s, p in per.items() if s not in AFTER_SPREADER)
    result = {
        "cutoff_deg": CUTOFF_DEG,
        "match": "nearest seat pc_recv_ms to camera ts_ms; seat off when seat_on == 0",
        "sessions": per,
        "total": total,
        "stand_alarms_removed_fraction": round(total["stand_alarms_removed"] / total["stand_alarms"], 4),
        "slouch_suppressed_fraction": round(total["slouch_alarms_removed"] / total["slouch_frames"], 4),
        "slouch_alarms_removed_before_spreader": before,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
