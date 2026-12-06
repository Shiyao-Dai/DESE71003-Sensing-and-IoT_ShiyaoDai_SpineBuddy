"""Upright versus slouch ear-shoulder angle gap in the 8 Nov early camera trials.

Reads the MediaPipe Pose Lite trial CSVs (mediapipe_lite_2026-11-08*.csv),
recorded from the early front-side camera position, about 30 s upright and
30 s slouch each. Means use only rows with angle_reliable True, the same rule
as the per-file summaries written by the trial script. delta_deg is the
slouch mean minus the upright mean. view is the tag in the file name.
A file without reliable rows for both postures is skipped.

Usage:
    python experiments/analysis/frontside_angle_delta.py --trials <test_results dir>
"""

import argparse
import csv
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE.parents[0] / "results" / "tables" / "frontside_angle_delta.csv"
PREFIX = "mediapipe_lite_2026-11-08"
COLUMNS = ("view", "posture", "mean_upright_deg", "mean_slouch_deg", "delta_deg", "n_frames", "source_file")


def view_tag(name):
    tag = name[len(PREFIX):].removesuffix(".csv").strip("_")
    return tag or "unlabelled"


def summarise(path):
    angles = {"upright": [], "slouch": []}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["angle_reliable"] != "True" or row["posture"] not in angles:
                continue
            angles[row["posture"]].append(float(row["slouch_angle_deg"]))
    if not angles["upright"] or not angles["slouch"]:
        print("skipped %s: upright %d, slouch %d reliable rows" % (path.name, len(angles["upright"]), len(angles["slouch"])))
        return None
    upright = statistics.mean(angles["upright"])
    slouch = statistics.mean(angles["slouch"])
    return {
        "view": view_tag(path.name),
        "posture": "upright_vs_slouch",
        "mean_upright_deg": round(upright, 2),
        "mean_slouch_deg": round(slouch, 2),
        "delta_deg": round(slouch - upright, 2),
        "n_frames": len(angles["upright"]) + len(angles["slouch"]),
        "source_file": path.name,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    found = [summarise(path) for path in sorted(args.trials.glob(PREFIX + "*.csv"))]
    rows = [row for row in found if row is not None]
    if not rows:
        raise SystemExit("no %s*.csv in %s" % (PREFIX, args.trials))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    gaps = [abs(row["delta_deg"]) for row in rows]
    print("files %d, |delta| min %.2f max %.2f" % (len(rows), min(gaps), max(gaps)))


if __name__ == "__main__":
    main()
