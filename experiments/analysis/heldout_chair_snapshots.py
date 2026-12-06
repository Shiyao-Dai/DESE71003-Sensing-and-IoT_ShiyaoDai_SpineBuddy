"""Export the chair readings saved once per segment for the four held-out rounds.

Each row is the seat and backrest raw value at the segment snapshot, with the
live thresholds applied: pressed if raw > 800, released if raw < 500,
otherwise between. A snapshot is one reading, so no hysteresis state is kept.

Usage:
    python experiments/analysis/heldout_chair_snapshots.py --snapshots <snapshots.csv>
"""

import argparse
import csv
from pathlib import Path

THRESHOLD_ON = 800
THRESHOLD_OFF = 500
PROBES = (
    "probe_20261123_173319",
    "probe_20261123_174504",
    "probe_20261124_222606",
    "probe_20261124_223906",
)
EXPECTED = {
    "baseline": ("pressed", "any"),
    "upright_back": ("pressed", "pressed"),
    "upright_noback": ("pressed", "released"),
    "mild_slouch": ("pressed", "released"),
    "severe_slouch": ("pressed", "released"),
    "other": ("pressed", "any"),
}
HERE = Path(__file__).resolve().parent
OUT_PATH = HERE.parents[0] / "results" / "tables" / "heldout_chair_snapshots.csv"
COLUMNS = (
    "round",
    "segment",
    "laptop_time",
    "seat_raw",
    "back_raw",
    "seat_state",
    "back_state",
    "expected_seat",
    "expected_back",
    "fits_posture",
)


def state(raw):
    if raw > THRESHOLD_ON:
        return "pressed"
    if raw < THRESHOLD_OFF:
        return "released"
    return "between"


def fits(actual, expected):
    return expected == "any" or actual == expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    with args.snapshots.open(encoding="utf-8", newline="") as handle:
        source = [row for row in csv.DictReader(handle) if row["round_id"] in PROBES]
    order = {probe: index for index, probe in enumerate(PROBES)}
    labels = list(EXPECTED)
    source.sort(key=lambda row: (order[row["round_id"]], labels.index(row["label"]) if row["label"] in labels else len(labels)))
    rows = []
    for row in source:
        seat_raw = int(float(row["seat_fsr"]))
        back_raw = int(float(row["back_fsr"]))
        seat_state = state(seat_raw)
        back_state = state(back_raw)
        expected_seat, expected_back = EXPECTED.get(row["label"], ("any", "any"))
        ok = fits(seat_state, expected_seat) and fits(back_state, expected_back)
        rows.append(
            {
                "round": row["round_id"],
                "segment": row["label"],
                "laptop_time": row["timestamp"],
                "seat_raw": seat_raw,
                "back_raw": back_raw,
                "seat_state": seat_state,
                "back_state": back_state,
                "expected_seat": expected_seat,
                "expected_back": expected_back,
                "fits_posture": int(ok),
            }
        )
    missing = [probe for probe in PROBES if not any(item["round"] == probe for item in rows)]
    if missing:
        raise SystemExit("no snapshots for %s" % ", ".join(missing))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    for item in rows:
        if not item["fits_posture"]:
            print("MISMATCH %s %s seat=%s back=%s" % (item["round"], item["segment"], item["seat_state"], item["back_state"]))
    print("rows %d, mismatches %d" % (len(rows), sum(1 for item in rows if not item["fits_posture"])))


if __name__ == "__main__":
    main()
