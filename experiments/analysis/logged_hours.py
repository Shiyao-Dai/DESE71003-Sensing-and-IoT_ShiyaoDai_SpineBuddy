"""Total logged time and logging days across all timestamped CSV logs under one folder.

Each file is split into active stretches wherever two consecutive timestamps are
more than --gap-s apart. Stretches from all files are merged, so streams recorded
at the same time (camera, seat, events) are counted once. Days are UTC dates.
Model outputs, summaries, indexes, snapshots, exports and eval tables are skipped.
"""

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "experiments" / "results" / "eval" / "logged_hours.json"

TIME_COLUMNS = ("pc_recv_ms", "pc_ms", "ts_ms", "t_ms", "utc_ms", "timestamp", "time",
                "london_time", "frame_utc", "utc", "ts", "iso_time", "t_utc")
SKIP = ("posture_model", "summary", "index", "results", "snapshots", "exports", "eval")
GAP_SWEEP_S = (10, 30, 60, 120, 300, 600)

csv.field_size_limit(10 ** 9)


def parse_time(value):
    value = value.strip()
    try:
        x = float(value)
    except ValueError:
        try:
            return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    if 1.7e12 < x < 1.9e12:
        return x / 1000.0
    if 1.7e9 < x < 1.9e9:
        return x
    return None


def file_times(path):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        cols = [i for i, h in enumerate(header) if h in TIME_COLUMNS]
        times = []
        for row in reader:
            for i in cols:
                if i < len(row):
                    t = parse_time(row[i])
                    if t:
                        times.append(t)
                        break
    return sorted(times)


def summarise(series, gap_s, start_date):
    stretches = []
    for times in series.values():
        a = p = times[0]
        for t in times[1:]:
            if t - p > gap_s:
                stretches.append((a, p))
                a = t
            p = t
        stretches.append((a, p))
    if start_date:
        stretches = [s for s in stretches if dt.datetime.fromtimestamp(s[0], dt.timezone.utc).date() >= start_date]
    merged = []
    for a, b in sorted(stretches):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    days = sorted({dt.datetime.fromtimestamp(a, dt.timezone.utc).date().isoformat() for a, _ in merged})
    return {"gap_s": gap_s, "hours": round(sum(b - a for a, b in merged) / 3600.0, 2), "days": len(days), "dates": days}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="folder that holds the raw CSV logs")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    series = {}
    for path in sorted(args.root.rglob("*.csv")):
        if any(k in path.relative_to(args.root).as_posix() for k in SKIP):
            continue
        times = file_times(path)
        if len(times) > 1:
            series[path.relative_to(args.root).as_posix()] = times

    result = {
        "files": len(series),
        "all_files": [summarise(series, g, None) for g in GAP_SWEEP_S],
        "from_2026_11_14": [summarise(series, g, dt.date(2026, 11, 14)) for g in GAP_SWEEP_S],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for key in ("all_files", "from_2026_11_14"):
        for r in result[key]:
            print("%s gap>%ds: %.2f h over %d days" % (key, r["gap_s"], r["hours"], r["days"]))


if __name__ == "__main__":
    main()
