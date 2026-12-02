"""Check that seat, camera, robot and fusion streams line up in InfluxDB.

All live points are stamped with the laptop receive time (rx_ms).
For each stream this prints the message rate, the arrival jitter, and the
sender-to-laptop offset (rx_ms - src_ts_ms) where the sender has a clock.
It also saves one plot of the same window for all streams.
Uses the read-only token in system/pc_pipeline/.env.readonly and never prints it.

    python system/pc_pipeline/sync_check.py
    python system/pc_pipeline/sync_check.py --seconds 60 --out sync_60s.png
"""

import argparse
import csv
import io
import statistics
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from influx_bridge import load_env

HERE = Path(__file__).resolve().parent
STATE_ORDER = ["AWAY", "BASELINE", "SEATED_OK", "SLOUCH_PENDING", "SLOUCH", "SLOUCH_ALERT", "SIT_TOO_LONG"]
ROBOT_ORDER = ["upright", "nod", "slouch"]


def query(env, flux):
    target = "%s/api/v2/query?org=%s" % (env["INFLUX_URL"].rstrip("/"), urllib.request.quote(env["INFLUX_ORG"]))
    request = urllib.request.Request(target, data=flux.encode("utf-8"), method="POST")
    request.add_header("Authorization", "Token %s" % env["INFLUX_TOKEN"])
    request.add_header("Content-Type", "application/vnd.flux")
    request.add_header("Accept", "application/csv")
    with urllib.request.urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8")
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        if row.get("_time"):
            rows.append(row)
    return rows


def fetch(env, measurement, fields, seconds):
    names = " or ".join('r._field == "%s"' % name for name in fields)
    flux = (
        'from(bucket: "%s") |> range(start: -%ds) '
        '|> filter(fn: (r) => r._measurement == "%s") |> filter(fn: (r) => %s) '
        '|> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")'
    ) % (env["INFLUX_BUCKET"], seconds, measurement, names)
    rows = query(env, flux)
    rows.sort(key=lambda row: int(row.get("rx_ms") or 0))
    return rows


def num(row, key):
    value = row.get(key)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def describe(name, rows, seconds, offset_key):
    rx = [num(row, "rx_ms") for row in rows if num(row, "rx_ms") is not None]
    if len(rx) < 2:
        print("%-7s no data" % name)
        return
    gaps = [b - a for a, b in zip(rx, rx[1:])]
    line = "%-7s %5.1f msg/s  gap median %4.0f ms  jitter sd %4.0f ms  max gap %5.0f ms" % (
        name,
        len(rx) / seconds,
        statistics.median(gaps),
        statistics.pstdev(gaps),
        max(gaps),
    )
    if offset_key:
        offsets = [num(row, "rx_ms") - num(row, offset_key) for row in rows if num(row, offset_key) is not None and num(row, "rx_ms") is not None]
        if offsets:
            offsets.sort()
            p95 = offsets[int(0.95 * (len(offsets) - 1))]
            line += "  rx-src median %+.0f ms p95 %+.0f ms" % (statistics.median(offsets), p95)
    print(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--out", default=str(HERE.parents[1] / "experiments" / "results" / "eval" / "sync_check.png"))
    args = parser.parse_args()
    env = load_env(HERE / ".env.readonly")

    seat = fetch(env, "seat", ["seat_raw", "back_raw", "rx_ms", "src_ts_ms"], args.seconds)
    camera = fetch(env, "camera", ["es_angle_deg", "rx_ms", "src_ts_ms"], args.seconds)
    robot = fetch(env, "robot", ["state", "a", "b", "rx_ms"], args.seconds)
    fusion = fetch(env, "fusion", ["state", "rel_angle_deg", "rx_ms", "src_ts_ms"], args.seconds)

    print("window last %d s, time base = laptop receive time rx_ms" % args.seconds)
    describe("seat", seat, args.seconds, "src_ts_ms")
    describe("camera", camera, args.seconds, "src_ts_ms")
    describe("robot", robot, args.seconds, None)
    describe("fusion", fusion, args.seconds, "src_ts_ms")

    starts = [num(rows[0], "rx_ms") for rows in (seat, camera, robot, fusion) if rows]
    if not starts:
        print("nothing to plot")
        return
    t0 = min(starts)

    def series(rows, key):
        xs, ys = [], []
        for row in rows:
            value = num(row, key)
            if value is None:
                continue
            xs.append((num(row, "rx_ms") - t0) / 1000.0)
            ys.append(value)
        return xs, ys

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for key, color in (("seat_raw", "#1f4e79"), ("back_raw", "#8a4b2f")):
        xs, ys = series(seat, key)
        axes[0].plot(xs, ys, color=color, label=key.replace("_raw", " FSR"))
    axes[0].set_ylabel("Seat ADC")
    axes[0].legend(loc="upper right")
    xs, ys = series(camera, "es_angle_deg")
    axes[1].plot(xs, ys, ".", markersize=2, color="#1f6b4a")
    axes[1].set_ylabel("Ear-shoulder\nangle (deg)")
    for key, color in (("a", "#1f4e79"), ("b", "#8a4b2f")):
        xs, ys = series(robot, key)
        axes[2].plot(xs, ys, color=color, label="servo " + key.upper())
    axes[2].set_ylabel("Robot angle (deg)")
    axes[2].legend(loc="upper right")
    xs = [(num(row, "rx_ms") - t0) / 1000.0 for row in fusion if row.get("state") in STATE_ORDER]
    ys = [STATE_ORDER.index(row["state"]) for row in fusion if row.get("state") in STATE_ORDER]
    axes[3].step(xs, ys, where="post", color="#a23b2a")
    axes[3].set_yticks(range(len(STATE_ORDER)))
    axes[3].set_yticklabels(STATE_ORDER, fontsize=8)
    axes[3].set_ylabel("Fusion state")
    axes[3].set_xlabel("Seconds (laptop receive time)")
    fig.suptitle("Spine Buddy streams on one clock, last %d s" % args.seconds)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print("plot saved %s" % out)


if __name__ == "__main__":
    main()
