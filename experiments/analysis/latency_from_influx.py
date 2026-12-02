"""End-to-end robot latency from InfluxDB: fusion state change -> robot ack.

Reads the spine_buddy bucket with the read-only token in system/pc_pipeline/.env.readonly.
Transitions come from the events measurement (label "live", written by the
bridge for every sb/event with event "state"). Only transitions that change
the robot command are paired: SLOUCH_ALERT -> nod, SIT_TOO_LONG -> slouch,
SEVERE -> shake, MONITOR -> upright. The ack is the first point in the robot
measurement after the transition whose state changes to that command.
Both timestamps are the laptop receive time rx_ms, so they share one clock.
Pairs more than --max-gap-s apart are excluded and counted.

    python experiments/analysis/latency_from_influx.py --start "2026-11-30 17:00" --stop "2026-12-01 01:30"
"""

import argparse
import csv
import io
import json
import statistics
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "system" / "pc_pipeline"))

from fusion_state import robot_command
from influx_bridge import load_env

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ENV_PATH = REPO / "system" / "pc_pipeline" / ".env.readonly"
LONDON = ZoneInfo("Europe/London")
STATES = ("SLOUCH_ALERT", "MONITOR", "SIT_TOO_LONG", "SEVERE")


def london(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M").replace(tzinfo=LONDON)


def rfc3339(moment):
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(text):
    text = text.replace("Z", "+00:00")
    if "." in text:
        head, rest = text.split(".", 1)
        digits = rest[: rest.index("+")]
        text = "%s.%s%s" % (head, digits[:6].ljust(6, "0"), rest[rest.index("+"):])
    return datetime.fromisoformat(text)


def query(env, flux):
    request = urllib.request.Request(
        "%s/api/v2/query?org=%s" % (env["INFLUX_URL"].rstrip("/"), urllib.request.quote(env["INFLUX_ORG"])),
        data=flux.encode("utf-8"),
        method="POST",
    )
    request.add_header("Authorization", "Token %s" % env["INFLUX_TOKEN"])
    request.add_header("Content-Type", "application/vnd.flux")
    request.add_header("Accept", "application/csv")
    with urllib.request.urlopen(request, timeout=60) as response:
        text = response.read().decode("utf-8")
    rows = []
    header = None
    for row in csv.reader(io.StringIO(text)):
        if not row or not any(row):
            header = None
            continue
        if header is None:
            header = row
            continue
        rows.append(dict(zip(header, row)))
    return rows


def fetch(env, start, stop):
    bucket = env["INFLUX_BUCKET"]
    span = 'from(bucket: "%s") |> range(start: %s, stop: %s)' % (bucket, rfc3339(start), rfc3339(stop))
    events = query(env, span + """
  |> filter(fn: (r) => r._measurement == "events" and r.label == "live")
  |> filter(fn: (r) => r._field == "state" or r._field == "from_state" or r._field == "robot_cmd")
  |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
  |> keep(columns: ["_time", "session_id", "state", "from_state", "robot_cmd"])
""")
    robot = query(env, span + """
  |> filter(fn: (r) => r._measurement == "robot" and r._field == "state")
  |> keep(columns: ["_time", "_value"])
""")
    transitions = sorted(
        (parse_time(row["_time"]), row.get("session_id", ""), row.get("state", ""), row.get("from_state", ""))
        for row in events
    )
    acks = sorted((parse_time(row["_time"]), row["_value"]) for row in robot)
    return transitions, acks


def pair(transitions, acks, max_gap_s):
    edges = [(t, state) for index, (t, state) in enumerate(acks) if index == 0 or acks[index - 1][1] != state]
    pairs, excluded, unmatched = [], [], []
    for t, session, state, from_state in transitions:
        if state not in STATES or robot_command(state) == robot_command(from_state):
            continue
        wanted = robot_command(state)
        ack = next((et for et, es in edges if et >= t and es == wanted), None)
        item = {"time_utc": t.isoformat(), "session_id": session, "state": state, "from_state": from_state, "robot": wanted}
        if ack is None:
            unmatched.append(item)
            continue
        item["latency_ms"] = round((ack - t).total_seconds() * 1000.0, 1)
        (pairs if item["latency_ms"] <= max_gap_s * 1000.0 else excluded).append(item)
    return pairs, excluded, unmatched


def summary(values):
    if not values:
        return {"n": 0, "median_ms": None, "min_ms": None, "max_ms": None}
    return {"n": len(values), "median_ms": round(statistics.median(values), 1), "min_ms": min(values), "max_ms": max(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2026-11-30 17:00", help="Europe/London, YYYY-MM-DD HH:MM")
    parser.add_argument("--stop", default="2026-12-01 01:30", help="Europe/London, YYYY-MM-DD HH:MM")
    parser.add_argument("--max-gap-s", type=float, default=5.0)
    parser.add_argument("--out", type=Path, default=REPO / "experiments" / "results" / "eval" / "latency_20261201.json")
    args = parser.parse_args()

    env = load_env(ENV_PATH)
    start, stop = london(args.start), london(args.stop)
    transitions, acks = fetch(env, start, stop)
    pairs, excluded, unmatched = pair(transitions, acks, args.max_gap_s)
    result = {
        "window_london": [args.start, args.stop],
        "source": "InfluxDB spine_buddy: events (label live, state changes) paired with robot (state edges), both rx_ms",
        "state_change_events_in_window": len(transitions),
        "robot_points_in_window": len(acks),
        "max_gap_s": args.max_gap_s,
        "excluded_over_max_gap": len(excluded),
        "unmatched": len(unmatched),
        "per_state": {state: summary([p["latency_ms"] for p in pairs if p["state"] == state]) for state in STATES},
        "overall": summary([p["latency_ms"] for p in pairs]),
        "pairs": pairs,
        "excluded": excluded,
        "unmatched_transitions": unmatched,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("window %s to %s (Europe/London)" % (args.start, args.stop))
    print("state-change events %d, robot points %d" % (len(transitions), len(acks)))
    for state in STATES:
        s = result["per_state"][state]
        print("%-13s n=%d median=%s min=%s max=%s" % (state, s["n"], s["median_ms"], s["min_ms"], s["max_ms"]))
    s = result["overall"]
    print("%-13s n=%d median=%s min=%s max=%s" % ("overall", s["n"], s["median_ms"], s["min_ms"], s["max_ms"]))
    print("excluded > %.0f s: %d, unmatched: %d" % (args.max_gap_s, len(excluded), len(unmatched)))
    print("saved %s" % args.out)


if __name__ == "__main__":
    main()
