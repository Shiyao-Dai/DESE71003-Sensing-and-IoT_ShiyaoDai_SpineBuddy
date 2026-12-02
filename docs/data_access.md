# How to read Spine Buddy data

Data current as of 2026-12-01. Local InfluxDB 2.7, organisation `siot`, bucket `spine_buddy`.

One writer (the bridge). Everyone else is read-only. A future device that must write gets its own scoped token for its own measurement only.

The write token lives only in `system/pc_pipeline/.env`. Only `system/pc_pipeline/influx_bridge.py` reads it. Other scripts use the read-only token in `system/pc_pipeline/.env.readonly`. Both files are gitignored. The repository commits only the empty placeholders in `system/pc_pipeline/.env.example` and `system/pc_pipeline/.env.readonly.example`.

If a device must write for itself, give it a separate token limited to its own measurement. Do not give it write access to the whole bucket.

## Who writes

`system/pc_pipeline/influx_bridge.py` runs alone in the background. It subscribes to:

| Topic | Stored as |
| --- | --- |
| `sb/seat` | measurement `seat` |
| `sb/health` | Not its own points. The latest `rssi` is stored on the next `seat` point |
| `sb/camera` | measurement `camera` |
| `sb/robot/status` | measurement `robot`, non-retained messages only |
| `sb/fusion` | measurement `fusion`, 2 Hz |
| `sb/event` | measurement `events`: session `start` / `stop`, and each fusion state change (`event` is `state`) |

From 2026-11-30, live points use the laptop MQTT receive time `rx_ms`, so every stream shares one clock. The sender's own time stays in `src_ts_ms`. Earlier points used the device or frame UTC milliseconds. `sb/event` `start` / `stop` still use the sender's `ts_ms`.

The bridge does not keep a write token in any other script. A local CSV backup can be handed to the bridge for backfill. The CSV remains the raw backup and is not stored in this repository.

In a camera CSV, `esh_angle_deg` (ear-shoulder-hip angle, written only when hip visibility is at least 0.5) is stored as `hip_angle_deg`. That CSV has no separate receive time, so on backfill `rx_ms` equals the frame time. On the live stream, `rx_ms` is when the bridge received the MQTT message.

## Measurements

Tags are `device`, `session_id`, and `label`.

| measurement | fields |
| --- | --- |
| `seat` | `seat_raw`, `back_raw`, `seat_on`, `back_on`, `rssi`, `rx_ms`, `src_ts_ms` |
| `camera` | `es_angle_deg`, `es_offset_norm`, `hip_angle_deg`, `hip_visibility`, `rx_ms`, `src_ts_ms` |
| `robot` | `state` (`upright` / `nod` / `slouch` / `shake`), `a`, `b`, `speed`, `cmd_ms`, `rx_ms`. SEVERE is sent as `shake` for historical reasons; the robot bends forward and nods |
| `fusion` | `state`, `angle_1s_deg`, `baseline_deg`, `rel_angle_deg`, `seated`, `leaning`, `slouch_s`, `sit_s`, `severe_s`, `break_s`, `src_ts_ms`, `rx_ms` |
| `events` | Session: `state` (`start` / `stop`), `rx_ms`. State change: `state` (`AWAY` through `SEVERE`), `from_state`, `robot_cmd`, `sit_s`, `slouch_s`, `src_ts_ms`, `rx_ms` |

`device`: the seat is `esp32a`, the robot is `esp32b`, and the camera, fusion, and events are `laptop`.

## Query examples

Put the read-only token in the request header. Do not write it anywhere except the env file. The Flux below contains no token.

Seat readings from the last hour:

```flux
from(bucket: "spine_buddy")
  |> range(start: -1h)
  |> filter(fn: (r) => r._measurement == "seat")
  |> filter(fn: (r) => r._field == "seat_raw" or r._field == "back_raw")
```

Seat raw values and laptop receive time for one collection:

```flux
from(bucket: "spine_buddy")
  |> range(start: 2026-11-19T21:08:00Z, stop: 2026-11-19T21:12:00Z)
  |> filter(fn: (r) => r._measurement == "seat" and r.session_id == "20261119_210901")
  |> filter(fn: (r) => r._field == "seat_raw" or r._field == "rx_ms")
```

Label start and stop inside one session:

```flux
from(bucket: "spine_buddy")
  |> range(start: 2026-11-19T00:00:00Z, stop: 2026-11-20T00:00:00Z)
  |> filter(fn: (r) => r._measurement == "events" and r._field == "state")
  |> filter(fn: (r) => r.session_id == "20261119_210901")
```

Every state change in a live session, including SEVERE:

```flux
from(bucket: "spine_buddy")
  |> range(start: -1d)
  |> filter(fn: (r) => r._measurement == "events" and r.label == "live" and r._field == "state")
```

## Landmark CSVs (side view)

Formal training and evaluation rounds are the 12 side-view files placed in `data/side_view/`, recorded on 14 Nov 2026. The camera faced the person's left side. The files store MediaPipe Pose coordinates and posture labels, not images. Scored frames are rows labelled upright or slouch. Total size is 81877159 bytes. They stay on the local machine and are available on request. They are not in this repository.

| round | raw rows | scored frames | upright | slouch | bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 6740 | 3321 | 1738 | 1583 | 8396368 |
| 2 | 7478 | 3618 | 1671 | 1947 | 9314872 |
| 3 | 7431 | 3654 | 1695 | 1959 | 9243074 |
| 4 | 7035 | 3414 | 1813 | 1601 | 8758490 |
| 5 | 7512 | 3970 | 1657 | 2313 | 9342680 |
| 6 | 9308 | 4129 | 1831 | 2298 | 11594486 |
| 7 | 1663 | 1406 | 1406 | 0 | 2075242 |
| 8 | 3450 | 2940 | 2940 | 0 | 4284589 |
| 9 | 3788 | 3530 | 1799 | 1731 | 4715592 |
| 10 | 2030 | 1771 | 1771 | 0 | 2530936 |
| 11 | 1536 | 651 | 385 | 266 | 1915298 |
| 12 | 7796 | 5711 | 4482 | 1229 | 9705532 |
| total | 65767 | 38115 | 23188 | 14927 | 81877159 |
