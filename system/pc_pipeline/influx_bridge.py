"""The only process that writes the spine_buddy bucket.

Subscribes to sb/seat, sb/health, sb/camera, sb/event, sb/robot/status
and sb/fusion. Live points are stamped with the laptop receive time rx_ms,
so all streams share one clock. The sender's own time is kept as src_ts_ms.
sb/event carries session start/stop and every fusion state change
(event "state"), both stored in the events measurement.
Also accepts backfill points on localhost from csv_to_influx.py.
The write token is read from the gitignored .env next to this file.
This process does not print that token.

Run with the siot env, from any directory:

    python system/pc_pipeline/influx_bridge.py
"""

import json
import socket
import sys
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from influx_write import BACKFILL_HOST, BACKFILL_PORT, WriteError, encode_point, write_points


HERE = Path(__file__).resolve().parent
ENV_PATH = HERE / ".env"
MQTT_ENV = HERE / ".env"


def load_env(path):
    values = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line and "=" not in line.split(":", 1)[0]:
            key, value = line.split(":", 1)
        elif "=" in line:
            key, value = line.split("=", 1)
        else:
            continue
        values[key.strip()] = value.strip()
    return values


class Bridge:
    def __init__(self, env):
        self.url = env["INFLUX_URL"]
        self.org = env["INFLUX_ORG"]
        self.bucket = env["INFLUX_BUCKET"]
        self.token = env["INFLUX_TOKEN"]
        self.session_id = "unset"
        self.label = "none"
        self.rssi = None
        self.lock = threading.Lock()
        self.pending = []
        self.written = 0
        self.stop = threading.Event()

    def add(self, measurement, tags, fields, ts_ms):
        line = encode_point(measurement, tags, fields, ts_ms)
        if line is None:
            return
        with self.lock:
            self.pending.append(line)

    def flush(self, force=False):
        with self.lock:
            if not self.pending:
                return
            if not force and len(self.pending) < 200:
                return
            batch = self.pending
            self.pending = []
        self._write(batch)

    def _write(self, batch):
        last = None
        for _attempt in range(2):
            try:
                write_points(self.url, self.org, self.bucket, self.token, batch)
                self.written += len(batch)
                return
            except WriteError as exc:
                last = exc
                time.sleep(0.4)
        print("WRITE FAILED twice: %s" % last, file=sys.stderr)
        self.stop.set()

    def tags(self, body, device):
        return {
            "device": body.get("device") or device,
            "session_id": body.get("session_id") or self.session_id,
            "label": body.get("label") or self.label,
        }

    def on_seat(self, body, rx_ms):
        fields = {
            "seat_raw": body.get("seat_raw"),
            "back_raw": body.get("back_raw"),
            "seat_on": body.get("seat_on"),
            "back_on": body.get("back_on"),
            "rx_ms": rx_ms,
            "src_ts_ms": body.get("ts_ms"),
        }
        if self.rssi is not None:
            fields["rssi"] = self.rssi
        self.add("seat", self.tags(body, "esp32a"), fields, rx_ms)

    def on_robot(self, body, rx_ms):
        self.add(
            "robot",
            self.tags({}, "esp32b"),
            {
                "state": body.get("state"),
                "a": body.get("a"),
                "b": body.get("b"),
                "speed": body.get("speed"),
                "cmd_ms": body.get("t_ms"),
                "rx_ms": rx_ms,
            },
            rx_ms,
        )

    def on_fusion(self, body, rx_ms):
        self.add(
            "fusion",
            self.tags(body, "laptop"),
            {
                "state": body.get("state"),
                "angle_1s_deg": body.get("angle_1s_deg"),
                "baseline_deg": body.get("baseline_deg"),
                "rel_angle_deg": body.get("rel_angle_deg"),
                "seated": body.get("seated"),
                "leaning": body.get("leaning"),
                "slouch_s": body.get("slouch_s"),
                "sit_s": body.get("sit_s"),
                "severe_s": body.get("severe_s"),
                "break_s": body.get("break_s"),
                "src_ts_ms": body.get("ts_ms"),
                "rx_ms": rx_ms,
            },
            rx_ms,
        )

    def on_health(self, body):
        rssi = body.get("rssi")
        if rssi is None:
            return
        try:
            self.rssi = int(rssi)
        except (TypeError, ValueError):
            return

    def on_camera(self, body, rx_ms):
        ts_ms = body.get("ts_ms")
        if ts_ms is None:
            return
        if body.get("session_id"):
            self.session_id = str(body["session_id"])
        if body.get("label"):
            self.label = str(body["label"])
        self.add(
            "camera",
            self.tags(body, "laptop"),
            {
                "es_angle_deg": body.get("es_angle_deg"),
                "es_offset_norm": body.get("es_offset_norm"),
                "hip_angle_deg": body.get("hip_angle_deg"),
                "hip_visibility": body.get("hip_visibility"),
                "rx_ms": rx_ms,
                "src_ts_ms": ts_ms,
            },
            rx_ms,
        )

    def on_event(self, body, rx_ms):
        ts_ms = body.get("ts_ms")
        label = body.get("label") or "none"
        session_id = body.get("session_id") or self.session_id
        state = body.get("state")
        if ts_ms is None:
            return
        if body.get("event") == "state":
            self.on_state_change(body, rx_ms)
            return
        if state not in ("start", "stop"):
            return
        self.add(
            "events",
            {
                "device": body.get("device") or "laptop",
                "session_id": session_id,
                "label": label,
            },
            {"state": state, "rx_ms": rx_ms},
            ts_ms,
        )
        if state == "start":
            self.session_id = str(session_id)
            self.label = str(label)
        elif self.label == str(label):
            self.label = "none"

    def on_state_change(self, body, rx_ms):
        self.add(
            "events",
            self.tags(body, "laptop"),
            {
                "state": body.get("state"),
                "from_state": body.get("from_state"),
                "robot_cmd": body.get("robot_cmd"),
                "sit_s": body.get("sit_s"),
                "slouch_s": body.get("slouch_s"),
                "src_ts_ms": body.get("ts_ms"),
                "rx_ms": rx_ms,
            },
            rx_ms,
        )

    def on_backfill(self, body):
        self.add(
            body.get("measurement"),
            body.get("tags") or {},
            body.get("fields") or {},
            body.get("ts_ms"),
        )


def serve_backfill(bridge):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((BACKFILL_HOST, BACKFILL_PORT))
    server.listen(1)
    server.settimeout(1.0)
    print("backfill listening on %s port %s" % (BACKFILL_HOST, BACKFILL_PORT))
    while not bridge.stop.is_set():
        try:
            conn, _addr = server.accept()
        except socket.timeout:
            continue
        except OSError as exc:
            print("backfill accept failed: %s" % exc, file=sys.stderr)
            break
        with conn:
            conn.settimeout(60)
            buffer = b""
            while not bridge.stop.is_set():
                try:
                    chunk = conn.recv(65536)
                except socket.timeout:
                    break
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    raw, buffer = buffer.split(b"\n", 1)
                    if not raw.strip():
                        continue
                    try:
                        body = json.loads(raw.decode("utf-8"))
                    except (UnicodeError, json.JSONDecodeError) as exc:
                        print("backfill row skipped: %s" % exc, file=sys.stderr)
                        continue
                    try:
                        bridge.on_backfill(body)
                    except WriteError as exc:
                        print("backfill row rejected: %s" % exc, file=sys.stderr)
            bridge.flush(force=True)
    server.close()


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    env = load_env(ENV_PATH)
    mqtt_env = load_env(MQTT_ENV)
    for key in ("INFLUX_URL", "INFLUX_ORG", "INFLUX_BUCKET", "INFLUX_TOKEN"):
        if not env.get(key):
            raise SystemExit("Missing %s in system/pc_pipeline/.env. Copy .env.example and fill the write token there." % key)
    host = mqtt_env.get("MQTT_HOST") or "localhost"
    port = int(mqtt_env.get("MQTT_PORT") or "1883")
    user = mqtt_env.get("MQTT_USER") or ""
    password = mqtt_env.get("MQTT_PASS") or ""
    if not user or not password:
        raise SystemExit("MQTT login is missing from system/pc_pipeline/.env")

    bridge = Bridge(env)
    print("bridge up. bucket %s. write token stays in system/pc_pipeline/.env" % bridge.bucket)

    def on_connect(client, userdata, flags, reason_code, properties):
        if str(reason_code) != "Success":
            print("MQTT connect failed: %s" % reason_code, file=sys.stderr)
            return
        client.subscribe("sb/seat")
        client.subscribe("sb/health")
        client.subscribe("sb/camera")
        client.subscribe("sb/event")
        client.subscribe("sb/robot/status")
        client.subscribe("sb/fusion")
        print("subscribed sb/seat sb/health sb/camera sb/event sb/robot/status sb/fusion")

    def on_message(client, userdata, message):
        rx_ms = int(time.time() * 1000)
        try:
            body = json.loads(message.payload.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return
        if message.topic == "sb/seat":
            bridge.on_seat(body, rx_ms)
        elif message.topic == "sb/health":
            bridge.on_health(body)
        elif message.topic == "sb/camera":
            bridge.on_camera(body, rx_ms)
        elif message.topic == "sb/event":
            bridge.on_event(body, rx_ms)
        elif message.topic == "sb/robot/status" and not message.retain:
            bridge.on_robot(body, rx_ms)
        elif message.topic == "sb/fusion":
            bridge.on_fusion(body, rx_ms)

    def on_disconnect(client, userdata, flags, reason_code, properties):
        print("MQTT disconnected. Retrying.", file=sys.stderr)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="spine-influx-bridge")
    client.username_pw_set(user, password)
    client.reconnect_delay_set(min_delay=1, max_delay=10)
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    last = None
    for _attempt in range(2):
        try:
            client.connect(host, port, keepalive=30)
            last = None
            break
        except Exception as exc:
            last = exc
            time.sleep(1)
    if last is not None:
        raise SystemExit("MQTT connect failed twice: %s" % type(last).__name__)
    client.loop_start()
    threading.Thread(target=serve_backfill, args=(bridge,), daemon=True).start()

    last_flush = time.time()
    last_report = time.time()
    try:
        while not bridge.stop.is_set():
            time.sleep(0.2)
            now = time.time()
            if now - last_flush >= 1:
                bridge.flush(force=True)
                last_flush = now
            if now - last_report >= 10:
                print("wrote %d points" % bridge.written)
                last_report = now
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        bridge.flush(force=True)
        client.loop_stop()
        client.disconnect()
        print("bridge exit. wrote %d points" % bridge.written)
        if bridge.stop.is_set():
            raise SystemExit(1)


if __name__ == "__main__":
    main()
