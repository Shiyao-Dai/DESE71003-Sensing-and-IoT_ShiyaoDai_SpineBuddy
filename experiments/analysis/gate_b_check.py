"""Gate B camera check.

Side camera and three timed steps.
Camera rows are not counted while the latest seat reading is 0.
This script does not write to InfluxDB. The bridge does.

    python experiments/analysis/gate_b_check.py
"""

import csv
import json
import math
import struct
import sys
import tempfile
import threading
import time
import winsound
from pathlib import Path

import cv2
import mediapipe as mp
import paho.mqtt.client as mqtt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "collection"))

import side_v2
from camera_io import open_camera

RAW_DIR = REPO / "data" / "raw"
SNAP_DIR = REPO / "data" / "snapshots"
ENV_PATH = REPO / "system" / "pc_pipeline" / ".env"
READY_SECONDS = 10.0
GAP_SECONDS = 10.0
STEPS = (
    ("upright", "Sit upright", 30.0),
    ("slouch", "Slouch", 30.0),
    ("away", "Leave the seat", 15.0),
)


def load_env(path):
    values = {}
    if not path.exists():
        raise SystemExit("Missing system/pc_pipeline/.env")
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def utc_ms():
    return int(time.time() * 1000)


def clean(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _wav(notes):
    rate = 22050
    chunks = []
    for freq, ms in notes:
        count = int(rate * ms / 1000)
        silence = int(rate * 0.04)
        amp = 28000
        samples = bytearray()
        for i in range(count):
            value = int(amp * math.sin(2 * math.pi * freq * i / rate))
            samples += int(value).to_bytes(2, "little", signed=True)
        samples += b"\x00\x00" * silence
        chunks.append(samples)
    data = b"".join(chunks)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        rate,
        rate * 2,
        2,
        16,
        b"data",
        len(data),
    )
    return header + data


def _play(notes):
    path = Path(tempfile.gettempdir()) / "spine_buddy_cue.wav"
    path.write_bytes(_wav(notes))
    try:
        winsound.PlaySound(
            str(path),
            winsound.SND_FILENAME | winsound.SND_NODEFAULT,
        )
    except RuntimeError:
        print("CUE failed")


def beep():
    _play(((880, 140),))


def beep_twice():
    _play(((880, 140), (880, 140)))


class SeatWatch:
    def __init__(self, env):
        self.seat_raw = None
        self.back_raw = None
        self.msg_times = []
        self.lock = threading.Lock()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="spine-gate-b")
        self.client.username_pw_set(env["MQTT_USER"], env["MQTT_PASS"])
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        last = None
        host = env.get("MQTT_HOST") or "localhost"
        port = int(env.get("MQTT_PORT") or "1883")
        for _attempt in range(2):
            try:
                self.client.connect(host, port, 30)
                last = None
                break
            except Exception as exc:
                last = exc
                time.sleep(1)
        if last is not None:
            raise SystemExit("MQTT connect failed twice: %s" % type(last).__name__)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if str(reason_code) == "Success":
            client.subscribe("sb/seat")
        else:
            print("MQTT connect failed: %s" % reason_code)

    def _on_message(self, client, userdata, message):
        if message.topic != "sb/seat":
            return
        try:
            body = json.loads(message.payload.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return
        with self.lock:
            self.seat_raw = body.get("seat_raw")
            self.back_raw = body.get("back_raw")
            now = time.time()
            self.msg_times.append(now)
            self.msg_times = [stamp for stamp in self.msg_times if now - stamp <= 2.0]

    def rate_hz(self):
        now = time.time()
        with self.lock:
            self.msg_times = [stamp for stamp in self.msg_times if now - stamp <= 2.0]
            if not self.msg_times:
                return 0.0
            return len(self.msg_times) / 2.0

    def absent(self):
        with self.lock:
            seat = self.seat_raw
        if seat is None:
            return False
        try:
            return int(seat) == 0
        except (TypeError, ValueError):
            return False

    def publish(self, topic, body):
        self.client.publish(topic, json.dumps(body), qos=0)

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()


def draw(frame, title, detail, left_seconds):
    lines = [title, detail, "%d s" % max(0, int(left_seconds))]
    try:
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np

        try:
            font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 32)
        except OSError:
            font = ImageFont.load_default()
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pen = ImageDraw.Draw(image)
        y = 16
        for text in lines:
            pen.text((12, y), text, font=font, fill=(0, 0, 0), stroke_width=3)
            pen.text((12, y), text, font=font, fill=(255, 255, 0))
            y += 40
        frame[:, :] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    except Exception:
        y = 40
        for text in lines:
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            y += 32


def open_side_camera():
    last = None
    for index in (0, 3, 1, 2):
        try:
            cap = open_camera(index, 640, 480, 30)
        except SystemExit as exc:
            last = exc
            continue
        print("Camera index %d" % index)
        return cap, index
    raise SystemExit(last or "Cannot open a camera.")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    session_id = "gateb_%s" % stamp
    csv_path = RAW_DIR / ("camera_gateb_%s.csv" % stamp)
    env = load_env(ENV_PATH)
    seat = SeatWatch(env)
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap, camera_index = open_side_camera()
    handle = csv_path.open("w", encoding="utf-8", newline="\n")
    writer = csv.writer(handle)
    writer.writerow(["ts_ms", "label", "es_angle_deg", "counted", "seat_raw"])
    counts = {name: {"frames": 0, "counted": 0, "valid": 0, "angle_sum": 0.0} for name, *_ in STEPS}
    counts["ready"] = {"frames": 0, "counted": 0, "valid": 0, "angle_sum": 0.0}
    counts["gap"] = {"frames": 0, "counted": 0, "valid": 0, "angle_sum": 0.0}
    label = "ready"
    step_index = -1
    next_index = 0
    phase = "ready"
    segment_t0 = time.perf_counter()
    print("Session %s" % session_id)
    print("CSV %s" % csv_path.name)
    window = "Spine Buddy Gate B"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 960, 720)
    print("Ready for %d seconds." % READY_SECONDS)
    beep()

    def publish_event(state, event_label):
        seat.publish(
            "sb/event",
            {
                "ts_ms": utc_ms(),
                "device": "laptop",
                "session_id": session_id,
                "label": event_label,
                "state": state,
            },
        )

    def one_frame(current_label, bucket):
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)
        landmarks = None if result.pose_landmarks is None else result.pose_landmarks.landmark
        if result.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                frame, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS
            )
        features = side_v2.frame_features(landmarks, frame.shape[1], frame.shape[0])
        angle = clean(features["es_angle_deg"])
        absent = seat.absent()
        counted = not absent
        ts_ms = utc_ms()
        bucket["frames"] += 1
        if counted:
            bucket["counted"] += 1
            if angle is not None:
                bucket["valid"] += 1
                bucket["angle_sum"] += angle
            seat.publish(
                "sb/camera",
                {
                    "ts_ms": ts_ms,
                    "device": "laptop",
                    "session_id": session_id,
                    "label": current_label,
                    "es_angle_deg": angle,
                    "es_offset_norm": clean(features["es_offset_norm"]),
                    "hip_angle_deg": clean(features["esh_angle_deg"]),
                    "hip_visibility": clean(features["hip_visibility"]),
                },
            )
        writer.writerow([ts_ms, current_label, "" if angle is None else "%.4f" % angle, 1 if counted else 0, ""])
        handle.flush()
        return frame

    def begin_step(index):
        nonlocal step_index, phase, segment_t0, label
        step_index = index
        phase = "run"
        segment_t0 = time.perf_counter()
        label = STEPS[index][0]
        publish_event("start", label)
        print("NOW %d/%d %s" % (index + 1, len(STEPS), label))

    try:
        while True:
            now = time.perf_counter()
            elapsed = now - segment_t0
            if phase == "ready" and elapsed >= READY_SECONDS:
                beep_twice()
                begin_step(0)
                elapsed = 0
            elif phase == "gap" and elapsed >= GAP_SECONDS:
                beep_twice()
                begin_step(next_index)
                elapsed = 0
            elif phase == "run" and elapsed >= STEPS[step_index][2]:
                beep()
                publish_event("stop", STEPS[step_index][0])
                print("DONE %s" % STEPS[step_index][0])
                if step_index + 1 >= len(STEPS):
                    break
                next_index = step_index + 1
                phase = "gap"
                segment_t0 = time.perf_counter()
                label = "gap"
                print("GAP 10 s before %s" % STEPS[next_index][0])
                elapsed = 0

            frame = one_frame(label, counts[label])
            if frame is None:
                continue
            if phase == "ready":
                title, detail, left = "Get ready", "Sit down. The round starts in 10 seconds", READY_SECONDS - elapsed
            elif phase == "gap":
                _name, prompt, _duration = STEPS[next_index]
                title, detail, left = "Next: " + prompt, prompt, GAP_SECONDS - elapsed
            else:
                _name, prompt, duration = STEPS[step_index]
                title, detail, left = prompt, prompt, duration - elapsed
            draw(frame, title, detail, left)
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                print("Stopped early.")
                beep()
                break
    finally:
        handle.close()
        cap.release()
        pose.close()
        cv2.destroyAllWindows()
        seat.close()
        print("SESSION", session_id)
        for name, _prompt, _duration in STEPS:
            item = counts[name]
            valid_pct = (100.0 * item["valid"] / item["counted"]) if item["counted"] else 0.0
            mean = (item["angle_sum"] / item["valid"]) if item["valid"] else None
            print(
                "%s frames=%d counted=%d valid=%d valid_pct=%.1f mean=%s"
                % (name, item["frames"], item["counted"], item["valid"], valid_pct, "" if mean is None else "%.2f" % mean)
            )


if __name__ == "__main__":
    main()
