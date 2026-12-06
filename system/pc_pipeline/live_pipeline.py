"""Live side-camera pipeline with seat fusion for Spine Buddy.

Camera: MediaPipe Pose on the side camera, ear-shoulder angle es_angle_deg,
published on sb/camera every frame with the laptop clock.
Seat: sb/seat from ESP32-A (seat_on, back_on with firmware hysteresis).
Fusion: fusion_state.Fusion (states, priorities and timers are documented there).
Output:
  sb/fusion at 2 Hz and sb/event on every state change (both go to InfluxDB);
  with --drive-robot, sb/robot/state gets upright / nod / slouch / shake;
  every frame goes to data/raw/live_<session>.csv with the laptop clock.

    python system/pc_pipeline/live_pipeline.py --drive-robot
    python system/pc_pipeline/live_pipeline.py --drive-robot --demo-timers
    python system/pc_pipeline/live_pipeline.py --drive-robot --demo-timers sit=60,severe=30,break=30

Keys in the window: b restarts the baseline, q quits.
"""

import argparse
import csv
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import paho.mqtt.client as mqtt
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "analysis"))
import gate_b_check as gate
from fusion_state import DEMO_TIMERS, REL_THRESHOLD_DEG, Fusion, RobotCommands, Timers, clock, parse_timers

FUSION_PERIOD_S = 0.5
REPORT_PERIOD_S = 10.0
SEAT_STALE_S = 2.0
WINDOW = "Spine Buddy Live Pipeline"


class Link:
    def __init__(self, env):
        self.lock = threading.Lock()
        self.connected = False
        self.seat_raw = None
        self.back_raw = None
        self.seat_on = None
        self.back_on = None
        self.seat_rx = []
        self.echoes = []
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="spine-live-pipeline")
        self.client.username_pw_set(env["MQTT_USER"], env["MQTT_PASS"])
        self.client.reconnect_delay_set(min_delay=1, max_delay=10)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.connect_async(env.get("MQTT_HOST") or "localhost", int(env.get("MQTT_PORT") or "1883"), 30)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        ok = str(reason_code) == "Success"
        self.connected = ok
        print("MQTT connected." if ok else "MQTT login failed: %s" % reason_code, flush=True)
        if ok:
            client.subscribe("sb/seat")
            client.subscribe("sb/robot/status")

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected = False
        print("MQTT disconnected. Retrying.", flush=True)

    def _on_message(self, client, userdata, message):
        try:
            body = json.loads(message.payload.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return
        now = time.time()
        with self.lock:
            if message.topic == "sb/robot/status":
                if not message.retain:
                    self.echoes.append((now, body))
                return
            self.seat_raw = body.get("seat_raw")
            self.back_raw = body.get("back_raw")
            self.seat_on = body.get("seat_on")
            self.back_on = body.get("back_on")
            self.seat_rx.append(now)
            self.seat_rx = [t for t in self.seat_rx if now - t <= 5.0]

    def seat(self):
        now = time.time()
        with self.lock:
            fresh = bool(self.seat_rx) and now - self.seat_rx[-1] < SEAT_STALE_S
            rate = len([t for t in self.seat_rx if now - t <= 5.0]) / 5.0
            return self.seat_raw, self.back_raw, self.seat_on, self.back_on, fresh, rate

    def take_echoes(self):
        with self.lock:
            items = self.echoes
            self.echoes = []
        return items

    def publish(self, topic, body):
        self.client.publish(topic, json.dumps(body), qos=0)

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()


FONT_REGULAR = r"C:\Windows\Fonts\segoeui.ttf"
FONT_BOLD = r"C:\Windows\Fonts\seguisb.ttf"
MARGIN = 10
PAD = 6
WHITE = (240, 240, 240)
GREY = (170, 170, 170)
STATE_RGB = {
    "AWAY": (190, 190, 190),
    "BASELINE": (60, 220, 240),
    "MONITOR": (60, 220, 90),
    "SLOUCH_PENDING": (255, 190, 40),
    "SLOUCH": (255, 190, 40),
    "SLOUCH_ALERT": (255, 70, 60),
    "SIT_TOO_LONG": (255, 70, 60),
    "SEVERE": (255, 60, 200),
}
EAR_SHOULDER = ((7, 11), (8, 12))
_fonts = {}


def font(path, size):
    key = (path, size)
    if key not in _fonts:
        try:
            _fonts[key] = ImageFont.truetype(path, size)
        except OSError:
            _fonts[key] = ImageFont.load_default()
    return _fonts[key]


def text_box(path, size, text):
    left, top, right, bottom = font(path, size).getbbox(text)
    return right - left, bottom - top, left, top


def fit(lines, size, max_width):
    """Shrink one font size for all lines until the widest line fits max_width."""
    while size > 9:
        widest = max(text_box(path, size, text)[0] for text, path, _color in lines)
        if widest <= max_width:
            break
        size -= 1
    return size


def panel(draw, lines, size, x, y, align, placed, indent=0):
    """Draw lines in a dark box; (x, y) is the box corner given by align. Returns the box."""
    gap = max(2, size // 4)
    sizes = [text_box(path, size, text) for text, path, _color in lines]
    width = max(s[0] for s in sizes) + 2 * PAD + indent
    height = sum(s[1] for s in sizes) + gap * (len(lines) - 1) + 2 * PAD
    left = x if align[0] == "l" else (x - width if align[0] == "r" else x - width // 2)
    top = y if align[1] == "t" else y - height
    draw.rounded_rectangle((left, top, left + width, top + height), radius=6, fill=(0, 0, 0, 140))
    cursor = top + PAD
    for (text, path, color), (tw, th, ox, oy) in zip(lines, sizes):
        tx = left + PAD + indent if align[0] != "r" else left + width - PAD - tw
        draw.text((tx - ox, cursor - oy), text, font=font(path, size), fill=color + (255,))
        placed.append((text, tx, cursor, tx + tw, cursor + th))
        cursor += th + gap
    return left, top, left + width, top + height


def draw_pose(frame, landmarks):
    if landmarks is None:
        return
    h, w = frame.shape[:2]
    for ear, shoulder in EAR_SHOULDER:
        a, b = landmarks[ear], landmarks[shoulder]
        if a.visibility < 0.5 or b.visibility < 0.5:
            continue
        pa = (int(a.x * w), int(a.y * h))
        pb = (int(b.x * w), int(b.y * h))
        cv2.line(frame, pa, pb, (255, 255, 255), 1, cv2.LINE_AA)
        for point in (pa, pb):
            cv2.circle(frame, point, 3, (0, 0, 255), -1, cv2.LINE_AA)


def deg(value, signed=False):
    if value is None:
        return "n/a"
    text = ("%+.1f" if signed else "%.1f") % value
    return text.replace("-", "\u2212") + "\u00b0"


def overlay_view(fusion, now, angle_1s, rel, seat_raw, back_raw, leaning):
    t = fusion.timers
    return {
        "state": fusion.state,
        "angle": angle_1s,
        "baseline": fusion.baseline,
        "rel": rel,
        "seat_raw": seat_raw,
        "back_raw": back_raw,
        "seated": fusion.seated,
        "leaning": leaning,
        "slouch_s": fusion.slouch_s,
        "alert_s": t.alert_s,
        "sit_s": fusion.sit_total,
        "sit_limit_s": t.sit_s,
        "severe_s": fusion.severe_clock if fusion.seated and fusion.sit_total >= t.sit_s else None,
        "severe_limit_s": t.severe_s,
        "break_s": fusion.break_elapsed(now) if fusion.on_break() else None,
        "break_limit_s": t.break_s,
        "baseline_left": fusion.baseline_left(now),
    }


def draw_overlay(frame, view):
    """Draw the recording overlay. Returns the frame and every text bbox (x0, y0, x1, y1)."""
    h, w = frame.shape[:2]
    small = max(11, round(h * 0.034))
    large = max(14, round(h * 0.05))
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    placed = []
    state = view["state"]

    top_lines = [
        ("State: %s" % state, FONT_BOLD, STATE_RGB.get(state, WHITE)),
        ("Angle %s  Baseline %s" % (deg(view["angle"]), deg(view["baseline"])), FONT_REGULAR, WHITE),
        ("Rel %s (limit +%.1f\u00b0)" % (deg(view["rel"], signed=True), REL_THRESHOLD_DEG), FONT_REGULAR, WHITE),
    ]
    size = fit(top_lines, small, int(w * 0.42) - 2 * PAD)
    panel(draw, top_lines, size, MARGIN, MARGIN, "lt", placed)

    bottom = h - MARGIN
    if view["baseline_left"] is not None:
        banner = [("Sit up straight and stay still: %d s" % view["baseline_left"], FONT_BOLD, STATE_RGB["BASELINE"])]
        size = fit(banner, large, w - 2 * MARGIN - 2 * PAD)
        box = panel(draw, banner, size, w // 2, bottom, "cb", placed)
        bottom = box[1] - 6

    if state == "SLOUCH_ALERT":
        slouch_color = STATE_RGB["SLOUCH_ALERT"]
    elif view["slouch_s"] > 0:
        slouch_color = STATE_RGB["SLOUCH"]
    else:
        slouch_color = WHITE
    sit_color = STATE_RGB["SIT_TOO_LONG"] if view["sit_s"] >= view["sit_limit_s"] else WHITE
    timer_lines = [
        ("Slouch %s / %s" % (clock(view["slouch_s"]), clock(view["alert_s"])), FONT_BOLD, slouch_color),
        ("Sitting %s / %s" % (clock(view["sit_s"]), clock(view["sit_limit_s"])), FONT_BOLD, sit_color),
    ]
    if view["severe_s"] is not None:
        severe_color = STATE_RGB["SEVERE"] if state == "SEVERE" else WHITE
        timer_lines.append(("Severe %s / %s" % (clock(view["severe_s"]), clock(view["severe_limit_s"])), FONT_BOLD, severe_color))
    if view["break_s"] is not None:
        timer_lines.append(("Break %s / %s" % (clock(view["break_s"]), clock(view["break_limit_s"])), FONT_BOLD, WHITE))
    seat_lines = [
        ("Seat %s %s" % (view["seat_raw"] if view["seat_raw"] is not None else "n/a", "pressed" if view["seated"] else "free"), FONT_REGULAR, WHITE),
        ("Back %s %s" % (view["back_raw"] if view["back_raw"] is not None else "n/a", "pressed" if view["leaning"] else "free"), FONT_REGULAR, WHITE),
    ]
    timer_size = large if len(timer_lines) <= 2 else round(large * 0.85)
    right_size = fit(timer_lines, timer_size, int(w * 0.40) - 2 * PAD)
    indent = small + 4
    left_size = fit(seat_lines, small, int(w * 0.40) - 2 * PAD - indent)
    panel(draw, timer_lines, right_size, w - MARGIN, bottom, "rb", placed)
    seat_box = panel(draw, seat_lines, left_size, MARGIN, bottom, "lb", placed, indent=indent)
    for index, on in enumerate((view["seated"], view["leaning"])):
        _text, _x0, y0, _x1, y1 = placed[-2 + index]
        radius = max(3, left_size // 3)
        cx = seat_box[0] + PAD + indent // 2
        cy = (y0 + y1) // 2
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=((60, 220, 90) if on else GREY) + (255,))

    image = Image.alpha_composite(image, layer).convert("RGB")
    frame[:, :] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    return frame, placed


def parse_args():
    parser = argparse.ArgumentParser(description="Spine Buddy live pipeline")
    parser.add_argument("--drive-robot", action="store_true", help="send robot commands to sb/robot/state")
    parser.add_argument(
        "--demo-timers", nargs="?", const=DEMO_TIMERS, default=None, metavar="SPEC",
        help="shortened timers in seconds, e.g. sit=60,severe=30 (no value: %s)" % DEMO_TIMERS,
    )
    parser.add_argument("--camera", type=int, default=1, help="camera index; index 0 is black on this laptop")
    args = parser.parse_args()
    try:
        args.timers = parse_timers(args.demo_timers) if args.demo_timers else Timers()
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args = parse_args()
    timers = args.timers

    env = gate.load_env(gate.ENV_PATH)
    link = Link(env)
    pose = gate.mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = gate.open_camera(args.camera, 640, 480, 30)
    session_id = "live_%s" % time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    fusion = Fusion(timers)
    robot = RobotCommands()
    gate.RAW_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = gate.RAW_DIR / ("%s.csv" % session_id)
    log_file = csv_path.open("w", encoding="utf-8", newline="\n")
    log = csv.writer(log_file)
    log.writerow(["pc_ms", "event", "state", "es_angle_deg", "angle_1s_deg", "baseline_deg", "rel_angle_deg",
                  "seat_raw", "back_raw", "seated", "leaning", "slouch_s", "sit_s", "severe_s", "break_s",
                  "robot_cmd", "detail"])
    print("Session %s, camera index %d, drive robot %s" % (session_id, args.camera, "on" if args.drive_robot else "off"), flush=True)
    print("Timers: alert %s, sit %s, severe %s, break %s%s" % (
        clock(timers.alert_s), clock(timers.sit_s), clock(timers.severe_s), clock(timers.break_s),
        " (demo)" if args.demo_timers else ""), flush=True)
    print("CSV %s" % csv_path, flush=True)
    print("TEST START %s" % time.strftime("%H:%M:%S"), flush=True)

    def event(body):
        body.update({"ts_ms": int(time.time() * 1000), "device": "laptop", "session_id": session_id})
        link.publish("sb/event", body)

    event({"label": "live_test", "state": "start"})

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 720)
    angle_window = []
    frame_times = []
    stats = {"frames": 0, "valid": 0}
    last_fusion = 0.0
    last_state = None
    pending = None
    last_report = time.time()

    def row(now, kind, angle, angle_1s, rel, seat_raw, back_raw, leaning, detail=""):
        log.writerow([
            int(now * 1000), kind, fusion.state,
            "" if angle is None else "%.3f" % angle,
            "" if angle_1s is None else "%.3f" % angle_1s,
            "" if fusion.baseline is None else "%.3f" % fusion.baseline,
            "" if rel is None else "%.3f" % rel,
            "" if seat_raw is None else seat_raw,
            "" if back_raw is None else back_raw,
            1 if fusion.seated else 0, 1 if leaning else 0,
            "%.1f" % fusion.slouch_s, "%.1f" % fusion.sit_total, "%.1f" % fusion.severe_clock,
            "%.1f" % fusion.break_elapsed(now),
            robot.current or "", detail,
        ])

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            now = time.time()
            ts_ms = int(now * 1000)
            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            landmarks = None if result.pose_landmarks is None else result.pose_landmarks.landmark
            draw_pose(frame, landmarks)
            features = gate.side_v2.frame_features(landmarks, frame.shape[1], frame.shape[0])
            angle = gate.clean(features["es_angle_deg"])
            stats["frames"] += 1
            if angle is not None:
                stats["valid"] += 1
                angle_window.append((now, angle))
            angle_window = [item for item in angle_window if now - item[0] <= 1.0]
            angle_1s = statistics.median(a for _t, a in angle_window) if angle_window else None
            frame_times.append(now)
            frame_times = [t for t in frame_times if now - t <= 2.0]

            link.publish("sb/camera", {
                "ts_ms": ts_ms,
                "device": "laptop",
                "session_id": session_id,
                "label": "live",
                "es_angle_deg": angle,
                "es_offset_norm": gate.clean(features["es_offset_norm"]),
                "hip_angle_deg": gate.clean(features["esh_angle_deg"]),
                "hip_visibility": gate.clean(features["hip_visibility"]),
            })

            seat_raw, back_raw, seat_on, back_on, seat_fresh, seat_rate = link.seat()
            leaning = bool(seat_fresh and back_on)
            rel = fusion.step(now, ts_ms, angle, angle_1s, bool(seat_on), seat_fresh, leaning)
            row(now, "frame", angle, angle_1s, rel, seat_raw, back_raw, leaning)

            for rx, body in link.take_echoes():
                if pending is not None and body.get("t_ms") == pending[0]:
                    detail = "robot=%s a=%s b=%s latency_ms=%.0f" % (
                        body.get("state"), body.get("a"), body.get("b"), (rx - pending[1]) * 1000.0)
                    print("ROBOT ECHO %s %s" % (time.strftime("%H:%M:%S"), detail), flush=True)
                    row(rx, "robot_echo", angle, angle_1s, rel, seat_raw, back_raw, leaning, detail)
                    pending = None

            if fusion.state != last_state:
                print("STATE %s %s rel=%s slouch=%s sit=%s seat=%s back=%s angle=%s reason=%s" % (
                    time.strftime("%H:%M:%S"), fusion.state, "n/a" if rel is None else "%+.1f" % rel,
                    clock(fusion.slouch_s), clock(fusion.sit_total), seat_raw, back_raw,
                    "none" if angle is None else "%.1f" % angle, fusion.reason), flush=True)
                row(now, "state", angle, angle_1s, rel, seat_raw, back_raw, leaning, "from=%s; %s" % (last_state, fusion.reason))
                command = robot.update(fusion.state) if args.drive_robot else None
                if command is not None:
                    t_ms = ts_ms % 1000000000
                    link.publish("sb/robot/state", {"state": command, "t_ms": t_ms})
                    pending = (t_ms, now)
                    print("ROBOT CMD %s %s" % (time.strftime("%H:%M:%S"), command), flush=True)
                    row(now, "robot_cmd", angle, angle_1s, rel, seat_raw, back_raw, leaning, command)
                event({
                    "label": "live",
                    "event": "state",
                    "state": fusion.state,
                    "from_state": last_state or "",
                    "robot_cmd": robot.current or "",
                    "sit_s": round(fusion.sit_total, 1),
                    "slouch_s": round(fusion.slouch_s, 1),
                })
                last_state = fusion.state

            if now - last_fusion >= FUSION_PERIOD_S:
                last_fusion = now
                link.publish("sb/fusion", {
                    "ts_ms": ts_ms,
                    "device": "laptop",
                    "session_id": session_id,
                    "label": "live",
                    "state": fusion.state,
                    "angle_1s_deg": angle_1s,
                    "baseline_deg": fusion.baseline,
                    "rel_angle_deg": rel,
                    "seated": 1 if fusion.seated else 0,
                    "leaning": 1 if leaning else 0,
                    "slouch_s": round(fusion.slouch_s, 1),
                    "sit_s": round(fusion.sit_total, 1),
                    "severe_s": round(fusion.severe_clock, 1),
                    "break_s": round(fusion.break_elapsed(now), 1),
                })

            if now - last_report >= REPORT_PERIOD_S:
                valid_pct = 100.0 * stats["valid"] / stats["frames"] if stats["frames"] else 0.0
                print("camera %.1f fps, pose %.0f%%, seat %.1f msg/s, mqtt %s, state %s, rel %s, slouch %s, sit %s, severe %s, break %s, episodes %d, robot %s, last transition: %s" % (
                    len(frame_times) / 2.0, valid_pct, seat_rate, "on" if link.connected else "off", fusion.state,
                    "n/a" if rel is None else "%+.1f" % rel, clock(fusion.slouch_s), clock(fusion.sit_total),
                    clock(fusion.severe_clock), clock(fusion.break_elapsed(now)), fusion.episodes,
                    robot.current or "not driven", fusion.reason), flush=True)
                stats = {"frames": 0, "valid": 0}
                last_report = now
                log_file.flush()

            draw_overlay(frame, overlay_view(fusion, now, angle_1s, rel, seat_raw, back_raw, leaning))
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("b"), ord("B")) and fusion.seated:
                fusion.restart_baseline(now, "Key b: baseline restarted")
    finally:
        if args.drive_robot:
            link.publish("sb/robot/state", {"state": "upright", "t_ms": int(time.time() * 1000) % 1000000000})
        event({"label": "live_test", "state": "stop"})
        log_file.close()
        cap.release()
        pose.close()
        cv2.destroyAllWindows()
        time.sleep(0.3)
        link.close()
        print("Stopped. episodes %d" % fusion.episodes, flush=True)


if __name__ == "__main__":
    main()
