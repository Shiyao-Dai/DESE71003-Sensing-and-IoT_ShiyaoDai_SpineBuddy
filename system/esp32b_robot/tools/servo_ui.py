"""Manual control for the ESP32-B desk robot over USB serial or MQTT.

Servo A is the body (GPIO25), servo B the head (GPIO26).
Sliders send a=<deg> / b=<deg>; over MQTT they go to sb/robot/angle with the
chosen speed. The state buttons send upright / nod / slouch / shake, the same
commands the live pipeline sends on sb/robot/state.
MQTT login comes from the gitignored .env beside this file, or from system/pc_pipeline/.env.

    python servo_ui.py --mqtt
    python servo_ui.py --port COM7
"""

import argparse
import json
import math
import queue
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import serial
from serial.tools import list_ports

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

BAUD = 115200
TOPIC_STATE = "sb/robot/state"
TOPIC_ANGLE = "sb/robot/angle"
TOPIC_STATUS = "sb/robot/status"


class ServoPanel:
    def __init__(self, parent, name, pin, key, send):
        self.name = name
        self.pin = pin
        self.key = key
        self.send = send
        self.actual = 180
        self.target = 180
        self.speed = 50
        self.suppress = False

        self.actual_var = tk.StringVar(value="180")
        self.angle_entry = tk.StringVar(value="180")
        self.speed_entry = tk.StringVar(value="50")

        card = tk.Frame(parent, bg="#fffdf8", highlightbackground="#ddd6c8", highlightthickness=1)
        card.pack(side="left", fill="both", expand=True, padx=8, pady=8)

        header = tk.Frame(card, bg="#fffdf8")
        header.pack(fill="x", padx=12, pady=(10, 0))
        tk.Label(header, text=name, bg="#fffdf8", fg="#1c1a17", font=("Segoe UI", 16, "bold")).pack(side="left")
        tk.Label(header, text=pin, bg="#fffdf8", fg="#8a8175", font=("Segoe UI", 12)).pack(side="left", padx=8)

        self.canvas = tk.Canvas(card, width=300, height=170, bg="#fffdf8", highlightthickness=0)
        self.canvas.pack(padx=12, pady=(4, 0))

        angle_row = tk.Frame(card, bg="#fffdf8")
        angle_row.pack(fill="x", padx=12)
        tk.Label(angle_row, textvariable=self.actual_var, bg="#fffdf8", fg="#1c1a17", font=("Segoe UI", 32, "bold"), width=4).pack(side="left")
        tk.Label(angle_row, text="° now", bg="#fffdf8", fg="#5c564c", font=("Segoe UI", 12)).pack(side="left", anchor="s", pady=8)

        tk.Label(card, text="Target angle", bg="#fffdf8", fg="#5c564c", font=("Segoe UI", 10)).pack(anchor="w", padx=12)
        self.angle_scale = ttk.Scale(card, from_=0, to=180, orient="horizontal", command=self._on_angle_scale)
        self.angle_scale.set(180)
        self.angle_scale.pack(fill="x", padx=12)
        angle_box = tk.Entry(card, textvariable=self.angle_entry, width=6, justify="center", font=("Segoe UI", 12))
        angle_box.pack(anchor="w", padx=12, pady=(2, 6))
        angle_box.bind("<Return>", self._on_angle_entry)
        angle_box.bind("<FocusOut>", self._on_angle_entry)

        tk.Label(card, text="Speed over MQTT (deg/s)", bg="#fffdf8", fg="#5c564c", font=("Segoe UI", 10)).pack(anchor="w", padx=12)
        self.speed_scale = ttk.Scale(card, from_=10, to=180, orient="horizontal", command=self._on_speed_scale)
        self.speed_scale.set(50)
        self.speed_scale.pack(fill="x", padx=12)
        speed_box = tk.Entry(card, textvariable=self.speed_entry, width=6, justify="center", font=("Segoe UI", 12))
        speed_box.pack(anchor="w", padx=12, pady=(2, 12))
        speed_box.bind("<Return>", self._on_speed_entry)
        speed_box.bind("<FocusOut>", self._on_speed_entry)
        self.draw()

    def _number(self, text, fallback, low, high):
        text = text.strip()
        if not text.isdigit():
            return fallback
        return max(low, min(high, int(text)))

    def _on_angle_scale(self, value):
        if self.suppress:
            return
        angle = int(float(value))
        self.target = angle
        self.angle_entry.set(str(angle))
        self.send(f"{self.key}={angle}")
        self.draw()

    def _on_angle_entry(self, _event):
        angle = self._number(self.angle_entry.get(), self.target, 0, 180)
        self.angle_entry.set(str(angle))
        self.set_target(angle)
        self.send(f"{self.key}={angle}")

    def _on_speed_scale(self, value):
        if self.suppress:
            return
        self.speed = int(float(value))
        self.speed_entry.set(str(self.speed))

    def _on_speed_entry(self, _event):
        self.speed = self._number(self.speed_entry.get(), self.speed, 10, 180)
        self.speed_entry.set(str(self.speed))
        self.suppress = True
        self.speed_scale.set(self.speed)
        self.suppress = False

    def set_target(self, angle):
        self.target = angle
        self.angle_entry.set(str(angle))
        self.suppress = True
        self.angle_scale.set(angle)
        self.suppress = False
        self.draw()

    def apply_actual(self, angle):
        self.actual = angle
        self.actual_var.set(str(angle))
        self.draw()

    def point(self, angle, length):
        radians = math.radians(angle - 90)
        return 150 + math.sin(radians) * length, 128 - math.cos(radians) * length

    def draw(self):
        canvas = self.canvas
        canvas.delete("all")
        canvas.create_rectangle(78, 128, 222, 158, fill="#d9d1c3", outline="#8a8175")
        canvas.create_oval(140, 118, 160, 138, fill="#1c1a17", outline="")
        for degree in range(0, 181, 4):
            x, y = self.point(degree, 78)
            canvas.create_oval(x - 1.2, y - 1.2, x + 1.2, y + 1.2, fill="#c4b49a", outline="")
        hx, hy = self.point(self.actual, 72)
        canvas.create_line(150, 128, hx, hy, fill="#1f4e79", width=4, capstyle="round")
        canvas.create_oval(hx - 4, hy - 4, hx + 4, hy + 4, fill="#1f4e79", outline="")
        tx, ty = self.point(self.target, 58)
        canvas.create_oval(tx - 3, ty - 3, tx + 3, ty + 3, fill="#b08968", outline="")


class ServoBenchUI:
    def __init__(self, root, port, start_mqtt):
        self.root = root
        self.root.title("Servo Angle & Speed")
        self.root.geometry("1040x700")
        self.root.minsize(960, 660)
        self.root.configure(bg="#f4f1ea")
        self.port_name = port
        self.port = None
        self.buffer = ""
        self.inbox = queue.Queue()
        self.link = tk.StringVar(value="mqtt" if start_mqtt else "serial")
        self.mqtt_client = None
        self.pending_ms = None
        self.pending_mono = None
        self.status_var = tk.StringVar(value="Connecting")

        tk.Label(root, text="Desk robot: body and head servos", bg="#f4f1ea", fg="#1c1a17", font=("Segoe UI", 18, "bold")).pack(anchor="w", padx=16, pady=(14, 0))
        tk.Label(root, text="Side view: the thick line is the servo now, the small dot is the target.", bg="#f4f1ea", fg="#5c564c", font=("Segoe UI", 11)).pack(anchor="w", padx=16)

        body = tk.Frame(root, bg="#f4f1ea")
        body.pack(fill="both", expand=True, padx=8)
        self.panel_a = ServoPanel(body, "Servo A · body", "GPIO25", "a", self.send)
        self.panel_b = ServoPanel(body, "Servo B · head", "GPIO26", "b", self.send)

        mark = tk.Frame(root, bg="#f4f1ea")
        mark.pack(fill="x", padx=16, pady=(0, 4))
        faces = tk.Frame(root, bg="#f4f1ea")
        faces.pack(fill="x", padx=16, pady=(0, 6))
        tk.Label(faces, text="States", bg="#f4f1ea", fg="#1c1a17", font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Button(faces, text="Upright · Smile  both 180°", command=lambda: self._select_state("upright", 180, 180), bg="#1f6b4a", fg="white", relief="flat", padx=8, pady=6).pack(side="left", padx=(8, 0))
        tk.Button(faces, text="Slouch alert · Nod  head 180°↔120°", command=lambda: self._select_state("nod", 180, 120), bg="#1f4e79", fg="white", relief="flat", padx=8, pady=6).pack(side="left", padx=8)
        tk.Button(faces, text="Sit too long · Sad  both 120°", command=lambda: self._select_state("slouch", 120, 120), bg="#8a4b2f", fg="white", relief="flat", padx=8, pady=6).pack(side="left")
        tk.Button(faces, text="Severe · Shake  head 100°↔140°", command=lambda: self._select_state("shake", 120, 100), bg="#8a2f5e", fg="white", relief="flat", padx=8, pady=6).pack(side="left", padx=8)

        self.straight_var = tk.StringVar(value="Upright: GPIO25  180°    GPIO26  180°")
        self.slouch_var = tk.StringVar(value="Slouch: GPIO25  120°    GPIO26  120°")
        tk.Button(mark, text="Mark upright", command=self._mark_straight, bg="#1f6b4a", fg="white", relief="flat", padx=10, pady=4).grid(row=0, column=0, sticky="w")
        tk.Label(mark, textvariable=self.straight_var, bg="#f4f1ea", fg="#1c1a17", font=("Segoe UI", 13, "bold")).grid(row=0, column=1, sticky="w", padx=12)
        tk.Button(mark, text="Mark slouch", command=self._mark_slouch, bg="#8a4b2f", fg="white", relief="flat", padx=10, pady=4).grid(row=1, column=0, sticky="w", pady=(6, 0))
        tk.Label(mark, textvariable=self.slouch_var, bg="#f4f1ea", fg="#1c1a17", font=("Segoe UI", 13, "bold")).grid(row=1, column=1, sticky="w", padx=12, pady=(6, 0))

        link = tk.Frame(root, bg="#f4f1ea")
        link.pack(fill="x", padx=16, pady=(0, 4))
        tk.Label(link, text="Link", bg="#f4f1ea", fg="#1c1a17", font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Radiobutton(link, text="Serial (%s)" % port, variable=self.link, value="serial", command=self._set_link, bg="#f4f1ea").pack(side="left", padx=(8, 0))
        tk.Radiobutton(link, text="MQTT", variable=self.link, value="mqtt", command=self._set_link, bg="#f4f1ea").pack(side="left", padx=8)
        tk.Label(root, textvariable=self.status_var, bg="#f4f1ea", fg="#5c564c", font=("Segoe UI", 10)).pack(anchor="w", padx=16, pady=(4, 10))

        if start_mqtt:
            self._open_mqtt()
        else:
            self._open_port()
        self.root.after(30, self._poll_serial)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def send(self, text):
        if self.link.get() == "mqtt":
            self._mqtt_send(text)
            return
        if self.port is None or not self.port.is_open:
            self.status_var.set("%s is not connected." % self.port_name)
            return
        try:
            self.port.write((text + "\n").encode("ascii"))
        except serial.SerialException as exc:
            self.status_var.set("Send failed: " + str(exc))
            return
        self.status_var.set("Sent " + text)

    def _set_link(self):
        if self.link.get() == "mqtt":
            self._close_serial()
            self._open_mqtt()
        else:
            self._close_mqtt()
            self._open_port()

    def _load_env(self):
        candidates = [
            Path(__file__).resolve().parent / ".env",
            Path(__file__).resolve().parents[3] / "system" / "pc_pipeline" / ".env",
        ]
        for path in candidates:
            if not path.is_file():
                continue
            values = {}
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
            if values.get("MQTT_HOST"):
                return values
        return {}

    def _mqtt_send(self, text):
        if self.mqtt_client is None:
            self.status_var.set("MQTT is not connected yet.")
            return
        sent_ms = int(time.time() * 1000)
        self.pending_ms = sent_ms
        self.pending_mono = time.perf_counter()
        if text.startswith("a=") or text.startswith("b="):
            which = text[0]
            angle = int(text.split("=", 1)[1])
            panel = self.panel_a if which == "a" else self.panel_b
            body = {"id": which, "angle": angle, "speed": int(panel.speed), "t_ms": sent_ms}
            self.mqtt_client.publish(TOPIC_ANGLE, json.dumps(body))
        else:
            self.mqtt_client.publish(TOPIC_STATE, json.dumps({"state": text, "t_ms": sent_ms}))
        self.status_var.set("Sent " + text)

    def _open_mqtt(self):
        if mqtt is None:
            self.status_var.set("paho-mqtt is missing.")
            return
        env = self._load_env()
        host = env.get("MQTT_HOST", "")
        if not host:
            self.status_var.set("MQTT settings file is missing.")
            return
        port = int(env.get("MQTT_PORT") or "1883")
        user = env.get("MQTT_USER") or ""
        password = env.get("MQTT_PASS") or ""
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="spine-robot-ui")
        if user:
            client.username_pw_set(user, password)
        client.reconnect_delay_set(min_delay=1, max_delay=10)
        client.on_connect = self._on_mqtt_connect
        client.on_disconnect = self._on_mqtt_disconnect
        client.on_message = self._on_mqtt_message
        client.connect_async(host, port, keepalive=30)
        client.loop_start()
        self.mqtt_client = client
        self.status_var.set("Connecting to MQTT.")

    def _on_mqtt_connect(self, client, userdata, flags, reason_code, properties):
        ok = str(reason_code) == "Success" or reason_code == 0
        if ok:
            client.subscribe(TOPIC_STATUS)
        self.inbox.put(("link", "MQTT connected." if ok else "MQTT login failed."))

    def _on_mqtt_disconnect(self, client, userdata, flags, reason_code, properties):
        self.inbox.put(("link", "MQTT disconnected. Retrying."))

    def _on_mqtt_message(self, client, userdata, message):
        if message.topic != TOPIC_STATUS:
            return
        self.inbox.put(("status", message.payload.decode("utf-8", errors="ignore")))

    def _drain_inbox(self):
        while True:
            try:
                kind, text = self.inbox.get_nowait()
            except queue.Empty:
                return
            if kind == "link":
                self.status_var.set(text)
                print(text, flush=True)
            else:
                self._handle_status(text)

    def _handle_status(self, payload):
        try:
            body = json.loads(payload)
        except json.JSONDecodeError:
            return
        if "a" in body:
            self.panel_a.apply_actual(int(body["a"]))
        if "b" in body:
            self.panel_b.apply_actual(int(body["b"]))
        sent = body.get("t_ms")
        if sent is not None and self.pending_ms == int(sent) and self.pending_mono is not None:
            rtt = (time.perf_counter() - self.pending_mono) * 1000.0
            print(f"rtt_ms={rtt:.0f}", flush=True)
            self.status_var.set(f"Round trip {rtt:.0f} ms")
            self.pending_ms = None

    def _close_serial(self):
        if self.port is not None and self.port.is_open:
            self.port.close()
        self.port = None

    def _close_mqtt(self):
        if self.mqtt_client is not None:
            self.mqtt_client.loop_stop()
            self.mqtt_client.disconnect()
            self.mqtt_client = None

    def _open_port(self):
        present = [item.device for item in list_ports.comports()]
        if self.port_name not in present:
            self.status_var.set("%s not found." % self.port_name)
            return
        try:
            self.port = serial.Serial(self.port_name, BAUD, timeout=0)
            self.status_var.set("%s connected. Drag a slider or press a state button." % self.port_name)
        except serial.SerialException as exc:
            self.status_var.set("Cannot open %s: %s" % (self.port_name, exc))

    def _poll_serial(self):
        self._drain_inbox()
        if self.port is not None and self.port.is_open:
            try:
                data = self.port.read(self.port.in_waiting or 1)
            except serial.SerialException as exc:
                self.status_var.set("Serial link lost: " + str(exc))
                data = b""
            if data:
                self.buffer += data.decode("ascii", errors="ignore")
                while "\n" in self.buffer:
                    line, self.buffer = self.buffer.split("\n", 1)
                    self._apply(line.strip())
        self.root.after(30, self._poll_serial)

    def _apply(self, line):
        if len(line) < 3 or line[1] != "=":
            return
        name, number = line[0], line[2:]
        if name not in ("a", "b") or not number.isdigit():
            return
        panel = self.panel_a if name == "a" else self.panel_b
        panel.apply_actual(int(number))

    def _pair_text(self, label):
        return f"{label}: GPIO25  {self.panel_a.actual}°    GPIO26  {self.panel_b.actual}°"

    def _select_state(self, command, lower, upper):
        self.send(command)
        self.panel_a.set_target(lower)
        self.panel_b.set_target(upper)
        self.status_var.set("Sent " + command)

    def _mark_straight(self):
        self.straight_var.set(self._pair_text("Upright"))

    def _mark_slouch(self):
        self.slouch_var.set(self._pair_text("Slouch"))

    def _close(self):
        self._close_serial()
        self._close_mqtt()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Manual control for the ESP32-B desk robot")
    parser.add_argument("--mqtt", action="store_true", help="start on the MQTT link instead of USB serial")
    parser.add_argument("--port", default="COM7", help="USB serial port of ESP32-B")
    args = parser.parse_args()
    root = tk.Tk()
    ServoBenchUI(root, args.port, args.mqtt)
    root.mainloop()


if __name__ == "__main__":
    main()
