"""Live seat viewer for ESP32-A over MQTT.

Shows the seat FSR (GPIO34) and back FSR (GPIO35) raw values, a 30 s plot,
the broker link, the ESP32-A online flag and the seat message rate.
Reads the broker login from the gitignored .env and never prints it.

Usage from the seat firmware folder, with the siot env:
    python seat_monitor.py
"""

import collections
import json
import queue
import time
import tkinter as tk
from pathlib import Path

import paho.mqtt.client as mqtt

TOPIC_SEAT = "sb/seat"
TOPIC_HEALTH = "sb/health"
TOPIC_ONLINE = "sb/status/esp32a"
WINDOW_S = 30.0
ADC_MAX = 4095
STALE_S = 2.0

BG = "#f4f1ea"
CARD = "#fffdf8"
INK = "#1c1a17"
MUTED = "#5c564c"
SEAT_COLOR = "#1f4e79"
BACK_COLOR = "#8a4b2f"
GOOD = "#1f6b4a"
BAD = "#a23b2a"


def load_env(path):
    values = {}
    if not path.is_file():
        raise SystemExit("Missing .env. Copy .env.example to .env and fill it in.")
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


class SeatMonitor:
    def __init__(self, root, env):
        self.root = root
        self.inbox = queue.Queue()
        self.samples = collections.deque()
        self.arrivals = collections.deque()
        self.last_rx = 0.0
        self.broker_ok = False
        self.device_online = None
        self.rssi = None
        self.total = 0

        root.title("Seat Sensors · ESP32-A")
        root.geometry("900x600")
        root.minsize(760, 520)
        root.configure(bg=BG)

        tk.Label(root, text="Seat and back pressure, live over MQTT", bg=BG, fg=INK, font=("Segoe UI", 18, "bold")).pack(anchor="w", padx=16, pady=(14, 0))
        tk.Label(root, text="Raw ADC 0 to 4095. Plot shows the last 30 seconds.", bg=BG, fg=MUTED, font=("Segoe UI", 11)).pack(anchor="w", padx=16)

        cards = tk.Frame(root, bg=BG)
        cards.pack(fill="x", padx=8, pady=(8, 0))
        self.seat_var, self.seat_on_var = self._card(cards, "Seat FSR", "GPIO34", SEAT_COLOR)
        self.back_var, self.back_on_var = self._card(cards, "Back FSR", "GPIO35", BACK_COLOR)

        self.canvas = tk.Canvas(root, bg=CARD, highlightbackground="#ddd6c8", highlightthickness=1)
        self.canvas.pack(fill="both", expand=True, padx=16, pady=10)

        status = tk.Frame(root, bg=BG)
        status.pack(fill="x", padx=16, pady=(0, 12))
        self.broker_var = tk.StringVar(value="Broker: connecting")
        self.device_var = tk.StringVar(value="ESP32-A: waiting")
        self.rate_var = tk.StringVar(value="Rate: 0.0 msg/s")
        self.rssi_var = tk.StringVar(value="Wi-Fi RSSI: -")
        self.broker_label = tk.Label(status, textvariable=self.broker_var, bg=BG, fg=MUTED, font=("Segoe UI", 11, "bold"))
        self.broker_label.pack(side="left")
        self.device_label = tk.Label(status, textvariable=self.device_var, bg=BG, fg=MUTED, font=("Segoe UI", 11, "bold"))
        self.device_label.pack(side="left", padx=18)
        tk.Label(status, textvariable=self.rate_var, bg=BG, fg=INK, font=("Segoe UI", 11)).pack(side="left", padx=(0, 18))
        tk.Label(status, textvariable=self.rssi_var, bg=BG, fg=INK, font=("Segoe UI", 11)).pack(side="left")

        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="spine-seat-monitor")
        if env.get("MQTT_USER"):
            client.username_pw_set(env.get("MQTT_USER"), env.get("MQTT_PASS") or "")
        client.reconnect_delay_set(min_delay=1, max_delay=10)
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.on_message = self._on_message
        client.connect_async(env.get("MQTT_HOST") or "localhost", int(env.get("MQTT_PORT") or "1883"), keepalive=30)
        client.loop_start()
        self.client = client

        root.protocol("WM_DELETE_WINDOW", self._close)
        root.after(100, self._tick)

    def _card(self, parent, title, pin, color):
        card = tk.Frame(parent, bg=CARD, highlightbackground="#ddd6c8", highlightthickness=1)
        card.pack(side="left", fill="x", expand=True, padx=8)
        header = tk.Frame(card, bg=CARD)
        header.pack(fill="x", padx=12, pady=(10, 0))
        tk.Label(header, text=title, bg=CARD, fg=color, font=("Segoe UI", 16, "bold")).pack(side="left")
        tk.Label(header, text=pin, bg=CARD, fg="#8a8175", font=("Segoe UI", 12)).pack(side="left", padx=8)
        value = tk.StringVar(value="-")
        pressed = tk.StringVar(value="Pressed: -")
        tk.Label(card, textvariable=value, bg=CARD, fg=INK, font=("Segoe UI", 32, "bold")).pack(anchor="w", padx=12)
        tk.Label(card, textvariable=pressed, bg=CARD, fg=MUTED, font=("Segoe UI", 11)).pack(anchor="w", padx=12, pady=(0, 10))
        return value, pressed

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        ok = str(reason_code) == "Success" or reason_code == 0
        if ok:
            client.subscribe(TOPIC_SEAT)
            client.subscribe(TOPIC_HEALTH)
            client.subscribe(TOPIC_ONLINE)
        self.inbox.put(("broker", ok))

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.inbox.put(("broker", False))

    def _on_message(self, client, userdata, message):
        try:
            body = json.loads(message.payload.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return
        self.inbox.put((message.topic, body))

    def _drain(self):
        now = time.monotonic()
        while True:
            try:
                kind, body = self.inbox.get_nowait()
            except queue.Empty:
                break
            if kind == "broker":
                self.broker_ok = body
                print("Broker connected." if body else "Broker disconnected. Retrying.", flush=True)
            elif kind == TOPIC_SEAT:
                seat, back = body.get("seat_raw"), body.get("back_raw")
                if seat is None or back is None:
                    continue
                self.samples.append((now, int(seat), int(back)))
                self.arrivals.append(now)
                self.last_rx = now
                self.total += 1
                self.seat_var.set(str(seat))
                self.back_var.set(str(back))
                self.seat_on_var.set("Pressed: yes" if body.get("seat_on") else "Pressed: no")
                self.back_on_var.set("Pressed: yes" if body.get("back_on") else "Pressed: no")
            elif kind == TOPIC_HEALTH:
                self.rssi = body.get("rssi")
            elif kind == TOPIC_ONLINE:
                self.device_online = body.get("status") == "online"
        while self.samples and now - self.samples[0][0] > WINDOW_S:
            self.samples.popleft()
        while self.arrivals and now - self.arrivals[0] > 5.0:
            self.arrivals.popleft()
        return now

    def _tick(self):
        now = self._drain()
        rate = len(self.arrivals) / 5.0
        self.rate_var.set(f"Rate: {rate:.1f} msg/s")
        self.rssi_var.set(f"Wi-Fi RSSI: {self.rssi} dBm" if self.rssi is not None else "Wi-Fi RSSI: -")
        self.broker_var.set("Broker: connected" if self.broker_ok else "Broker: disconnected")
        self.broker_label.configure(fg=GOOD if self.broker_ok else BAD)
        fresh = self.last_rx and now - self.last_rx < STALE_S
        if fresh:
            self.device_var.set("ESP32-A: streaming")
            self.device_label.configure(fg=GOOD)
        elif self.device_online is False:
            self.device_var.set("ESP32-A: offline")
            self.device_label.configure(fg=BAD)
        else:
            self.device_var.set("ESP32-A: no data")
            self.device_label.configure(fg=BAD)
        self._plot(now)
        self.root.after(100, self._tick)

    def _plot(self, now):
        c = self.canvas
        c.delete("all")
        w = max(c.winfo_width(), 200)
        h = max(c.winfo_height(), 120)
        left, right, top, bottom = 56, 16, 14, 30
        pw, ph = w - left - right, h - top - bottom
        for level in (0, 1024, 2048, 3072, 4095):
            y = top + ph - level / ADC_MAX * ph
            c.create_line(left, y, left + pw, y, fill="#ece6da")
            c.create_text(left - 8, y, text=str(level), anchor="e", fill=MUTED, font=("Segoe UI", 9))
        for sec in range(0, int(WINDOW_S) + 1, 5):
            x = left + pw - sec / WINDOW_S * pw
            c.create_text(x, top + ph + 14, text=f"-{sec} s" if sec else "now", fill=MUTED, font=("Segoe UI", 9))
        if len(self.samples) >= 2:
            for index, color in ((1, SEAT_COLOR), (2, BACK_COLOR)):
                points = []
                for sample in self.samples:
                    x = left + pw - (now - sample[0]) / WINDOW_S * pw
                    y = top + ph - min(sample[index], ADC_MAX) / ADC_MAX * ph
                    points.extend((x, y))
                c.create_line(*points, fill=color, width=2)
        c.create_text(left + 8, top + 8, text="Seat FSR", anchor="nw", fill=SEAT_COLOR, font=("Segoe UI", 10, "bold"))
        c.create_text(left + 80, top + 8, text="Back FSR", anchor="nw", fill=BACK_COLOR, font=("Segoe UI", 10, "bold"))

    def _close(self):
        self.client.loop_stop()
        self.client.disconnect()
        self.root.destroy()


def main():
    env = load_env(Path(__file__).resolve().parents[1] / ".env")
    root = tk.Tk()
    SeatMonitor(root, env)
    root.mainloop()


if __name__ == "__main__":
    main()
