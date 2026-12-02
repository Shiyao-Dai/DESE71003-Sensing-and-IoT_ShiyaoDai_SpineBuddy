"""Live window for the two seat FSR readings.

Reads lines from the ESP32: timestamp_ms,front_raw,rear_raw
Front is GPIO34. Rear is GPIO35. Close this window before flashing.

Usage (from this folder):
    python seat_fsr_monitor.py --port COM7
"""
import argparse
import sys
import tkinter as tk

import serial


def parse_line(line):
    parts = line.strip().split(",")
    if len(parts) != 3:
        return None
    try:
        stamp = int(parts[0])
        front = int(parts[1])
        rear = int(parts[2])
    except ValueError:
        return None
    return stamp, front, rear


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM7")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()

    root = tk.Tk()
    root.title("Seat FSR")
    root.geometry("720x420")
    root.configure(bg="#1c1c1c")

    status = tk.StringVar(value="Opening %s ..." % args.port)
    front_text = tk.StringVar(value="---")
    rear_text = tk.StringVar(value="---")

    tk.Label(root, textvariable=status, fg="#d0d0d0", bg="#1c1c1c", font=("Segoe UI", 14)).pack(pady=(18, 8))
    row = tk.Frame(root, bg="#1c1c1c")
    row.pack(expand=True, fill="both", padx=24, pady=8)

    def column(parent, title, variable):
        box = tk.Frame(parent, bg="#2a2a2a", padx=16, pady=16)
        box.pack(side="left", expand=True, fill="both", padx=8)
        tk.Label(box, text=title, fg="#9ad0ff", bg="#2a2a2a", font=("Segoe UI", 18)).pack()
        tk.Label(box, textvariable=variable, fg="#ffffff", bg="#2a2a2a", font=("Consolas", 64)).pack(expand=True)
        return box

    column(row, "FRONT  GPIO34", front_text)
    column(row, "REAR  GPIO35", rear_text)
    tk.Label(
        root,
        text="Press each round pad. The number on that side should rise, then fall when you let go.",
        fg="#b0b0b0",
        bg="#1c1c1c",
        font=("Segoe UI", 12),
    ).pack(pady=(0, 16))

    try:
        port = serial.Serial(args.port, args.baud, timeout=0.05)
    except serial.SerialException as exc:
        status.set("Cannot open %s: %s" % (args.port, exc))
        port = None

    buffer = ""

    def poll():
        nonlocal buffer
        if port is None:
            return
        try:
            chunk = port.read(256).decode("utf-8", errors="ignore")
        except serial.SerialException as exc:
            status.set("Serial lost: %s" % exc)
            return
        if chunk:
            buffer += chunk
            lines = buffer.split("\n")
            buffer = lines[-1]
            latest = None
            for line in lines[:-1]:
                parsed = parse_line(line)
                if parsed is not None:
                    latest = parsed
            if latest is not None:
                stamp, front, rear = latest
                front_text.set(str(front))
                rear_text.set(str(rear))
                status.set("%s  %d ms" % (args.port, stamp))
        root.after(50, poll)

    def on_close():
        if port is not None and port.is_open:
            port.close()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    if port is not None:
        status.set("%s open. Waiting for numbers." % args.port)
        root.after(50, poll)
    root.mainloop()


if __name__ == "__main__":
    main()
