"""SIOT spine lamp, laptop side.

USB camera + local MediaPipe Pose -> one averaged JSON record per second -> InfluxDB 2.
Seated for at least 40 minutes AND slouching -> MQTT siot/lamp/cmd {"cmd":"nod"}.
Frames are shown locally only. They are not saved or uploaded.
Frontal view (camera clipped to the laptop, facing the person): calibrate an upright
baseline at startup, then score slouch as change from that baseline.

Environment: INFLUX_TOKEN (required unless --no-influx), INFLUX_URL (default http://localhost:8086),
             MQTT_HOST (default localhost)
Usage: python posture_logger.py --camera 0 --show
       python posture_logger.py --seated-min 1        # use 1 minute instead of 40 while debugging
"""
import argparse, json, math, os, time
from collections import deque
from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import mediapipe as mp

TZ = ZoneInfo("Europe/London")
P = mp.solutions.pose.PoseLandmark


def frontal_features(lm):
    """Frontal features. All distances are divided by shoulder width.
    neck = (shoulder-mid y - ear-mid y) / shoulder width. Smaller when the ears drop toward the shoulders.
    nose = (nose y - ear-mid y) / shoulder width. Larger when the nose drops below the ears.
    fwd  = (shoulder-mid z - ear-mid z) / shoulder width. Larger when the ears move toward the camera.
    MediaPipe z is coarse and only a helper."""
    L, R = lm[P.LEFT_SHOULDER], lm[P.RIGHT_SHOULDER]
    sw = math.hypot(L.x - R.x, L.y - R.y) or 1e-6
    sy, sz = (L.y + R.y) / 2, (L.z + R.z) / 2
    ey = (lm[P.LEFT_EAR].y + lm[P.RIGHT_EAR].y) / 2
    ez = (lm[P.LEFT_EAR].z + lm[P.RIGHT_EAR].z) / 2
    return {"neck": (sy - ey) / sw, "nose": (lm[P.NOSE].y - ey) / sw, "fwd": (sz - ez) / sw}


def slouch_score(f, base):
    """Slouch score in percent, relative to the upright baseline taken at startup. Larger means more slouch.
    Main term: percent drop in neck height. Then extra nose drop and forward reach, scaled by 100."""
    neck_drop = (base["neck"] - f["neck"]) / max(base["neck"], 1e-6) * 100
    nose_inc = (f["nose"] - base["nose"]) * 100
    fwd_inc = (f["fwd"] - base["fwd"]) * 100
    return max(0.0, neck_drop + 0.5 * max(0.0, nose_inc) + 0.25 * max(0.0, fwd_inc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--slouch-pct", type=float, default=15.0, help="slouch score threshold, percent above the upright baseline; still to be measured")
    ap.add_argument("--calib-s", type=float, default=10.0, help="seconds to sit upright at startup while the baseline is taken")
    ap.add_argument("--seated-min", type=float, default=40.0, help="minutes seated before a nod can fire")
    ap.add_argument("--absent-reset-s", type=float, default=60.0, help="seconds away before the seated timer resets")
    ap.add_argument("--slouch-window", type=int, default=5, help="recent frames used for the control decision")
    ap.add_argument("--fps", type=int, default=60, help="requested camera frame rate")
    ap.add_argument("--width", type=int, default=640, help="lower resolution is faster; try --width 1920 --height 1080")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--no-influx", action="store_true")
    ap.add_argument("--no-mqtt", action="store_true")
    ap.add_argument("--show", action="store_true", help="local preview only; frames are not saved")
    a = ap.parse_args()

    write_api = None
    if not a.no_influx:
        from influxdb_client import InfluxDBClient, Point
        from influxdb_client.client.write_api import SYNCHRONOUS
        cli = InfluxDBClient(url=os.getenv("INFLUX_URL", "http://localhost:8086"),
                             token=os.environ["INFLUX_TOKEN"], org="siot")
        write_api = cli.write_api(write_options=SYNCHRONOUS)

    mq = None
    if not a.no_mqtt:
        import paho.mqtt.client as mqtt
        mq = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="siot-laptop")
        acks = {}
        def on_msg(c, u, m):
            d = json.loads(m.payload)
            if d.get("state") == "nod_start" and "sent" in acks:
                print(f"[latency] MQTT command to ESP32 nod start: {(time.time()-acks.pop('sent'))*1000:.0f} ms")
            print("[status]", d)
        mq.on_message = on_msg
        mq.connect(os.getenv("MQTT_HOST", "localhost"), 1883)
        mq.subscribe("siot/lamp/status")
        mq.loop_start()

    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open the camera. Try --camera 1")
    # Request 60 fps. The fps field printed once a second is the actual processing rate.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    cap.set(cv2.CAP_PROP_FPS, a.fps)
    print(f"[camera] requested {a.fps} fps {a.width}x{a.height}; driver reports {cap.get(cv2.CAP_PROP_FPS):.1f} fps "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
          "(the fps field below is the processing rate)")
    pose = mp.solutions.pose.Pose(model_complexity=1)

    win_ang, win_conf, frames = [], [], 0
    calib, base, t_start = [], None, time.time()
    print(f"Calibrating: sit upright and look at the screen for {a.calib_s:.0f}s...")
    recent = deque(maxlen=a.slouch_window)
    seated_start, last_seen, triggered = None, None, False
    t_sec = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame read failed"); break
        frames += 1
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        now = time.time()
        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            keys = [P.LEFT_SHOULDER, P.RIGHT_SHOULDER, P.LEFT_EAR, P.RIGHT_EAR, P.NOSE]
            conf = sum(lm[k].visibility for k in keys) / len(keys)
            win_conf.append(conf)
            if conf >= 0.5:
                f = frontal_features(lm)
                last_seen = now
                if base is None:
                    calib.append(f)
                    if now - t_start >= a.calib_s and len(calib) >= 10:
                        base = {k: sum(c[k] for c in calib) / len(calib) for k in f}
                        print("Baseline:", {k: round(v, 3) for k, v in base.items()})
                else:
                    ang = slouch_score(f, base)
                    win_ang.append(ang); recent.append(ang)
        if a.show:
            if res.pose_landmarks:  # preview skeleton only; it does not affect the score
                mp.solutions.drawing_utils.draw_landmarks(frame, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
            cv2.imshow("preview (not saved)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if now - t_sec >= 1.0:  # one record per second: mean of the frames in that second
            fps = frames / (now - t_sec)
            presence = last_seen is not None and now - last_seen < 2.0
            if presence and seated_start is None:
                seated_start = now
            if last_seen is None or now - last_seen > a.absent_reset_s:
                seated_start, triggered = None, False
            seated_min = (now - seated_start) / 60 if seated_start else 0.0
            slouch = sum(win_ang) / len(win_ang) if win_ang else None
            short = sum(recent) / len(recent) if recent else None
            flag = short is not None and short >= a.slouch_pct
            nod = presence and seated_min >= a.seated_min and flag and not triggered
            rec = {
                "ts": datetime.now(TZ).isoformat(timespec="seconds"),
                "seated_min": round(seated_min, 2),
                "slouch_score": round(slouch, 1) if slouch is not None else None,
                "posture_flag": bool(flag), "nod_triggered": bool(nod),
                "presence": bool(presence),
                "confidence": round(sum(win_conf) / len(win_conf), 3) if win_conf else None,
                "fps": round(fps, 1),
            }
            print(json.dumps(rec, ensure_ascii=False))
            if write_api:
                p = Point("posture")
                for k, v in rec.items():
                    if k != "ts" and v is not None:
                        p = p.field(k, v)
                write_api.write(bucket="siot", record=p)
            if nod and mq:
                acks["sent"] = time.time()
                mq.publish("siot/lamp/cmd", json.dumps({"cmd": "nod"}))
                triggered = True  # nod once per seated session; reset after the person leaves
            win_ang, win_conf, frames, t_sec = [], [], 0, now

    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
