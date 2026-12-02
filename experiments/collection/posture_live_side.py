"""Live side-view demo.

Shows the near side, the ear-shoulder angle, its change from the origin, and
the lamp decision. z / x / v switch the sensitive, medium, and dull thresholds.
Slump is a chin that stays up while the ear is still in front of the shoulder.
The fitted side_v1 bars were 14.4 / 17.8 / 26.5 degrees. A live slouch of about
+10 degrees stayed upright on those bars, so the live bars are 8 / 9 / 14.

Usage (siot env), from this folder:
    python posture_live_side.py --camera-side left --seat mid

Click the preview, then:
    c  calibrate: sit upright and still for 10 seconds
    f  random forest from side_v1
    r  angle rule, then z / x / v pick sensitive, medium, dull
    q  quit
"""
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp

import posture_side as ps
from camera_io import beep, draw_overlay, open_camera

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "posture_model" / "side_v1" / "model.joblib"
PROVISIONAL = {"sensitive": 6.0, "medium": 10.0, "dull": 14.0}
ORDER = ("sensitive", "medium", "dull")
KEYS = {"z": "sensitive", "x": "medium", "v": "dull"}


def load_bundle(path):
    """Thresholds plus the side_v1 forest. Missing file means the angle rule only."""
    if not path.exists():
        return dict(PROVISIONAL), None, True
    import joblib

    bundle = joblib.load(path)
    saved = bundle.get("thresholds")
    if not isinstance(saved, dict) or any(name not in saved for name in ORDER):
        raise SystemExit(f"{path} has no sensitive, medium, and dull thresholds.")
    forest = bundle.get("random_forest")
    return {name: float(saved[name]) for name in ORDER}, forest, False


def forest_label(forest, feat):
    name = str(forest.predict([feat])[0])
    if name not in ("upright", "slouch", "slump"):
        return "upright"
    return name


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--camera-side", choices=("left", "right"), default="left")
    parser.add_argument("--seat", default="mid")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    saved, forest, provisional = load_bundle(args.model)
    thresholds = dict(ps.LIVE_THRESHOLDS)
    choice = "medium"
    mode = "rule"
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = open_camera(args.camera, args.width, args.height, args.fps)
    window = "Spine Lamp side view"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 960, 720)
    print(f"Camera side {args.camera_side}, seat {args.seat}.")
    if provisional:
        print("No side_v1 model yet. Thresholds 6 / 10 / 14 degrees are PROVISIONAL.")
    else:
        print(
            "Live bars "
            + ", ".join(f"{name} {thresholds[name]:.1f} deg" for name in ORDER)
            + ". Trained file was "
            + ", ".join(f"{name} {saved[name]:.1f}" for name in ORDER)
            + "."
        )
    print("Press c and sit upright for 10 seconds. f forest, r angle rule, z x v thresholds, q quit.")
    origin = None
    calib = []
    calib_until = None
    samples = deque()
    frame_times = deque()
    gate = ps.FaceGate()
    lamp = ps.LampState()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            now = time.perf_counter()
            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            height, width = frame.shape[:2]
            landmarks = None if result.pose_landmarks is None else result.pose_landmarks.landmark
            if result.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS
                )
            geo = ps.side_geometry(landmarks, width, height)
            if calib_until is not None:
                calib.append(geo)
                if now >= calib_until:
                    held = list(calib)
                    candidate, stats, problem = ps.calibrate(held)
                    calib = []
                    calib_until = None
                    if problem is None:
                        origin = candidate
                        origin["place"] = ps.place_origin(held)
                        samples.clear()
                        gate.reset()
                        print(
                            f"Calibration ok: side {origin['side']}, "
                            f"angle spread {stats['head_spread']:.1f} deg."
                        )
                    else:
                        print(f"Calibration rejected: {problem}. Press c again.")
                    beep()
            feat = None if origin is None else ps.features(geo, origin)
            allowed, reason = gate.update(now, geo) if origin is not None and calib_until is None else (False, "calibrating")
            frame_times.append(now)
            while frame_times and frame_times[0] < now - ps.SMOOTH_SECONDS:
                frame_times.popleft()
            if origin is not None and calib_until is None and feat is not None and allowed:
                shift = ps.body_shift(geo, origin.get("place"))
                if mode == "forest":
                    label = forest_label(forest, feat)
                elif ps.leans_back(shift):
                    label = "slump"
                elif ps.is_slouch(
                    float(feat[ps.ANGLE_INDEX]),
                    None if shift is None else shift[0],
                    thresholds[choice],
                    None if shift is None else shift[3],
                ):
                    label = "slouch"
                else:
                    label = "upright"
                samples.append((now, label))
            else:
                samples.append((now, None))
            while samples and samples[0][0] < now - ps.SMOOTH_SECONDS:
                samples.popleft()
            decision = ps.smooth_vote([value for _t, value in samples])
            if origin is None or calib_until is not None:
                decision = "unsure"
            lamp.update("slouch" if decision in ("slouch", "slump") else decision)
            angle = None if geo is None or not geo["valid"] else geo["ear_shoulder_angle"]
            delta = None if feat is None else float(feat[ps.ANGLE_INDEX])
            pitch = None if feat is None else float(feat[ps.PITCH_INDEX])
            shift = None if origin is None else ps.body_shift(geo, origin.get("place"))
            if shift is None:
                down_line = "DOWN ----"
                back_line = "BACK ----"
            else:
                ear_down, ear_back, shoulder_down, shoulder_back = shift
                down_line = f"DOWN ear {ear_down:+.2f}  sh {shoulder_down:+.2f}"
                back_line = f"BACK ear {ear_back:+.2f}  sh {shoulder_back:+.2f}"
            tag = "PROVISIONAL " if provisional else ""
            shown = {"slouch": "SLOUCH", "slump": "SLUMP", "upright": "UPRIGHT", "unsure": "UNSURE"}[decision]
            baseline = None if origin is None else origin["ear_shoulder_angle"]
            if mode == "forest":
                headline = f"{tag}FOREST  camera {args.camera_side}"
            else:
                headline = f"{tag}{choice} {thresholds[choice]:.1f} deg  camera {args.camera_side}"
            lines = [
                (headline, (0, 220, 255)),
                ("SIDE ----" if geo is None else f"SIDE {geo['side']}", (255, 255, 255)),
                ("ANGLE ----" if angle is None else f"ANGLE {angle:.1f} deg", (255, 255, 255)),
                ("BASE ----" if baseline is None else f"BASE {baseline:.1f} deg", (255, 255, 255)),
                ("DELTA ----" if delta is None else f"DELTA {delta:+.1f} deg", (255, 255, 255)),
                ("PITCH ----" if pitch is None else f"PITCH {pitch:+.1f} deg", (255, 255, 255)),
                (down_line, (255, 255, 255)),
                (back_line, (255, 255, 255)),
                (shown, {"slouch": (0, 140, 255), "slump": (255, 180, 0), "upright": (0, 220, 0), "unsure": (0, 220, 255)}[decision]),
                ("LAMP BENT" if lamp.bent else "LAMP UPRIGHT", (0, 0, 255) if lamp.bent else (0, 220, 0)),
            ]
            if not allowed and reason:
                lines.append((f"FACE GATE: {reason}", (80, 80, 255)))
            if calib_until is not None:
                lines.append((f"CALIBRATING {max(0.0, calib_until - now):.0f}s", (0, 220, 255)))
            elif origin is None:
                lines.append(("PRESS C", (80, 80, 255)))
            draw_overlay(frame, lines)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")) and calib_until is None:
                calib = []
                calib_until = now + ps.CALIB_SECONDS
                beep()
            if key in (ord("f"), ord("F")) and forest is not None:
                mode = "forest"
                samples.clear()
                print("Decision: random forest.")
                beep()
            if key in (ord("r"), ord("R")):
                mode = "rule"
                samples.clear()
                print(f"Decision: angle rule, {choice} {thresholds[choice]:.1f} degrees.")
                beep()
            for char, name in KEYS.items():
                if key in (ord(char), ord(char.upper())):
                    mode = "rule"
                    choice = name
                    samples.clear()
                    print(f"Threshold {name}: {thresholds[name]:.1f} degrees.")
                    beep()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose.close()


if __name__ == "__main__":
    main()
