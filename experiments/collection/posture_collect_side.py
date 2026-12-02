"""Collect side-view rounds.

MediaPipe Pose Lite only finds landmarks. Press c once, sit upright, and that
stores angle and ratio baselines. Later labels:
    1  upright, including a straight back with only the head tilted down
    2  slouch: head forward and down, ear in front of the shoulder
    3  activity: drinking, phone. Not trained on
    4  slump: hips forward, upper body leaning back
    m  mark the current 2 or 4 segment as mild
    h  mark it as severe
    0  pause
    q  save

Do not press c again when only the stool moves. A stool_shift round is upright
at the front, middle, and back stool positions after one calibration.

Usage (siot env), from this folder:
    python posture_collect_side.py --round 1 --camera-side left --seat high --seat-cm 52 --camera-height-cm 120 --camera-distance-cm 80
    python posture_collect_side.py --round 7 --camera-side left --seat mid --seat-cm 49 --camera-height-cm 120 --camera-distance-cm 80 --scenario stool_shift
"""
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp

import posture_side as ps
from camera_io import TZ, beep, draw_overlay, fieldnames, fill_points, open_camera

HERE = Path(__file__).resolve().parent
SIDE_DIR = HERE.parents[1] / "data" / "side_view"
SEATS = ("high", "mid", "low")
SIDES = ("left", "right")
SCENARIOS = ("posture", "stool_shift", "typing", "writing", "front_half", "accuracy")
LABELS = {
    "c": ("c", "calibration"),
    "1": ("1", "upright"),
    "2": ("2", "slouch"),
    "3": ("3", "activity"),
    "4": ("4", "slump"),
}
POSTURES = ("calibration", "upright", "slouch", "activity", "slump")
BLOCK_SECONDS = 60.0
STEP_PLAN = {
    "posture": (
        ("1", "UPRIGHT", "sit straight"),
        ("2", "SLOUCH", "head forward and down"),
        ("4", "SLUMP", "lean back"),
        ("3", "ACTIVITY", "drink or phone"),
    ),
    "stool_shift": (
        ("1", "UPRIGHT", "move stool front, middle, back. Do not press C"),
    ),
    "typing": (
        ("1", "UPRIGHT", "type with a straight back"),
    ),
    "writing": (
        ("1", "UPRIGHT", "write, back straight"),
        ("2", "SLOUCH", "write with head forward"),
    ),
    "front_half": (
        ("1", "UPRIGHT", "front half of the stool, back straight"),
    ),
    "accuracy": (
        ("1", "UPRIGHT", "sit straight and look at the screen", 30),
        ("1", "HEAD DOWN", "back straight, lower only the head", 30),
        ("2", "SLOUCH", "M mild now, H severe at 20s", 40),
        ("4", "SLUMP", "lean back. M mild now, H severe at 20s", 40),
        ("3", "ACTIVITY", "drink or look at the phone", 30),
    ),
}


def step_fields(step):
    """Key, short name, hint, and how many seconds this step should last."""
    seconds = float(step[3]) if len(step) > 3 else None
    return step[0], step[1], step[2], seconds


def step_target(plan, done, default):
    if done >= len(plan):
        return default
    _key, _name, _hint, seconds = step_fields(plan[done])
    return default if seconds is None else seconds


def step_banner(plan, done, label, beeped, elapsed, target, origin, calibrating):
    """One short line: which step this is, and which key comes next."""
    if calibrating:
        return f"CALIBRATING  {max(0.0, target - elapsed):.0f}s left    sit upright and still"
    if origin is None:
        return "PRESS C     sit upright and still for 10 seconds"
    total = len(plan)
    if done >= total:
        return f"ALL {total} STEPS DONE     press Q to save"
    key, name, hint, _seconds = step_fields(plan[done])
    if label is None or label[0] != key:
        return f"NEXT {done + 1}/{total}   press {key}    {name}: {hint}"
    note = ""
    if key in ("2", "4"):
        note = "    M now, H at halfway"
    if not beeped:
        return f"NOW {done + 1}/{total}  {name}  {elapsed:.0f}/{target:.0f}s{note}"
    if done + 1 >= total:
        return f"{done + 1}/{total} {name} DONE     press Q to save"
    next_key, next_name, _next_hint, _next_seconds = step_fields(plan[done + 1])
    if next_key == key:
        return f"{done + 1}/{total} {name} DONE     press 0, then {next_key}    {next_name}"
    return f"{done + 1}/{total} {name} DONE     press {next_key}    {next_name}"


def draw_banner(frame, text):
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, height - 64), (width, height), (0, 0, 0), -1)
    cv2.putText(frame, text, (8, height - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)


def extra_fields():
    return fieldnames() + [
        "seat",
        "seat_cm",
        "camera_side",
        "camera_height_cm",
        "camera_distance_cm",
        "scenario",
        "near_side",
        "severity",
    ]


def record_round(cap, pose, meta, csv_path):
    window = f"side collect round {meta['round_id']} camera {meta['camera_side']}"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 960, 720)
    rows = []
    label = None
    segment_t0 = None
    beeped = False
    calib_geos = []
    calibrations = []
    origin = None
    severity = ""
    read_failures = 0
    plan = STEP_PLAN.get(meta["scenario"], STEP_PLAN["posture"])
    done = 0
    counted = False
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=extra_fields())
        writer.writeheader()
        while True:
            ok, frame = cap.read()
            if not ok:
                read_failures += 1
                if read_failures >= 30:
                    print("No frames for too long. Ending this round early.")
                    break
                time.sleep(0.05)
                continue
            read_failures = 0
            now = time.perf_counter()
            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            height, width = frame.shape[:2]
            landmarks = None if result.pose_landmarks is None else result.pose_landmarks.landmark
            if result.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS
                )
            geo = ps.side_geometry(landmarks, width, height)
            status = "PAUSED  C calibrate  1 upright  2 slouch  3 activity  4 slump  M mild  H severe  Q end"
            if label is not None:
                elapsed = now - segment_t0
                target = ps.CALIB_SECONDS if label[1] == "calibration" else step_target(plan, done, meta["block_seconds"])
                if label[1] == "calibration":
                    calib_geos.append(geo)
                    status = f"CALIBRATING  {max(0.0, target - elapsed):.0f}s left"
                    if elapsed >= target:
                        candidate, stats, problem = ps.calibrate(calib_geos)
                        calibrations.append((stats, problem))
                        if problem is None:
                            origin = candidate
                            print(
                                f"Calibration ok: ear-shoulder {stats['width_median_px']:.0f}px, "
                                f"angle spread {stats['head_spread']:.1f} deg, side {origin['side']}."
                            )
                        else:
                            print(f"Calibration rejected: {problem}. Press c again.")
                        calib_geos = []
                        label = None
                        segment_t0 = None
                        beep()
                else:
                    status = f"REC {label[1]}  {elapsed:.0f}s / {target:.0f}s"
                    if elapsed >= target and not beeped:
                        beeped = True
                        if done < len(plan) and label[0] == plan[done][0]:
                            counted = True
                        beep()
                        nxt = "press Q to save" if done + 1 >= len(plan) else f"press {plan[done + 1][0]}"
                        if done + 1 < len(plan) and plan[done + 1][0] == label[0]:
                            nxt = f"press 0, then {plan[done + 1][0]}"
                        print(f"{label[1]} reached {target:.0f}s. {nxt}.")
                row = {
                    "timestamp": datetime.now(TZ).isoformat(timespec="milliseconds"),
                    "label": label[0] if label is not None else "",
                    "posture": label[1] if label is not None else "",
                    "round_id": meta["round_id"],
                    "view": meta["camera_side"],
                    "light": "bright",
                    "occlusion": "none",
                    "frame_width": width,
                    "frame_height": height,
                    "seat": meta["seat"],
                    "seat_cm": meta["seat_cm"],
                    "camera_side": meta["camera_side"],
                    "camera_height_cm": meta["camera_height_cm"],
                    "camera_distance_cm": meta["camera_distance_cm"],
                    "scenario": meta["scenario"],
                    "near_side": "" if geo is None else geo["side"],
                    "severity": severity if label is not None and label[1] in ("slouch", "slump") else "",
                }
                if label is not None:
                    fill_points(row, landmarks)
                    rows.append(row)
                    writer.writerow(row)
            side_text = "SIDE ----" if geo is None else f"SIDE {geo['side']}"
            elapsed = 0.0 if label is None or segment_t0 is None else now - segment_t0
            target = ps.CALIB_SECONDS if label is not None and label[1] == "calibration" else step_target(plan, done, meta["block_seconds"])
            banner = step_banner(
                plan, done, label, beeped, elapsed, target, origin, label is not None and label[1] == "calibration"
            )
            lines = [
                (banner, (0, 255, 255)),
                (f"ROUND {meta['round_id']}  camera {meta['camera_side']}  seat {meta['seat_cm']} cm", (0, 220, 255)),
                (side_text, (255, 255, 255)),
                (f"note {severity or 'unset'}", (255, 255, 255)),
            ]
            draw_overlay(frame, lines)
            draw_banner(frame, banner)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key == ord("0") and label is not None:
                if label[1] == "calibration":
                    calib_geos = []
                    print("Calibration cancelled.")
                if counted:
                    done += 1
                label = None
                segment_t0 = None
                beeped = False
                counted = False
                beep()
            for char, value in LABELS.items():
                if key in (ord(char), ord(char.upper())) and (label is None or label[0] != char):
                    if label is not None and label[1] == "calibration":
                        calib_geos = []
                    if counted:
                        done += 1
                    label = value
                    segment_t0 = time.perf_counter()
                    beeped = False
                    counted = False
                    beep()
            if key in (ord("m"), ord("M")):
                severity = "mild"
                print("Severity: mild.")
            if key in (ord("h"), ord("H")):
                severity = "severe"
                print("Severity: severe.")
        handle.flush()
    cv2.destroyWindow(window)
    return rows, calibrations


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
    parser.add_argument("--round", dest="round_id", type=int, required=True)
    parser.add_argument("--camera-side", choices=SIDES, required=True)
    parser.add_argument("--seat", choices=SEATS, required=True)
    parser.add_argument("--seat-cm", type=float, required=True)
    parser.add_argument("--camera-height-cm", type=float, required=True, help="floor to lens, centimetres")
    parser.add_argument("--camera-distance-cm", type=float, required=True, help="lens to near shoulder, centimetres")
    parser.add_argument("--scenario", choices=SCENARIOS, default="posture")
    parser.add_argument("--block-seconds", type=float, default=BLOCK_SECONDS)
    args = parser.parse_args()
    if args.block_seconds <= 0:
        raise SystemExit("--block-seconds must be positive.")
    SIDE_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(SIDE_DIR.glob(f"round_{args.round_id:02d}_*.csv"))
    if existing:
        raise SystemExit(f"Round {args.round_id} already exists: {existing[0].name}")
    meta = {
        "round_id": args.round_id,
        "camera_side": args.camera_side,
        "seat": args.seat,
        "seat_cm": f"{args.seat_cm:g}",
        "camera_height_cm": f"{args.camera_height_cm:g}",
        "camera_distance_cm": f"{args.camera_distance_cm:g}",
        "scenario": args.scenario,
        "block_seconds": args.block_seconds,
    }
    stamp = datetime.now(TZ).strftime("%Y%m%dT%H%M%S")
    csv_path = SIDE_DIR / (
        f"round_{args.round_id:02d}_{args.camera_side}_seat-{args.seat}_"
        f"{args.scenario}_{stamp}.csv"
    )
    print(
        f"Round {args.round_id}: camera on the {args.camera_side}, "
        f"{args.camera_height_cm:g} cm high, {args.camera_distance_cm:g} cm away, "
        f"seat {args.seat} {args.seat_cm:g} cm, scenario {args.scenario}."
    )
    print("Press c once. Do not press c again just because the stool moved.")
    print("1 upright, 2 slouch, 3 activity, 4 slump. m mild, h severe, q saves.")
    if args.scenario == "stool_shift":
        print("After calibration, stay upright and move the stool to the front, middle, and back. Keep pressing 1.")
    print(f"CSV: {csv_path}")
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = open_camera(args.camera, args.width, args.height, args.fps)
    try:
        rows, calibrations = record_round(cap, pose, meta, csv_path)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose.close()
    passed = sum(1 for _stats, problem in calibrations if problem is None)
    print(f"Saved {len(rows)} rows. Calibration passed {passed} of {len(calibrations)} attempts.")
    print("Nothing has been trained.")


if __name__ == "__main__":
    main()
