"""One formal probe round.

10 s empty seat, tap the seat and raise one hand, 30 s baseline, then five
60 s segments. One longer beep ends each part. Two short beeps, with a gap
between them, play just before the next part starts.
Ten seconds between parts.
About 30 s into each of baseline, upright_back, upright_noback, mild_slouch,
severe_slouch and other, one side frame is saved as
data/snapshots/<round_id>/<label>.png.
Baseline is only 30 s, so that frame is taken at 29 s, still inside the segment.
A missing or empty image stops the round.
Camera rows are not counted while the latest seat reading is 0.
This script does not write to InfluxDB. The bridge does.

    python experiments/analysis/probe_collect.py
    python experiments/analysis/probe_collect.py --dry-run
"""

import argparse
import csv
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "system" / "pc_pipeline"))

import cv2
import numpy as np

import gate_b_check as gate
from fusion_state import trimmed_median

RAW_DIR = gate.RAW_DIR
SNAP_DIR = gate.SNAP_DIR
SNAP_CSV = SNAP_DIR / "snapshots.csv"
LONDON = ZoneInfo("Europe/London")
READY_SECONDS = 10.0
GAP_SECONDS = 10.0
ACTIONS = (
    ("fsr_check", "Stay off the seat", 10.0),
    ("sync_tap", "Tap the seat and raise one hand", 10.0),
    ("baseline", "Sit your baseline posture", 30.0),
    ("upright_back", "Sit upright, lean on the backrest", 60.0),
    ("upright_noback", "Sit upright, do not touch the backrest", 60.0),
    ("mild_slouch", "Mild slouch", 60.0),
    ("severe_slouch", "Clear slouch", 60.0),
    ("other", "Sit the way you usually do", 60.0),
)
SNAPSHOT_LABELS = (
    "baseline",
    "upright_back",
    "upright_noback",
    "mild_slouch",
    "severe_slouch",
    "other",
)
SITTING_LABELS = SNAPSHOT_LABELS
EXPECTED_SNAPSHOTS = len(SNAPSHOT_LABELS)
FSR_WARN_SECONDS = 3.0
FSR_INVALID_FRACTION = 0.10
READOUT_SECONDS = 0.5
MILD_REL_LOW = 13.0
MILD_REL_HIGH = 18.0
MILD_STABLE_S = 2.0


def cue_done():
    gate._play(((740, 280),))


def cue_ready():
    gate._play(((988, 160), (1, 240), (988, 160)))


def london_now():
    return datetime.now(LONDON).isoformat(timespec="milliseconds")


def snapshot_second(duration):
    if duration > 30.0:
        return 30.0
    return max(1.0, duration - 1.0)


def remember_angle(window, angle):
    now = time.perf_counter()
    if angle is not None:
        window.append((now, angle))
    cutoff = now - 1.0
    while window and window[0][0] < cutoff:
        window.pop(0)


def median_angle(window):
    if not window:
        return None
    return statistics.median(item[1] for item in window)


def seat_pair(seat):
    with seat.lock:
        return seat.seat_raw, seat.back_raw


def fsr_missing(seat_raw, back_raw):
    def zero(value):
        if value is None:
            return True
        try:
            return int(value) == 0
        except (TypeError, ValueError):
            return True

    return zero(seat_raw) and zero(back_raw)


class Readout:
    def __init__(self):
        self.at = 0.0
        self.angle = None
        self.seat = None
        self.back = None

    def touch(self, angle, seat, back):
        now = time.perf_counter()
        if self.at and now - self.at < READOUT_SECONDS:
            return
        self.at = now
        self.angle = angle
        self.seat = seat
        self.back = back


def paint_frame(frame, title, detail, left, label, angle, seat, back, warning, banner=None, extra_lines=None):
    gate.draw(frame, title, detail, left)
    angle_text = "n/a" if angle is None else "%.1f deg" % angle
    seat_text = "n/a" if seat is None else str(int(seat))
    back_text = "n/a" if back is None else str(int(back))
    lines = [
        "label %s" % label,
        "angle %s" % angle_text,
        "seat_fsr %s" % seat_text,
        "back_fsr %s" % back_text,
    ]
    y = 150
    for text in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        y += 34
    if warning:
        cv2.putText(frame, "NO FSR DATA", (12, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(frame, "NO FSR DATA", (12, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 2, cv2.LINE_AA)
        y += 48
    if banner:
        cv2.putText(frame, banner, (12, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.putText(frame, banner, (12, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)
        y += 48
    for text in extra_lines or []:
        cv2.putText(frame, text, (12, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (12, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        y += 34


def overlay_angle(frame, angle):
    text = "n/a" if angle is None else "%.1f deg" % angle
    y = frame.shape[0] - 20
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)


def write_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        return False
    try:
        encoded.tofile(str(path))
    except OSError:
        return False
    return path.is_file() and path.stat().st_size > 0


def image_relpath(round_id, label):
    return "data/snapshots/%s/%s.png" % (round_id, label)


def ensure_snapshot_header():
    fields = ["timestamp", "round_id", "label", "angle_median_1s", "seat_fsr", "back_fsr", "image_path"]
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    if not SNAP_CSV.exists() or SNAP_CSV.stat().st_size == 0:
        return fields, True
    lines = SNAP_CSV.read_text(encoding="utf-8").splitlines()
    if not lines:
        return fields, True
    if "image_path" in lines[0]:
        return fields, False
    rewritten = [lines[0] + ",image_path"]
    for line in lines[1:]:
        if line.strip():
            rewritten.append(line + ",")
    SNAP_CSV.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    return fields, False


def save_snapshot(frame, round_id, label, angle, seat_raw, back_raw):
    now = datetime.now(LONDON)
    folder = SNAP_DIR / round_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("%s.png" % label)
    image = frame.copy()
    overlay_angle(image, angle)
    if not write_png(path, image):
        print("SNAPSHOT FAILED %s" % path)
        return None
    _fields, new_file = ensure_snapshot_header()
    rel = image_relpath(round_id, label)
    with SNAP_CSV.open("a", encoding="utf-8", newline="\n") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(_fields)
        writer.writerow(
            [
                now.isoformat(timespec="milliseconds"),
                round_id,
                label,
                "" if angle is None else "%.4f" % angle,
                "" if seat_raw is None else seat_raw,
                "" if back_raw is None else back_raw,
                rel,
            ]
        )
    print(
        "SNAPSHOT %s timestamp=%s round_id=%s label=%s angle_median_1s=%s seat_fsr=%s back_fsr=%s"
        % (
            rel,
            now.isoformat(timespec="milliseconds"),
            round_id,
            label,
            "" if angle is None else "%.4f" % angle,
            "" if seat_raw is None else seat_raw,
            "" if back_raw is None else back_raw,
        )
    )
    return path


def snapshot_self_test():
    folder = SNAP_DIR / "_self_test"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "test.png"
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[:, :] = (0, 180, 0)
    ok = write_png(path, frame)
    size = path.stat().st_size if path.is_file() else 0
    if path.is_file():
        path.unlink()
    try:
        folder.rmdir()
    except OSError:
        pass
    passed = bool(ok and size > 0)
    print("SNAPSHOT SELF-TEST %s bytes=%d" % ("pass" if passed else "FAIL", size))
    return passed


def report_snapshot_count(round_id):
    folder = SNAP_DIR / round_id
    count = len(list(folder.glob("*.png"))) if folder.is_dir() else 0
    print("SNAPSHOTS %d/%d" % (count, EXPECTED_SNAPSHOTS))
    return count


def fsr_precheck(seat):
    time.sleep(1.5)
    seat_raw, back_raw = seat_pair(seat)
    print(
        "FSR PRE-CHECK seat=%s back=%s"
        % ("none" if seat_raw is None else seat_raw, "none" if back_raw is None else back_raw)
    )
    return seat_raw, back_raw


def open_pose_camera():
    pose = gate.mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap, index = gate.open_side_camera()
    return pose, cap, index


def read_features(cap, pose):
    ok, frame = cap.read()
    if not ok or frame is None:
        return None, None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)
    landmarks = None if result.pose_landmarks is None else result.pose_landmarks.landmark
    if result.pose_landmarks:
        gate.mp.solutions.drawing_utils.draw_landmarks(
            frame, result.pose_landmarks, gate.mp.solutions.pose.POSE_CONNECTIONS
        )
    features = gate.side_v2.frame_features(landmarks, frame.shape[1], frame.shape[0])
    return frame, gate.clean(features["es_angle_deg"])


def dry_run():
    env = gate.load_env(gate.ENV_PATH)
    seat = gate.SeatWatch(env)
    pose, cap, _index = open_pose_camera()
    stamp = datetime.now(LONDON).strftime("%Y%m%d_%H%M%S")
    round_id = "dryrun_%s" % stamp
    window_name = "Spine Buddy dry run"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)
    angle_window = []
    frames = 0
    valid = 0
    last_frame = None
    started = time.perf_counter()
    print("DRY RUN %s" % round_id)
    try:
        while True:
            elapsed = time.perf_counter() - started
            if elapsed >= 30.0 and last_frame is not None:
                break
            frame, angle = read_features(cap, pose)
            if frame is None:
                if elapsed >= 30.0:
                    break
                continue
            frames += 1
            if angle is not None:
                valid += 1
            remember_angle(angle_window, angle)
            last_frame = frame
            gate.draw(frame, "Dry run", "Camera check", 30.0 - elapsed)
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                print("Stopped early.")
                break
        if last_frame is None:
            raise SystemExit("Dry run got no frames.")
        seat_raw, back_raw = seat_pair(seat)
        save_snapshot(last_frame, round_id, "dry_run", median_angle(angle_window), seat_raw, back_raw)
    finally:
        cap.release()
        pose.close()
        cv2.destroyAllWindows()
        seat.close()
    elapsed = max(0.001, time.perf_counter() - started)
    fps = frames / elapsed
    valid_pct = (100.0 * valid / frames) if frames else 0.0
    print("frames=%d fps=%.1f valid_ear_shoulder=%d valid_pct=%.1f" % (frames, fps, valid, valid_pct))


def collect():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(LONDON).strftime("%Y%m%d_%H%M%S")
    session_id = "probe_%s" % stamp
    camera_path = RAW_DIR / ("camera_%s.csv" % session_id)
    event_path = RAW_DIR / ("events_%s.csv" % session_id)
    env = gate.load_env(gate.ENV_PATH)
    seat = gate.SeatWatch(env)
    if not snapshot_self_test():
        print("SNAPSHOT SELF-TEST FAIL")
        seat.close()
        return
    fsr_precheck(seat)
    pose, cap, _index = open_pose_camera()
    camera_file = camera_path.open("w", encoding="utf-8", newline="\n")
    camera_writer = csv.writer(camera_file)
    camera_writer.writerow(["london_time", "ts_ms", "label", "es_angle_deg", "counted"])
    event_file = event_path.open("w", encoding="utf-8", newline="\n")
    event_writer = csv.writer(event_file)
    event_writer.writerow(["london_time", "ts_ms", "event", "state", "label"])

    def log_event(event, state, label):
        ts_ms = gate.utc_ms()
        event_writer.writerow([london_now(), ts_ms, event, state, label])
        event_file.flush()
        seat.publish(
            "sb/event",
            {
                "ts_ms": ts_ms,
                "device": "laptop",
                "session_id": session_id,
                "label": label,
                "state": state,
                "event": event,
            },
        )

    counts = {
        name: {"frames": 0, "counted": 0, "valid": 0, "angle_sum": 0.0}
        for name, *_rest in ACTIONS
    }
    counts["ready"] = {"frames": 0, "counted": 0, "valid": 0, "angle_sum": 0.0}
    counts["gap"] = {"frames": 0, "counted": 0, "valid": 0, "angle_sum": 0.0}
    label = "ready"
    action_index = -1
    next_index = 0
    phase = "ready"
    segment_t0 = time.perf_counter()
    angle_window = []
    latest_angle = {"value": None}
    baseline_samples = []
    baseline_median = None
    mild_stable_since = None
    snapped = set()
    readout = Readout()
    seated_s = 0.0
    missing_s = 0.0
    zero_since = None
    last_beep = 0.0
    last_tick = time.perf_counter()
    closed = False
    print("Session %s" % session_id)
    print("Camera %s" % camera_path.name)
    print("Events %s" % event_path.name)
    window = "Spine Buddy probe"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 960, 720)
    gate.beep()

    def one_frame(current_label):
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)
        landmarks = None if result.pose_landmarks is None else result.pose_landmarks.landmark
        if result.pose_landmarks:
            gate.mp.solutions.drawing_utils.draw_landmarks(
                frame, result.pose_landmarks, gate.mp.solutions.pose.POSE_CONNECTIONS
            )
        features = gate.side_v2.frame_features(landmarks, frame.shape[1], frame.shape[0])
        angle = gate.clean(features["es_angle_deg"])
        latest_angle["value"] = angle
        remember_angle(angle_window, angle)
        counted = not seat.absent()
        ts_ms = gate.utc_ms()
        if current_label == "baseline" and counted and angle is not None:
            baseline_samples.append((ts_ms, angle))
        bucket = counts.setdefault(
            current_label, {"frames": 0, "counted": 0, "valid": 0, "angle_sum": 0.0}
        )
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
                    "es_offset_norm": gate.clean(features["es_offset_norm"]),
                    "hip_angle_deg": gate.clean(features["esh_angle_deg"]),
                    "hip_visibility": gate.clean(features["hip_visibility"]),
                },
            )
        camera_writer.writerow(
            [london_now(), ts_ms, current_label, "" if angle is None else "%.4f" % angle, 1 if counted else 0]
        )
        camera_file.flush()
        return frame

    def begin_action(index):
        nonlocal action_index, phase, segment_t0, label, mild_stable_since
        action_index = index
        name, _prompt, _seconds = ACTIONS[index]
        if name == "mild_slouch":
            phase = "adjust"
            segment_t0 = time.perf_counter()
            label = "mild_adjust"
            angle_window.clear()
            mild_stable_since = None
            print("ADJUST mild_slouch waiting for rel %.0f-%.0f" % (MILD_REL_LOW, MILD_REL_HIGH))
            return
        phase = "run"
        segment_t0 = time.perf_counter()
        label = name
        angle_window.clear()
        if name in ("fsr_check", "sync_tap"):
            log_event(name, "start", name)
        else:
            log_event("segment", "start", name)
        print("NOW %d/%d %s" % (index + 1, len(ACTIONS), name))

    def close_round(state):
        nonlocal closed
        if closed:
            return
        closed = True
        if seated_s > 0 and missing_s / seated_s > FSR_INVALID_FRACTION:
            log_event("round_invalid", "invalid", "fsr_missing")
            print("INVALID fsr_missing %.1f%% of seated time" % (100.0 * missing_s / seated_s))
        log_event("probe_end", state, session_id)

    try:
        log_event("probe_start", "start", session_id)
        while True:
            now = time.perf_counter()
            elapsed = now - segment_t0
            if phase == "ready" and elapsed >= READY_SECONDS:
                cue_ready()
                begin_action(0)
                elapsed = 0
            elif phase == "gap" and elapsed >= GAP_SECONDS:
                cue_ready()
                begin_action(next_index)
                elapsed = 0
            elif phase == "run" and elapsed >= ACTIONS[action_index][2]:
                name = ACTIONS[action_index][0]
                if name in SNAPSHOT_LABELS and name not in snapped:
                    pass
                else:
                    cue_done()
                    if name in ("fsr_check", "sync_tap"):
                        log_event(name, "stop", name)
                    else:
                        log_event("segment", "stop", name)
                    print("DONE %s" % name)
                    if name == "baseline":
                        baseline_median = trimmed_median(baseline_samples)
                        print(
                            "BASELINE_MEDIAN %s"
                            % ("none" if baseline_median is None else "%.2f" % baseline_median)
                        )
                    if action_index + 1 >= len(ACTIONS):
                        close_round("stop")
                        break
                    next_index = action_index + 1
                    phase = "gap"
                    segment_t0 = time.perf_counter()
                    label = "gap"
                    print("GAP 10 s before %s" % ACTIONS[next_index][0])
                    elapsed = 0

            tick = time.perf_counter()
            step = min(0.5, tick - last_tick)
            last_tick = tick
            live_seat, live_back = seat_pair(seat)
            warning = False
            if phase == "run" and label in SITTING_LABELS:
                seated_s += step
                if fsr_missing(live_seat, live_back):
                    missing_s += step
                    if zero_since is None:
                        zero_since = tick
                    warning = (tick - zero_since) >= FSR_WARN_SECONDS
                else:
                    zero_since = None
            elif phase == "adjust":
                if fsr_missing(live_seat, live_back):
                    if zero_since is None:
                        zero_since = tick
                    warning = (tick - zero_since) >= FSR_WARN_SECONDS
                else:
                    zero_since = None
            else:
                zero_since = None
            if warning and tick - last_beep >= FSR_WARN_SECONDS:
                gate.beep()
                last_beep = tick
                print("NO FSR DATA")

            frame = one_frame(label)
            if frame is None:
                continue
            readout.touch(latest_angle["value"], live_seat, live_back)
            rel = None
            if baseline_median is not None and readout.angle is not None:
                rel = readout.angle - baseline_median
            if phase == "adjust":
                stable = rel is not None and MILD_REL_LOW <= rel <= MILD_REL_HIGH
                if stable:
                    if mild_stable_since is None:
                        mild_stable_since = tick
                    elif tick - mild_stable_since >= MILD_STABLE_S:
                        phase = "run"
                        label = "mild_slouch"
                        segment_t0 = tick
                        elapsed = 0
                        angle_window.clear()
                        mild_stable_since = None
                        log_event("segment", "start", "mild_slouch")
                        print("NOW mild_slouch timer")
                else:
                    mild_stable_since = None
            if phase == "ready":
                title, detail, left = "Get ready", "Stand beside the chair", READY_SECONDS - elapsed
            elif phase == "gap":
                _name, prompt, _seconds = ACTIONS[next_index]
                title, detail, left = "Next: " + prompt, prompt, GAP_SECONDS - elapsed
            elif phase == "adjust":
                title, detail, left = "Adjust mild slouch", "Keep the relative angle between 13 and 18", 0
            else:
                _name, prompt, seconds = ACTIONS[action_index]
                title, detail, left = prompt, prompt, seconds - elapsed
            extra_lines = ["mqtt %.1f Hz" % seat.rate_hz()]
            if baseline_median is not None:
                extra_lines.append("baseline %.1f deg" % baseline_median)
            if rel is not None:
                extra_lines.append("rel %+.1f deg" % rel)
            paint_frame(
                frame,
                title,
                detail,
                left,
                label,
                readout.angle,
                readout.seat,
                readout.back,
                warning,
                extra_lines=extra_lines,
            )
            snapshot_failed = False
            if phase == "run":
                name, _prompt, duration = ACTIONS[action_index]
                if name in SNAPSHOT_LABELS and name not in snapped and elapsed >= snapshot_second(duration):
                    seat_raw, back_raw = seat_pair(seat)
                    saved = save_snapshot(frame, session_id, name, median_angle(angle_window), seat_raw, back_raw)
                    if saved is None:
                        snapshot_failed = True
                    else:
                        snapped.add(name)
            if snapshot_failed:
                paint_frame(
                    frame,
                    title,
                    detail,
                    left,
                    label,
                    readout.angle,
                    readout.seat,
                    readout.back,
                    warning,
                    "SNAPSHOT FAILED",
                )
                cv2.imshow(window, frame)
                cv2.waitKey(1500)
                print("SNAPSHOT FAILED")
                cue_done()
                close_round("stop")
                break
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                print("Stopped early.")
                gate.beep()
                close_round("stop")
                break
    finally:
        camera_file.close()
        event_file.close()
        cap.release()
        pose.close()
        cv2.destroyAllWindows()
        seat.close()
        print("SESSION", session_id)
        report_snapshot_count(session_id)
        for name, _prompt, _seconds in ACTIONS:
            item = counts[name]
            valid_pct = (100.0 * item["valid"] / item["counted"]) if item["counted"] else 0.0
            mean = (item["angle_sum"] / item["valid"]) if item["valid"] else None
            print(
                "%s frames=%d counted=%d valid=%d valid_pct=%.1f mean=%s"
                % (name, item["frames"], item["counted"], item["valid"], valid_pct, "" if mean is None else "%.2f" % mean)
            )


def preview():
    env = gate.load_env(gate.ENV_PATH)
    seat = gate.SeatWatch(env)
    pose, cap, _index = open_pose_camera()
    window = "Spine Buddy probe"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 960, 720)
    readout = Readout()
    zero_since = None
    started = time.perf_counter()
    print("PREVIEW")
    try:
        while time.perf_counter() - started < 15.0:
            frame, angle = read_features(cap, pose)
            if frame is None:
                continue
            seat_raw, back_raw = seat_pair(seat)
            readout.touch(angle, seat_raw, back_raw)
            now = time.perf_counter()
            if fsr_missing(seat_raw, back_raw):
                if zero_since is None:
                    zero_since = now
                warning = (now - zero_since) >= FSR_WARN_SECONDS
            else:
                zero_since = None
                warning = False
            paint_frame(
                frame,
                "Live readout",
                "Seat and camera",
                15.0 - (now - started),
                "baseline",
                readout.angle,
                readout.seat,
                readout.back,
                warning,
            )
            cv2.imshow(window, frame)
            cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        pose.close()
        cv2.destroyAllWindows()
        seat.close()
    print("PREVIEW DONE")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="30 s camera check and one snapshot")
    parser.add_argument("--preview", action="store_true", help="Show the live readout and exit")
    args = parser.parse_args()
    if args.preview:
        preview()
    elif args.dry_run:
        dry_run()
    else:
        collect()


if __name__ == "__main__":
    main()
