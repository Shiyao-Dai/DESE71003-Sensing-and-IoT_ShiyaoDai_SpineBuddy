"""Camera and landmark-CSV helpers for side-view collection."""
import winsound
from zoneinfo import ZoneInfo

import cv2
import mediapipe as mp

TZ = ZoneInfo("Europe/London")
P = mp.solutions.pose.PoseLandmark
LANDMARKS = sorted(P, key=lambda item: item.value)
LANDMARK_NAMES = [item.name.lower() for item in LANDMARKS]


def beep():
    try:
        winsound.MessageBeep(winsound.MB_OK)
    except RuntimeError:
        pass


def open_camera(index, width, height, fps):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(
            "Cannot open the camera. Close other apps that are using it, then retry."
            f" Or pick another index: python posture_collect_side.py --camera {index + 1}"
        )
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def fieldnames():
    fields = [
        "timestamp",
        "label",
        "posture",
        "round_id",
        "view",
        "light",
        "occlusion",
        "frame_width",
        "frame_height",
    ]
    for name in LANDMARK_NAMES:
        fields.extend((f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_visibility"))
    return fields


def fill_points(row, landmarks):
    if landmarks is None:
        for name in LANDMARK_NAMES:
            row[f"{name}_x"] = ""
            row[f"{name}_y"] = ""
            row[f"{name}_z"] = ""
            row[f"{name}_visibility"] = ""
        return row
    for item in LANDMARKS:
        point = landmarks[item.value]
        name = item.name.lower()
        row[f"{name}_x"] = f"{point.x:.6f}"
        row[f"{name}_y"] = f"{point.y:.6f}"
        row[f"{name}_z"] = f"{point.z:.6f}"
        row[f"{name}_visibility"] = f"{point.visibility:.4f}"
    return row


def draw_overlay(frame, lines):
    y = 28
    for text, color in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)
        y += 26
    return frame
