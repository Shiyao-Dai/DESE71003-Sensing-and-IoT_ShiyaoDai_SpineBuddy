"""Side-view v2 features. Does not change posture_side.py or firmware_seat.

es_angle_deg: ear-to-shoulder angle from vertical. Positive means the ear is
in front of the shoulder.
es_offset_norm: horizontal ear offset divided by the ear-shoulder length.
esh_angle_deg: angle at the shoulder between the ear and the hip. Empty unless
the hip visibility is at least 0.5.
"""

import math

import posture_side as ps


HIP = {
    "left": ps.P.LEFT_HIP,
    "right": ps.P.RIGHT_HIP,
}
HIP_VIS_MIN = 0.5


def _angle_between(ax, ay, bx, by, cx, cy):
    """Angle ABC in degrees, measured at B."""
    v1x, v1y = ax - bx, ay - by
    v2x, v2y = cx - bx, cy - by
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return math.nan
    cos = (v1x * v2x + v1y * v2y) / (n1 * n2)
    cos = max(-1.0, min(1.0, cos))
    return math.degrees(math.acos(cos))


def frame_features(landmarks, width, height):
    """One frame. Missing numbers are None. All 33 keypoints are included."""
    points = []
    if landmarks is not None:
        for index, point in enumerate(landmarks):
            points.append(
                {
                    "i": index,
                    "x": point.x,
                    "y": point.y,
                    "z": point.z,
                    "v": point.visibility,
                }
            )
    while len(points) < 33:
        points.append({"i": len(points), "x": None, "y": None, "z": None, "v": None})

    out = {
        "es_angle_deg": None,
        "es_offset_norm": None,
        "esh_angle_deg": None,
        "hip_visibility": None,
        "side": None,
        "points": points[:33],
    }
    geo = ps.side_geometry(landmarks, width, height)
    if geo is None or not geo.get("valid"):
        return out
    out["side"] = geo["side"]
    out["es_angle_deg"] = geo["ear_shoulder_angle"]
    out["es_offset_norm"] = geo["ear_horizontal"]

    hip_item = HIP[geo["side"]]
    hip = ps._visible(landmarks, hip_item) if landmarks is not None else None
    # _visible uses VIS_MIN 0.5, which matches the hip rule.
    if hip is None:
        raw = landmarks[hip_item.value] if landmarks is not None else None
        out["hip_visibility"] = None if raw is None else raw.visibility
        return out
    out["hip_visibility"] = hip.visibility
    if hip.visibility < HIP_VIS_MIN:
        return out
    hip_x, hip_y = ps._xy(hip, width, height)
    out["esh_angle_deg"] = _angle_between(
        geo["ear_x"], geo["ear_y"], geo["shoulder_x"], geo["shoulder_y"], hip_x, hip_y
    )
    return out
