"""Line protocol and the HTTP write used only by the bridge.

This file does not read a token. The bridge loads the write token and passes
it in. Other scripts must not call write_points.
"""

import urllib.error
import urllib.request


BACKFILL_HOST = "localhost"
BACKFILL_PORT = 8791

INT_FIELDS = {
    "seat_raw",
    "back_raw",
    "seat_on",
    "back_on",
    "rssi",
    "rx_ms",
    "src_ts_ms",
    "a",
    "b",
    "speed",
    "cmd_ms",
    "seated",
    "leaning",
}
FLOAT_FIELDS = {
    "es_angle_deg",
    "es_offset_norm",
    "hip_angle_deg",
    "hip_visibility",
    "angle_1s_deg",
    "baseline_deg",
    "rel_angle_deg",
    "slouch_s",
    "sit_s",
    "severe_s",
    "break_s",
}
STRING_FIELDS = {"state", "from_state", "robot_cmd"}


class WriteError(RuntimeError):
    pass


def escape_tag(value):
    text = str(value)
    return (
        text.replace("\\", "\\\\")
        .replace(" ", "\\ ")
        .replace(",", "\\,")
        .replace("=", "\\=")
    )


def format_field(name, value):
    if value is None or value == "":
        return None
    if name in STRING_FIELDS:
        text = str(value).replace("\\", "\\\\").replace('"', '\\"')
        return '%s="%s"' % (name, text)
    if name in INT_FIELDS:
        return "%s=%di" % (name, int(value))
    if name in FLOAT_FIELDS:
        number = float(value)
        if number != number:
            return None
        text = format(number, ".6f").rstrip("0").rstrip(".")
        if text in ("", "-"):
            text = "0"
        return "%s=%s" % (name, text)
    raise WriteError("unknown field %s" % name)


def encode_point(measurement, tags, fields, ts_ms):
    if measurement not in ("seat", "camera", "events", "robot", "fusion"):
        raise WriteError("unknown measurement %s" % measurement)
    tag_parts = []
    for key in ("device", "session_id", "label"):
        value = tags.get(key)
        if value is None or str(value) == "":
            raise WriteError("missing tag %s" % key)
        tag_parts.append("%s=%s" % (key, escape_tag(value)))
    field_parts = []
    for key, value in fields.items():
        piece = format_field(key, value)
        if piece:
            field_parts.append(piece)
    if not field_parts:
        return None
    return "%s,%s %s %d" % (
        measurement,
        ",".join(tag_parts),
        ",".join(field_parts),
        int(ts_ms),
    )


def write_points(url, org, bucket, token, lines):
    """POST line protocol. The token is not included in errors."""
    if not lines:
        return
    body = ("\n".join(lines) + "\n").encode("utf-8")
    target = "%s/api/v2/write?org=%s&bucket=%s&precision=ms" % (
        url.rstrip("/"),
        urllib.request.quote(org),
        urllib.request.quote(bucket),
    )
    request = urllib.request.Request(target, data=body, method="POST")
    request.add_header("Authorization", "Token %s" % token)
    request.add_header("Content-Type", "text/plain; charset=utf-8")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise WriteError("HTTP %s %s" % (exc.code, detail)) from None
    except urllib.error.URLError as exc:
        raise WriteError("write transport error: %s" % exc.reason) from None
