"""Spine Buddy fusion state machine.

Pure logic with no camera, MQTT or clock of its own, so live_pipeline.py and
the replay tests drive exactly the same code. Call Fusion.step once per camera
frame with the laptop time in seconds.

Seat
  A stand-up is confirmed when the seat FSR has been off (firmware hysteresis)
  for STAND_CONFIRM_S. Stale seat data keeps the last seat state.
Posture (frozen rule)
  Every confirmed sit-down starts BASELINE: the first BASELINE_S seconds give
  the baseline as the trimmed median of 1 s medians.
  rel_angle_deg = 1 s median angle - baseline.
  Slouch = seat pressed AND back not pressed AND rel_angle_deg >= 13.0 for
  ENTER_S; it exits after EXIT_S without that condition.
  Without a camera angle the slouch timer and both debounce timers pause.
Sitting
  Seated time adds up while seated, also when the camera is lost.
  A break of break_s off the seat resets it. Sitting down earlier keeps it.
  SIT_TOO_LONG at sit_s seated. SEVERE after a further severe_s seated in
  SIT_TOO_LONG; that clock restarts on every stand-up.
State priority
  AWAY (not seated) > SEVERE > SIT_TOO_LONG > BASELINE > SLOUCH_ALERT >
  SLOUCH > SLOUCH_PENDING > MONITOR.
"""

import statistics
from dataclasses import dataclass

REL_THRESHOLD_DEG = 13.0
BASELINE_S = 30.0
ENTER_S = 5.0
EXIT_S = 3.0
STAND_CONFIRM_S = 3.0
MAX_STEP_S = 1.0

STATES = (
    "AWAY",
    "BASELINE",
    "MONITOR",
    "SLOUCH_PENDING",
    "SLOUCH",
    "SLOUCH_ALERT",
    "SIT_TOO_LONG",
    "SEVERE",
)

# Command on sb/robot/state for each state. Anything else is "upright" (smile).
ROBOT_FOR_STATE = {
    "SLOUCH_ALERT": "nod",
    "SIT_TOO_LONG": "slouch",
    "SEVERE": "shake",
}


@dataclass(frozen=True)
class Timers:
    alert_s: float = 120.0
    sit_s: float = 2400.0
    severe_s: float = 300.0
    break_s: float = 600.0


DEMO_TIMERS = "alert=30,sit=60,severe=30,break=30"


def parse_timers(text):
    """Parse "alert=30,sit=60,severe=30,break=30" (seconds) over the defaults."""
    names = {"alert": "alert_s", "sit": "sit_s", "severe": "severe_s", "break": "break_s"}
    values = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        key, _, number = part.partition("=")
        key = key.strip().lower()
        if key not in names:
            raise ValueError("unknown timer %r, use alert, sit, severe or break" % key)
        seconds = float(number)
        if seconds <= 0:
            raise ValueError("timer %s must be positive" % key)
        values[names[key]] = seconds
    return Timers(**values)


def robot_command(state):
    return ROBOT_FOR_STATE.get(state, "upright")


def clock(seconds):
    seconds = max(0, int(seconds))
    return "%d:%02d" % (seconds // 60, seconds % 60)


def trimmed_median(samples):
    """Median of 1 s medians, dropping 3 s at each end. samples are (ts_ms, angle)."""
    if not samples:
        return None
    start_ms = min(item[0] for item in samples)
    stop_ms = max(item[0] for item in samples)
    inner_start = start_ms + 3000
    inner_stop = stop_ms - 3000
    if inner_stop <= inner_start:
        return None
    buckets = {}
    for ts_ms, angle in samples:
        if ts_ms < inner_start or ts_ms > inner_stop:
            continue
        second = (ts_ms - inner_start) // 1000
        buckets.setdefault(second, []).append(angle)
    medians = [statistics.median(bucket) for bucket in buckets.values()]
    if not medians:
        return None
    return statistics.median(medians)


class RobotCommands:
    """Turns state changes into robot commands; returns a command only when it changes."""

    def __init__(self):
        self.current = None

    def update(self, state):
        wanted = robot_command(state)
        if wanted == self.current:
            return None
        self.current = wanted
        return wanted


class Fusion:
    def __init__(self, timers=Timers()):
        self.timers = timers
        self.state = "AWAY"
        self.reason = "Start: waiting for the seat"
        self.started = False
        self.seated = False
        self.seat_off_since = None
        self.away_since = None
        self.last_step = None
        self.sit_total = 0.0
        self.severe_clock = 0.0
        self.baseline = None
        self.baseline_samples = []
        self.baseline_t0 = None
        self.slouch = False
        self.cross_s = 0.0
        self.slouch_s = 0.0
        self.episodes = 0

    @property
    def capturing(self):
        return self.seated and self.baseline is None

    def baseline_left(self, now):
        if not self.capturing:
            return None
        return max(0.0, BASELINE_S - (now - self.baseline_t0))

    def break_elapsed(self, now):
        return now - self.away_since if self.away_since is not None else 0.0

    def on_break(self):
        return self.started and not self.seated

    def restart_baseline(self, now, reason):
        self.baseline = None
        self.baseline_samples = []
        self.baseline_t0 = now
        self._clear_slouch()
        self.reason = reason

    def _clear_slouch(self):
        self.slouch = False
        self.cross_s = 0.0
        self.slouch_s = 0.0

    def _seat(self, now, seat_pressed, seat_fresh):
        if not seat_fresh:
            return self.seated
        if seat_pressed:
            self.seat_off_since = None
            return True
        if self.seat_off_since is None:
            self.seat_off_since = now
        if not self.seated:
            return False
        return now - self.seat_off_since < STAND_CONFIRM_S

    def step(self, now, ts_ms, angle, angle_1s, seat_pressed, seat_fresh, leaning):
        """Advance one frame. Returns rel_angle_deg, or None without baseline or camera."""
        dt = 0.0 if self.last_step is None else min(MAX_STEP_S, max(0.0, now - self.last_step))
        self.last_step = now
        previous = self.state
        rel = None
        if self._seat(now, seat_pressed, seat_fresh):
            if not self.seated:
                self._sit_down(now)
            rel = self._seated_step(now, dt, ts_ms, angle, angle_1s, leaning)
        else:
            if self.seated:
                self._stand_up(now)
            self._away_step(now)
        self._resolve(previous, rel)
        return rel

    def _sit_down(self, now):
        if not self.started:
            reason = "First start: seat pressed"
        elif self.sit_total > 0.0:
            reason = "Sat down after a %s break, sitting timer kept" % clock(self.break_elapsed(now))
        else:
            reason = "Sat down after a confirmed stand-up"
        self.started = True
        self.seated = True
        self.away_since = None
        self.severe_clock = 0.0
        self.restart_baseline(now, reason)

    def _stand_up(self, now):
        self.seated = False
        self.away_since = self.seat_off_since if self.seat_off_since is not None else now
        self.severe_clock = 0.0
        self.baseline = None
        self.baseline_t0 = None
        self._clear_slouch()
        self.reason = "Stand-up confirmed: seat released %.0f s" % STAND_CONFIRM_S

    def _away_step(self, now):
        if self.started and self.sit_total > 0.0 and self.break_elapsed(now) >= self.timers.break_s:
            self.sit_total = 0.0
            self.reason = "Break reached %s: sitting timer reset" % clock(self.timers.break_s)

    def _seated_step(self, now, dt, ts_ms, angle, angle_1s, leaning):
        self.sit_total += dt
        if self.sit_total >= self.timers.sit_s:
            self.severe_clock += dt
        if self.baseline is None:
            if angle is not None:
                self.baseline_samples.append((ts_ms, angle))
            if now - self.baseline_t0 >= BASELINE_S:
                self.baseline = trimmed_median(self.baseline_samples)
                if self.baseline is None:
                    self.restart_baseline(now, "Baseline retry: no pose in %.0f s" % BASELINE_S)
                else:
                    self.reason = "Baseline captured %.1f deg" % self.baseline
            return None
        if angle_1s is None:
            return None
        rel = angle_1s - self.baseline
        over = rel >= REL_THRESHOLD_DEG and not leaning
        if over != self.slouch:
            self.cross_s += dt
            if self.cross_s >= (ENTER_S if over else EXIT_S):
                self.slouch = over
                self.cross_s = 0.0
                self.slouch_s = 0.0
                if over:
                    self.episodes += 1
                    self.reason = "Slouch: rel >= %.1f, back free, %.0f s" % (REL_THRESHOLD_DEG, ENTER_S)
                else:
                    self.reason = "Recovered: %.0f s without slouch%s" % (EXIT_S, " (back pressed)" if leaning else "")
        else:
            self.cross_s = 0.0
            if self.slouch:
                self.slouch_s += dt
        return rel

    def _resolve(self, previous, rel):
        t = self.timers
        if not self.seated:
            self.state = "AWAY"
        elif self.severe_clock >= t.severe_s:
            self.state = "SEVERE"
        elif self.sit_total >= t.sit_s:
            self.state = "SIT_TOO_LONG"
        elif self.baseline is None:
            self.state = "BASELINE"
        elif self.slouch and self.slouch_s >= t.alert_s:
            self.state = "SLOUCH_ALERT"
        elif self.slouch:
            self.state = "SLOUCH"
        elif self.cross_s > 0.0:
            self.state = "SLOUCH_PENDING"
        else:
            self.state = "MONITOR"
        if self.state != previous:
            if self.state == "SEVERE":
                self.reason = "Still seated %s after SIT_TOO_LONG" % clock(t.severe_s)
            elif self.state == "SIT_TOO_LONG" and previous != "AWAY":
                self.reason = "Seated time reached %s" % clock(t.sit_s)
            elif self.state == "SLOUCH_ALERT":
                self.reason = "Slouch timer reached %s" % clock(t.alert_s)
            elif self.state == "SLOUCH_PENDING":
                self.reason = "rel >= %.1f with back free, counting %.0f s" % (REL_THRESHOLD_DEG, ENTER_S)
            elif self.state == "MONITOR" and previous == "SLOUCH_PENDING":
                self.reason = "Back to MONITOR: condition gone before %.0f s" % ENTER_S
        if self.seated and rel is None and self.slouch and self.baseline is not None:
            self.reason = "Camera lost: slouch timer paused"
