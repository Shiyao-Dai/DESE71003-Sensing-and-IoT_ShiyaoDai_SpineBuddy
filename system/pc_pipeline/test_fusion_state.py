"""Replay tests for fusion_state with a simulated clock.

Each test feeds frames at 10 Hz into the same Fusion and RobotCommands that
live_pipeline.py uses, with a 1 s median angle built the same way.

    python -m unittest discover -s tools -p "test_*.py" -v
"""

import statistics
import unittest

from fusion_state import DEMO_TIMERS, Fusion, RobotCommands, Timers, parse_timers, trimmed_median

UPRIGHT = 20.0
SLOUCHED = 36.0
COMPRESSED = Timers(alert_s=20.0, sit_s=60.0, severe_s=30.0, break_s=40.0)
POSTURE_ONLY = Timers(alert_s=20.0, sit_s=3600.0, severe_s=300.0, break_s=40.0)


class Replay:
    def __init__(self, timers, fps=10):
        self.fusion = Fusion(timers)
        self.robot = RobotCommands()
        self.dt = 1.0 / fps
        self.t = 1000.0
        self.window = []
        self.states = []
        self.commands = []

    def run(self, seconds, angle=UPRIGHT, seat=True, back=False, fresh=True):
        for _ in range(int(round(seconds / self.dt))):
            self.t += self.dt
            if angle is not None:
                self.window.append((self.t, angle))
            self.window = [item for item in self.window if self.t - item[0] <= 1.0]
            angle_1s = statistics.median(a for _t, a in self.window) if self.window else None
            before = self.fusion.state
            self.fusion.step(self.t, int(self.t * 1000), angle, angle_1s, seat, fresh, back and fresh)
            if self.fusion.state != before or not self.states:
                self.states.append(self.fusion.state)
                command = self.robot.update(self.fusion.state)
                if command is not None:
                    self.commands.append(command)
        return self.fusion

    def sit_with_baseline(self):
        self.run(1.0, seat=False)
        self.run(31.0)
        return self.fusion


class SitDownBaseline(unittest.TestCase):
    def test_first_sit_down_captures_baseline(self):
        replay = Replay(POSTURE_ONLY)
        replay.run(2.0, seat=False)
        self.assertEqual(replay.fusion.state, "AWAY")
        replay.run(15.0)
        self.assertEqual(replay.fusion.state, "BASELINE")
        self.assertAlmostEqual(replay.fusion.baseline_left(replay.t), 15.0, delta=0.2)
        replay.run(16.0)
        self.assertEqual(replay.fusion.state, "MONITOR")
        self.assertAlmostEqual(replay.fusion.baseline, UPRIGHT)

    def test_every_confirmed_sit_down_restarts_baseline(self):
        replay = Replay(POSTURE_ONLY)
        replay.sit_with_baseline()
        replay.run(4.0, seat=False)
        self.assertEqual(replay.fusion.state, "AWAY")
        replay.run(1.0)
        self.assertEqual(replay.fusion.state, "BASELINE")
        self.assertIn("Sat down after", replay.fusion.reason)

    def test_short_seat_dip_and_back_release_keep_baseline(self):
        replay = Replay(POSTURE_ONLY)
        replay.sit_with_baseline()
        replay.run(2.0, seat=False)
        replay.run(2.0, back=True)
        replay.run(2.0, back=False)
        self.assertEqual(replay.fusion.state, "MONITOR")
        self.assertEqual(replay.states.count("BASELINE"), 1)

    def test_stale_seat_data_keeps_seat_state(self):
        replay = Replay(POSTURE_ONLY)
        replay.sit_with_baseline()
        replay.run(10.0, seat=False, fresh=False)
        self.assertEqual(replay.fusion.state, "MONITOR")


class SlouchAlert(unittest.TestCase):
    def test_slouch_to_alert_and_recovery(self):
        replay = Replay(POSTURE_ONLY)
        replay.sit_with_baseline()
        replay.run(4.0, angle=SLOUCHED)
        self.assertEqual(replay.fusion.state, "SLOUCH_PENDING")
        replay.run(2.0, angle=SLOUCHED)
        self.assertEqual(replay.fusion.state, "SLOUCH")
        replay.run(18.0, angle=SLOUCHED)
        self.assertEqual(replay.fusion.state, "SLOUCH")
        replay.run(2.5, angle=SLOUCHED)
        self.assertEqual(replay.fusion.state, "SLOUCH_ALERT")
        self.assertEqual(replay.robot.current, "nod")
        replay.run(2.0)
        self.assertEqual(replay.fusion.state, "SLOUCH_ALERT")
        replay.run(2.0)
        self.assertEqual(replay.fusion.state, "MONITOR")
        self.assertEqual(replay.commands, ["upright", "nod", "upright"])
        self.assertEqual(replay.fusion.episodes, 1)

    def test_backrest_suppresses_slouch(self):
        replay = Replay(POSTURE_ONLY)
        replay.sit_with_baseline()
        replay.run(30.0, angle=SLOUCHED, back=True)
        self.assertEqual(replay.fusion.state, "MONITOR")
        self.assertEqual(replay.fusion.episodes, 0)

    def test_camera_lost_pauses_slouch_timer_not_sitting_timer(self):
        replay = Replay(POSTURE_ONLY)
        replay.sit_with_baseline()
        replay.run(15.0, angle=SLOUCHED)
        slouch_before = replay.fusion.slouch_s
        sit_before = replay.fusion.sit_total
        replay.run(20.0, angle=None)
        self.assertEqual(replay.fusion.state, "SLOUCH")
        self.assertLessEqual(replay.fusion.slouch_s - slouch_before, 1.05)
        self.assertAlmostEqual(replay.fusion.sit_total - sit_before, 20.0, delta=0.15)
        self.assertIn("Camera lost", replay.fusion.reason)
        replay.run(10.0, angle=SLOUCHED)
        self.assertEqual(replay.fusion.state, "SLOUCH_ALERT")


class SittingTimers(unittest.TestCase):
    def test_sit_too_long_at_40_minutes_then_severe_at_45(self):
        replay = Replay(Timers())
        replay.sit_with_baseline()
        replay.run(2398.0 - 31.0)
        self.assertEqual(replay.fusion.state, "MONITOR")
        replay.run(3.0)
        self.assertEqual(replay.fusion.state, "SIT_TOO_LONG")
        self.assertEqual(replay.robot.current, "slouch")
        replay.run(297.0)
        self.assertEqual(replay.fusion.state, "SIT_TOO_LONG")
        replay.run(3.0)
        self.assertEqual(replay.fusion.state, "SEVERE")
        self.assertEqual(replay.commands, ["upright", "slouch", "shake"])
        replay.run(4.0, seat=False)
        self.assertEqual(replay.fusion.state, "AWAY")
        self.assertEqual(replay.commands[-1], "upright")

    def test_priority_severe_over_sit_too_long_over_slouch_alert(self):
        replay = Replay(COMPRESSED)
        replay.sit_with_baseline()
        replay.run(30.0, angle=SLOUCHED)
        self.assertEqual(replay.fusion.state, "SIT_TOO_LONG")
        self.assertNotIn("SLOUCH_ALERT", replay.states[replay.states.index("SIT_TOO_LONG"):])
        replay.run(30.0, angle=SLOUCHED)
        self.assertEqual(replay.fusion.state, "SEVERE")

    def test_break_of_break_s_resets_sitting_timer(self):
        replay = Replay(COMPRESSED)
        replay.sit_with_baseline()
        replay.run(30.0)
        self.assertEqual(replay.fusion.state, "SIT_TOO_LONG")
        replay.run(41.0, seat=False, angle=None)
        self.assertEqual(replay.fusion.state, "AWAY")
        self.assertEqual(replay.fusion.sit_total, 0.0)
        self.assertIn("sitting timer reset", replay.fusion.reason)
        replay.run(5.0)
        self.assertEqual(replay.fusion.state, "BASELINE")
        self.assertEqual(replay.commands, ["upright", "slouch", "upright"])

    def test_early_sit_down_keeps_sitting_timer(self):
        replay = Replay(COMPRESSED)
        replay.sit_with_baseline()
        replay.run(30.0)
        sit_before = replay.fusion.sit_total
        replay.run(15.0, seat=False)
        self.assertEqual(replay.fusion.state, "AWAY")
        self.assertEqual(replay.robot.current, "upright")
        replay.run(1.0)
        self.assertEqual(replay.fusion.state, "SIT_TOO_LONG")
        self.assertEqual(replay.robot.current, "slouch")
        self.assertIn("sitting timer kept", replay.fusion.reason)
        self.assertGreaterEqual(replay.fusion.sit_total, sit_before)
        replay.run(30.0)
        self.assertEqual(replay.fusion.state, "SEVERE")
        self.assertEqual(replay.commands, ["upright", "slouch", "upright", "slouch", "shake"])

    def test_camera_ignored_on_break(self):
        replay = Replay(COMPRESSED)
        replay.sit_with_baseline()
        replay.run(10.0, seat=False, angle=SLOUCHED)
        self.assertEqual(replay.fusion.state, "AWAY")
        self.assertEqual(replay.fusion.episodes, 0)
        self.assertAlmostEqual(replay.fusion.break_elapsed(replay.t), 10.0, delta=0.15)


class Helpers(unittest.TestCase):
    def test_parse_timers(self):
        timers = parse_timers("sit=60,severe=30")
        self.assertEqual((timers.alert_s, timers.sit_s, timers.severe_s, timers.break_s), (120.0, 60.0, 30.0, 600.0))
        demo = parse_timers(DEMO_TIMERS)
        self.assertEqual((demo.sit_s, demo.severe_s), (60.0, 30.0))
        with self.assertRaises(ValueError):
            parse_timers("nap=5")

    def test_default_timers_are_40_and_5_minutes(self):
        timers = Timers()
        self.assertEqual((timers.alert_s, timers.sit_s, timers.severe_s, timers.break_s), (120.0, 2400.0, 300.0, 600.0))

    def test_severe_state_change_is_written_to_events(self):
        from influx_bridge import Bridge

        bridge = Bridge({"INFLUX_URL": "http://localhost:8086", "INFLUX_ORG": "siot", "INFLUX_BUCKET": "test", "INFLUX_TOKEN": "x"})
        bridge.on_event({
            "ts_ms": 1000, "device": "laptop", "session_id": "live_test", "label": "live", "event": "state",
            "state": "SEVERE", "from_state": "SIT_TOO_LONG", "robot_cmd": "shake", "sit_s": 2700.0, "slouch_s": 0.0,
        }, 1050)
        self.assertEqual(len(bridge.pending), 1)
        line = bridge.pending[0]
        self.assertTrue(line.startswith("events,device=laptop,session_id=live_test,label=live "))
        self.assertIn('state="SEVERE"', line)
        self.assertIn('robot_cmd="shake"', line)
        self.assertTrue(line.endswith(" 1050"))
        self.assertEqual(bridge.label, "none")

    def test_trimmed_median_drops_three_seconds_each_end(self):
        samples = [(ms, 50.0) for ms in range(0, 3000, 100)]
        samples += [(ms, 20.0) for ms in range(3000, 27000, 100)]
        samples += [(ms, 50.0) for ms in range(27000, 30000, 100)]
        self.assertEqual(trimmed_median(samples), 20.0)


if __name__ == "__main__":
    unittest.main()
