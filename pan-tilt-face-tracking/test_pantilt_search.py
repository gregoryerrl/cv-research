import math
import unittest
from collections import deque
from itertools import product

import numpy as np

from follow_me import (CAMERA_FIELD_US, FPS_ACTIVE, H, LH, LW, PAN_RANGE, SEARCH_DET_HZ,
                       SERVO_DEAD, SERVO_TAU, TILT_RANGE, V_GATE, W, apply_identity,
                       needs_search_check)
from pantilt_search import RECENT_VIEW_S, SearchSweep, exit_hint, recent_view_hint


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.sweep = SearchSweep(PAN_RANGE, TILT_RANGE, CAMERA_FIELD_US, (LW, LH))

    def test_full_range_is_visible_for_multiple_detections(self):
        # For long exposures also require two sharp frames. The exposure starts after
        # servo lag; merely commanding the mount to stop cannot satisfy the check.
        points = np.array(list(product(np.linspace(*PAN_RANGE, 33), np.linspace(*TILT_RANGE, 29))))
        half_view = np.array(CAMERA_FIELD_US) * 0.35
        starts = ((1359, 800), (2000, 1800), (400, 400))
        for start, exposure in product(starts, (2500, 4000, 16000)):
            with self.subTest(start=start, exposure=exposure):
                sweep = self.sweep
                sweep.reset()
                pose = start
                physical = np.array(start, float)
                delay = deque([start] * round(SERVO_DEAD * FPS_ACTIVE))
                consecutive = np.zeros(len(points), int)
                covered = np.zeros(len(points), bool)
                reached = set()
                for i in range(25 * FPS_ACTIVE):
                    delay.append(pose)
                    before = physical.copy()
                    physical += (np.array(delay.popleft()) - physical) * (1 - math.exp(-1 / (FPS_ACTIVE * SERVO_TAU)))
                    now = i / FPS_ACTIVE
                    if i % (FPS_ACTIVE // SEARCH_DET_HZ) == 0:
                        sweep.observe_detection(now, physical)
                        visible = (np.abs(points - physical) <= half_view).all(axis=1)
                        if exposure == 16000:
                            blur = math.hypot(*((physical - before) * sweep.pixels_per_us)) * FPS_ACTIVE * exposure / 1e6
                            visible &= blur <= 2
                        consecutive = np.where(visible, consecutive + 1, 0)
                        covered |= consecutive >= (2 if exposure == 16000 else 3)
                    command = sweep.step(pose, 1 / FPS_ACTIVE, now, exposure, False)
                    if command is not None:
                        pose = command
                    self.assertTrue(PAN_RANGE[0] <= pose[0] <= PAN_RANGE[1])
                    self.assertTrue(TILT_RANGE[0] <= pose[1] <= TILT_RANGE[1])
                    reached.add(pose)
                    if sweep.sharp_pass:  # check the fast lap on its own
                        break
                self.assertTrue(set(product(PAN_RANGE, TILT_RANGE)).issubset(reached))
                self.assertEqual(points[~covered].tolist(), [])

    def test_local_probe_then_global_search_even_with_stale_direction(self):
        origin = (1200, 1100)
        for error in ((-500, 0), (0, 300), (500, -300)):
            with self.subTest(error=error):
                hint = exit_hint(error, (0, 0), (W, H), CAMERA_FIELD_US, V_GATE)
                expected = tuple(x + dx for x, dx in zip(origin, hint))
                self.sweep.reset()
                pose = origin
                reached = set()
                for i in range(300):
                    self.sweep.observe_detection(i * 0.05, pose)
                    command = self.sweep.step(pose, 0.05, i * 0.05, 4000, False, hint)
                    if command is not None:
                        pose = command
                    reached.add(pose)
                self.assertIn(expected, reached)
                self.assertTrue(set(product(PAN_RANGE, TILT_RANGE)).issubset(reached))
        self.assertIsNone(exit_hint((0, 0), (10, -10), (W, H), CAMERA_FIELD_US, V_GATE))
        self.assertGreater(exit_hint((0, 0), (500, 0), (W, H), CAMERA_FIELD_US, V_GATE)[0], 0)

    def test_recent_view_requires_same_person_and_a_fresh_out_of_center_bearing(self):
        pose = (1359, 1230)
        field = CAMERA_FIELD_US
        seen = ("selected", 10, (1350, 800))
        self.assertEqual(recent_view_hint(seen, "selected", 12, pose, field), (-9, -430))
        self.assertIsNone(recent_view_hint(seen, "other", 12, pose, field))
        self.assertIsNone(recent_view_hint(seen, "selected", 10 + RECENT_VIEW_S + 0.01, pose, field))
        self.assertIsNone(recent_view_hint(seen, "selected", 9, pose, field))
        self.assertIsNone(recent_view_hint(seen, "selected", 12, (1400, 810), field))
        distant = ("selected", 10, (pose[0] - field[0], pose[1] - 3 * field[1]))
        dx, dy = recent_view_hint(distant, "selected", 12, pose, field)
        self.assertAlmostEqual(dx, -0.5 * field[0])
        self.assertAlmostEqual(dy, -1.5 * field[1])

    def test_cold_start_joins_nearest_lane_then_checks_toward_middle(self):
        pose = (1359, 1230)
        for i in range(12):
            pose = self.sweep.step(pose, 1 / FPS_ACTIVE, i / FPS_ACTIVE, 4000, False)
            self.assertLessEqual(pose[1], 1230)
        self.assertEqual(pose[0], 1400)
        self.assertLess(pose[1], 1230)

    def test_single_settled_retry_only_for_a_fully_framed_unknown_face(self):
        track = {"name": None, "box": (0, 0, 80, 80)}
        self.assertFalse(needs_search_check(track))
        track["box"] = (100, 100, 80, 80)
        self.assertTrue(needs_search_check(track))
        apply_identity(track, None, 0.1, 1.0)
        self.assertTrue(needs_search_check(track))
        apply_identity(track, None, 0.1, 1.2)
        self.assertFalse(needs_search_check(track))
        self.assertFalse(needs_search_check(dict(track, checks=1, name="another person")))

    def test_speed_depends_on_exposure_and_verification_cannot_starve_scan(self):
        origin, hint, dt = (1200, 1000), (300, 0), 0.05

        def displacement(exposure):
            self.sweep.reset()
            pose = self.sweep.step(origin, dt, 0, exposure, False, hint)
            return math.dist(pose, origin)

        self.assertGreater(displacement(2500), displacement(7500))
        self.assertGreater(displacement(None), 0)
        self.sweep.reset()
        self.assertIsNone(self.sweep.step(origin, dt, 0, 4000, True, hint))
        self.assertIsNotNone(self.sweep.step(origin, dt, 0.05, 4000, False, hint))
        pose = origin
        for i in range(1, 20):
            step = self.sweep.step(pose, dt, i * dt, 4000, True, hint)
            if step is not None:
                pose = step
        self.assertNotEqual(pose, origin)
        self.sweep.reset()
        # An old probe must not survive a target switch or a manual move.
        restarted = self.sweep.step(origin, dt, 1, 4000, False)
        fresh = SearchSweep(PAN_RANGE, TILT_RANGE, CAMERA_FIELD_US, (LW, LH))
        self.assertEqual(restarted, fresh.step(origin, dt, 1, 4000, False))

    def test_long_exposure_waits_for_two_settled_full_detections_at_each_stop(self):
        origin, hint = (1200, 1000), (100, 0)
        stop = self.sweep.step(origin, 0.1, 10, 16000, False, hint)
        self.assertEqual(stop, (1300, 1000))
        self.sweep.observe_detection(9.99, stop)  # older buffered exposure
        self.sweep.observe_detection(10.06, origin)  # camera is still moving
        self.sweep.observe_detection(10.12, stop)
        self.sweep.observe_detection(10.12, stop)  # duplicate timestamp
        self.assertIsNone(self.sweep.step(stop, 0.02, 10.13, 9500, False))
        self.sweep.observe_detection(10.18, stop)
        moving = self.sweep.step(stop, 0.02, 10.19, 9500, False)
        self.assertIsNotNone(moving)
        self.assertNotEqual(moving, stop)
        self.assertTrue(self.sweep.stepped)
        self.sweep.step(stop, 0.02, 10.21, 7500, False)
        self.assertFalse(self.sweep.stepped)
        self.sweep.reset()
        stop = self.sweep.step(origin, 0.1, 20, 16000, False, hint)
        self.assertIsNotNone(self.sweep.step(stop, 0.02, 21, 16000, False))

    def test_slow_full_frame_detection_reduces_continuous_speed(self):
        origin, hint, dt = (1100, 900), (0, 300), 0.02
        self.sweep.observe_detection(1, origin)
        fast = self.sweep.step(origin, dt, 1, 2000, False, hint)
        self.sweep.observe_detection(1.15, origin)
        slow = self.sweep.step(origin, dt, 1.15, 2000, False, hint)
        self.assertLess(math.dist(origin, slow), 0.5 * math.dist(origin, fast))
        for i in range(1, 13):
            self.sweep.observe_detection(1.15 + i * 0.05, origin)
        recovered = self.sweep.step(origin, dt, 1.76, 2000, False, hint)
        self.assertGreater(math.dist(origin, recovered), 0.9 * math.dist(origin, fast))

    def test_a_missed_blurred_lap_gets_one_sharp_pass(self):
        for exposure, expected in ((4000, [False, True, False]), (800, [False])):
            self.sweep.reset()
            modes = [self.sweep.stepped]
            pose = (1100, 700)
            for i in range(36 * FPS_ACTIVE):
                now = i / FPS_ACTIVE
                if i % (FPS_ACTIVE // SEARCH_DET_HZ) == 0:
                    self.sweep.observe_detection(now, pose)
                command = self.sweep.step(pose, 1 / FPS_ACTIVE, now, exposure, False)
                if command is not None:
                    pose = command
                if self.sweep.stepped != modes[-1]:
                    modes.append(self.sweep.stepped)
                    if len(modes) == 3:
                        break
            self.assertEqual(modes, expected)


if __name__ == "__main__":
    unittest.main()
