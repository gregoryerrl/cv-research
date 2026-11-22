import unittest

import cv2
import numpy as np

from evaluate_rotation import TurningPackage, run
from tracker import MAX_VIEWS, PixelLock


class RotationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)

    def test_translation_and_rotation_in_both_planes(self):
        for motion, colored, speed in (("spin", False, 16), ("turn", False, 6), ("turn", True, 6)):
            with self.subTest(motion=motion, colored=colored):
                scene = TurningPackage(colored=colored)
                errors, _ = run(scene.frame(i, motion, speed) for i in range(110))
                self.assertLessEqual(max(errors), 10)

    def test_remembers_a_previously_seen_surface_and_starts_fresh_on_reselection(self):
        rng = np.random.default_rng(1412)
        a, b, c = (rng.integers(35, 218, (40, 40), np.uint8) for _ in range(3))
        background = rng.integers(35, 218, (170, 180), np.uint8)
        center = (90, 85)

        def image(patch):
            frame = background.copy()
            frame[65:105, 70:110] = patch
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        def transition(before, after):
            return [cv2.addWeighted(before, 1 - f, after, f, 0) for f in np.linspace(0, 1, 22)]

        sequence = [a] * 15 + transition(a, b) + [b] * 8 + transition(b, c) + [c] * 7
        lock = PixelLock()
        lock.start(image(a), (0, 0), center, 40, 0)
        for i, patch in enumerate(sequence[1:], 1):
            lock.update(image(patch), (0, 0), center, i / 24)
        self.assertGreater(len(lock.views), 0)
        self.assertLessEqual(len(lock.views), MAX_VIEWS)
        np.testing.assert_array_equal(lock.seed, a)
        # The surface jumps back to B with no intermediate views and no fresh selection.
        observed = lock.update(image(b), (0, 0), center, len(sequence) / 24)
        np.testing.assert_allclose(observed, center, atol=2)
        lock.start(image(c), (0, 0), center, 40, 4)
        self.assertFalse(lock.views)
        np.testing.assert_array_equal(lock.seed, c)

    def test_equal_lookalikes_and_occlusion_do_not_teach_or_steer(self):
        rng = np.random.default_rng(633)
        background = rng.choice(np.uint8([70, 180]), (130, 180))
        tile = rng.choice(np.uint8([70, 180]), (24, 24))
        center = (90, 64)

        def frame(positions):
            image = background.copy()
            for x in positions:
                image[52:76, x - 12 : x + 12] = tile
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        lock = PixelLock()
        lock.start(frame([90]), (0, 0), center, 24, 0)
        for i in range(1, 14):
            lock.update(frame([90]), (0, 0), center, i / 24)
        self.assertEqual(lock.state, "Following")
        old = [p.copy() for p in (lock.appearance, lock.palette, *lock.views)]
        for i in range(14, 23):
            self.assertIsNone(lock.update(frame([71, 109] if i < 16 else []), (0, 0), center, i / 24))
        self.assertEqual(lock.state, "Lost")
        self.assertIsNone(lock.update(frame([90]), (0, 0), center, 1))
        new = [lock.appearance, lock.palette, *lock.views]
        self.assertEqual(len(old), len(new))
        for a, b in zip(old, new):
            np.testing.assert_array_equal(a, b)
