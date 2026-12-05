import unittest

import numpy as np

from detect import detections, prepare


class DetectionTests(unittest.TestCase):
    def test_rgb_letterbox_and_source_coordinates(self):
        frame = np.full((90, 160, 3), (1, 2, 3), np.uint8)
        rgb, content = prepare(frame, (640, 640, 3))
        self.assertEqual(content, (0, 140, 640, 360))
        self.assertEqual(rgb[139, 0].tolist(), [114] * 3)
        self.assertEqual(rgb[140, 0].tolist(), [3, 2, 1])
        rows = [[] for _ in range(80)]
        rows[14] = [[0.0, .25, .5, .75, .9], [0.0, 0.0, .1, 1.0, .8],
                    [0, 0, 1, 1, .1]]
        self.assertEqual(detections(rows, rgb.shape, content, frame.shape, .4),
                         [dict(class_id=14, confidence=.9, box=[40, 0, 120, 45])])


if __name__ == "__main__":
    unittest.main()
