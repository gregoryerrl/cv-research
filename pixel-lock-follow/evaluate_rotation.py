"""Score a lock on a translating, rotating object. Only scoring uses the known trajectory."""

import argparse
import math
import re
import zipfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from tracker import PixelLock


class TurningPackage:
    def __init__(self, size=40, colored=False):
        self.size = size
        rng = np.random.default_rng(73)
        background = cv2.resize(rng.integers(45, 170, (50, 120), np.uint8), (450, 210))
        self.background = cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)
        self.faces = []
        inks = [(0.35, 0.5, 1), (0.35, 1, 0.48), (1, 0.42, 0.28), (0.7, 0.8, 0.35)]
        for letter, ink in zip("RB57", inks):
            face = cv2.resize(
                rng.integers(35, 220, (13, 13), np.uint8), (72, 72), interpolation=cv2.INTER_CUBIC
            )
            cv2.rectangle(face, (1, 1), (70, 70), 38, 3)
            cv2.putText(face, letter, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.55, 241, 4, cv2.LINE_AA)
            face = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
            self.faces.append((face * ink).astype(np.uint8) if colored else face)

    @staticmethod
    def _draw(image, face, quad):
        corners = np.float32([[0, 0], [71, 0], [71, 71], [0, 71]])
        matrix = cv2.getPerspectiveTransform(corners, quad.astype(np.float32))
        projected = cv2.warpPerspective(face, matrix, image.shape[:2][::-1])
        cv2.copyTo(projected, (projected[:, :, 0] > 0).astype(np.uint8), image)

    def frame(self, index, motion, degrees_per_frame=6, hidden=False):
        k = max(0, index - 12)
        center = np.array([90 + round(1.4 * k), 100 + round(23 * math.sin(k / 16))])
        left = max(0, int(center[0] - 105))
        image = self.background.copy()
        theta = math.radians(degrees_per_frame * k)
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
        if not hidden and motion == "spin":
            rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
            self._draw(image, self.faces[0], center + (corners * (self.size * 0.66)) @ rotation.T)
        elif not hidden and motion == "turn":
            radius = self.size * 0.51
            xs = radius * (corners[:, 0] * math.cos(theta) + corners[:, 1] * math.sin(theta))
            for j, face in enumerate(self.faces):
                x1, x2 = xs[j], xs[(j + 1) % 4]
                if x2 - x1 > 1:
                    quad = np.array([[x1, -radius], [x2, -radius], [x2, radius], [x1, radius]])
                    self._draw(image, face, center + quad)
        return image[:, left : left + 210], (left, 0), center


def run(frames, tracker_class=PixelLock):
    frames = iter(frames)
    image, origin, aim = next(frames)
    lock = tracker_class()
    if not lock.start(image, origin, aim, 40, 0):
        raise ValueError("Could not select the first frame.")
    errors, elapsed = [], []
    for index, (image, origin, truth) in enumerate(frames, 1):
        start = perf_counter()
        point = lock.update(image, origin, aim, index / 24)
        if lock.state in ("Following", "Acquiring", "Holding"):
            elapsed.append(1000 * (perf_counter() - start))
        if index >= 12:
            errors.append(float(np.linalg.norm(point - truth)) if point is not None else float("inf"))
        if point is not None:
            aim = point
    return errors, elapsed


def coil_frames(archive, names, obj, background):
    for i in range(84):
        k = max(0, i - 12)
        photo = cv2.imdecode(np.frombuffer(archive.read(names[obj, k]), np.uint8), cv2.IMREAD_GRAYSCALE)
        photo = cv2.resize(photo, (52, 52), interpolation=cv2.INTER_AREA)
        center = np.array([69 + round(0.95 * k), 80 + round(15 * np.sin(k / 12))])
        x, y = center - 26
        scene = background.copy()
        cv2.copyTo(
            cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR),
            (photo > 10).astype(np.uint8),
            scene[y : y + 52, x : x + 52],
        )
        yield scene, (0, 0), center


def report(label, errors, elapsed):
    hits = np.count_nonzero(np.asarray(errors) <= 10)
    median, p95 = np.percentile(elapsed, [50, 95])
    print(
        f"{label}: within 10 px on {hits}/{len(errors)} frames; matcher median/p95 {median:.2f}/{p95:.2f} ms"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coil20", type=Path, help="Path to Columbia's processed coil-20-proc.zip")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    for motion, colored in (("spin", False), ("turn", False), ("turn", True)):
        scene = TurningPackage(colored=colored)
        report("colored turn" if colored else motion, *run(scene.frame(i, motion) for i in range(110)))
    if args.coil20:
        rng = np.random.default_rng(853)
        bg = cv2.resize(rng.integers(52, 154, (40, 70), dtype=np.uint8), (220, 160))
        bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
        errors, times = [], []
        with zipfile.ZipFile(args.coil20) as archive:
            names = {
                (int(m[1]), int(m[2])): name
                for name in archive.namelist()
                if (m := re.search(r"obj(\d+)__(\d+)\.png$", name))
            }
            for obj in range(1, 21):
                each, elapsed = run(coil_frames(archive, names, obj, bg))
                errors.extend(each)
                times.extend(elapsed)
        report("COIL-20", errors, times)
