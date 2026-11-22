"""Pixel tracking on a fixed-size live camera image and a two-axis camera stand."""
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from tracker import PixelLock
from trial import PATCH_SIZES

SIZE = (640, 360)
CENTER = np.array(SIZE) / 2
FPS = 24
MANUAL_SPEED = 240.0  # commanded microseconds per second
FOLLOW_SPEED = 480.0
DEADBAND = 6.0        # image pixels
MAX_GAP = 0.45       # discard lock if the browser misses this much live time


class PiRig:
    """Use the same PWM driver, mount pose estimate and orientation as Follow Me."""
    def __init__(self, start_pose):
        # Hardware imports are lazy so recorded trials and desktop tests need only OpenCV.
        face_project = str(Path(__file__).resolve().parents[1] / "pan-tilt-face-tracking")
        if face_project not in sys.path:
            sys.path.append(face_project)
        import follow_me
        from picamera2 import Picamera2

        self.rotated = follow_me.ROTATION_FLAG.is_file()
        self.camera_image = follow_me.camera_image
        self.limits = np.array([follow_me.PAN_RANGE, follow_me.TILT_RANGE]).T
        self.manual_limits = (follow_me.MOUNT_MIN_US, 19999)
        self.camera = Picamera2()
        self.board = None
        try:
            config = self.camera.create_video_configuration(
                main={"size": SIZE, "format": "RGB888"}, controls={"FrameRate": FPS},
                buffer_count=3, queue=False)
            self.camera.configure(config)
            self.camera.start()
            self.board = follow_me.RobustPCA()
            self.mount = follow_me.Servos(self.board, *start_pose)
        except Exception:
            self.close()
            raise

    @property
    def position(self):
        return np.array([self.mount.pan, self.mount.tilt], dtype=float)

    def read(self):
        request = self.camera.wait(self.camera.capture_request(wait=False), timeout=2)
        try:
            stamp = request.get_metadata()["SensorTimestamp"] / 1e9
            image = self.camera_image(request, "main", self.rotated)
            return image, stamp, np.array(self.mount.pose_at(stamp))
        finally:
            request.release()

    def move(self, position):
        pan = position[0] if position[0] != self.mount.pan else None
        tilt = position[1] if position[1] != self.mount.tilt else None
        if pan is not None or tilt is not None:
            self.mount.manual_move(pan, tilt)

    def close(self):
        try:
            if self.board is not None:
                self.board.close()
        finally:
            self.camera.close()


@dataclass
class Frame:
    index: int
    image: np.ndarray
    stamp: float
    pose: np.ndarray
    origin: np.ndarray


class LiveTrial:
    def __init__(self, rig, gains):
        self.rig = rig
        self.gains = np.array(gains, dtype=float)
        self.tracker = PixelLock()
        self.size = 40
        self.previous = None
        self.frame = self.capture(0)
        self._jpeg = None

    def capture(self, index):
        image, stamp, pose = self.rig.read()
        # As pulse increases the stationary scene shifts by gain * delta-pulse.
        # The opposite offset places successive images in the same coordinate system.
        return Frame(index, image, stamp, pose, -self.gains * pose)

    def lock(self, index, size):
        if size not in PATCH_SIZES:
            raise ValueError("Choose a listed patch size.")
        frame = self.frame if index == self.frame.index else self.previous
        if frame is None or frame.index != index or time.monotonic() - frame.stamp > MAX_GAP:
            raise ValueError("That live frame has expired. Try Lock-follow on the current frame.")
        self.size = size
        self.tracker.start(frame.image, frame.origin, frame.origin + CENTER, size, frame.stamp)
        if frame is not self.frame:
            self.match()

    def match(self):
        f = self.frame
        return self.tracker.update(f.image, f.origin, f.origin + CENTER, f.stamp)

    def step(self, index, direction):
        if index != self.frame.index:
            return  # A retry cannot command the mount twice.
        frame = self.capture(index + 1)
        dt = frame.stamp - self.frame.stamp
        if dt <= 0:
            return
        self.previous, self.frame = self.frame, frame
        self._jpeg = None
        if dt > MAX_GAP:
            if self.tracker.state not in ("Manual", "Lost"):
                self.tracker = PixelLock()
                self.tracker.message = "Live video was interrupted. Select the object again."
            return
        point = self.match()
        position = self.rig.position
        dt = min(dt, 0.1)
        if any(direction):
            direction = np.asarray(direction, float)
            step = -np.sign(self.gains) * direction / np.linalg.norm(direction)
            target = np.clip(position + step * MANUAL_SPEED * dt, *self.rig.manual_limits)
        elif point is not None:
            error = point - frame.origin - CENTER
            # Express the bearing at exposure time, so commands already in flight
            # are accounted for when the next image arrives.
            desired = np.where(np.abs(error) > DEADBAND, frame.pose - error / self.gains, position)
            low, high = self.rig.limits
            desired = np.clip(desired, np.minimum(low, position), np.maximum(high, position))
            target = position + np.clip(desired - position, -FOLLOW_SPEED * dt, FOLLOW_SPEED * dt)
        else:
            return
        self.rig.move(np.rint(target))

    def state(self):
        tracker = self.tracker
        point = None
        if tracker.point is not None and tracker.state in ("Acquiring", "Following"):
            point = (tracker.point - self.frame.origin).tolist()
        return dict(frame=self.frame.index, mode=tracker.state, message=tracker.message,
                    progress=round(tracker.progress, 2), size=self.size, point=point,
                    pose=self.rig.position.tolist(), rotated=self.rig.rotated)

    def jpeg(self):
        if self._jpeg is None:
            ok, data = cv2.imencode(".jpg", self.frame.image, [cv2.IMWRITE_JPEG_QUALITY, 83])
            if not ok:
                raise RuntimeError("Could not encode the camera frame.")
            self._jpeg = data.tobytes()
        return self._jpeg
