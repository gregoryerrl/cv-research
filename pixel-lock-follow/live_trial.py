"""Pixel tracking on a fixed-size live camera image and a two-axis camera stand."""
from collections import deque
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
        self.catchup_speed = follow_me.MAX_SPEED
        self.manual_limits = (follow_me.MOUNT_MIN_US, 19999)
        self.camera = Picamera2()
        self.board = None
        try:
            config = self.camera.create_video_configuration(
                main={"size": SIZE, "format": "RGB888"}, controls={"FrameRate": FPS},
                buffer_count=3, queue=True)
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
            # libcamera timestamps use CLOCK_BOOTTIME. Servo history and freshness
            # checks use monotonic time, which differs after a system suspend.
            stamp += time.monotonic() - time.clock_gettime(time.CLOCK_BOOTTIME)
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
        self.frame = self.capture(0)
        self.history = deque([self.frame], maxlen=int(FPS * MAX_GAP) + 3)
        self.match_ms = None
        self.moved = False
        self.profile = "fast"
        self.rate_capped = self.slew_us_s = None

    def capture(self, index):
        image, stamp, pose = self.rig.read()
        # As pulse increases the stationary scene shifts by gain * delta-pulse.
        # The opposite offset places successive images in the same coordinate system.
        return Frame(index, image, stamp, pose, -self.gains * pose)

    def lock(self, index, size):
        if size not in PATCH_SIZES:
            raise ValueError("Choose a listed patch size.")
        frame = next((f for f in reversed(self.history) if f.index == index), None)
        if frame is None or time.monotonic() - frame.stamp > MAX_GAP:
            raise ValueError("That live frame has expired. Try Lock-follow on the current frame.")
        self.size = size
        if self.tracker.start(frame.image, frame.origin, frame.origin + CENTER, size, frame.stamp):
            # The laptop may be several frames behind. Replay the intervening pixels
            # once without issuing historical motor commands.
            for newer in self.history:
                if newer.index > index:
                    self.match(newer)

    def match(self, frame):
        return self.tracker.update(frame.image, frame.origin, frame.origin + CENTER, frame.stamp)

    def step(self, index, direction):
        if index != self.frame.index:
            return  # A retry cannot command the mount twice.
        self.advance(self.capture(index + 1), direction)

    def advance(self, frame, direction, *, authorized=True):
        self.match_ms, self.moved = None, False
        self.rate_capped = self.slew_us_s = None
        dt = frame.stamp - self.frame.stamp
        if dt <= 0:
            return
        self.frame = frame
        if dt > MAX_GAP:
            self.history.clear()
        self.history.append(frame)
        if dt > MAX_GAP or not authorized:
            if self.tracker.state not in ("Manual", "Lost"):
                self.tracker = PixelLock()
                self.tracker.message = "Live video was interrupted. Select the object again."
            return
        point = None
        if self.tracker.state not in ("Manual", "Lost"):
            started = time.perf_counter()
            point = self.match(frame)
            self.match_ms = (time.perf_counter() - started) * 1000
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
            delta = desired - position
            rate = FOLLOW_SPEED
            if self.profile == "fast" and self.tracker.trusted_frames >= 2:
                # A large pending PWM correction can use this stand's Follow Me
                # slew limit. Near the requested pulse keep the original fine motion.
                blend = np.clip((np.abs(delta) - 40) / 60, 0, 1)
                rate = FOLLOW_SPEED + blend * (self.rig.catchup_speed - FOLLOW_SPEED)
            self.rate_capped = bool(np.any(np.abs(delta) > rate * dt + 0.5))
            target = position + np.clip(delta, -rate * dt, rate * dt)
            self.slew_us_s = float(np.max(np.abs(np.rint(target) - position)) / dt)
        else:
            return
        target = np.rint(target)
        if np.any(target != position):
            self.rig.move(target)
            self.moved = True

    def state(self):
        tracker = self.tracker
        point = None
        if tracker.point is not None and tracker.state in ("Acquiring", "Following"):
            point = (tracker.point - self.frame.origin).tolist()
        return dict(frame=self.frame.index, mode=tracker.state, message=tracker.message,
                    progress=round(tracker.progress, 2), size=self.size, point=point,
                    pose=self.rig.position.tolist(), rotated=self.rig.rotated, profile=self.profile)

    def jpeg(self, frame=None):
        image = (self.frame if frame is None else frame).image
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            raise RuntimeError("Could not encode the camera frame.")
        return data.tobytes()
