"""One operator's recorded-video replay and its fixed-size virtual camera."""
from pathlib import Path
import math
import cv2
import numpy as np
from tracker import PixelLock

MEDIA = Path(__file__).resolve().parent/'media'
CLIPS = {"duck": MEDIA/'duck.mp4', "puck": MEDIA/'puck.mp4'}
VIEW = (384, 216)
PATCH_SIZES = (24, 40, 64)


class Trial:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        ok, self.image = self._read_frame()
        if not ok:
            self.cap.release()
            raise ValueError(f"Could not decode {path.name}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not 0 < self.fps <= 240:
            self.cap.release()
            raise ValueError("Video needs a valid frame rate")
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.index = 0
        self.ended = False
        self.previous = None
        self.size = 40
        self.tracker = PixelLock()
        self.h, self.w = self.image.shape[:2]
        self.aim = np.array([self.w/2, self.h/2])
        self.jpg = None

    def close(self):
        self.cap.release()

    def _read_frame(self):
        ok, image = self.cap.read()
        if ok and max(image.shape[:2]) > 768:
            scale = 768 / max(image.shape[:2])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return ok, image

    def place(self, point):
        self.aim = np.clip(point, (0,0), (self.w-1,self.h-1)).astype(float)

    def origin(self):
        return tuple(int(round(p-s/2)) for p,s in zip(self.aim, VIEW))

    def visible(self, frame, origin):
        x, y = origin
        left, top = max(0,x), max(0,y)
        return frame[top:y+VIEW[1], left:x+VIEW[0]], (left,top)

    def lock(self, index, size):
        if size not in PATCH_SIZES:
            raise ValueError("Unsupported selection size")
        if index == self.index:
            image, origin, aim = self.image, self.origin(), self.aim
        elif self.previous and index == self.previous[0]:
            _, image, origin, aim = self.previous
        else:
            raise ValueError("That preview frame has expired. Press Lock-follow again.")
        self.size = size
        crop, offset = self.visible(image, origin)
        ok = self.tracker.start(crop, offset, aim, size, index/self.fps)
        if ok and index != self.index:
            self._track(allow_pan=False)
        return ok

    def _track(self, allow_pan):
        if self.tracker.state in ('Manual','Lost'):
            return
        crop, offset = self.visible(self.image, self.origin())
        point = self.tracker.update(crop, offset, self.aim, self.index/self.fps)
        if point is None or not allow_pan:
            return
        # Same framing principles as the camera mount: a quiet centre and bounded travel.
        error = point - self.aim
        length = np.linalg.norm(error)
        if length > 4:
            amount = min(length*(1-math.exp(-10/self.fps)), 360/self.fps)
            self.place(self.aim + error*(amount/length))

    def advance(self, direction=(0,0)):
        if self.ended:
            return
        ok, image = self._read_frame()
        if not ok:
            self.ended = True
            return
        self.previous = self.index, self.image, self.origin(), self.aim.copy()
        manual = any(direction)
        if manual:
            delta = np.asarray(direction, float)
            self.place(self.aim + delta*(200/self.fps/np.linalg.norm(delta)))
        self.image = image
        self.index += 1
        self.jpg = None
        self._track(allow_pan=not manual)

    def state(self):
        t = self.tracker
        return dict(frame=self.index, count=self.count, fps=self.fps, ended=self.ended,
                    aim=self.aim.tolist(), origin=self.origin(), view=VIEW, source=(self.w,self.h),
                    mode=t.state, message=t.message, progress=round(t.progress,2), size=self.size,
                    point=t.point.tolist() if t.point is not None and t.state in ('Following','Acquiring') else None)

    def jpeg(self):
        if self.jpg is None:
            ok, data = cv2.imencode('.jpg', self.image, [cv2.IMWRITE_JPEG_QUALITY,78])
            if not ok:
                raise RuntimeError("Could not encode preview")
            self.jpg = data.tobytes()
        return self.jpg
