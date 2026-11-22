"""Process sensor frames while the controller is present. Deliver previews on demand."""

import time
from threading import Condition, Thread

from live_metrics import LiveMetrics
from live_trial import MAX_GAP
from tracker import PixelLock

MANUAL_LEASE = 0.16


class LiveLoop:
    def __init__(self, trial):
        self.trial = trial
        self.changed = Condition()
        self.stopped = False
        self.failure = None
        self.last_ack = time.monotonic()
        self.last_input = -1
        self.direction = (0, 0)
        self.manual_until = 0.0
        self.sent = {}
        self.preview = None
        self.preview_state = None
        self.metrics = LiveMetrics()
        self.worker = Thread(target=self._run, name="pixel-camera", daemon=True)
        self.worker.start()

    def _run(self):
        trial = self.trial
        try:
            while True:
                with self.changed:
                    if self.stopped:
                        return
                frame = trial.capture(trial.frame.index + 1)
                ready = time.monotonic()
                with self.changed:
                    if self.stopped:
                        return
                    now = time.monotonic()
                    authorized = now - self.last_ack <= MAX_GAP and now - frame.stamp <= MAX_GAP
                    direction = self.direction if now < self.manual_until else (0, 0)
                    trial.advance(frame, direction, authorized=authorized)
                    if frame is trial.frame:
                        self.metrics.frame(trial, ready, time.monotonic())
                    self.changed.notify_all()
        except Exception as exc:  # noqa: BLE001 -- pass any worker failure back to the owning request
            with self.changed:
                self.failure = exc
                self.changed.notify_all()

    def close(self):
        with self.changed:
            self.stopped = True
            self.changed.notify_all()
        # PiRig.read has a camera timeout. Never close a device under an in-flight read.
        self.worker.join()

    def _check(self):
        if self.failure is not None:
            raise RuntimeError(f"Live frame capture failed: {self.failure}") from self.failure

    def command(self, action, index=None, size=None, direction=(0, 0), report=None, profile=None):
        with self.changed:
            self._check()
            self.metrics.rendered(report, self.sent)
            now = time.monotonic()
            if action == "lock":
                if index not in self.sent:
                    raise ValueError(
                        "That frame was not displayed. Select the object on the current frame."
                    )
                self.trial.lock(index, size)
                if self.trial.tracker.state != "Manual":
                    self.metrics.lock_frames.clear()
                self.last_ack = now
            elif action == "unlock":
                self.trial.tracker = PixelLock()
                self.direction = (0, 0)
            elif action == "step":
                if index > self.trial.frame.index:
                    raise ValueError("Expected a displayed frame number.")
                if index > self.last_input and now - self.sent.get(index, -1e9) <= MAX_GAP:
                    self.last_ack = now
                    self.last_input = index
                    self.direction = tuple(direction)
                    self.manual_until = now + MANUAL_LEASE
                    if profile is not None:
                        self.trial.profile = profile
                # A slow viewer gets the newest frame immediately. A fast viewer
                # waits for a genuinely new one, without owning the camera loop.
                self.changed.wait_for(lambda: self.trial.frame.index > index or self.failure, timeout=1.0)
                self._check()
            frame, state = self.trial.frame, self.trial.state()

        # Command requests are serialized by LiveCamera. The sensor can process its
        # next exposure while an immutable frame is encoded for this response.
        if self.preview_state is None or self.preview_state["frame"] != frame.index:
            start = time.perf_counter()
            self.preview = self.trial.jpeg(frame)
            elapsed = time.perf_counter() - start
            with self.changed:
                self.metrics.preview(elapsed, len(self.preview))
                self.sent[frame.index] = frame.stamp
                if len(self.sent) > 32:
                    del self.sent[next(iter(self.sent))]
        self.preview_state = state
        return self.preview, state

    def summary(self):
        with self.changed:
            return self.metrics.summary()
