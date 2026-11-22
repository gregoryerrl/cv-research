"""In-memory timing for the camera, tracker and the controlling browser."""

import math
import time
from collections import Counter, deque, namedtuple

import numpy as np

WINDOW = 10.0
FrameTime = namedtuple("FrameTime", "at sensor ready match decision mode moved error profile capped slew")
PreviewTime = namedtuple("PreviewTime", "at encode size")
BrowserTime = namedtuple("BrowserTime", "at interval fetch draw")


def rate(stamps):
    if len(stamps) > 1 and stamps[-1] > stamps[0]:
        return round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 1)


def percentiles(values):
    values = [v for v in values if v is not None]
    if values:
        median, p95 = np.percentile(values, (50, 95))
        return {"median": round(float(median), 1), "p95": round(float(p95), 1)}


def mount_stats(rows):
    capped = [r.capped for r in rows if r.capped is not None]
    return {
        "command_speed_us_per_s": percentiles(r.slew for r in rows),
        "slew_capped_pct": round(100 * sum(capped) / len(capped), 1) if capped else None,
    }


class LiveMetrics:
    def __init__(self):
        self.started = time.monotonic()
        self.frames = deque(maxlen=512)
        self.lock_frames = deque(maxlen=512)
        self.previews = deque(maxlen=512)
        self.browser = deque(maxlen=512)
        self.transitions = deque(maxlen=20)
        self.last_browser_frame = -1

    def frame(self, trial, ready, done):
        state = trial.tracker
        sensor = trial.frame.stamp
        error = None
        if state.state == "Following" and state.point is not None:
            center = np.array(trial.frame.image.shape[1::-1]) / 2
            error = float(np.linalg.norm(state.point - trial.frame.origin - center))
        row = FrameTime(
            done,
            sensor,
            (ready - sensor) * 1000,
            trial.match_ms,
            (done - sensor) * 1000,
            state.state,
            trial.moved,
            error,
            trial.profile,
            trial.rate_capped,
            trial.slew_us_s,
        )
        self.frames.append(row)
        if trial.match_ms is not None:
            self.lock_frames.append(row)
        if not self.transitions or self.transitions[-1]["mode"] != state.state:
            self.transitions.append({"second": round(done - self.started, 2), "mode": state.state})

    def preview(self, elapsed, size):
        self.previews.append(PreviewTime(time.monotonic(), elapsed * 1000, size))

    def rendered(self, report, sent):
        if not isinstance(report, dict):
            return
        index = report.get("frame")
        if type(index) is not int or index <= self.last_browser_frame or index not in sent:
            return
        values = [report.get(k) for k in ("interval", "fetch", "draw")]
        if not all(type(v) in (int, float) and 0 <= v <= 30000 and math.isfinite(v) for v in values):
            return
        self.last_browser_frame = index
        self.browser.append(BrowserTime(time.monotonic(), *values))

    def summary(self):
        now = time.monotonic()
        end = self.frames[-1].at if self.frames else now
        since = end - WINDOW
        frames = [r for r in self.frames if r.at >= since]
        previews = [r for r in self.previews if r.at >= since]
        browser = [r for r in self.browser if r.at >= since]
        intervals = [r.interval for r in browser if r.interval > 0]
        lock = self.lock_frames
        return {
            "frames": len(frames),
            "last_sample_age_s": round(now - end, 1) if frames else None,
            "camera_fps": rate([r.sensor for r in frames]),
            "mount_profile": frames[-1].profile if frames else None,
            "preview_send_fps": rate([r.at for r in previews]),
            "browser_fps": round(1000 * len(intervals) / sum(intervals), 1) if intervals else None,
            "modes": dict(Counter(r.mode for r in frames)),
            "transitions": list(self.transitions),
            "commands": sum(r.moved for r in frames),
            "framing_error_px": percentiles(r.error for r in frames),
            **mount_stats(frames),
            "capture_age_ms": percentiles(r.ready for r in frames),
            "match_ms": percentiles(r.match for r in frames),
            "decision_age_ms": percentiles(r.decision for r in frames if r.match is not None),
            "encode_ms": percentiles(r.encode for r in previews),
            "preview_kib": percentiles(r.size / 1024 for r in previews),
            "browser_fetch_ms": percentiles(r.fetch for r in browser),
            "browser_draw_ms": percentiles(r.draw for r in browser),
            "last_lock": {
                "frames": len(lock),
                "modes": dict(Counter(r.mode for r in lock)),
                "last_mode": lock[-1].mode,
                "sample_age_s": round(now - lock[-1].at, 1),
                "match_ms": percentiles(r.match for r in lock),
                "decision_age_ms": percentiles(r.decision for r in lock),
                "framing_error_px": percentiles(r.error for r in lock),
                **mount_stats(lock),
            }
            if lock
            else None,
        }
