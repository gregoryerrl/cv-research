"""Appearance matching inside one visible video frame. Positions are in source pixels."""
import cv2
import numpy as np

ACQUIRE_S = 0.30
LOSS_S = 0.24


def color_bins(image):
    """Coarse HSV bins. Neutral colours use brightness rather than an unstable hue."""
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    hue = ((h.astype(np.int32) + 3) % 180) // 6
    return np.where(s < 38, 120 + v // 32, hue * 4 + s // 64)


def histogram(bins):
    counts = np.bincount(bins.ravel(), minlength=128).astype(np.float32)
    # Share chromatic evidence with the neighbouring hue bins, including red at the wrap.
    chroma = counts[:120].reshape(30, 4)
    chroma[:] = 0.6 * chroma + 0.2 * (np.roll(chroma, 1, axis=0) + np.roll(chroma, -1, axis=0))
    return counts / max(1, counts.sum())


class PixelLock:
    def __init__(self):
        self.state = "Manual"
        self.point = None
        self.size = 40
        self.message = "Place the crosshair on a distinctive part of the object."
        self.progress = 0.0

    def start(self, frame, origin, point, size, stamp):
        """Seed from the operator's displayed crop. Nothing is learned outside it."""
        x, y = (round(a - b) for a, b in zip(point, origin))
        r = size // 2
        h, w = frame.shape[:2]
        if x-r < 0 or y-r < 0 or x+r > w or y+r > h:
            self.__init__()
            self.message = "Place the selection fully inside the video."
            return False
        patch = frame[y-r:y+r, x-r:x+r]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        bins = color_bins(frame[max(0,y-size):min(h,y+size), max(0,x-size):min(w,x+size)])
        mask = np.ones(bins.shape, bool)
        px, py = x - max(0,x-size), y - max(0,y-size)
        mask[py-r:py+r,px-r:px+r] = False
        fg = color_bins(patch)
        inner = max(1, r // 4)
        target = histogram(fg[inner:-inner, inner:-inner])
        surround = histogram(bins[mask])
        lut = target / (target + surround + 0.001)
        strength = float(lut[fg].mean() - lut[bins[mask]].mean()) if mask.any() else 0.0
        if gray.std() < 6 and strength < 0.28:
            self.__init__()
            self.message = "Too little detail here. Try an edge, marking, or contrasting colour."
            return False
        self.seed = gray
        self.appearance = gray.copy()
        self.lut = lut
        # A patch with distinctive colours can turn or deform substantially.
        # Keep some texture weight even there to discriminate nearby lookalikes.
        self.color_weight = min(0.78, max(0., (strength - 0.055) * 3.5))
        self.initial_color = float(lut[fg[inner:-inner, inner:-inner]].mean())
        self.point = np.array(point, dtype=float)
        self.velocity = np.zeros(2)
        self.last_seen = self.last_frame = stamp
        self.stable_since = None
        self.confirmed = False
        self.progress = 0.0
        self.size = size
        self.state = "Acquiring"
        self.message = "Keep the crosshair on the object until the lock turns green."
        return True

    def _match(self, frame, origin, stamp):
        n = self.size
        predicted = self.point + self.velocity * min(stamp-self.last_seen, 0.12) - origin
        radius = round(n * (1.35 if self.state == "Holding" else 0.95))
        x, y = np.rint(predicted).astype(int)
        x0, y0 = max(0, x-radius-n//2), max(0, y-radius-n//2)
        window = frame[y0:max(0,y+radius+n//2), x0:max(0,x+radius+n//2)]
        if min(window.shape[:2]) < n:
            return None
        gray = cv2.cvtColor(window, cv2.COLOR_BGR2GRAY)
        # Normalized correlation of a constant template is undefined. A uniformly
        # coloured selection can still match through the foreground colour model.
        moving = cv2.matchTemplate(gray, self.appearance, cv2.TM_CCOEFF_NORMED)
        anchor = cv2.matchTemplate(gray, self.seed, cv2.TM_CCOEFF_NORMED)
        if self.appearance.std() < 3:
            moving.fill(0)
        if self.seed.std() < 3:
            anchor.fill(0)
        texture = 0.72 * moving + 0.28 * anchor
        weight = self.color_weight
        # Integral sums compare colour support in the interior of every candidate window.
        inset = max(1, n // 8)
        k = n - 2*inset
        probs = self.lut[color_bins(window)]
        sums = cv2.integral(probs[inset:probs.shape[0]-inset, inset:probs.shape[1]-inset])
        color = (sums[k:,k:] - sums[:-k,k:] - sums[k:,:-k] + sums[:-k,:-k]) / (k*k)
        scores = weight * color + (1-weight) * texture
        cy, cx = np.ogrid[:scores.shape[0], :scores.shape[1]]
        distance = np.hypot(cx + x0 + n/2 - predicted[0], cy + y0 + n/2 - predicted[1])
        scores -= 0.12 * np.minimum(distance / radius, 2)
        _, best, _, (bx, by) = cv2.minMaxLoc(scores)
        # An equally convincing *separate* patch is ambiguous. Neighbouring offsets
        # of the same object naturally produce similar scores.
        other = (cx-bx)**2 + (cy-by)**2 >= (n*0.85)**2
        if best < 0.50 or (other.any() and best - scores[other].max() < 0.045):
            return None
        if weight > 0.4 and color[by,bx] < max(0.39, self.initial_color*0.56):
            return None
        if weight < 0.35 and anchor[by,bx] < 0.35:
            return None
        point = np.asarray(origin) + (x0+bx+n/2, y0+by+n/2)
        return point, gray[by:by+n, bx:bx+n]

    def update(self, frame, origin, aim, stamp):
        """Return a framing point only after a current match and a completed handoff."""
        if self.state in ("Manual", "Lost") or stamp <= self.last_frame:
            return None
        self.last_frame = stamp
        match = self._match(frame, np.asarray(origin), stamp)
        if match is None:
            self.stable_since = None
            self.progress = 0.0
            self.state = "Holding" if stamp - self.last_seen < LOSS_S else "Lost"
            self.message = ("Match uncertain. The view is holding still." if self.state == "Holding"
                            else "Object lost. Aim at it again and press Lock-follow.")
            return None
        point, patch = match
        dt = stamp - self.last_seen
        self.velocity = 0.55*self.velocity + 0.45*np.clip((point-self.point)/dt, -400, 400)
        self.point, self.last_seen = point, stamp
        self.appearance = cv2.addWeighted(self.appearance, 0.85, patch, 0.15, 0)
        if not self.confirmed:
            self.state = "Acquiring"
            self.message = "Keep the crosshair on the object until the lock turns green."
            if np.linalg.norm(point-aim) > max(24, self.size*0.85):
                self.stable_since = None
                self.progress = 0.0
                return None
            if self.stable_since is None:
                self.stable_since = stamp
            self.progress = min(1., (stamp-self.stable_since)/ACQUIRE_S)
            if self.progress < 1:
                return None
            self.confirmed = True
        self.state = "Following"
        self.progress = 1.0
        self.message = "Following the selected patch. Steer or unlock to take over."
        return point
