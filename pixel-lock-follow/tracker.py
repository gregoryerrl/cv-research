"""Appearance matching inside one visible video frame. Positions are in source pixels."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

ACQUIRE_S = 0.30
LOSS_S = 0.24
MAX_VIEWS = 4
VIEW_INTERVAL = 0.20  # minimum time between storing distinct, aligned appearances
ANGLE_STEP = 12  # degrees between neighbouring in-plane rotation hypotheses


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


@lru_cache(maxsize=192)
def rotation_matrix(size, angle):
    middle = (size - 1) / 2
    return cv2.getRotationMatrix2D((middle, middle), angle, 1.0)


def rotate_patch(image, angle):
    if angle % 360 == 0:
        return image
    size = image.shape[0]
    return cv2.warpAffine(
        image, rotation_matrix(size, angle % 360), (size, size), borderMode=cv2.BORDER_REFLECT_101
    )


def correlate(image, template):
    # A flat template has undefined normalized correlation. It can still match by colour.
    if cv2.meanStdDev(template)[1][0, 0] < 3:
        h, w = image.shape
        return np.zeros((h - template.shape[0] + 1, w - template.shape[1] + 1), np.float32)
    return cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)


@dataclass
class Observation:
    point: np.ndarray
    patch: np.ndarray
    angle: int
    learn: bool


def isolated_outline(probs, center, size, reference_area=None):
    """Look for one compact, same-palette object around the selected point."""
    smooth = max(3, size // 6) | 1
    mask = (cv2.blur(probs, (smooth, smooth)) > 0.51).astype(np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (smooth, smooth))
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    h, w = probs.shape
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + bw == w or y + bh == h:
            continue
        if min(bw, bh) < 0.55 * size or max(bw, bh) > 1.95 * size:
            continue
        area = cv2.contourArea(contour)
        if area < 0.40 * bw * bh:
            continue
        if reference_area is not None and not 0.55 * reference_area <= area <= 2.1 * reference_area:
            continue
        mid = np.array([x + (bw - 1) / 2, y + (bh - 1) / 2])
        if np.linalg.norm(mid - center) < (0.85 if reference_area else 0.22) * size:
            found.append((mid, area))
    return found[0] if len(found) == 1 else None


class PixelLock:
    def __init__(self):
        self.views = deque(maxlen=MAX_VIEWS)
        self.seed = self.appearance = None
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
        if x - r < 0 or y - r < 0 or x + r > w or y + r > h:
            self.__init__()
            self.message = "Place the selection fully inside the video."
            return False
        patch = frame[y - r : y + r, x - r : x + r]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        bins = color_bins(frame[max(0, y - size) : min(h, y + size), max(0, x - size) : min(w, x + size)])
        mask = np.ones(bins.shape, bool)
        px, py = x - max(0, x - size), y - max(0, y - size)
        mask[py - r : py + r, px - r : px + r] = False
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
        self.views.clear()
        self.border = int(np.ceil(size * 0.15))
        self.angle = 0
        self.last_view_check = stamp
        self.trusted_frames = 0
        self.seed_palette = self.palette = target
        self.background = surround
        self.lut = self.outline_lut = lut
        self.last_palette_update = stamp
        # On a neutral surround, new chromatic pixels touching the object can
        # delineate a previously unseen side before it fills the selection.
        self.color_boundary = target[:120].sum() > 0.5 and surround[:120].sum() < 0.3
        if self.color_boundary:
            self._set_palette(target)
        # A patch with distinctive colours can turn or deform substantially.
        # Keep some texture weight even there to discriminate nearby lookalikes.
        self.color_weight = min(0.78, max(0.0, (strength - 0.055) * 3.5))
        self.outline = None
        if self.color_weight > 0.05:
            left, top = max(0, x - size * 2), max(0, y - size * 2)
            support = self.outline_lut[color_bins(frame[top : y + size * 2, left : x + size * 2])]
            center = np.array([x - left, y - top])
            detected = isolated_outline(support, center, size)
            if detected is not None:
                mid, area = detected
                self.outline = (center - mid, area)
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
        predicted = self.point + self.velocity * min(stamp - self.last_seen, 0.12) - origin
        radius = round(n * (1.35 if self.state == "Holding" else 0.95))
        x, y = np.rint(predicted).astype(int)
        x0, y0 = max(0, x - radius - n // 2), max(0, y - radius - n // 2)
        window = frame[y0 : max(0, y + radius + n // 2), x0 : max(0, x + radius + n // 2)]
        if min(window.shape[:2]) < n:
            return None
        gray = cv2.cvtColor(window, cv2.COLOR_BGR2GRAY)
        location = predicted - (x0, y0)
        result = outline = None
        color = 0.0
        if self.color_weight > 0:
            bins = color_bins(window)
            if self.outline is not None:
                offset, area = self.outline
                shape = isolated_outline(self.outline_lut[bins], location - offset, n, area)
                if shape is not None:
                    outline = shape[0] + offset
                    result = self._body_match(gray, bins, outline, n)
            if result is None:
                inset = max(1, n // 8)
                k = n - 2 * inset
                probs = self.lut[bins[inset:-inset, inset:-inset]]
                sums = cv2.integral(probs, sdepth=cv2.CV_32F)
                color = (sums[k:, k:] - sums[:-k, k:] - sums[k:, :-k] + sums[:-k, :-k]) / (k * k)
        if result is None:
            result = self._search_angles(gray, color, location, radius, outline)
        if result is None:
            return None
        bx, by, angle, learn = result
        point = origin + (x0 + bx + n / 2, y0 + by + n / 2)
        return Observation(point, gray[by : by + n, bx : bx + n], angle, learn)

    def _search_angles(self, gray, color, location, radius, outline):
        """Check the last angle first, extending the search only on weak or competing peaks."""
        n, weight = self.size, self.color_weight
        # An inscribed square stays inside the selected pixels at every angle.
        border = self.border
        core = gray[border:-border, border:-border]
        h, w = gray.shape
        cy, cx = np.ogrid[: h - n + 1, : w - n + 1]
        dx = (cx + n / 2 - location[0]).astype(np.float32)
        dy = (cy + n / 2 - location[1]).astype(np.float32)
        penalty = np.minimum(np.hypot(dx, dy) / radius, 2.0) * 0.12
        hypotheses = []

        def score(angle, references):
            angle %= 360
            use_full = angle == 0 and self.outline is None and weight < 0.35

            def response(template):
                if use_full:
                    return correlate(gray, template)
                return correlate(core, rotate_patch(template, angle)[border:-border, border:-border])

            current = response(self.appearance)
            ref = response(references[0])
            for view in references[1:]:
                cv2.max(ref, response(view), ref)
            texture = np.maximum(0.75 * current + 0.25 * ref, np.maximum(0.91 * current, 0.96 * ref))
            votes = (1 - weight) * texture + weight * color
            if weight > 0:
                votes = np.maximum(votes, 0.87 * texture)
            hypotheses.append((angle, votes - penalty, texture))

        def strongest():
            scores = hypotheses[0][1].copy()
            for _, other, _ in hypotheses[1:]:
                cv2.max(scores, other, scores)
            _, best, _, (bx, by) = cv2.minMaxLoc(scores)
            separate = (cx - bx) ** 2 + (cy - by) ** 2 >= (n * 0.85) ** 2
            margin = best - scores[separate].max(initial=-1.0)
            angle, _, texture = max(hypotheses, key=lambda v: v[1][by, bx])
            return bx, by, angle, float(texture[by, bx]), best, margin

        references = [self.seed]
        score(self.angle, references)
        bx, by, angle, texture, best, margin = strongest()
        compact = outline is not None and np.linalg.norm(outline - [bx + n / 2, by + n / 2]) <= n * 0.5
        if not (compact and texture >= 0.72 and margin >= 0.08) and (texture < 0.83 or margin < 0.09):
            for turn in (-ANGLE_STEP, ANGLE_STEP):
                score(self.angle + turn, references)
            bx, by, angle, texture, best, margin = strongest()
            if texture < 0.72 or margin < 0.07:
                for turn in (-2 * ANGLE_STEP, 2 * ANGLE_STEP):
                    score(self.angle + turn, references)
                if self.views:
                    score(self.angle, list(self.views))
                bx, by, angle, texture, best, margin = strongest()

        color_at = float(color[by, bx]) if weight > 0 else 0.0
        compact = (
            outline is not None
            and np.linalg.norm(outline - [bx + n / 2, by + n / 2]) <= n * 0.6
            and texture >= 0.42
            and color_at >= max(0.46, self.initial_color * 0.67)
        )
        if best < 0.50 or margin < (0.025 if compact else 0.045):
            return None
        if weight > 0.4 and color_at < max(0.39, self.initial_color * 0.56) and texture < 0.85:
            return None
        if weight < 0.35 and texture < 0.55:
            return None
        if compact:
            # Markings travel across a turning object. Use the independently observed
            # silhouette to keep the selected location on the body as new sides appear.
            shift = outline - [bx + n / 2, by + n / 2]
            if np.linalg.norm(shift) > n * 0.08:
                bx, by = np.clip(np.rint([bx, by] + shift), [0, 0], [w - n, h - n]).astype(int)
        learn = (
            margin >= 0.085
            and best >= 0.61
            and (texture >= 0.65 or (weight > 0.4 and color_at >= 0.65 and texture >= 0.38))
        )
        learn = learn or (compact and best >= 0.55 and texture >= 0.54 and margin >= 0.045)
        return bx, by, angle, learn

    def _body_match(self, gray, bins, outline, n):
        # Check the appearance in a small window on the independently located body.
        bx, by = np.rint(outline - n / 2).astype(int)
        rows, cols = gray.shape
        if bx < 0 or by < 0 or bx + n > cols or by + n > rows:
            return None
        border = self.border
        fg = bins[by + border : by + n - border, bx + border : bx + n - border]
        agreement = np.sqrt(self.palette * histogram(fg)).sum()
        if agreement < 0.82:
            return None
        pad = max(3, n // 4)
        left, top = max(0, bx - pad), max(0, by - pad)
        right, bottom = min(cols, bx + n + pad), min(rows, by + n + pad)
        core = gray[top + border : bottom - border, left + border : right - border]

        def align(angle):
            tmpl = rotate_patch(self.appearance, angle)[border:-border, border:-border]
            _, value, _, xy = cv2.minMaxLoc(correlate(core, tmpl))
            return value, angle % 360, np.array(xy) + [left, top]

        fit = align(self.angle)
        if fit[0] < 0.79:
            fit = max(
                (fit, align(self.angle - ANGLE_STEP), align(self.angle + ANGLE_STEP)), key=lambda a: a[0]
            )
        score, angle, pos = fit
        if score < 0.69 and not (agreement > 0.89 and score > 0.50):
            return None
        # Preserve the precise texture location when it agrees with the body centre.
        if np.linalg.norm(pos - [bx, by]) > n * 0.08:
            pos = (bx, by)
        return pos[0], pos[1], angle, score >= 0.60 or agreement >= 0.94

    def _set_palette(self, palette):
        self.palette = palette
        self.lut = palette / (palette + self.background + 0.001)
        self.outline_lut = self.lut.copy()
        if self.color_boundary:
            # A new hue touching an already verified object can reveal its turning side.
            # Only use background rarity for grouping; accepting a match still needs appearance.
            rare = 0.77 * np.maximum(0, 1 - self.background[:120] / 0.015)
            self.outline_lut[:120] = np.maximum(self.lut[:120], rare)

    def _learn(self, match, stamp, frame, origin):
        if self.color_boundary and stamp - self.last_palette_update >= 0.08:
            self.last_palette_update = stamp
            x, y = np.rint(match.point - origin).astype(int)
            radius = self.size // 2 - max(1, self.size // 8)
            palette = histogram(color_bins(frame[y - radius : y + radius, x - radius : x + radius]))
            if palette[:120].sum() > 0.35 and np.minimum(palette, self.background).sum() < 0.75:
                self._set_palette(0.08 * self.seed_palette + 0.42 * self.palette + 0.50 * palette)

        canonical = rotate_patch(match.patch, -match.angle)
        # Align to the selected orientation before blending, so a turning marking stays sharp.
        self.appearance = cv2.addWeighted(self.appearance, 0.60, canonical, 0.40, 0)
        if self.trusted_frames < 3 or stamp - self.last_view_check < VIEW_INTERVAL:
            return
        self.last_view_check = stamp
        border = self.border
        core = canonical[border:-border, border:-border]
        agreement = max(
            float(correlate(core, ref[border:-border, border:-border])[0, 0])
            for ref in [self.seed, *self.views]
        )
        if agreement < 0.82 and core.std() >= 6:
            self.views.append(canonical.copy())

    def update(self, frame, origin, aim, stamp):
        """Return a framing point only after a current match and a completed handoff."""
        if self.state in ("Manual", "Lost") or stamp <= self.last_frame:
            return None
        self.last_frame = stamp
        match = self._match(frame, np.asarray(origin), stamp)
        if match is None:
            self.stable_since = None
            self.trusted_frames = 0
            self.progress = 0.0
            self.state = "Holding" if stamp - self.last_seen < LOSS_S else "Lost"
            self.message = (
                "Match uncertain. The view is holding still."
                if self.state == "Holding"
                else "Object lost. Aim at it again and press Lock-follow."
            )
            return None
        point = match.point
        dt = stamp - self.last_seen
        self.velocity = 0.55 * self.velocity + 0.45 * np.clip((point - self.point) / dt, -400, 400)
        self.point, self.last_seen = point, stamp
        self.angle = match.angle
        self.trusted_frames = self.trusted_frames + 1 if match.learn else 0
        if not self.confirmed:
            self.state = "Acquiring"
            self.message = "Keep the crosshair on the object until the lock turns green."
            if np.linalg.norm(point - aim) > max(24, self.size * 0.85):
                self.stable_since = None
                self.progress = 0.0
                return None
            if self.stable_since is None:
                self.stable_since = stamp
            self.progress = min(1.0, (stamp - self.stable_since) / ACQUIRE_S)
            if self.progress < 1:
                return None
            self.confirmed = True
        if self.trusted_frames >= 2:
            self._learn(match, stamp, frame, origin)
        self.state = "Following"
        self.progress = 1.0
        self.message = "Following the selected patch. Steer or unlock to take over."
        return point
