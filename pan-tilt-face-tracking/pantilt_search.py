"""Coverage and reacquisition for a stationary pan/tilt camera. Coordinates are servo µs."""
from itertools import cycle
from math import ceil, dist, hypot

# Keep overlap between adjacent views for complete faces and imperfect mount geometry.
LANE_WIDTH = 0.65         # fraction of the cross-sweep field of view
MAX_SCAN_SPEED = 1600     # µs/s, independently of the higher lock-follow speed
BLUR_BUDGET_PX = 5        # pixels of motion during one exposure in the detection image
SHARP_PASS_BLUR_PX = 3    # a missed lap with this much blur warrants stationary checks
SEARCH_DET_HZ = 20
VIEW_PER_DETECTION = 0.17 # maximum fraction of a view between detections on a moving pass
STEP_ENTER_US, STEP_LEAVE_US = 10500, 8500
VIEW_SPACING = 0.60       # maximum step between stationary views, per axis
SETTLED_ERROR_PX = 4      # predicted residual camera motion, in detection-image pixels
MAX_VIEW_WAIT_S = 0.6     # recover if full-frame detection timestamps stop arriving
VERIFY_PAUSE_S = 0.55     # covers a cold recognition job on the Pi
VERIFY_PAUSE_INTERVAL_S = 1.5
RECENT_VIEW_S = 4.0


def _lane_loop(cross, along, cross_field, along_field):
    """A closed route. The edge-to-edge return pass covers the ends of the interior lanes."""
    left, right = cross
    bottom, top = along
    pairs = max(1, ceil((right - left) / (2 * LANE_WIDTH * cross_field)))
    pitch = (right - left) / (2 * pairs)
    lanes = [left + (i + 0.5) * pitch for i in range(2 * pairs)]
    inset = min(0.16 * along_field, (top - bottom) / 4)
    # The outer lanes see the edges throughout their stroke and visit the actual corners.
    route = [(left, bottom), (lanes[0], bottom + inset), (lanes[0], top - inset),
             (left, top), (right, top), (lanes[-1], top - inset),
             (lanes[-1], bottom + inset), (right, bottom)]
    # The long pass across the top already sees this band. Fold each interior pair
    # back just inside it, so the last segment rejoins the start at the bottom.
    for i in range(len(lanes) - 2, 0, -2):
        # Reach into the gap between their bottom ends. At higher speeds the physical
        # mount rounds these turns and otherwise skims past a face at the bottom centre.
        reach = pitch / 4
        route.extend([(lanes[i] - reach, bottom), (lanes[i], bottom + inset),
                      (lanes[i], top - 2 * inset), (lanes[i - 1], top - 2 * inset),
                      (lanes[i - 1], bottom + inset), (lanes[i - 1] + reach, bottom)])
    return route


def coverage_route(pan_range, tilt_range, field):
    """Choose the shorter of two full-coverage routes for this camera and mount."""
    vertical = _lane_loop(pan_range, tilt_range, field[0], field[1])
    horizontal = [(p, t) for t, p in _lane_loop(tilt_range, pan_range, field[1], field[0])]
    return min((vertical, horizontal),
               key=lambda route: sum(dist(a, b) for a, b in zip(route, route[1:] + route[:1])))


def _join_route(route, origin, heading):
    """Enter at the closest point on any leg, taking the direction closest to the heading."""
    best_distance = float("inf")
    for i, (start, end) in enumerate(zip(route, route[1:] + route[:1])):
        dx, dy = end[0] - start[0], end[1] - start[1]
        fraction = ((origin[0] - start[0]) * dx + (origin[1] - start[1]) * dy) / (dx * dx + dy * dy)
        fraction = max(0.0, min(1.0, fraction))
        point = (start[0] + fraction * dx, start[1] + fraction * dy)
        distance = dist(origin, point)
        if distance < best_distance:
            best_distance = distance
            entry, leg = point, i
    yield entry
    a, b = route[leg], route[(leg + 1) % len(route)]
    if (b[0] - a[0]) * heading[0] + (b[1] - a[1]) * heading[1] < 0:
        yield from cycle(route[leg::-1] + route[:leg:-1])
    else:
        yield from cycle(route[leg + 1:] + route[:leg + 1])


def exit_hint(image_error, velocity, image_size, field, velocity_gate):
    """One nearby look in the last observed exit direction, including vertical exits."""
    # Image offsets point opposite to the movement of the scene as pulse width increases.
    heading = [-error / size if abs(error) >= size / 4 else 0.0
               for error, size in zip(image_error, image_size)]
    if not any(heading):
        heading = [v / span if abs(v) > velocity_gate else 0.0 for v, span in zip(velocity, field)]
    scale = max(map(abs, heading))
    if scale == 0:
        return None
    return tuple(0.6 * span * u / scale for span, u in zip(field, heading))


def recent_view_hint(sighting, selected, now, pose, field):
    """One bounded look at a recently recognized view on enabling Follow."""
    if sighting is None:
        return None
    name, seen_at, bearing = sighting
    if name != selected or not 0 <= now - seen_at <= RECENT_VIEW_S:
        return None
    offset = tuple(x - p for x, p in zip(bearing, pose))
    views = max(abs(d) / span for d, span in zip(offset, field))
    if views <= 0.3:      # Already well inside this view; the first full frame checks it.
        return None
    scale = min(1.0, 1.5 / views)
    return tuple(d * scale for d in offset)


class SearchSweep:
    def __init__(self, pan_range, tilt_range, field, detection_size):
        self.bounds = (pan_range, tilt_range)
        self.route = coverage_route(pan_range, tilt_range, field)
        self.field = field
        self.pixels_per_us = tuple(px / span for px, span in zip(detection_size, field))
        self.reset()

    def reset(self):
        self.goals = None
        self.goal = None
        self.pause_until = self.next_pause = 0.0
        self.last_detection = self.view_goal = self.arrived_at = None
        self.detection_period = 1 / SEARCH_DET_HZ
        self.long_exposure = self.sharp_pass = self.lap_had_blur = False
        self.settled_frames = 0

    @property
    def stepped(self):
        return self.long_exposure or self.sharp_pass

    def settled(self, estimated, commanded):
        return hypot(*((p - c) * scale for p, c, scale in
                       zip(estimated, commanded, self.pixels_per_us))) <= SETTLED_ERROR_PX

    def observe_detection(self, sensor_time, estimated_pose):
        """A completed full-frame detection and camera pose at the start of its exposure."""
        if self.last_detection is not None:
            interval = sensor_time - self.last_detection
            if interval <= 0:
                return
            # React to a dropped frame at once and regain speed over subsequent good frames.
            self.detection_period = max(1 / SEARCH_DET_HZ, interval,
                                        0.75 * self.detection_period + 0.25 * interval)
        self.last_detection = sensor_time
        if self.arrived_at is not None and sensor_time >= self.arrived_at:
            self.settled_frames = self.settled_frames + 1 if self.settled(estimated_pose, self.view_goal) else 0

    def _bounded(self, pose):
        return tuple(max(low, min(high, x)) for x, (low, high) in zip(pose, self.bounds))

    def _goals(self, start, hint):
        if hint is not None:
            probe = self._bounded((start[0] + hint[0], start[1] + hint[1]))
            if probe != start:
                yield probe
            start = probe
        # With no observed direction, search toward the interior before a distant edge.
        heading = hint or tuple((lo + hi) / 2 - p for (lo, hi), p in zip(self.bounds, start))
        path = _join_route(self.route, start, heading)
        entry = next(path)
        yield entry
        while True:
            for _ in self.route:
                yield next(path)
            # Complete the entry segment before counting a lap. A match resets this
            # iterator. A missed moving pass can get one full lap of stationary views.
            yield entry
            self.sharp_pass, self.lap_had_blur = self.lap_had_blur, False

    def step(self, pose, dt, now, exposure_us, verifying, hint=None):
        """Next bounded command, or None while capturing or verifying a stationary view."""
        # Hysteresis keeps the scan mode stable as auto-exposure adjusts.
        if not exposure_us or exposure_us <= STEP_LEAVE_US:
            self.long_exposure = False
        elif exposure_us >= STEP_ENTER_US:
            self.long_exposure = True
        if not self.stepped:
            self.view_goal = self.arrived_at = None
        if verifying and now >= self.next_pause:
            self.pause_until = now + VERIFY_PAUSE_S
            self.next_pause = now + VERIFY_PAUSE_INTERVAL_S
        if verifying and now < self.pause_until:
            return None
        if self.arrived_at is not None:
            if self.settled_frames < 2 and now - self.arrived_at < MAX_VIEW_WAIT_S:
                return None
            self.view_goal = self.arrived_at = None

        pos = self._bounded(pose)
        if self.goals is None:
            self.goals = self._goals(pos, hint)
        while self.goal is None or self.goal == pos:
            self.goal = next(self.goals)

        dx, dy = self.goal[0] - pos[0], self.goal[1] - pos[1]
        views = max(abs(dx) / self.field[0], abs(dy) / self.field[1])
        if self.stepped:
            if self.view_goal is None:
                hops = max(1, ceil(views / VIEW_SPACING))
                self.view_goal = self.goal if hops == 1 else (pos[0] + dx / hops, pos[1] + dy / hops)
            dest = self.view_goal
            dx, dy = dest[0] - pos[0], dest[1] - pos[1]
            speed = MAX_SCAN_SPEED
        else:
            dest = self.goal
            speed = 400.0
            if exposure_us and exposure_us > 0:
                distance = hypot(dx, dy)
                pixels = hypot(dx * self.pixels_per_us[0], dy * self.pixels_per_us[1])
                speed = min(MAX_SCAN_SPEED, BLUR_BUDGET_PX * 1e6 * distance / (exposure_us * pixels),
                            VIEW_PER_DETECTION * distance / (self.detection_period * views))
                if speed * exposure_us * pixels / (1e6 * distance) >= SHARP_PASS_BLUR_PX:
                    self.lap_had_blur = True
        length = hypot(dx, dy)
        step = speed * dt
        if step >= length:
            if self.stepped:
                self.arrived_at, self.settled_frames = now, 0
            return dest
        return pos[0] + dx * step / length, pos[1] + dy * step / length
