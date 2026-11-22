"""On-demand ownership of the one physical camera and mount."""
import json
from pathlib import Path
import secrets
import threading
import time

from flask import Blueprint, Response, jsonify, request, send_from_directory

from live_trial import LiveTrial, PiRig
from tracker import PixelLock
from trial import PATCH_SIZES

HERE = Path(__file__).resolve().parent
IDLE_RELEASE = 5.0


class LiveCamera:
    def __init__(self, gains, start_pose, factory=PiRig):
        self.gains, self.start_pose, self.factory = gains, start_pose, factory
        self.guard = threading.Lock()
        self.owner = self.trial = None
        self.last_request = 0.0
        self.stopping = threading.Event()
        self.watchdog = threading.Thread(target=self._watch, daemon=True)
        self.watchdog.start()

    def _close(self):
        trial = self.trial
        self.trial = self.owner = None
        if trial is not None:
            self.start_pose = trial.rig.position.tolist()
            trial.rig.close()

    def _expire(self):
        if self.trial is not None and time.monotonic() - self.last_request > IDLE_RELEASE:
            self._close()

    def _watch(self):
        while not self.stopping.wait(0.5):
            with self.guard:
                self._expire()

    def shutdown(self):
        self.stopping.set()
        with self.guard:
            self._close()

    def _packet(self):
        state = dict(self.trial.state(), id=self.owner)
        return Response(self.trial.jpeg(), mimetype="image/jpeg", headers={
            "X-Trial": json.dumps(state, separators=(",", ":")), "Cache-Control": "no-store"})

    def command(self, data):
        action, token = data.get("action"), data.get("id")
        with self.guard:
            try:
                self._expire()
                if action == "open":
                    if self.trial is not None and token != self.owner:
                        return jsonify(error="Another tab controls the mount. Disconnect it, then connect here."), 409
                    if self.trial is None:
                        rig = self.factory(self.start_pose)
                        try:
                            self.trial = LiveTrial(rig, self.gains)
                        except Exception:
                            rig.close()
                            raise
                        self.owner = secrets.token_urlsafe(18)
                elif self.trial is None or token != self.owner:
                    return jsonify(error="Camera disconnected. Press Connect camera."), 410
                elif action == "close":
                    self._close()
                    return Response(status=204)
                elif action in ("step", "lock"):
                    index = data.get("frame")
                    if type(index) is not int or index < 0:
                        return jsonify(error="Expected a displayed frame number."), 400
                    if action == "lock":
                        size = data.get("size")
                        if type(size) is not int or size not in PATCH_SIZES:
                            return jsonify(error="Choose a listed patch size."), 400
                        self.trial.lock(index, size)
                    else:
                        direction = data.get("direction", [0, 0])
                        if not isinstance(direction, list) or len(direction) != 2 or any(
                                type(d) is not int or d not in (-1, 0, 1) for d in direction):
                            return jsonify(error="Invalid steering direction."), 400
                        self.trial.step(index, direction)
                elif action == "unlock":
                    self.trial.tracker = PixelLock()
                else:
                    return jsonify(error="Unknown camera control."), 400
                self.last_request = time.monotonic()
                return self._packet()
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            except Exception as exc:
                self._close()
                print(f"Live hardware error: {exc}", flush=True)
                return jsonify(error="Camera or mount unavailable. Check the connection and reconnect."), 503


def live_routes(camera):
    routes = Blueprint("live", __name__)

    @routes.get("/live")
    def page():
        return send_from_directory(HERE, "live.html")

    @routes.get("/live.js")
    def javascript():
        return send_from_directory(HERE, "live.js")

    @routes.post("/live/trial")
    def command():
        if request.headers.get("Origin") not in (None, request.host_url.rstrip("/")):
            return jsonify(error="Open the controls on this server."), 403
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Expected a JSON command."), 400
        return camera.command(data)

    return routes
