"""On-demand ownership of the one physical camera and mount."""
import json
from pathlib import Path
import secrets
import threading
import time

from flask import Blueprint, Response, jsonify, make_response, request, send_from_directory

from live_loop import LiveLoop
from live_trial import LiveTrial, PiRig
from trial import PATCH_SIZES

HERE = Path(__file__).resolve().parent
IDLE_RELEASE = 5.0


class LiveCamera:
    def __init__(self, gains, start_pose, factory=PiRig):
        self.gains, self.start_pose, self.factory = gains, start_pose, factory
        self.guard = threading.Lock()
        self.owner = self.trial = None
        self.loop = self.last_metrics = None
        self.last_request = 0.0
        self.stopping = threading.Event()
        self.watchdog = threading.Thread(target=self._watch, daemon=True)
        self.watchdog.start()

    def _close(self):
        trial = self.trial
        self.trial = self.owner = None
        if trial is not None:
            self.loop.close()
            self.last_metrics = self.loop.metrics
            self.loop = None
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

    def observe(self, image=False):
        with self.guard:
            if image:
                if self.loop is None or self.loop.preview is None:
                    return jsonify(error="No active preview."), 404
                return Response(self.loop.preview, mimetype="image/jpeg", headers={
                    "X-Frame": json.dumps(self.loop.preview_state, separators=(",", ":")),
                    "Cache-Control": "no-store"})
            if self.loop is not None:
                data = self.loop.summary()
            else:
                data = self.last_metrics.summary() if self.last_metrics is not None else {}
            return jsonify(active=self.loop is not None, **data)

    def command(self, data):
        action, token = data.get("action"), data.get("id")
        index = size = None
        direction = (0, 0)
        profile = data.get("profile")
        with self.guard:
            try:
                self._expire()
                if action == "open":
                    if self.trial is not None and token != self.owner:
                        return jsonify(error="Another tab controls the mount. Disconnect it, then connect here."), 409
                    if self.trial is None:
                        rig = self.factory(self.start_pose)
                        try:
                            trial = LiveTrial(rig, self.gains)
                            self.loop = LiveLoop(trial)
                            self.trial = trial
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
                    else:
                        if profile not in (None, "standard", "fast"):
                            return jsonify(error="Choose a listed mount response."), 400
                        direction = data.get("direction", [0, 0])
                        if not isinstance(direction, list) or len(direction) != 2 or any(
                                type(d) is not int or d not in (-1, 0, 1) for d in direction):
                            return jsonify(error="Invalid steering direction."), 400
                elif action != "unlock":
                    return jsonify(error="Unknown camera control."), 400
                preview, state = self.loop.command(action, index, size, direction, data.get("display"), profile)
                self.last_request = time.monotonic()
                return Response(preview, mimetype="image/jpeg", headers={
                    "X-Trial": json.dumps(dict(state, id=self.owner), separators=(",", ":")),
                    "Cache-Control": "no-store"})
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

    @routes.get("/live/diagnostics", defaults={"image": False})
    @routes.get("/live/diagnostics.jpg", defaults={"image": True})
    def diagnostics(image):
        # Use the actual connected socket. The live service can be bound only to
        # its LAN address, in which case the Pi connects to itself at that address.
        sock = request.environ.get("werkzeug.socket")
        if sock is None or sock.getpeername()[0] != sock.getsockname()[0]:
            return "", 403
        response = make_response(camera.observe(image))
        response.headers["Cache-Control"] = "no-store"
        return response

    @routes.post("/live/trial")
    def command():
        if request.headers.get("Origin") not in (None, request.host_url.rstrip("/")):
            return jsonify(error="Open the controls on this server."), 403
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Expected a JSON command."), 400
        return camera.command(data)

    return routes
