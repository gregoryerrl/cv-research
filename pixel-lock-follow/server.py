"""Serve isolated, frame-by-frame video trials. All image processing runs on the Pi."""
import argparse
import json
import math
import secrets
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory

from tracker import PixelLock
from trial import CLIPS, PATCH_SIZES, Trial

HERE = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 2048
sessions = {}
# Limit the number of decoders and serialize access to a session's native OpenCV state.
access = threading.Lock()
TTL = 600


def packet(token, trial):
    state = trial.state()
    state["id"] = token
    return Response(trial.jpeg(), mimetype="image/jpeg",
                    headers={"X-Trial": json.dumps(state, separators=(",",":")), "Cache-Control":"no-store"})


@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.get("/app.js")
def javascript():
    return send_from_directory(HERE, "app.js")


@app.get("/style.css")
def stylesheet():
    return send_from_directory(HERE, "style.css")


@app.get("/clips")
def clip_names():
    titles = {"duck":"Walking duck · Yvoire", "puck":"Crossing puck · Occlusion test"}
    response = jsonify([{"id":key, "title":titles.get(key,path.stem)} for key,path in CLIPS.items()])
    if "live" in app.blueprints:
        response.headers["X-Live-Camera"] = "1"
    return response


@app.post("/trial")
def control():
    if request.headers.get("Origin") not in (None, request.host_url.rstrip("/")):
        return jsonify(error="Open the controls on this server."), 403
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON command."), 400
    action = data.get("action")
    token = data.get("id")
    if token is not None and not isinstance(token, str):
        return jsonify(error="Invalid session."), 400
    with access:
        now = time.monotonic()
        for key, (seen, trial) in list(sessions.items()):
            if now - seen > TTL:
                sessions.pop(key)
                trial.close()
        if action == "open":
            clip = data.get("clip")
            if not isinstance(clip, str) or clip not in CLIPS:
                return jsonify(error="Choose a listed clip."), 400
            if token in sessions:
                sessions.pop(token)[1].close()
            if len(sessions) >= 6:
                return jsonify(error="All replay slots are in use."), 503
            trial = Trial(CLIPS[clip])
            token = secrets.token_urlsafe(18)
            sessions[token] = now, trial
            return packet(token, trial)
        if token not in sessions:
            return jsonify(error="Replay expired. Press Replay to start again."), 410
        trial = sessions[token][1]
        sessions[token] = now, trial
        if action == "close":
            sessions.pop(token)[1].close()
            return Response(status=204)
        try:
            if action == "step":
                if type(data.get("frame")) is not int:
                    raise ValueError("Missing frame number.")
                if data["frame"] == trial.index:
                    direction = data.get("direction", [0,0])
                    if not isinstance(direction, list) or len(direction)!=2 or any(
                            type(d) is not int or d not in (-1,0,1) for d in direction):
                        raise ValueError("Invalid direction.")
                    trial.advance(direction)
            elif action == "aim":
                point = data.get("point")
                if not isinstance(point, list) or len(point)!=2 or any(
                        type(x) not in (int,float) or abs(x)>100000 or not math.isfinite(x) for x in point):
                    raise ValueError("Invalid video position.")
                trial.place(point)
            elif action == "lock":
                size = data.get("size")
                if type(size) is not int or size not in PATCH_SIZES or type(data.get("frame")) is not int:
                    raise ValueError("Invalid selection.")
                trial.lock(data["frame"], size)
            elif action == "unlock":
                trial.tracker = PixelLock()
            else:
                raise ValueError("Unknown control.")
        except ValueError as error:
            return jsonify(error=str(error)),400
        return packet(token,trial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8001)
    parser.add_argument("--video", type=Path, help="Offer an additional local recording in the clip selector")
    parser.add_argument("--camera", action="store_true", help="Offer the physical camera and mount at /live")
    parser.add_argument("--camera-gains", type=float, nargs=2, default=(1.0, 1.05), metavar=("PAN", "TILT"),
                        help="Signed scene motion in 640×360 pixels per positive servo microsecond")
    parser.add_argument("--start-pose", type=int, nargs=2, default=(1500, 1500), metavar=("PAN", "TILT"),
                        help="Initial pan and tilt pulses in microseconds when opening the live camera")
    args = parser.parse_args()
    if args.video:
        path = args.video.expanduser().resolve()
        if not path.is_file():
            parser.error("--video requires an existing video file")
        CLIPS["local"] = path
    cv2.setNumThreads(2)
    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # avoid a journal entry per video frame
    camera = None
    if args.camera:
        from live_server import LiveCamera, live_routes
        if any(not math.isfinite(gain) or gain == 0 for gain in args.camera_gains):
            parser.error("--camera-gains requires two finite, nonzero values")
        if not (400 <= args.start_pose[0] <= 2000 and 400 <= args.start_pose[1] <= 1800):
            parser.error("--start-pose must be within the mount's automatic travel")
        camera = LiveCamera(args.camera_gains, args.start_pose)
        app.register_blueprint(live_routes(camera))
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        app.run(host=args.bind,port=args.port,threaded=True,debug=False,use_reloader=False)
    finally:
        if camera is not None:
            camera.shutdown()
