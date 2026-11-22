import json
import time
import unittest
from unittest.mock import Mock, patch

import cv2
from flask import Flask
import numpy as np

from live_server import IDLE_RELEASE, LiveCamera, live_routes
from live_trial import CENTER, LiveTrial, MAX_GAP


class SimulatedRig:
    """An asymmetric textured object on a scene that shifts when the camera turns."""
    rotated = True
    limits = np.array([[400, 400], [2000, 1800]])
    manual_limits = (400, 19999)
    catchup_speed = 3000

    def __init__(self, start=(1500, 1100)):
        self.home = np.array(start, float)
        self.position = self.home.copy()
        self.stamp = time.monotonic()
        self.object_offset = np.zeros(2)
        self.hidden = self.closed = False
        self.patch = np.random.default_rng(22).integers(0, 255, (40,40,3), dtype=np.uint8)

    def read(self):
        self.stamp += 1/24
        image = np.full((360,640,3), 67, dtype=np.uint8)
        pose = self.exposure_position()
        x,y = (CENTER + self.object_offset + (pose-self.home)*[0.5,0.6]).round().astype(int)
        if not self.hidden:
            image[y-20:y+20,x-20:x+20] = self.patch
        return image, self.stamp, pose

    def exposure_position(self):
        return self.position.copy()

    def move(self, target):
        self.position = target.copy()

    def close(self):
        self.closed = True


class PacedRig(SimulatedRig):
    def read(self):
        time.sleep(max(0, self.stamp + 1/24 - time.monotonic()))
        return super().read()


class DelayedRig(SimulatedRig):
    """Model the stand's roughly one-frame dead time and 40 ms time constant."""
    def __init__(self):
        super().__init__()
        self.actual = self.position.copy()
        self.previous_command = self.position.copy()

    def exposure_position(self):
        self.actual += (1-np.exp(-1/(24*.040))) * (self.previous_command-self.actual)
        self.previous_command = self.position.copy()
        return self.actual.copy()


class LiveTests(unittest.TestCase):
    def test_fast_mount_recenters_a_moving_patch_with_servo_lag(self):
        errors = {}
        for profile in ("standard","fast"):
            rig = DelayedRig()
            trial = LiveTrial(rig, (0.5,0.6))
            trial.profile = profile
            trial.lock(0,40)
            samples = []
            for i in range(1,151):
                seconds = max(0,i-15)/24
                rig.object_offset[:] = [88*np.sin(2*np.pi*.85*seconds), 45*np.sin(2*np.pi*.65*seconds)]
                trial.step(trial.frame.index,(0,0))
                if i >= 15:
                    self.assertEqual(trial.tracker.state, "Following")
                    samples.append(np.linalg.norm(rig.object_offset + (rig.actual-rig.home)*[.5,.6]))
                else:
                    np.testing.assert_array_equal(rig.position, rig.home)
            errors[profile] = np.percentile(samples,[50,95])
        self.assertTrue(np.all(errors["fast"] < 0.8*errors["standard"]))

    def test_acquisition_manual_priority_physical_framing_and_loss(self):
        rig = SimulatedRig()
        trial = LiveTrial(rig, (0.5,0.6))
        trial.lock(0,40)
        for _ in range(5):
            trial.step(trial.frame.index,(0,0))
        self.assertEqual(trial.tracker.state, "Acquiring")
        np.testing.assert_array_equal(rig.position, rig.home)
        index = trial.frame.index
        trial.step(index,(0,-1))
        moved = rig.position.copy()
        self.assertGreater(moved[1], rig.home[1])
        trial.step(index,(0,-1))
        np.testing.assert_array_equal(rig.position, moved)
        for _ in range(10):
            trial.step(trial.frame.index,(0,0))
        for _ in range(50):
            rig.object_offset[0] += 2
            trial.step(trial.frame.index,(0,0))
        self.assertEqual(trial.tracker.state, "Following")
        self.assertLess(rig.position[0], rig.home[0]-150)
        self.assertLess(np.linalg.norm(np.array(trial.state()["point"])-CENTER), 16)
        self.assertEqual(cv2.imdecode(np.frombuffer(trial.jpeg(),np.uint8),1).shape, (360,640,3))
        before_loss = rig.position.copy()
        rig.hidden = True
        for _ in range(12):
            trial.step(trial.frame.index,(0,0))
            np.testing.assert_array_equal(rig.position, before_loss)
        self.assertEqual(trial.tracker.state, "Lost")

    def test_stale_camera_frames_require_a_fresh_selection(self):
        rig = SimulatedRig()
        trial = LiveTrial(rig, (0.5,0.6))
        trial.step(0,(0,0))
        trial.lock(0,40)
        self.assertEqual(trial.tracker.state, "Acquiring")
        trial.step(1,(0,0))
        trial.lock(0,40)
        self.assertEqual(trial.tracker.last_frame, trial.frame.stamp)
        with patch("live_trial.time.monotonic", return_value=rig.stamp+MAX_GAP+0.01):
            with self.assertRaises(ValueError):
                trial.lock(0,40)
        rig.stamp += MAX_GAP + 0.1
        trial.step(2,(1,0))
        self.assertEqual(trial.tracker.state, "Manual")
        np.testing.assert_array_equal(rig.position, rig.home)
        with self.assertRaises(ValueError):
            trial.lock(0,40)

    def test_exclusive_control_disconnect_and_idle_release(self):
        cam = LiveCamera((0.5,0.6),(1500,1100),PacedRig)
        self.addCleanup(cam.shutdown)
        app = Flask(__name__)
        app.register_blueprint(live_routes(cam))
        client = app.test_client()
        def post(action, **fields):
            return client.post('/live/trial',json=dict(action=action,**fields))
        first = post('open')
        token = json.loads(first.headers['X-Trial'])['id']
        rig = cam.trial.rig
        self.assertEqual(post('open').status_code, 409)
        self.assertEqual(post('step',id='wrong',frame=0).status_code, 410)
        self.assertEqual(post('step',id=token,frame=0,direction=[2,0]).status_code, 400)
        self.assertEqual(client.post('/live/trial', json={'action':'close','id':token},
                         headers={'Origin':'http://elsewhere.invalid'}).status_code, 403)
        cam.last_request -= IDLE_RELEASE+1
        self.assertEqual(post('step',id=token,frame=0).status_code, 410)
        self.assertTrue(rig.closed)
        second = post('open')
        new_token = json.loads(second.headers['X-Trial'])['id']
        self.assertNotEqual(token,new_token)
        new_rig = cam.trial.rig
        self.assertEqual(post('close',id=new_token).status_code, 204)
        self.assertTrue(new_rig.closed)

    def test_slow_preview_keeps_camera_cadence_and_observation_has_no_control(self):
        cam = LiveCamera((0.5,0.6), (1500,1100), PacedRig)
        self.addCleanup(cam.shutdown)
        app = Flask(__name__)
        app.register_blueprint(live_routes(cam))
        client = app.test_client()
        def command(action, **fields):
            result = client.post("/live/trial", json=dict(action=action, **fields))
            self.assertEqual(result.status_code, 200)
            return json.loads(result.headers["X-Trial"])
        def observe(path, local=True):
            sock = Mock()
            sock.getsockname.return_value = ("192.0.2.1",8001)
            sock.getpeername.return_value = ("192.0.2.1" if local else "192.0.2.2",5000)
            return client.get("/live/diagnostics"+path, environ_overrides={"werkzeug.socket":sock})

        self.assertEqual(observe("").get_json(), {"active":False})
        self.assertEqual(observe(".jpg").status_code, 404)
        state = command("open")
        token, first = state["id"], state["frame"]
        state = command("lock", id=token, frame=first, size=40)
        for _ in range(6):
            time.sleep(.09)
            state = command("step", id=token, frame=state["frame"], profile="standard",
                            display=dict(frame=state["frame"], interval=95, fetch=12, draw=3))
        self.assertEqual(state["mode"], "Following")
        self.assertEqual(state["profile"], "standard")
        self.assertGreaterEqual(state["frame"]-first, 11)
        self.assertEqual(observe("", local=False).status_code, 403)
        last_request = cam.last_request
        stats = observe("").get_json()
        self.assertGreater(stats["camera_fps"], 23)
        self.assertLess(stats["browser_fps"], 12)
        self.assertGreater(stats["last_lock"]["modes"]["Following"], 0)
        snapshot = observe(".jpg")
        self.assertEqual(snapshot.mimetype, "image/jpeg")
        self.assertNotIn("id", json.loads(snapshot.headers["X-Frame"]))
        self.assertEqual(cam.last_request, last_request)

        command("step", id=token, frame=state["frame"], direction=[1,0])
        time.sleep(MAX_GAP + .10)
        with cam.loop.changed:
            self.assertEqual(cam.trial.tracker.state, "Manual")
            pose = cam.trial.rig.position.copy()
        command("step", id=token, frame=state["frame"], direction=[1,0])
        time.sleep(.10)
        np.testing.assert_array_equal(cam.trial.rig.position, pose)
        self.assertEqual(client.post("/live/trial", json=dict(action="close", id=token)).status_code, 204)
        self.assertEqual(observe(".jpg").status_code, 404)
        self.assertFalse(observe("").get_json()["active"])
