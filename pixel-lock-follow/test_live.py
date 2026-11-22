import json
import time
import unittest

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
        x,y = (CENTER + self.object_offset + (self.position-self.home)*[0.5,0.6]).round().astype(int)
        if not self.hidden:
            image[y-20:y+20,x-20:x+20] = self.patch
        return image, self.stamp, self.position.copy()

    def move(self, target):
        self.position = target.copy()

    def close(self):
        self.closed = True


class LiveTests(unittest.TestCase):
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
        with self.assertRaises(ValueError):
            trial.lock(0,40)
        rig.stamp += MAX_GAP + 0.1
        trial.step(2,(1,0))
        self.assertEqual(trial.tracker.state, "Manual")
        np.testing.assert_array_equal(rig.position, rig.home)

    def test_exclusive_control_disconnect_and_idle_release(self):
        cam = LiveCamera((0.5,0.6),(1500,1100),SimulatedRig)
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
