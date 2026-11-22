import unittest
import cv2
import numpy as np

from tracker import PixelLock
from trial import CLIPS, Trial
from server import app, sessions


class PixelLockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)

    def test_low_detail_selection_fails(self):
        tracker = PixelLock()
        blank = np.full((140,220,3), 80, np.uint8)
        self.assertFalse(tracker.start(blank, (0,0), (100,70), 40, 0))
        self.assertEqual(tracker.state, 'Manual')
        self.assertIsNone(tracker.update(blank,(0,0),(100,70),1))

    def test_gray_textured_patch_tracks_across_a_manually_panned_view(self):
        # The subject and background have the same two intensities. Only their
        # spatial pattern distinguishes the subject. Each update sees the crop only.
        rng = np.random.default_rng(555)
        noise = rng.choice(np.uint8([74,183]), (180,520))
        tile = rng.choice(np.uint8([74,183]), (32,32))

        def view(i, left, hidden=False):
            world = noise.copy()
            x=90+4*i
            if not hidden:
                world[72:104, x-16:x+16]=tile
            return cv2.cvtColor(world[:,left:left+180],cv2.COLOR_GRAY2BGR)

        tracker = PixelLock()
        self.assertTrue(tracker.start(view(0,0),(0,0),(90,88),24,0))
        for _ in range(20):
            tracker.update(view(0,0),(0,0),(90,88),0)
        self.assertEqual(tracker.state,'Acquiring')
        for i in range(1,62):
            left=4*i
            target=np.array([90+4*i,88])
            measured=tracker.update(view(i,left),(left,0),target,i/24)
            if i<8:
                self.assertIsNone(measured)
            if i>=10:
                np.testing.assert_allclose(measured,target,atol=1)
        for i in range(62,70):
            left=4*i
            self.assertIsNone(tracker.update(view(i,left,True),(left,0),(90+left,88),i/24))
        self.assertEqual(tracker.state,'Lost')
        self.assertIsNone(tracker.update(view(70,280),(280,0),(370,88),70/24))

    def test_replay_handoff_manual_priority_and_loss_hold(self):
        trial = Trial(CLIPS['puck'])
        self.addCleanup(trial.close)
        trial.place((212,222))
        self.assertTrue(trial.lock(0,40))
        for _ in range(7):
            trial.advance((1,0))
        self.assertEqual(trial.tracker.state,'Acquiring')
        # The operator can move the crosshair during handoff.
        self.assertGreater(trial.aim[0],212)
        trial.place((226,230))
        while trial.index<130:
            trial.advance()
        self.assertEqual(trial.tracker.state,'Following')
        self.assertGreater(trial.aim[0],420)
        while trial.index<180:
            trial.advance()
        self.assertEqual(trial.tracker.state,'Lost')
        held=trial.aim.copy()
        while trial.index<230:
            trial.advance()
        np.testing.assert_array_equal(held,trial.aim)

    def test_lock_uses_displayed_frame_during_streaming(self):
        trial = Trial(CLIPS['puck'])
        self.addCleanup(trial.close)
        trial.place((212,222))
        trial.advance()
        trial.place((620,160))
        self.assertTrue(trial.lock(0,40))
        self.assertEqual(trial.tracker.state,'Holding')  # previous subject is outside the new view
        np.testing.assert_allclose(trial.tracker.point,(212,222),atol=1)
        trial.advance()
        with self.assertRaises(ValueError):
            trial.lock(0,40)


class ReplayApiTests(unittest.TestCase):
    def setUp(self):
        self.client=app.test_client()
        self.tokens=[]

    def tearDown(self):
        for token in self.tokens:
            self.client.post('/trial',json={'id':token,'action':'close'})

    def open(self):
        import json
        response=self.client.post('/trial',json={'action':'open','clip':'duck'})
        self.assertEqual(response.status_code,200)
        self.assertTrue(response.data.startswith(b'\xff\xd8'))
        token=json.loads(response.headers['X-Trial'])['id']
        self.tokens.append(token)
        return token

    def test_tab_isolation_and_retried_step(self):
        a,b=self.open(),self.open()
        message={'action':'step','id':a,'frame':0,'direction':[0,0]}
        for _ in range(2):
            self.assertEqual(self.client.post('/trial',json=message).status_code,200)
        self.assertEqual(sessions[a][1].index,1)
        self.assertEqual(sessions[b][1].index,0)
        invalid={'action':'aim','id':a,'point':['any',44]}
        self.assertEqual(self.client.post('/trial',json=invalid).status_code,400)
        self.assertEqual(self.client.post('/trial',json=message,
                         headers={'Origin':'http://elsewhere.invalid'}).status_code,403)
        self.assertEqual(self.client.post('/trial',json={'action':'open','clip':'missing'}).status_code,400)


if __name__ == '__main__':
    unittest.main()
