import http.client
import importlib
import json
import threading
import unittest
from unittest.mock import Mock, call, patch

import follow_me


class TemplateTests(unittest.TestCase):
    def test_manual_commands_reach_driver_outside_automatic_travel(self):
        from servo_test import LED0_ON_L, PAN_CH, TILT_CH, pulse_ticks

        board = object.__new__(follow_me.RobustPCA)
        board.bus, board.addr = Mock(), 0x40
        mount = follow_me.Servos(board, 1500, 1500)
        mount.manual_move(2200, 500)
        for ch, us in ((PAN_CH, 2200), (TILT_CH, 500)):
            ticks = pulse_ticks(us)
            write = call(board.addr, LED0_ON_L + 4 * ch, [0, 0, ticks & 255, ticks >> 8])
            self.assertIn(write, board.bus.write_i2c_block_data.call_args_list[-2:])

        mount.go(2200, 500)
        self.assertEqual((mount.pan, mount.tilt), (2000, 500))
        mount.go(300, 300)
        self.assertEqual((mount.pan, mount.tilt), (400, 400))
        ticks = pulse_ticks(400)
        self.assertEqual(board.bus.write_i2c_block_data.call_args_list[-2:], [
            call(board.addr, LED0_ON_L + 4 * ch, [0, 0, ticks & 255, ticks >> 8])
            for ch in (PAN_CH, TILT_CH)
        ])

    def test_calibration_resets_both_controls_without_moving_either_axis(self):
        board = Mock()
        board.set_pulse_us.side_effect = board.write_pulse_us.side_effect = lambda ch, us: us
        mount = follow_me.Servos(board, 1350, 940)
        board.reset_mock()
        mount.calibrate()
        self.assertEqual((mount.pan, mount.tilt), (1350, 940))
        self.assertEqual((mount.pan_control, mount.tilt_control), (400, 400))
        self.assertEqual(board.mock_calls, [])
        mount.manual_move(pan=mount.pan_control + 13)
        board.write_pulse_us.assert_called_once_with(follow_me.F.PAN_CH, 413)
        self.assertEqual(mount.pan_control, 413)
        self.assertEqual((mount.tilt, mount.tilt_control), (940, 400))
        mount.manual_move(tilt=mount.tilt_control + 13)
        self.assertEqual((mount.tilt, mount.tilt_control), (413, 413))
        mount.manual_move(tilt=375)
        board.write_pulse_us.assert_called_with(follow_me.F.TILT_CH, 400)
        mount.manual_move(pan=375)
        board.write_pulse_us.assert_called_with(follow_me.F.PAN_CH, 400)

    def test_importing_bench_modules_leaves_hardware_idle(self):
        with patch("picamera2.Picamera2") as camera, patch("servo_test.PCA9685") as pwm:
            importlib.import_module("pantilt_calibrate")
        camera.assert_not_called()
        pwm.assert_not_called()

    def test_control_page_over_forwarded_port(self):
        with follow_me.Server(("127.0.0.1", 0), follow_me.Handler) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                port = server.server_address[1]
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                conn.request("GET", "/", headers={"Host": "localhost:8000"})
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn(b"/api/cmd", response.read())
                conn.close()
                for origin, expected in (("http://localhost:8000", 200),
                                         ("http://unrelated.invalid", 403)):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                    with patch.object(follow_me, "cmds") as commands:
                        conn.request("POST", "/api/cmd", json.dumps({"action": "enroll_cancel"}),
                                     {"Host": "localhost:8000", "Content-Type": "application/json",
                                      "Origin": origin})
                        self.assertEqual(conn.getresponse().status, expected)
                        self.assertEqual(commands.put.called, expected == 200)
                    conn.close()
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    unittest.main()
