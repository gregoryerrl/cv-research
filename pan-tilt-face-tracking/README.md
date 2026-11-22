# Pan-tilt face tracking

Tested on a Raspberry Pi 5 with an IMX708 NoIR camera and a PCA9685 on I²C bus 1. Enable I²C for the pan-tilt mount. Face enrollment data stays in the git-ignored `faces/` directory.

## Setup

From this project directory on Raspberry Pi OS Trixie, run

```sh
sudo apt install python3-picamera2 python3-opencv python3-numpy python3-smbus2
/usr/bin/python3 check_setup.py
/usr/bin/python3 -m unittest -v
```

To start the control page in manual mode, run `/usr/bin/python3 follow_me.py --no-follow`. For a checkout under `~/cv-research`, install the user service with the following commands.

```sh
mkdir -p ~/.config/systemd/user
ln -sf "$PWD/rpi-follow-me.service" ~/.config/systemd/user/rpi-follow-me.service
systemctl --user daemon-reload
systemctl --user start rpi-follow-me.service
```

## Camera preview

Run `/usr/bin/python3 cam_server.py` on the Pi. From the same network, open `http://<pi-address>:8000/`. The preview is visible to other clients on that network while it runs. Viewers share a 1280×720 encoder. Closing the last viewer releases the camera. Press Ctrl-C to stop the server.

## Pan/tilt control

The control page listens on the Pi's loopback interface by default. For direct access on a trusted LAN, put the Pi's LAN IPv4 address on one line in `~/.config/cv-research/pan-tilt-face-tracking/lan-address` and start the application. It will also listen at that address when available. Anyone who can reach it there can use the controls. From your laptop, use `ssh -L 8000:127.0.0.1:8000 <pi-user>@<pi-address>`. Open `http://127.0.0.1:8000/` on the laptop once the application is running. For an explicitly trusted LAN, `--bind` selects another listen address. The application has no separate web password.

Use `/usr/bin/python3 follow_me.py --help` to inspect its options. Starting the application initializes the actuators, even in manual mode. Stop the standalone preview before using the pan/tilt application; both use the camera and port 8000 by default. A trace export creates a new private temporary CSV and reports its path in the UI.

For an upside-down mount, turn on **Rotate camera 180°** below the live image. Both the preview and face recognition use the upright image, with labels drawn after rotation. The switch applies live for all viewers. Each Pi remembers its setting in `~/.config/cv-research/pan-tilt-face-tracking/rotate-180`. A fresh installation starts with rotation off.

## Recheck the mount after power-off

These tilt commands were observed on Stryka with pan at 1500 µs, before the unpowered mount was moved by hand. Their repeatability after power loss is unverified.

| Camera direction | Tilt pulse |
| --- | --- |
| Level, facing forward (0° elevation) | 500 µs |
| Straight up (90° elevation) | 1500 µs |

The center button sends 1500 µs to each servo. The Pi has no shaft-angle readback, so the displayed command can stay the same while the unpowered bracket moves. Hold a direction button or keyboard arrow to move one axis, then release to hold the last commanded target.

Face follow uses 400–2000 µs for pan and 400–1800 µs for tilt. Turning Follow on checks the current view first. If the camera saw the selected person in the last four seconds, it looks toward that position. Otherwise it joins the nearest part of a closed search loop and heads toward the middle of the range. On this landscape camera, four overlapping vertical passes and an edge-to-edge return cover the range. If the person leaves the frame during tracking, the camera first checks a nearby view in their exit direction.

The search can move at up to 1600 µs/s. In bright light it sweeps continuously, adjusting speed to the exposure and the rate of full-frame detection. At exposures of 10.5 ms or longer it moves quickly between overlapping views, holding each position for two full-frame checks after the mount settles. It switches back to continuous motion at 8.5 ms or shorter. If an entire moving lap misses and the exposure predicts enough blur to obscure a small face, the next lap takes stationary views. A potential face can interrupt either type of sweep for an identity check.

Press **Calibrate** to pause follow and reset both manual controls to 400 µs. The reset sends no motor command. Right and Up increase their respective commands from that reference. Left and Down stop at 400 µs. Moving one axis leaves the other at its last motor command. For physical alignment, with the servo at its 400 µs command, support the bracket and disconnect servo power before repositioning the bracket on its horn. Startup still commands the home pose.

The camera app and `pantilt_calibrate.py` share the home pulses in `servo_test.py`. The calibration script starts each axis at home, samples image motion within ±50 µs of that axis's home pulse, and returns both axes to home before releasing them. It measures relative motion. Absolute tilt comes from observing the mount.

For a repeatable physical check, mark the base and both moving brackets at home. After power-off, press the center button and compare the marks. If a horn has slipped, recheck the physical alignment before treating this pose as a reference again.
