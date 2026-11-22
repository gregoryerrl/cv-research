# Pixel lock-follow

Follow a visual patch selected by the operator, using a live pan-tilt camera or a repeatable video trial. Each recorded trial uses a 384 × 216 digital crop and independent per-tab playback. The live trial uses a 640 × 360 camera image and the Pi's physical mount.

## Try your own object

Open `/live` on the running camera-enabled server. The preview opens in **Manual**. Use the arrows to place a distinctive detail, such as lettering on a box, under the crosshair. Press **Lock-follow** and keep steering during **Acquiring**. When the box turns green and says **Following**, release the arrows and move the object slowly. Select **Unlock** to end the lock or **Disconnect** to release the camera.

The camera trial uses the same pixel matcher as the recordings. The Pi corrects an upside-down mount using the orientation saved by Follow Me. It accounts for the lens's image motion and estimated servo position at exposure time. Manual steering takes priority. An uncertain match holds the mount's last command, and sustained loss requires a new selection. The mount moves only on fresh frame requests. Closing or hiding the tab releases the devices, and an abandoned connection expires after five seconds.

## Try a recorded clip

1. Choose **Walking duck** or **Crossing puck**. Playback starts paused.
2. Click on the duck's chest or the orange puck to bring it under the crosshair. You can also use the arrow keys, direction buttons or the full-scene thumbnail. Choose a box that mostly covers the object and includes a distinctive feature.
3. Press **Lock-follow**. The video plays. Keep the crosshair on the object during **Acquiring**. Steering stays available throughout the handoff.
4. When the indicator turns **Following**, release the controls. An uncertain match puts the view on hold immediately. After sustained loss, aim at the object again and press **Lock-follow** to select it afresh. **Pause** freezes the clip and **Replay** resets the experiment.

## Run on a Pi

From this directory on Raspberry Pi OS Trixie with OpenCV 4.10 or newer, run

```sh
sudo apt install python3-opencv python3-numpy python3-flask
/usr/bin/python3 server.py
```

Open port 8001 through an SSH tunnel, or pass `--bind <pi-lan-address>` to serve the replay to your laptop on a trusted LAN. To add your own recording to the selector, start the server with `--video /path/to/clip.mp4`. A constant frame rate makes the replay timing reproducible. Larger inputs are reduced to 768 pixels on their longest side. Source footage and frame selections stay on the server and viewing browser.

For physical trials, keep the sibling `pan-tilt-face-tracking` project in the checkout for its PCA9685 driver and pose estimation. Install `python3-picamera2` and `python3-smbus2` and stop other camera apps. Run `/usr/bin/python3 server.py --camera --bind <pi-lan-address>`. Open `/live` for hardware or `/` for recordings. One live tab controls the mount at a time. The live page takes control on open and applies the starting pose. Live frames stay in memory.

On Stryka with the upright IMX296, the measured scene shift per positive microsecond was about +0.51 horizontal and +0.46 vertical pixels at 640 × 360. This trial runs with `--camera-gains 0.51 0.46 --start-pose 1500 1114`. These settings depend on the lens and mount. Automatic commands use the face project's travel ranges.

## Tracking and handoff

Locking samples the patch from the frame shown when the operator clicked. The tracker searches a small neighbourhood around the previous match inside the visible crop. It compares grayscale texture and foreground colour. It learns how distinctive the colours are from the surroundings. A changing appearance template accommodates motion, and the original template remains available to check for drift. Digital pan offsets keep the patch in the same coordinate system while the operator steers.

The handoff requires 0.30 seconds of successive matches near the crosshair. During follow, the view has a small central deadband and a bounded pan speed. A missing or ambiguous match suspends automatic pan for that frame. After 0.24 seconds of missing evidence the operator must select again. Uniform surfaces, lookalikes, large scale changes and full occlusion can break a lock. The method uses pixel appearance and does not classify the object.

## Reproduce the checks

```sh
/usr/bin/python3 -m unittest -v
/usr/bin/python3 evaluate.py
```

The duck test seeds the chest at frame 0 and makes one explicit reselection at frame 240 after the bird passes behind the tree. It scores all 21 hand-labelled, fully visible checkpoints outside the two seed frames. On the test Pi the patch centre was inside the duck's box at 21 of 21 checkpoints. Automatic pan held at frame 223 and the tracker declared loss at frame 228. Each selection handed off after nine frames (0.375 s at 24 fps).

The puck test checks every fully uncovered frame after acquisition until the first obstruction. The patch centre was inside the puck on all 130 scored frames. Median distance from puck centre to crosshair was about four input pixels. The view held position after loss. A separate test uses a monochrome patch moving over a background with the same intensities.

On one Pi 5 run, decoding, updating and encoding the preview took **10.0 ms median / 15.6 ms p95** on the duck, and **5.6 ms / 10.7 ms** on the puck. The clip interval is 41.7 ms. Browser rendering and LAN transfer add latency. These measurements cover the replay pipeline. [Footage and credits](media/README.md)
