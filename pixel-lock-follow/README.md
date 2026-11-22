# Pixel lock-follow

Follow a visual patch selected by the operator, using a live pan-tilt camera or a repeatable video trial. Each recorded trial uses a 384 × 216 digital crop and independent per-tab playback. The live trial uses a 640 × 360 camera image and the Pi's physical mount.

## Try your own object

Open `/live` on the running camera-enabled server. The preview opens in **Manual**. Use the arrows to place a distinctive detail, such as lettering on a box, under the crosshair. Press **Lock-follow** and keep steering during **Acquiring**. When the box turns green and says **Following**, release the arrows and move the object slowly. Select **Unlock** to end the lock or **Disconnect** to release the camera.

To teach the tracker another side, turn the object gradually while it says **Following**. A 40-pixel box is a good starting point. Include some of the object's outline if you want to follow its body as a marking turns out of sight. Each new selection starts with a fresh memory.

Use **Mount response** to compare servo behaviour during the same lock. **Standard** caps each axis at 480 µs of pulse change per second. **Fast catch-up** starts at that rate and, after consecutive confident matches, increases it for large outstanding corrections. It reaches the stand's Follow Me ceiling at a 100 µs correction and returns to the standard rate below 40 µs. The ceiling on this mount is 3,000 µs/s. Both settings use the same camera frames, tracker and automatic travel range.

The camera trial uses the same pixel matcher as the recordings. The Pi corrects an upside-down mount using the orientation saved by Follow Me. It accounts for the lens's image motion and estimated servo position at exposure time. Camera frames drive tracking at the sensor cadence. The browser receives the newest preview it can display, and the rate above the picture counts frames drawn on that device. When you click an object, the Pi can replay up to 0.45 seconds of recent frames to catch up from the image you saw.

Manual steering takes priority. An uncertain match holds the mount's last command, and sustained loss requires a new selection. A held arrow expires after 0.16 seconds without a fresh steering update. Automatic steering requires a recent acknowledgement from the controlling tab and a fresh exposure. After 0.45 seconds without either, the next camera frame clears an active lock. Closing or hiding the tab releases the devices, and an abandoned connection expires after five seconds.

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

## Observe a live trial from the Pi

While someone uses the camera page, run the command below on the Pi, using the same server address as the browser.

```sh
/usr/bin/python3 observe_live.py http://192.168.0.117:8001 --watch 10
```

The read-only observer reports camera processing rate, preview rate, browser fetch and draw times, JPEG encoding, time spent matching, and time from the sensor timestamp to the Pi's steering decision. It also reports the active mount response, the pulse-command speed in µs/s and the percentage of automatic updates that hit the slew cap on either axis. The mount has no physical position readback. Framing error measures the tracker's reported point relative to the crosshair. The main statistics cover the most recent ten seconds. The most recent lock also retains up to 512 evaluated frames of timing and framing measurements, plus a short history of mode changes for the session.

Add `--snapshot /tmp/lock-test.jpg` to save one already-served frame with the crosshair and tracking box. This works while the operator's preview is active. The observer never opens the camera or keeps a session alive. Timing stays in memory and a frame is saved only when a path is provided.

## Tracking and handoff

Locking samples the patch from the frame shown when the operator clicked. The tracker predicts its next position and first checks the last known angle in a small area around that point. It compares texture and foreground colour. If the selection has a distinct outline, agreement between its outline, texture and colours lets the tracker follow its body as surface markings move. A weak or competing match triggers checks at neighbouring angles, then against previously learned views. Digital pan offsets keep patch positions consistent while the operator steers.

During a lock, consecutive high-confidence matches update a short-term template. The tracker aligns each patch before blending it so that turning markings stay sharp. It also keeps the first view and up to four distinct later views. An uncertain match pauses learning and automatic steering together. These views exist only in memory for the current selection.

The handoff requires 0.30 seconds of successive matches near the crosshair. During follow, the view has a small central deadband and a bounded pan speed. A missing or ambiguous match suspends automatic pan for that frame. After 0.24 seconds of missing evidence the operator must select again. Uniform surfaces, lookalikes, large scale changes and full occlusion can break a lock. The method uses pixel appearance and does not classify the object.

## Reproduce the checks

```sh
/usr/bin/python3 -m unittest -v
/usr/bin/python3 evaluate.py
/usr/bin/python3 evaluate_rotation.py
```

The moving-patch mount test uses the same motion for both profiles at 24 fps and models the stand with one frame of delay and a 40 ms response time constant. Median distance from the object to the crosshair was 61.1 pixels on Standard and 41.4 on Fast catch-up. The 95th percentiles were 91.2 and 56.6 pixels respectively. The live observer can compare a physical trial against those simulated results.

The duck test seeds the chest at frame 0 and makes one explicit reselection at frame 240 after the bird passes behind the tree. It scores all 21 hand-labelled, fully visible checkpoints outside the two seed frames. On the test Pi the patch centre was inside the duck's box at 21 of 21 checkpoints. Automatic pan held at frame 227 and the tracker declared loss at frame 232. Each selection handed off after nine frames (0.375 s at 24 fps).

The puck test checks every fully uncovered frame after acquisition until the first obstruction. The patch centre was inside the puck on all 130 scored frames. Median distance from puck centre to crosshair was about four input pixels. The view held position after loss. A separate test uses a monochrome patch moving over a background with the same intensities.

On one Pi 5 run, decoding, updating and encoding the preview took **10.5 ms median / 17.7 ms p95** on the duck and **4.6 ms / 7.7 ms** on the puck. The clip interval is 41.7 ms. Browser rendering and LAN transfer add latency. [Footage and credits](media/README.md)

The rotation check scores distance from the centre while a printed surface spins or a four-sided box turns as it travels. A 40-pixel selection stayed within 10 pixels on all 98 scored frames in each of the three cases, including a box with different colours on its four sides.

To repeat the real-object benchmark, download Columbia's processed COIL-20 archive and run `/usr/bin/python3 evaluate_rotation.py --coil20 /path/to/coil-20-proc.zip`. The test moves 72 turntable photos per object across a textured background, using one initial selection per object. The previous tracker stayed within 10 pixels of the centre on 973 of 1,440 views (67.6%). The updated tracker reached 1,253 of 1,440 (87.0%). On the Pi 5, matching during active tracking took about 0.9 ms median and 8.1 ms at the 95th percentile. Camera capture, preview delivery and mount movement are outside that measurement. [Columbia COIL-20 dataset](https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php)
