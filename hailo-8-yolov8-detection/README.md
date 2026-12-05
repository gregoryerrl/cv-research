# Hailo-8 YOLOv8 object detection

Run the packaged YOLOv8s network on a Raspberry Pi AI HAT+ (Hailo-8). The Pi CPU decodes images, letterboxes them and maps the detections back to the source. The HAT runs the neural network. Use this experiment to measure inference latency and inspect detections on the same images used for pixel tracking. The existing appearance-based lock-follow algorithm still runs on the CPU.

## Run a repeatable trial

Complete the [Hailo-8 setup](https://github.com/gregoryerrl/rpi_dev/tree/main/raspberry-pi-ai-hat-hailo-8), then run these commands from this directory on the Pi. The first command runs against the bundled duck clip and needs no camera. For another recording, add `--video /path/to/video.mp4`.

```sh
/usr/bin/python3 detect.py --frames 100 > duck-detections.jsonl
/usr/bin/python3 -m unittest -v
```

Each JSON line gives a zero-based source frame number, model call time in milliseconds and detected objects. A detection contains a zero-based COCO class index (14 is bird), confidence and a pixel box in left, top, right, bottom order. An empty detection list means inference completed and no boxes passed the threshold. Use `--threshold 0.5` to change the default of 0.4. See the [duck recording and annotations](../pixel-lock-follow/media/README.md).

The final summary goes to standard error. Median inference time covers the synchronous HailoRT call, including host-to-device and result transfer. Pipeline FPS also includes input acquisition, preprocessing, decoding model output and writing JSON. Compare runs using the same source, frame count and threshold.

## Observe the live camera

Connect to the pixel-lock-follow server's `/live` page in your browser. While that tab is receiving video, run the command below **on the Pi**, substituting the address where the server listens.

```sh
/usr/bin/python3 detect.py --live http://<pi-address>:8001 --frames 100
```

This reads distinct JPEGs from the server's local diagnostics endpoint. It shares the tab's preview without claiming the camera, moving the mount or changing the display. The printed frame numbers let you associate the detections with preview frames. Receiving a 404 usually means the controlling tab has released the camera. Model weights are supplied by Raspberry Pi's `hailo-models` package. [Raspberry Pi model configuration](https://github.com/raspberrypi/rpicam-apps/blob/main/assets/hailo_yolov8_inference.json)

## Measurements on the project Pi

The Pi 5 identified a Hailo-8 running firmware 4.23.0. With the packaged YOLOv8s H8 model and confidence threshold 0.4, the first 100 frames of the duck clip took 10.25 ms median per model call and ran at 73.8 FPS end to end. The detector returned at least one bird box in 97 of those frames. This count measures class presence. Box overlap requires a separate comparison with the hand labels.

A separate run on the IMX296 fixed-camera preview processed 60 distinct 640 × 360 frames at 57.5 FPS, including acquisition and JPEG decoding. The median model call took 10.18 ms. Both runs wrote detection records to a local consumer. A slower output destination can lower throughput.
