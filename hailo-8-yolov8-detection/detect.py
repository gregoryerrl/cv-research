"""Run YOLOv8s on the Hailo-8 and emit one JSON record per source frame."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np


MODEL = Path("/usr/share/hailo-models/yolov8s_h8.hef")
DUCK = Path(__file__).resolve().parents[1] / "pixel-lock-follow/media/duck.mp4"


def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video {path}")
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                if index == 0:
                    raise ValueError(f"No decodable frames in {path}")
                break
            yield index, frame
            index += 1
    finally:
        cap.release()


def live_frames(server):
    """Read the on-Pi observer endpoint without acquiring the camera or mount."""
    http = build_opener(ProxyHandler({}))
    url = server.rstrip("/") + "/live/diagnostics.jpg"
    last_index = None
    last_change = time.monotonic()
    while True:
        with http.open(url, timeout=4) as response:
            index = json.loads(response.headers["X-Frame"])["frame"]
            data = response.read()
        if index == last_index:
            if time.monotonic() - last_change > 5:
                raise ValueError("The preview stopped advancing. Check the controlling live tab.")
            time.sleep(0.015)
            continue
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("The live endpoint returned an invalid JPEG")
        last_index = index
        last_change = time.monotonic()
        yield index, frame


def prepare(frame, shape):
    """Letterbox into the network input and retain the exact inverse mapping."""
    height, width = frame.shape[:2]
    net_h, net_w, channels = shape
    if channels != 3:
        raise ValueError(f"Expected a three-channel model input, got {shape}")
    scale = min(net_w / width, net_h / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (net_w - w) // 2, (net_h - h) // 2
    rgb = np.full(shape, 114, np.uint8)
    rgb[y:y+h, x:x+w] = cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2RGB)
    return rgb, (x, y, w, h)


def detections(outputs, shape, content, source_shape, threshold):
    """Decode class-wise Hailo NMS rows and express boxes in source pixels."""
    if len(outputs) != 80:
        raise ValueError("Expected the packaged YOLOv8s COCO model with 80 NMS classes")
    net_h, net_w = shape[:2]
    height, width = source_shape[:2]
    x, y, w, h = content
    found = []
    for class_id, rows in enumerate(outputs):
        for top, left, bottom, right, score in rows:
            if not np.isfinite([top, left, bottom, right, score]).all() or score < threshold:
                continue
            xs = np.clip((np.array([left, right]) * net_w - x) * width / w, 0, width)
            ys = np.clip((np.array([top, bottom]) * net_h - y) * height / h, 0, height)
            x0, x1 = np.rint(xs).astype(int).tolist()
            y0, y1 = np.rint(ys).astype(int).tolist()
            if x1 > x0 and y1 > y0:
                found.append(dict(class_id=class_id, confidence=round(float(score), 4),
                                  box=[x0, y0, x1, y1]))
    return found


@contextmanager
def open_model(path):
    from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface,
                                InferVStreams, InputVStreamParams, OutputVStreamParams, VDevice)

    hef = HEF(str(path))
    shape = hef.get_input_vstream_infos()[0].shape
    with VDevice() as device:
        config = ConfigureParams.create_from_hef(hef, HailoStreamInterface.PCIe)
        network, = device.configure(hef, config)
        inputs = InputVStreamParams.make_from_network_group(network, format_type=FormatType.UINT8)
        outputs = OutputVStreamParams.make_from_network_group(network, format_type=FormatType.FLOAT32)
        with InferVStreams(network, inputs, outputs) as pipeline, network.activate():
            yield shape, pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, default=DUCK, help="Input recording (default: bundled duck clip)")
    source.add_argument("--live", metavar="SERVER_URL", help="Observe an active pixel-lock-follow preview on this Pi")
    parser.add_argument("--frames", type=int, default=100, help="Maximum distinct frames to process")
    parser.add_argument("--threshold", type=float, default=0.40, help="Minimum detection confidence")
    args = parser.parse_args()
    if args.frames < 1 or not 0 <= args.threshold <= 1:
        parser.error("Choose a positive frame count and a threshold from 0 to 1")
    if not MODEL.is_file():
        parser.exit(1, f"Missing {MODEL}. Install the Hailo-8 setup from rpi_dev.\n")
    frames = live_frames(args.live) if args.live else video_frames(args.video)
    timings = []
    try:
        with open_model(MODEL) as (shape, pipeline):
            start = time.perf_counter()
            for index, frame in frames:
                rgb, content = prepare(frame, shape)
                before = time.perf_counter()
                batch, = pipeline.infer(rgb[None]).values()
                elapsed = (time.perf_counter() - before) * 1000
                boxes = detections(batch[0], shape, content, frame.shape, args.threshold)
                timings.append(elapsed)
                print(json.dumps(dict(frame=index, detections=boxes, inference_ms=round(elapsed, 2))), flush=True)
                if len(timings) >= args.frames:
                    break
            duration = time.perf_counter() - start
    except HTTPError as exc:
        parser.exit(1, f"Preview HTTP {exc.code}. Run on the Pi and connect a browser to /live.\n")
    except (ImportError, KeyError, OSError, URLError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        frames.close()
    print(json.dumps(dict(model=MODEL.name, frames=len(timings), pipeline_fps=round(len(timings)/duration, 1),
                          median_inference_ms=round(float(np.median(timings)), 2))), file=sys.stderr)


if __name__ == "__main__":
    main()
