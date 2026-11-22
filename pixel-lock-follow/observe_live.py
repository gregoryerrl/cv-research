"""Read timing and an optional operator preview from the running Pi without taking control."""

import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener


def save_snapshot(response, path):
    import cv2
    import numpy as np

    state = json.loads(response.headers["X-Frame"])
    image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    cv2.drawMarker(image, (w // 2, h // 2), (255, 255, 255), markerSize=16)
    if state["point"] is not None:
        x, y = map(round, state["point"])
        r = state["size"] // 2
        cv2.rectangle(image, (x - r, y - r), (x + r, y + r), (80, 235, 120), 2)
    cv2.putText(
        image,
        f"{state['mode']}  frame {state['frame']}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Server address as reached from the Pi")
    parser.add_argument(
        "--watch", type=float, default=0, metavar="SECONDS", help="Repeat every two seconds"
    )
    parser.add_argument("--snapshot", type=Path, help="Save one annotated frame from the active preview")
    args = parser.parse_args()
    http = build_opener(ProxyHandler({}))
    url = args.url.rstrip("/") + "/live/diagnostics"
    deadline = time.monotonic() + args.watch
    try:
        while True:
            with http.open(url, timeout=4) as response:
                print(json.dumps(json.load(response), indent=2), flush=True)
            delay = deadline - time.monotonic()
            if delay <= 0:
                break
            time.sleep(min(delay, 2))
        if args.snapshot:
            with http.open(url + ".jpg", timeout=4) as response:
                save_snapshot(response, args.snapshot)
    except HTTPError as exc:
        parser.exit(1, f"HTTP {exc.code}. Run this on the Pi; a snapshot needs an active preview.\n")
    except (OSError, URLError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
