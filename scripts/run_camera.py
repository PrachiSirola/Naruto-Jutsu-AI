"""Phase 0: show the live webcam with an FPS counter. Press q or Esc to quit."""

from __future__ import annotations

import argparse
import time

import cv2

from jutsu_engine.capture import Camera, CameraError, list_cameras
from jutsu_engine.config import get_settings


def main() -> int:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=int, default=s.camera_index, help="camera index (/dev/videoN)")
    p.add_argument("--width", type=int, default=s.frame_width)
    p.add_argument("--height", type=int, default=s.frame_height)
    p.add_argument("--no-mirror", action="store_true", help="do not flip the image")
    p.add_argument("--list", action="store_true", help="list camera indices and exit")
    args = p.parse_args()

    if args.list:
        print("Cameras:", list_cameras() or "none found")
        return 0

    try:
        cam = Camera(args.camera, args.width, args.height, s.camera_fps, mirror=not args.no_mirror)
        cam.start()
    except CameraError as exc:
        print(exc)
        return 1

    print(f"Camera {args.camera} opened at {cam.actual_size[0]}x{cam.actual_size[1]}. Press q to quit.")
    fps, last = 0.0, time.perf_counter()
    try:
        while True:
            frame = cam.read()
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 30.0
            last = now
            cv2.putText(frame, f"FPS {fps:5.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("Phase 0 - camera", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    except CameraError as exc:
        print(exc)
        return 1
    finally:
        cam.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
