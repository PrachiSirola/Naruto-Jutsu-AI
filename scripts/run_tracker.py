"""Phase 1: live hand skeleton + FPS + feature-vector length. Press q or Esc to quit."""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from jutsu_engine.capture import Camera, CameraError
from jutsu_engine.config import get_settings
from jutsu_engine.vision.features import FEATURE_DIM, build_feature_vector
from jutsu_engine.vision.hand_tracker import HandTracker, ModelMissingError, draw_hands


def put(frame, text, y, color=(0, 255, 0)):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def main() -> int:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=int, default=s.camera_index)
    p.add_argument("--width", type=int, default=s.frame_width)
    p.add_argument("--height", type=int, default=s.frame_height)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--print-every", type=int, default=0,
                   help="print a feature summary to the terminal every N frames (0 = off)")
    args = p.parse_args()

    try:
        tracker = HandTracker(
            s.hand_model_path,
            max_hands=s.max_hands,
            min_detection_confidence=s.min_detection_confidence,
            min_presence_confidence=s.min_presence_confidence,
            min_tracking_confidence=s.min_tracking_confidence,
        )
    except ModelMissingError as exc:
        print(exc)
        return 1

    try:
        cam = Camera(args.camera, args.width, args.height, s.camera_fps, mirror=not args.no_mirror)
        cam.start()
    except CameraError as exc:
        print(exc)
        tracker.close()
        return 1

    print("Tracking started. Press q or Esc in the window to quit.")
    fps, last, n = 0.0, time.perf_counter(), 0
    try:
        while True:
            frame = cam.read()
            result = tracker.detect(frame)
            vec = build_feature_vector(result.hands, result.image_width)
            assert vec.shape == (FEATURE_DIM,) and np.isfinite(vec).all()

            draw_hands(frame, result)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 30.0
            last = now
            put(frame, f"FPS {fps:5.1f}", 26)
            put(frame, f"Hands {len(result.hands)}   Feature vector length {vec.shape[0]}", 52)
            if result.hands:
                labels = ", ".join(f"{l} {sc:.2f}" for l, sc in zip(result.labels, result.scores))
                put(frame, labels, 78, (255, 200, 80))

            n += 1
            if args.print_every and n % args.print_every == 0:
                print(f"frame {n}: hands={len(result.hands)} len={vec.shape[0]} "
                      f"present={vec[126:128].tolist()} wrist_dist={vec[153]:.2f}")

            cv2.imshow("Phase 1 - hand tracker", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    except CameraError as exc:
        print(exc)
        return 1
    finally:
        cam.stop()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
