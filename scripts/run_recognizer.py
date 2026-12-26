"""Phase 3-4: live seals and Jutsu. Keys: t = guided test of every seal, q or Esc = quit."""

from __future__ import annotations

import argparse
import random
import time

import cv2

from jutsu_engine.capture import Camera, CameraError
from jutsu_engine.config import get_settings
from jutsu_engine.jutsu import JutsuEngine, load_jutsus
from jutsu_engine.recognition import GuidedTest, SealClassifier
from jutsu_engine.vision.features import build_feature_vector
from jutsu_engine.vision.hand_tracker import HandTracker, ModelMissingError, draw_hands


def put(frame, text, y, color=(0, 255, 0), scale=0.7):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main() -> int:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=int, default=s.camera_index)
    p.add_argument("--model", default="latest", help="latest, v001, v002, ...")
    args = p.parse_args()

    path = s.hand_model_path.parent / f"seal_classifier_{args.model}.joblib"
    if not path.is_file():
        print(f"No model at {path}. Run: python scripts/train_classifier.py")
        return 1
    clf = SealClassifier(path)
    jutsus = load_jutsus(s.jutsus_path)
    engine = JutsuEngine(jutsus)
    titles = {j.id: j.name for j in jutsus}
    try:
        tracker = HandTracker(s.hand_model_path, s.max_hands, s.min_detection_confidence,
                              s.min_presence_confidence, s.min_tracking_confidence)
    except ModelMissingError as exc:
        print(exc)
        return 1
    try:
        cam = Camera(args.camera, s.frame_width, s.frame_height, s.camera_fps, mirror=s.mirror).start()
    except CameraError as exc:
        print(exc)
        tracker.close()
        return 1

    print(f"Model v{clf.version:03d}. Keys: t guided test, q quit")
    for j in jutsus:
        print(f"  {j.name}: {' > '.join(j.sequence)}")
    test: GuidedTest | None = None
    banner = ""
    frames, started = 0, time.monotonic()
    try:
        while True:
            frame = cam.read()
            result = tracker.detect(frame)
            label, conf = clf.predict(build_feature_vector(result.hands, result.image_width))
            now = time.monotonic()
            frames += 1
            draw_hands(frame, result)

            if test:
                test.add(now, label, conf)
                st = test.state(now)
                if st is None:
                    print(f"\nLive test, model v{clf.version:03d}\n{test.report()}", flush=True)
                    test = None
                else:
                    i, measuring, left = st
                    put(frame, f"{'HOLD' if measuring else 'Get ready'}: {test.labels[i].upper()} {left:.1f}s",
                        70, (0, 0, 255) if measuring else (0, 255, 255), 1.0)
            else:
                for e in engine.step(now, label, conf):
                    sure = f" {e.confidence:.0%}" if e.kind == "seal" else ""
                    print(f"{now - started:7.1f}s  {e.kind:<8} {titles.get(e.name, e.name)}{sure}", flush=True)
                    if e.kind == "jutsu":
                        banner = titles[e.name]
                if now < engine.locked_until:
                    put(frame, banner.upper(), frame.shape[0] // 2, (0, 200, 255), 1.6)
                put(frame, " > ".join(engine.buffer), 62, (255, 255, 255))
            put(frame, f"{label.upper()} {conf:.0%}   hands {len(result.hands)}", 28,
                (0, 255, 0) if conf >= 0.8 else (0, 165, 255))
            put(frame, "t guided test   q quit", frame.shape[0] - 14, (200, 200, 200), 0.5)

            cv2.imshow("Hand seals", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("t") and test is None:
                test = GuidedTest(random.sample(clf.classes, len(clf.classes)), now)
                engine = JutsuEngine(jutsus)  # start clean after the test
    except CameraError as exc:
        print(exc)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        tracker.close()
        cv2.destroyAllWindows()
        print(f"{frames} frames, {frames / max(time.monotonic() - started, 1e-6):.1f} FPS average")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
