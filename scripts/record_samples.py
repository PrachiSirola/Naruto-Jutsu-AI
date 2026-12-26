"""Phase 2: record labelled hand-seal samples.

Keys (click the video window first):
  1-6   choose seal: 1=ox 2=hare 3=monkey 4=tiger 5=snake 6=cross      0 = idle
  SPACE start a take (3 s countdown, then 5 s recording)
  u     undo (delete) the last take of this session            c  cancel the running take
  q/Esc quit
"""

from __future__ import annotations

import argparse
import datetime as dt
import time

import cv2

from jutsu_engine.capture import Camera, CameraError
from jutsu_engine.config import ALL_CLASSES, IDLE_LABEL, SEAL_CLASSES, get_settings
from jutsu_engine.training.dataset import count_samples
from jutsu_engine.training.recorder import Phase, TakeRecorder
from jutsu_engine.vision.hand_tracker import HandTracker, ModelMissingError, draw_hands

KEY_TO_LABEL = {ord(str(i + 1)): label for i, label in enumerate(SEAL_CLASSES)}
KEY_TO_LABEL[ord("0")] = IDLE_LABEL
IDLE_HINT = "IDLE: move hands freely, drop them, change between poses"


def put(frame, text, org, scale=0.55, color=(0, 255, 0), thick=1):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main() -> int:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=s.camera_index)
    p.add_argument("--session", default=dt.datetime.now().strftime("%Y%m%d-%H%M%S"),
                   help="session name (default: current date-time). Use a NEW session for each sitting.")
    p.add_argument("--note", default="", help='free text, e.g. "evening, lamp on, 60 cm"')
    p.add_argument("--countdown", type=float, default=3.0)
    p.add_argument("--hold", type=float, default=5.0)
    args = p.parse_args()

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

    rec = TakeRecorder(s.samples_dir, args.session, ALL_CLASSES, args.note,
                       args.countdown, args.hold, s.mirror)
    counts = {label: info["frames"] for label, info in count_samples(s.samples_dir).items()}
    current = SEAL_CLASSES[0]
    toast, toast_until, toast_color = "", 0.0, (0, 255, 0)

    print(f"Session: {args.session}   (data in {rec.session_dir})")
    print("Keys: 1-6 seal, 0 idle, SPACE record, u undo, c cancel, q quit")
    try:
        while True:
            frame = cam.read()
            result = tracker.detect(frame)
            draw_hands(frame, result)
            now = time.monotonic()
            saved = rec.step(now, result.hands, result.image_width)
            h, w = frame.shape[:2]

            if saved:
                counts[saved.label] = counts.get(saved.label, 0) + saved.frames
                toast = f"Saved {saved.label}: {saved.frames} frames"
                toast_color = (0, 255, 0)
                if saved.label != IDLE_LABEL and saved.empty_frames > 0.3 * saved.frames:
                    toast = f"{saved.label}: {saved.empty_frames}/{saved.frames} frames had NO hands - press u and retake"
                    toast_color = (0, 165, 255)
                toast_until = now + 4.0
                print(toast)

            # --- overlay ---
            label_text = f"Seal: {current.upper()}   hands: {len(result.hands)}"
            put(frame, label_text, (10, 24), 0.7, (255, 255, 255), 2)
            if rec.phase == Phase.COUNTDOWN:
                big = str(int(rec.seconds_left(now)) + 1)
                put(frame, big, (w // 2 - 30, h // 2 + 30), 3.0, (0, 255, 255), 6)
                put(frame, "Get into position", (w // 2 - 95, h // 2 + 70), 0.7, (0, 255, 255), 2)
            elif rec.phase == Phase.RECORDING:
                cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 0, 255), 6)
                put(frame, f"REC {rec.seconds_left(now):.1f}s  frames {rec.frames_recorded}",
                    (10, 52), 0.7, (0, 0, 255), 2)
            if current == IDLE_LABEL and rec.phase == Phase.READY:
                put(frame, IDLE_HINT, (10, 52), 0.5, (255, 200, 80))
            if now < toast_until:
                put(frame, toast, (10, h - 62), 0.55, toast_color, 2)

            row = "  ".join(f"{i + 1 if l != IDLE_LABEL else 0}:{l} {counts.get(l, 0)}"
                            for i, l in enumerate(ALL_CLASSES))
            put(frame, row, (10, h - 38), 0.5, (200, 200, 200))
            put(frame, f"session takes: {len(rec.saved_this_session)}   SPACE rec  u undo  q quit",
                (10, h - 14), 0.5, (200, 200, 200))

            cv2.imshow("Phase 2 - recorder", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in KEY_TO_LABEL and rec.phase == Phase.READY:
                current = KEY_TO_LABEL[key]
            elif key == ord(" "):
                rec.start(current, time.monotonic())
            elif key == ord("c"):
                rec.cancel()
            elif key == ord("u") and rec.phase == Phase.READY:
                undone = rec.undo_last()
                if undone:
                    counts[undone.label] = counts.get(undone.label, 0) - undone.frames
                    toast, toast_color, toast_until = f"Undid {undone.label} take", (0, 255, 255), now + 3.0
    except CameraError as exc:
        print(exc)
        return 1
    finally:
        cam.stop()
        tracker.close()
        cv2.destroyAllWindows()
    print(f"Done. Takes this session: {len(rec.saved_this_session)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
