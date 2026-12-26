"""Camera to Jutsu, one frame at a time, packed for the web page."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from jutsu_engine.capture import Camera
from jutsu_engine.config import IDLE_LABEL, Settings
from jutsu_engine.jutsu import JutsuEngine, load_jutsus
from jutsu_engine.recognition import SealClassifier
from jutsu_engine.vision.features import build_feature_vector
from jutsu_engine.vision.hand_tracker import HandTracker, TrackingResult, draw_hands
from jutsu_engine.vision.segmenter import PersonSegmenter

# Effects that need to know where the person is.
MASKED_EFFECTS = {"stone_rampart", "shadow_clone"}


@dataclass(frozen=True)
class Snapshot:
    jpeg: bytes
    state: dict
    events: tuple[dict, ...]  # the most recent ones, each with a growing "id"
    mask: bytes = b""  # JPEG person mask, only during effects that use it


class Pipeline:
    def __init__(self, s: Settings, camera: Camera | None = None) -> None:
        self._classifier = SealClassifier(s.seal_model_path)
        self._engine = JutsuEngine(load_jutsus(s.jutsus_path))
        self._tracker = HandTracker(s.hand_model_path, s.max_hands, s.min_detection_confidence,
                                    s.min_presence_confidence, s.min_tracking_confidence)
        try:
            self._camera = (camera or Camera(s.camera_index, s.frame_width, s.frame_height,
                                             s.camera_fps, mirror=s.mirror)).start()
        except Exception:
            self._tracker.close()
            raise
        self._segmenter = None
        if s.person_model_path.is_file():
            self._segmenter = PersonSegmenter(s.person_model_path)
        else:
            print("Person mask model missing, some effects will look flat. "
                  "Run: python scripts/download_model.py", flush=True)
        self._events: deque[dict] = deque(maxlen=50)
        self._next_id = 1
        self._cast: dict | None = None  # effect now playing
        self._casts = 0
        self._preview: str | None = None
        self._started = self._last = time.monotonic()
        self._fps = 0.0

    def preview(self, jutsu_id: str) -> None:
        self._preview = jutsu_id  # called from the web thread, handled in the next step

    def _start_cast(self, now: float, jutsu_id: str) -> None:
        self._casts += 1
        self._cast = {"id": jutsu_id, "n": self._casts, "start": now,
                      "length": self._engine.locked_until - now}

    def step(self) -> Snapshot:
        frame = self._camera.read()
        now = time.monotonic()
        # These effects ignore the hands, so tracking pauses to keep the picture smooth. It is back
        # for the last second, so a seal begun before the effect ends still counts.
        paused = (self._cast is not None and self._cast["id"] in MASKED_EFFECTS
                  and self._engine.locked_until - now > 1.0)
        if paused:
            result = TrackingResult(image_width=frame.shape[1], image_height=frame.shape[0])
            label, confidence = IDLE_LABEL, 0.0
        else:
            result = self._tracker.detect(frame)
            label, confidence = self._classifier.predict(
                build_feature_vector(result.hands, result.image_width))
            now = time.monotonic()
        wanted, self._preview = self._preview, None
        if wanted and self._engine.preview(now, wanted):
            self._start_cast(now, wanted)
            print(f"{now - self._started:7.1f}s  preview  {wanted}", flush=True)
        for e in [] if paused else self._engine.step(now, label, confidence):
            self._events.append({"id": self._next_id, "kind": e.kind, "name": e.name,
                                 "confidence": round(e.confidence, 3)})
            self._next_id += 1
            if e.kind == "jutsu":
                self._start_cast(now, e.name)
            print(f"{now - self._started:7.1f}s  {e.kind:<8} {e.name} {e.confidence:.0%}", flush=True)

        rate = 1.0 / max(now - self._last, 1e-6)
        self._fps = 0.9 * self._fps + 0.1 * rate if self._fps else rate
        self._last = now
        if self._cast and now >= self._engine.locked_until:
            self._cast = None
        mask = b""
        if self._cast is None:
            draw_hands(frame, result)  # the skeleton would spoil the effects
        elif self._segmenter and self._cast["id"] in MASKED_EFFECTS:
            mask = cv2.imencode(".jpg", self._segmenter.mask(frame))[1].tobytes()
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("Could not encode the camera frame.")
        state = {
            "frame": self._camera.frames_read,
            "label": label,
            "confidence": round(confidence, 3),
            "held": self._engine.stabilizer.current,
            "hands": len(result.hands),
            "buffer": list(self._engine.buffer),
            "cast": self._cast and {"id": self._cast["id"], "n": self._cast["n"],
                                    "age": round(now - self._cast["start"], 3),
                                    "length": round(self._cast["length"], 3)},
            # Hand points as fractions of the image: 21 (x, y) pairs per hand.
            "points": [np.round(h[:, :2] / (result.image_width, result.image_height), 4).tolist()
                       for h in result.hands],
            "seals": self._classifier.classes,
            "fps": round(self._fps, 1),
            "model": self._classifier.version,
        }
        return Snapshot(jpeg.tobytes(), state, tuple(self._events), mask)

    def close(self) -> None:
        if self._segmenter:
            self._segmenter.close()
        self._camera.stop()
        self._tracker.close()
