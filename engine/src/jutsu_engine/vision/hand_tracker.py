"""MediaPipe hand tracking wrapper (Tasks API) plus a small skeleton drawer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# 21 bones of the hand skeleton (pairs of landmark indices).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm edge
)


@dataclass
class TrackingResult:
    # Each hand: (21, 3) float32 array in PIXEL units: x = col, y = row, z = depth (same scale as x).
    hands: list[np.ndarray] = field(default_factory=list)
    # MediaPipe's own label per hand ("Left"/"Right"), for display only. Do not use it for features.
    labels: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0


class ModelMissingError(FileNotFoundError):
    pass


class HandTracker:
    def __init__(
        self,
        model_path: str | Path,
        max_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        # Imported here so the rest of the package (features, camera) works without mediapipe.
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_path = Path(model_path)
        if not model_path.is_file():
            raise ModelMissingError(
                f"Hand model not found at {model_path}. Run: python scripts/download_model.py"
            )
        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def detect(self, frame_bgr: np.ndarray) -> TrackingResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode needs strictly increasing timestamps in milliseconds.
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts

        raw = self._landmarker.detect_for_video(image, ts)

        result = TrackingResult(image_width=w, image_height=h)
        for landmarks, handedness in zip(raw.hand_landmarks, raw.handedness):
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in landmarks], dtype=np.float32)
            result.hands.append(pts)
            top = handedness[0]
            result.labels.append(top.category_name)
            result.scores.append(float(top.score))
        return result


def draw_hands(frame_bgr: np.ndarray, result: TrackingResult) -> np.ndarray:
    """Draw the skeleton for every detected hand onto the frame (in place) and return it."""
    colors = [(80, 220, 120), (255, 170, 60)]  # per hand slot as detected
    for i, pts in enumerate(result.hands):
        color = colors[i % len(colors)]
        xy = pts[:, :2].astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame_bgr, tuple(xy[a]), tuple(xy[b]), color, 2, cv2.LINE_AA)
        for p in xy:
            cv2.circle(frame_bgr, tuple(p), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, tuple(p), 4, color, 1, cv2.LINE_AA)
    return frame_bgr
