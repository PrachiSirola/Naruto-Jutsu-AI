"""Person mask from MediaPipe's selfie segmenter, for effects that go behind the user."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MASK_SIZE = (320, 240)


class PersonSegmenter:
    def __init__(self, model_path: str | Path) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE, output_confidence_masks=True))

    def mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """(240, 320) uint8, 255 = person."""
        small = cv2.cvtColor(cv2.resize(frame_bgr, MASK_SIZE, interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=small)
        confidence = self._segmenter.segment(image).confidence_masks[-1].numpy_view()
        return (np.squeeze(confidence) * 255).astype(np.uint8)

    def close(self) -> None:
        self._segmenter.close()
