"""Central settings. Every value can be overridden with a JUTSU_* environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Classes for the first dataset (MVP). Add more seals here later; the order sets label order.
SEAL_CLASSES: tuple[str, ...] = ("ox", "hare", "monkey", "tiger", "snake", "cross")
IDLE_LABEL = "idle"
ALL_CLASSES: tuple[str, ...] = SEAL_CLASSES + (IDLE_LABEL,)

# Repository root: .../hand-seal-jutsu (engine/src/jutsu_engine/config.py -> parents[3])
REPO_ROOT = Path(__file__).resolve().parents[3]


def _env(name: str, default, cast=str):
    raw = os.environ.get(f"JUTSU_{name}")
    return default if raw is None else cast(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(f"JUTSU_{name}")
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # Camera
    camera_index: int = field(default_factory=lambda: _env("CAMERA_INDEX", 0, int))
    frame_width: int = field(default_factory=lambda: _env("FRAME_WIDTH", 640, int))
    frame_height: int = field(default_factory=lambda: _env("FRAME_HEIGHT", 480, int))
    camera_fps: int = field(default_factory=lambda: _env("CAMERA_FPS", 30, int))
    # Mirror the image like a mirror. Keep this the same for training and live use.
    mirror: bool = field(default_factory=lambda: _env_bool("MIRROR", True))

    # Hand tracking
    max_hands: int = 2
    min_detection_confidence: float = field(
        default_factory=lambda: _env("MIN_DETECTION_CONF", 0.5, float)
    )
    min_presence_confidence: float = field(
        default_factory=lambda: _env("MIN_PRESENCE_CONF", 0.5, float)
    )
    min_tracking_confidence: float = field(
        default_factory=lambda: _env("MIN_TRACKING_CONF", 0.5, float)
    )

    # Seal classifier to use: "latest", "v004", ...
    seal_model: str = field(default_factory=lambda: _env("SEAL_MODEL", "latest"))

    # Paths
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", REPO_ROOT / "data", Path)))

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @property
    def jutsus_path(self) -> Path:
        return self.data_dir / "jutsus.json"

    @property
    def hand_model_path(self) -> Path:
        return self.data_dir / "models" / "hand_landmarker.task"

    @property
    def person_model_path(self) -> Path:
        return self.data_dir / "models" / "selfie_segmenter.tflite"

    @property
    def seal_model_path(self) -> Path:
        return self.data_dir / "models" / f"seal_classifier_{self.seal_model}.joblib"


HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

PERSON_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)


def get_settings() -> Settings:
    return Settings()
