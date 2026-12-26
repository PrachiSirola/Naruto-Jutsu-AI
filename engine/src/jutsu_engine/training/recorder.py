"""Take recorder: countdown, then record frames for a fixed time, then save one .npz file.

The class has no camera or window code. You call `step(now, hands, image_width)` once per
frame with the current time, so it is easy to test with a fake clock.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable

import numpy as np

from jutsu_engine.vision.features import (
    FEATURE_DIM,
    NUM_LANDMARKS,
    assign_slots,
    build_feature_vector,
)


class Phase(str, Enum):
    READY = "ready"
    COUNTDOWN = "countdown"
    RECORDING = "recording"


@dataclass
class SavedTake:
    path: Path
    label: str
    frames: int
    empty_frames: int  # frames in which no hand was detected


class TakeRecorder:
    def __init__(
        self,
        samples_dir: str | Path,
        session_id: str,
        valid_labels: Iterable[str],
        note: str = "",
        countdown_s: float = 3.0,
        hold_s: float = 5.0,
        mirror: bool = True,
    ) -> None:
        self.session_id = session_id
        self.session_dir = Path(samples_dir) / session_id
        self.valid_labels = tuple(valid_labels)
        self.note = note
        self.countdown_s = countdown_s
        self.hold_s = hold_s
        self.mirror = mirror

        self.phase = Phase.READY
        self.label: str | None = None
        self.last_saved: SavedTake | None = None
        self.saved_this_session: list[SavedTake] = []

        self._t_start = 0.0
        self._t_record = 0.0
        self._width = 0
        self._features: list[np.ndarray] = []
        self._landmarks: list[np.ndarray] = []
        self._hands_count: list[int] = []

    # ---- control -----------------------------------------------------------
    def start(self, label: str, now: float) -> bool:
        """Begin a take. Returns False if one is already running."""
        if label not in self.valid_labels:
            raise ValueError(f"Unknown label {label!r}; valid: {self.valid_labels}")
        if self.phase != Phase.READY:
            return False
        self.label = label
        self.phase = Phase.COUNTDOWN
        self._t_start = now
        self._clear()
        return True

    def cancel(self) -> None:
        self.phase = Phase.READY
        self._clear()

    def seconds_left(self, now: float) -> float:
        if self.phase == Phase.COUNTDOWN:
            return max(0.0, self._t_start + self.countdown_s - now)
        if self.phase == Phase.RECORDING:
            return max(0.0, self._t_record + self.hold_s - now)
        return 0.0

    @property
    def frames_recorded(self) -> int:
        return len(self._features)

    # ---- per-frame update ------------------------------------------------------
    def step(self, now: float, hands: list[np.ndarray], image_width: int) -> SavedTake | None:
        """Advance the state machine. Returns a SavedTake on the frame a take finishes."""
        if self.phase == Phase.COUNTDOWN and now - self._t_start >= self.countdown_s:
            self.phase = Phase.RECORDING
            self._t_record = now
        if self.phase == Phase.RECORDING:
            if now - self._t_record >= self.hold_s:
                return self._finish()
            self._push(hands, image_width)
        return None

    def _push(self, hands: list[np.ndarray], image_width: int) -> None:
        self._width = image_width
        slots = assign_slots(hands, image_width)
        lm = np.full((2, NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
        for i, pts in enumerate(slots):
            if pts is not None:
                lm[i] = pts
        self._landmarks.append(lm)
        self._features.append(build_feature_vector(hands, image_width))
        self._hands_count.append(sum(s is not None for s in slots))

    def _finish(self) -> SavedTake | None:
        label = self.label
        assert label is not None
        if not self._features:
            self.cancel()
            return None
        stamp = dt.datetime.now()
        n_prior = len(self.saved_this_session)
        name = f"{label}_{stamp.strftime('%Y%m%d-%H%M%S-%f')[:-3]}_{n_prior:03d}.npz"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        path = self.session_dir / name

        hands_count = np.asarray(self._hands_count, dtype=np.int8)
        np.savez_compressed(
            path,
            features=np.stack(self._features).astype(np.float32),
            landmarks=np.stack(self._landmarks).astype(np.float32),
            hands_count=hands_count,
            image_width=np.int32(self._width),
            label=np.array(label),
            session_id=np.array(self.session_id),
            note=np.array(self.note),
            mirror=np.bool_(self.mirror),
            created=np.array(stamp.isoformat(timespec="seconds")),
            feature_dim=np.int32(FEATURE_DIM),
        )
        take = SavedTake(path, label, len(hands_count), int((hands_count == 0).sum()))
        self.saved_this_session.append(take)
        self.last_saved = take
        self.phase = Phase.READY
        self._clear()
        return take

    def undo_last(self) -> SavedTake | None:
        """Delete the most recent take saved in this session."""
        if not self.saved_this_session:
            return None
        take = self.saved_this_session.pop()
        take.path.unlink(missing_ok=True)
        self.last_saved = self.saved_this_session[-1] if self.saved_this_session else None
        return take

    def _clear(self) -> None:
        self._features, self._landmarks, self._hands_count = [], [], []
