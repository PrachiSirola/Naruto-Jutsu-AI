"""Load, count, clean and split the recorded samples."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jutsu_engine.config import IDLE_LABEL
from jutsu_engine.vision.features import FEATURE_DIM, build_feature_vector


@dataclass
class Dataset:
    X: np.ndarray            # (n, FEATURE_DIM) float32
    y: np.ndarray            # (n,) str labels
    sessions: np.ndarray     # (n,) str session ids
    hands_count: np.ndarray  # (n,) int, hands detected in that frame
    takes: np.ndarray        # (n,) str file names (one per recording)
    landmarks: np.ndarray    # (n, 2, 21, 3) raw pixel landmarks, NaN = no hand

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def subset(self, mask: np.ndarray) -> "Dataset":
        return Dataset(self.X[mask], self.y[mask], self.sessions[mask],
                       self.hands_count[mask], self.takes[mask], self.landmarks[mask])


def empty_dataset() -> Dataset:
    return Dataset(
        np.zeros((0, FEATURE_DIM), np.float32), np.array([], dtype=str), np.array([], dtype=str),
        np.array([], dtype=np.int8), np.array([], dtype=str),
        np.zeros((0, 2, 21, 3), np.float32),
    )


def rebuild_features(landmarks: np.ndarray, image_width: int) -> np.ndarray:
    """Recompute feature vectors from saved raw landmarks (n, 2, 21, 3; NaN = no hand).

    Use this after changing features.py, so old recordings stay usable.
    """
    out = np.zeros((landmarks.shape[0], FEATURE_DIM), dtype=np.float32)
    for i, frame in enumerate(landmarks):
        hands = [frame[s] for s in range(2) if not np.isnan(frame[s]).any()]
        out[i] = build_feature_vector(hands, image_width)
    return out


def take_files(samples_dir: str | Path) -> list[Path]:
    return sorted(Path(samples_dir).glob("*/*.npz"))


def load_dataset(samples_dir: str | Path, rebuild: bool = False) -> Dataset:
    """Load every take under samples_dir/<session>/<label>_*.npz into one Dataset."""
    xs, ys, ss, hs, ts, ls = [], [], [], [], [], []
    for path in take_files(samples_dir):
        with np.load(path, allow_pickle=False) as d:
            feats = d["features"]
            if rebuild or feats.shape[1] != FEATURE_DIM:
                feats = rebuild_features(d["landmarks"], int(d["image_width"]))
            n = feats.shape[0]
            xs.append(feats.astype(np.float32))
            ys.append(np.full(n, str(d["label"])))
            ss.append(np.full(n, str(d["session_id"])))
            hs.append(d["hands_count"].astype(np.int8))
            ts.append(np.full(n, path.name))
            ls.append(d["landmarks"])
    if not xs:
        return empty_dataset()
    return Dataset(np.concatenate(xs), np.concatenate(ys), np.concatenate(ss),
                   np.concatenate(hs), np.concatenate(ts), np.concatenate(ls))


def count_samples(samples_dir: str | Path) -> dict[str, dict]:
    """Cheap per-label summary without loading all features: frames, takes, sessions."""
    out: dict[str, dict] = {}
    for path in take_files(samples_dir):
        with np.load(path, allow_pickle=False) as d:
            label = str(d["label"])
            entry = out.setdefault(label, {"frames": 0, "takes": 0, "sessions": set()})
            entry["frames"] += int(d["hands_count"].shape[0])
            entry["takes"] += 1
            entry["sessions"].add(str(d["session_id"]))
    return out


def clean(ds: Dataset, idle_label: str = IDLE_LABEL) -> Dataset:
    """Drop frames with no detected hand, except for the idle class (empty hands ARE idle)."""
    keep = (ds.hands_count > 0) | (ds.y == idle_label)
    return ds.subset(keep)


def split_by_session(ds: Dataset, test_sessions: list[str]) -> tuple[Dataset, Dataset]:
    """Split so that no session appears in both parts (neighbouring frames are near-identical,
    so a random split would make accuracy look better than it really is)."""
    is_test = np.isin(ds.sessions, np.asarray(test_sessions, dtype=str))
    return ds.subset(~is_test), ds.subset(is_test)
