"""Load a trained seal classifier and measure it live, one seal at a time."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np

from jutsu_engine.vision.features import FEATURE_DIM


class SealClassifier:
    def __init__(self, path: str | Path) -> None:
        bundle = joblib.load(path)  # joblib runs code on load: only open models you trained yourself
        if bundle["feature_dim"] != FEATURE_DIM:
            raise ValueError(f"Model expects {bundle['feature_dim']} features, engine gives "
                             f"{FEATURE_DIM}. Run: python scripts/train_classifier.py")
        self.version: int = bundle["version"]
        self.classes: list[str] = bundle["classes"]
        self._model = bundle["model"]

    def predict(self, vec: np.ndarray) -> tuple[str, float]:
        proba = self._model.predict_proba(vec.reshape(1, -1))[0]
        best = int(proba.argmax())
        return self.classes[best], float(proba[best])


class GuidedTest:
    """Ask for each label in turn: time to get ready, then count predictions while it is held."""

    def __init__(self, labels: Sequence[str], start: float, prepare_s: float = 4.0,
                 hold_s: float = 4.0, min_confidence: float = 0.8) -> None:
        self.labels = list(labels)
        self.start = start
        self.prepare_s, self.hold_s = prepare_s, hold_s
        self.min_confidence = min_confidence
        self.counts = [Counter() for _ in self.labels]      # every frame
        self.confident = [Counter() for _ in self.labels]   # frames at or above min_confidence

    def state(self, now: float) -> tuple[int, bool, float] | None:
        """(label index, is measuring, seconds left in this part), or None when finished."""
        i, t = divmod(now - self.start, self.prepare_s + self.hold_s)
        if i >= len(self.labels):
            return None
        measuring = t >= self.prepare_s
        return int(i), measuring, self.prepare_s + (self.hold_s if measuring else 0.0) - t

    def add(self, now: float, predicted: str, confidence: float) -> None:
        st = self.state(now)
        if st is None or not st[1]:
            return
        self.counts[st[0]][predicted] += 1
        if confidence >= self.min_confidence:
            self.confident[st[0]][predicted] += 1

    def report(self) -> str:
        lines = [f"{'seal':<8}{'frames':>8}{'correct':>9}{'conf ok':>9}{'conf wrong':>12}  mistakes"]
        for label, c, sure in zip(self.labels, self.counts, self.confident):
            n = max(1, sum(c.values()))
            wrong = sum(sure.values()) - sure[label]
            mistakes = ", ".join(f"{k} {v}" for k, v in c.most_common() if k != label) or "-"
            lines.append(f"{label:<8}{sum(c.values()):>8}{c[label] / n:>9.1%}{sure[label] / n:>9.1%}"
                         f"{wrong / n:>12.1%}  {mistakes}")
        return "\n".join(lines)
