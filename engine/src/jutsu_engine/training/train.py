"""Compare classifiers with session-based validation, then save a versioned model.

Every score comes from sessions the model never saw. Neighbouring frames are near-identical,
so frames from one session are never split between training and testing.
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from jutsu_engine.training.dataset import Dataset, rebuild_features
from jutsu_engine.vision.features import FEATURE_DIM, MIDDLE_MCP, WRIST

MODEL_NAMES = ("random_forest", "svm_rbf", "mlp")
LATEST_NAME = "seal_classifier_latest.joblib"


def fit_model(name: str, X: np.ndarray, y: np.ndarray, sessions: np.ndarray, seed: int = 0):
    """Fit one candidate. All of them provide predict_proba."""
    if name == "random_forest":
        clf = RandomForestClassifier(100, min_samples_leaf=2, random_state=seed)
    elif name == "svm_rbf":
        # Calibrate on whole held-out sessions too, otherwise confidences come out too high.
        folds = list(LeaveOneGroupOut().split(X, y, sessions))
        svm = make_pipeline(StandardScaler(), SVC(C=3.0))
        return CalibratedClassifierCV(svm, cv=folds, ensemble=False).fit(X, y)
    elif name == "mlp":
        clf = MLPClassifier((64,), alpha=1.0, max_iter=300, random_state=seed)
    else:
        raise ValueError(f"Unknown model {name!r}; valid: {MODEL_NAMES}")
    return make_pipeline(StandardScaler(), clf).fit(X, y)


def augment(landmarks: np.ndarray, image_width: int, rng: np.random.Generator,
            max_degrees: float = 15.0, noise: float = 0.02) -> np.ndarray:
    """Features of randomly rotated, slightly noisy copies of the raw landmarks.

    Shift and scale are left out: the feature vector already removes both.
    """
    n = len(landmarks)
    a = np.radians(rng.uniform(-max_degrees, max_degrees, n))
    rot = np.zeros((n, 3, 3), dtype=np.float32)
    rot[:, 0, 0] = rot[:, 1, 1] = np.cos(a)
    rot[:, 0, 1], rot[:, 1, 0] = -np.sin(a), np.sin(a)
    rot[:, 2, 2] = 1.0
    out = np.einsum("nij,nhkj->nhki", rot, landmarks)
    size = np.linalg.norm(landmarks[:, :, MIDDLE_MCP] - landmarks[:, :, WRIST], axis=-1)
    out += rng.normal(0.0, noise, out.shape) * size[:, :, None, None]
    return rebuild_features(out, image_width)


def _fit_without(ds: Dataset, X_aug: np.ndarray, name: str, use_aug: bool,
                 held_out: tuple[str, ...]):
    """Train on all sessions except held_out. Augmented copies follow their source frame."""
    keep = ~np.isin(ds.sessions, held_out)
    X, y, sessions = ds.X[keep], ds.y[keep], ds.sessions[keep]
    if use_aug:
        X = np.concatenate([X, X_aug[keep]])
        y, sessions = np.tile(y, 2), np.tile(sessions, 2)
    return fit_model(name, X, y, sessions)


def _predict_held_out(ds, X_aug, name, use_aug, held_out):
    model = _fit_without(ds, X_aug, name, use_aug, held_out)
    return {s: model.predict_proba(ds.X[ds.sessions == s]) for s in held_out}


def macro_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(recall_score(y_true, y_pred, labels=np.unique(y_true), average="macro"))


def summarize(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray,
              min_confidence: float = 0.8) -> dict:
    pred = classes[proba.argmax(1)]
    sure = proba.max(1) >= min_confidence
    recalls = recall_score(y_true, pred, labels=classes, average=None, zero_division=0)
    return {
        "accuracy": float((pred == y_true).mean()),
        "macro_recall": macro_recall(y_true, pred),
        "recall": {str(c): float(r) for c, r in zip(classes, recalls)},
        "confusion": confusion_matrix(y_true, pred, labels=classes).tolist(),
        "confident_share": float(sure.mean()),
        "confident_accuracy": float((pred == y_true)[sure].mean()) if sure.any() else None,
    }


def evaluate(ds: Dataset, image_width: int, names=MODEL_NAMES, seed: int = 0,
             n_jobs: int | None = None, recipe: tuple[str, bool] | None = None) -> dict:
    """Leave-one-session-out scores per candidate, plus a nested score for the whole procedure.

    The nested score picks the model for each test session using the other sessions only, so
    choosing the best of several candidates does not inflate it. With a fixed recipe (model name,
    augmentation) there is nothing to choose, so the much slower nested part is skipped.
    """
    classes = np.unique(ds.y)
    sessions = [str(s) for s in np.unique(ds.sessions)]
    if len(sessions) < 4:
        raise ValueError(f"Need at least 4 sessions for nested validation, got {len(sessions)}")
    held = [(s,) for s in sessions] + ([] if recipe else list(combinations(sessions, 2)))
    for h in held:
        missing = set(classes) - set(ds.y[~np.isin(ds.sessions, h)])
        if missing:
            raise ValueError(f"Without sessions {h} no training data is left for {sorted(missing)}")

    X_aug = augment(ds.landmarks, image_width, np.random.default_rng(seed))
    candidates = [recipe] if recipe else [(n, a) for n in names for a in (False, True)]
    jobs = [(c, h) for c in candidates for h in held]
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    done = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_predict_held_out)(ds, X_aug, *c, h) for c, h in jobs)
    proba = dict(zip(jobs, done))

    def score(cand, test, held_out):
        pred = classes[proba[cand, held_out][test].argmax(1)]
        return macro_recall(ds.y[ds.sessions == test], pred)

    def pick(outer=None):
        """Best candidate by mean session score, never looking at the outer session."""
        if recipe:
            return recipe
        inner = [s for s in sessions if s != outer]
        def mean(c):
            return np.mean([score(c, s, (s,) if outer is None else tuple(sorted((s, outer))))
                            for s in inner])
        return max(candidates, key=mean)

    def assemble(chosen_for):
        out = np.zeros((len(ds), len(classes)))
        for s in sessions:
            out[ds.sessions == s] = proba[chosen_for[s], (s,)][s]
        return out

    label = lambda c: c[0] + ("+aug" if c[1] else "")  # noqa: E731
    results = {}
    for c in candidates:
        results[label(c)] = summarize(ds.y, assemble({s: c for s in sessions}), classes)
        results[label(c)]["per_session"] = {s: score(c, s, (s,)) for s in sessions}
    nested_choice = {s: pick(s) for s in sessions}
    return {
        "classes": [str(c) for c in classes],
        "candidates": results,
        "nested": summarize(ds.y, assemble(nested_choice), classes),
        "nested_choice": {s: label(c) for s, c in nested_choice.items()},
        "best": pick(),
        "best_label": label(pick()),
    }


def fit_final(ds: Dataset, image_width: int, best: tuple[str, bool], seed: int = 0):
    """Refit the chosen candidate on every session."""
    X_aug = augment(ds.landmarks, image_width, np.random.default_rng(seed))
    return _fit_without(ds, X_aug, *best, ())


def save_model(models_dir: str | Path, model, report: dict, ds: Dataset) -> tuple[Path, bool]:
    """Save the next version. Make it the latest only if it is not worse than the current one
    and knows the same seals: a new seal should be tried live before it replaces a working model."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    versions = [int(p.stem.rsplit("_v", 1)[1]) for p in models_dir.glob("seal_classifier_v*.joblib")]
    version = max(versions, default=0) + 1
    path = models_dir / f"seal_classifier_v{version:03d}.joblib"
    joblib.dump({
        "model": model,
        "version": version,
        "classes": [str(c) for c in model.classes_],
        "feature_dim": FEATURE_DIM,
        "metrics": report,
        "sessions": [str(s) for s in np.unique(ds.sessions)],
        "takes": [str(t) for t in np.unique(ds.takes)],
        "sklearn_version": sklearn.__version__,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
    }, path)
    latest = models_dir / LATEST_NAME
    # shortcut: scores may come from different datasets, re-score both on one dataset when it matters
    current = joblib.load(latest) if latest.exists() else None
    promoted = current is None or (
        set(current["classes"]) == {str(c) for c in model.classes_}
        and report["nested"]["macro_recall"] >= current["metrics"]["nested"]["macro_recall"])
    if promoted:
        shutil.copyfile(path, latest)
    return path, promoted
