import joblib
import numpy as np
import pytest

from jutsu_engine.recognition import GuidedTest, SealClassifier
from jutsu_engine.vision.features import FEATURE_DIM


class FakeModel:
    def predict_proba(self, X):
        return np.array([[0.1, 0.9]])


def bundle(feature_dim=FEATURE_DIM):
    return {"model": FakeModel(), "version": 3, "classes": ["hare", "ox"], "feature_dim": feature_dim}


def test_classifier_returns_best_label_and_rejects_wrong_feature_size(tmp_path):
    joblib.dump(bundle(), tmp_path / "ok.joblib")
    assert SealClassifier(tmp_path / "ok.joblib").predict(np.zeros(FEATURE_DIM)) == ("ox", 0.9)
    joblib.dump(bundle(10), tmp_path / "old.joblib")
    with pytest.raises(ValueError, match="expects 10 features"):
        SealClassifier(tmp_path / "old.joblib")


def test_guided_test_counts_only_while_holding():
    t = GuidedTest(["ox", "hare"], start=100.0, prepare_s=4, hold_s=4)
    t.add(102.0, "hare", 0.99)              # getting ready: ignored
    t.add(105.0, "ox", 0.95)
    t.add(106.0, "snake", 0.50)             # wrong, but not confident
    t.add(113.0, "hare", 0.90)
    t.add(117.0, "ox", 0.90)                # finished: ignored
    assert t.state(102.0) == (0, False, 2.0) and t.state(105.0) == (0, True, 3.0)
    assert t.state(116.0) is None
    assert dict(t.counts[0]) == {"ox": 1, "snake": 1} and dict(t.confident[0]) == {"ox": 1}
    assert dict(t.counts[1]) == {"hare": 1}
    assert "snake 1" in t.report()
