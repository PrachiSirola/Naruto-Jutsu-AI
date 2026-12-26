import joblib
import numpy as np
import pytest

from jutsu_engine.training import train
from jutsu_engine.training.dataset import Dataset, rebuild_features
from jutsu_engine.vision.features import FEATURE_DIM
from test_features import WIDTH, make_hand, place


def toy_dataset(sessions=("a", "b", "c", "d"), per_class=8):
    rng = np.random.default_rng(0)
    lm, y, ss = [], [], []
    for sess in sessions:
        for label, seed in (("ox", 1), ("hare", 5), ("idle", 9)):
            for _ in range(per_class):
                frame = np.full((2, 21, 3), np.nan, dtype=np.float32)
                frame[0] = place(make_hand(seed), 150, 300) + rng.normal(0, 0.5, (21, 3))
                lm.append(frame)
                y.append(label)
                ss.append(sess)
    lm = np.stack(lm)
    n = len(lm)
    return Dataset(rebuild_features(lm, WIDTH), np.array(y), np.array(ss),
                   np.ones(n, np.int8), np.array(["t.npz"] * n), lm)


@pytest.mark.parametrize("name", train.MODEL_NAMES)
def test_every_model_learns_and_gives_probabilities(name):
    ds = toy_dataset()
    model = train.fit_model(name, ds.X, ds.y, ds.sessions)
    assert (model.predict(ds.X) == ds.y).mean() > 0.95
    assert np.allclose(model.predict_proba(ds.X).sum(1), 1.0)


def test_held_out_sessions_never_reach_training(monkeypatch):
    ds = toy_dataset()
    X_aug = ds.X + 1000.0
    seen = {}

    def spy(name, X, y, sessions):
        seen.update(X=X, sessions=sessions)

    monkeypatch.setattr(train, "fit_model", spy)
    train._fit_without(ds, X_aug, "mlp", True, ("a", "c"))
    assert set(seen["sessions"]) == {"b", "d"}
    keep = np.isin(ds.sessions, ["b", "d"])
    assert np.array_equal(seen["X"], np.concatenate([ds.X[keep], X_aug[keep]]))


def test_augment_changes_hands_but_keeps_missing_hands_zero():
    ds = toy_dataset(per_class=1)
    ds.landmarks[0] = np.nan
    out = train.augment(ds.landmarks, WIDTH, np.random.default_rng(0))
    assert out.shape == (len(ds), FEATURE_DIM) and np.isfinite(out).all()
    assert not out[0].any() and not np.allclose(out[1], ds.X[1], atol=1e-3)


def test_augment_without_rotation_or_noise_is_identity():
    ds = toy_dataset(per_class=1)
    out = train.augment(ds.landmarks, WIDTH, np.random.default_rng(0), max_degrees=0, noise=0)
    assert np.allclose(out, ds.X, atol=1e-5)


def test_evaluate_and_reject_too_few_sessions():
    ds = toy_dataset()
    report = train.evaluate(ds, WIDTH, names=("mlp",), n_jobs=1)
    assert report["nested"]["accuracy"] > 0.95 and report["best"][0] == "mlp"
    assert np.sum(report["nested"]["confusion"]) == len(ds)
    with pytest.raises(ValueError, match="at least 4 sessions"):
        train.evaluate(toy_dataset(("a", "b", "c")), WIDTH, n_jobs=1)


def test_worse_model_is_saved_but_not_promoted(tmp_path):
    ds = toy_dataset()
    model = train.fit_model("mlp", ds.X, ds.y, ds.sessions)
    for score, expect in ((0.8, True), (0.7, False), (0.9, True)):
        path, promoted = train.save_model(tmp_path, model, {"nested": {"macro_recall": score}}, ds)
        assert path.exists() and promoted is expect
    latest = joblib.load(tmp_path / train.LATEST_NAME)
    six = ds.subset(ds.y != "hare")
    other = train.fit_model("mlp", six.X, six.y, six.sessions)
    assert train.save_model(tmp_path, other, {"nested": {"macro_recall": 1.0}}, six)[1] is False
    assert latest["version"] == 3 and latest["classes"] == ["hare", "idle", "ox"]


def test_fixed_recipe_still_tests_every_session():
    ds = toy_dataset()
    report = train.evaluate(ds, WIDTH, n_jobs=1, recipe=("svm_rbf", False))
    assert report["best"] == ("svm_rbf", False) and list(report["candidates"]) == ["svm_rbf"]
    assert np.sum(report["nested"]["confusion"]) == len(ds)
