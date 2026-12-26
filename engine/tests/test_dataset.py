import numpy as np
import pytest

from jutsu_engine.training.dataset import (
    clean,
    count_samples,
    load_dataset,
    rebuild_features,
    split_by_session,
)
from jutsu_engine.training.recorder import Phase, TakeRecorder
from jutsu_engine.vision.features import FEATURE_DIM
from test_features import WIDTH, make_hand, place

LABELS = ("ox", "hare", "idle")


def two_hands():
    return [place(make_hand(1), 150, 300), place(make_hand(2), 450, 300)]


def run_take(rec, label, t0, hands_fn=two_hands, fps=30):
    """Drive a take with a fake clock; returns the SavedTake."""
    assert rec.start(label, t0)
    t, saved = t0, None
    while saved is None and t < t0 + 20:
        saved = rec.step(t, hands_fn(), WIDTH)
        t += 1.0 / fps
    return saved


@pytest.fixture
def rec(tmp_path):
    return TakeRecorder(tmp_path, "s1", LABELS, note="test", countdown_s=3.0, hold_s=5.0)


def test_phases_follow_countdown_then_recording_then_saved(rec):
    assert rec.phase == Phase.READY
    rec.start("ox", 0.0)
    assert rec.phase == Phase.COUNTDOWN
    rec.step(1.0, two_hands(), WIDTH)
    assert rec.phase == Phase.COUNTDOWN and rec.frames_recorded == 0   # no frames during countdown
    assert rec.seconds_left(1.0) == pytest.approx(2.0)
    rec.step(3.1, two_hands(), WIDTH)
    assert rec.phase == Phase.RECORDING and rec.frames_recorded == 1
    assert rec.step(8.2, two_hands(), WIDTH) is not None               # 5 s after recording began
    assert rec.phase == Phase.READY


def test_take_saves_about_hold_seconds_of_frames(rec):
    take = run_take(rec, "ox", 0.0)
    assert 140 <= take.frames <= 160          # ~5 s at 30 fps
    assert take.empty_frames == 0
    assert take.path.exists()


def test_start_is_ignored_while_busy_and_rejects_unknown_labels(rec):
    assert rec.start("ox", 0.0)
    assert rec.start("hare", 0.1) is False
    with pytest.raises(ValueError):
        TakeRecorder("x", "s", LABELS).start("dragon", 0.0)


def test_cancel_discards_without_saving(rec, tmp_path):
    rec.start("ox", 0.0)
    rec.step(3.5, two_hands(), WIDTH)
    rec.cancel()
    assert rec.phase == Phase.READY and not list(tmp_path.glob("*/*.npz"))


def test_roundtrip_shapes_and_metadata(rec, tmp_path):
    take = run_take(rec, "hare", 0.0)
    ds = load_dataset(tmp_path)
    assert ds.X.shape == (take.frames, FEATURE_DIM)
    assert set(ds.y) == {"hare"} and set(ds.sessions) == {"s1"}
    assert (ds.hands_count == 2).all()
    with np.load(take.path) as d:
        assert str(d["note"]) == "test" and bool(d["mirror"]) is True
        assert d["landmarks"].shape == (take.frames, 2, 21, 3)


def test_rebuilding_features_from_landmarks_matches_saved(rec, tmp_path):
    run_take(rec, "ox", 0.0)
    saved = load_dataset(tmp_path)
    rebuilt = load_dataset(tmp_path, rebuild=True)
    assert np.allclose(saved.X, rebuilt.X, atol=1e-5)


def test_rebuild_handles_missing_hands():
    lm = np.full((2, 2, 21, 3), np.nan, dtype=np.float32)
    lm[0, 0] = place(make_hand(), 150, 300)
    out = rebuild_features(lm, WIDTH)
    assert out.shape == (2, FEATURE_DIM) and np.isfinite(out).all()
    assert not out[1].any()                       # frame with no hands is all zeros


def test_clean_drops_empty_frames_except_idle(rec, tmp_path):
    run_take(rec, "ox", 0.0, hands_fn=lambda: [])            # seal with no hands detected
    run_take(rec, "idle", 30.0, hands_fn=lambda: [])         # idle with no hands is valid
    ds = load_dataset(tmp_path)
    kept = clean(ds)
    assert "ox" not in set(kept.y) and "idle" in set(kept.y)


def test_split_by_session_has_no_overlap(tmp_path):
    for sess in ("a", "b", "c"):
        r = TakeRecorder(tmp_path, sess, LABELS)
        run_take(r, "ox", 0.0)
    ds = load_dataset(tmp_path)
    train, test = split_by_session(ds, ["c"])
    assert set(test.sessions) == {"c"} and set(train.sessions) == {"a", "b"}
    assert len(train) + len(test) == len(ds)


def test_undo_deletes_last_take_only(rec, tmp_path):
    first = run_take(rec, "ox", 0.0)
    second = run_take(rec, "hare", 30.0)
    undone = rec.undo_last()
    assert undone.path == second.path and not second.path.exists() and first.path.exists()


def test_count_samples(rec, tmp_path):
    run_take(rec, "ox", 0.0)
    run_take(rec, "ox", 30.0)
    info = count_samples(tmp_path)["ox"]
    assert info["takes"] == 2 and info["sessions"] == {"s1"} and info["frames"] > 250
