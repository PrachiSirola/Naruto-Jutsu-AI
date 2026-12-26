import json

import pytest

from jutsu_engine.config import get_settings
from jutsu_engine.jutsu import Jutsu, JutsuEngine, Stabilizer, load_jutsus

FPS = 25


def feed(engine, *parts, t=0.0):
    """parts: (label, seconds[, confidence]). Returns (events, end time)."""
    events = []
    for label, seconds, *conf in parts:
        for _ in range(round(seconds * FPS)):
            events += engine.step(t, label, conf[0] if conf else 0.95)
            t += 1 / FPS
    return events, t


def names(events, kind):
    return [e.name for e in events if e.kind == kind]


def make(*recipes, cooldown=4.0, effect=2.0):
    return JutsuEngine([Jutsu(i, i, tuple(s.split()), cooldown, effect) for i, s in recipes])


ABC = ("abc", "ox hare tiger")


def test_sequence_fires_once_and_each_held_seal_counts_once():
    ev, _ = feed(make(ABC), ("ox", 2), ("hare", 1), ("tiger", 5))
    assert names(ev, "seal") == ["ox", "hare", "tiger"] and names(ev, "jutsu") == ["abc"]


def test_brief_unsure_or_idle_frames_never_confirm():
    ev, _ = feed(make(ABC), ("ox", 0.2), ("idle", 1), ("ox", 3, 0.5), ("idle", 3))
    assert ev == []


def test_flicker_does_not_count_a_held_seal_twice_but_release_does():
    s = Stabilizer()
    out, t = [], 0.0
    for label in ["ox"] * 25 + ["snake"] * 4 + ["ox"] * 25 + ["idle"] * 20 + ["ox"] * 25:
        out.append(s.step(t, label, 0.95))
        t += 1 / FPS
    assert [o[0] for o in out if o] == ["ox", "ox"]


def test_camera_stall_does_not_confirm_from_two_frames():
    s = Stabilizer()
    assert s.step(0.0, "ox", 0.95) is None and s.step(5.0, "ox", 0.95) is None


def test_gap_counts_from_release_not_from_confirmation():
    ev, _ = feed(make(ABC), ("ox", 6), ("idle", 2), ("hare", 1), ("tiger", 1))
    assert names(ev, "jutsu") == ["abc"]
    ev, _ = feed(make(ABC), ("ox", 1), ("idle", 4), ("hare", 1), ("tiger", 1))
    assert names(ev, "jutsu") == [] and names(ev, "reset")[0] == "ox"


def test_wrong_seal_resets_but_can_start_a_new_sequence():
    ev, _ = feed(make(ABC), ("ox", 1), ("hare", 1), ("ox", 1), ("hare", 1), ("tiger", 1))
    assert names(ev, "reset") == ["ox hare"] and names(ev, "jutsu") == ["abc"]


def test_reconfirmed_held_seal_does_not_break_the_sequence():
    ev, _ = feed(make(ABC), ("ox", 1), ("hare", 1), ("idle", 0.8), ("hare", 1), ("tiger", 1))
    assert names(ev, "jutsu") == ["abc"] and names(ev, "reset") == []
    ev, _ = feed(make(("twice", "ox ox")), ("ox", 1), ("idle", 0.8), ("ox", 1))
    assert names(ev, "jutsu") == ["twice"]


def test_longer_jutsu_wins_and_shorter_fires_after_the_gap():
    recipes = (("short", "ox hare"), ("long", "ox hare tiger"))
    ev, _ = feed(make(*recipes), ("ox", 1), ("hare", 1), ("tiger", 1))
    assert names(ev, "jutsu") == ["long"]
    ev, _ = feed(make(*recipes), ("ox", 1), ("hare", 1), ("idle", 4))
    assert names(ev, "jutsu") == ["short"]
    ev, _ = feed(make(*recipes), ("ox", 1), ("hare", 1), ("snake", 1))
    assert names(ev, "jutsu") == ["short"]


def test_cooldown_and_effect_lock():
    e = make(("a", "ox"), ("b", "hare"), cooldown=6.0, effect=2.0)
    ev, t = feed(e, ("ox", 1), ("hare", 0.8))                # hare during the effect: ignored
    assert names(ev, "jutsu") == ["a"] and names(ev, "seal") == ["ox"]
    ev, t = feed(e, ("idle", 1.5), ("ox", 1), ("idle", 1), t=t)
    assert names(ev, "cooldown") == ["a"]
    ev, _ = feed(e, ("idle", 3), ("ox", 1), t=t)
    assert names(ev, "jutsu") == ["a"]


def test_project_library_is_valid():
    assert len(load_jutsus(get_settings().jutsus_path)) == 4


@pytest.mark.parametrize("sequences, message", [
    ([["dragon"]], "must use seals"), ([[]], "must use seals"),
    ([["ox", "hare"], ["ox", "hare"]], "hidden inside"),
    ([["hare", "tiger"], ["ox", "hare", "tiger"]], "hidden inside"),
])
def test_bad_library_is_rejected(tmp_path, sequences, message):
    path = tmp_path / "j.json"
    path.write_text(json.dumps([{"id": f"j{i}", "name": "J", "sequence": s, "cooldown_s": 1,
                                 "effect_s": 1} for i, s in enumerate(sequences)]))
    with pytest.raises(ValueError, match=message):
        load_jutsus(path)


def test_seal_started_during_the_effect_counts_if_still_held_when_it_ends():
    e = make(("a", "ox"), ("b", "hare tiger"), effect=2.0)
    ev, t = feed(e, ("ox", 0.5), ("hare", 2.5), ("tiger", 1))   # hare confirmed inside the lock
    assert names(ev, "jutsu") == ["a", "b"]


def test_last_seal_held_through_the_effect_does_not_count_again():
    ev, _ = feed(make(("a", "ox")), ("ox", 10))
    assert names(ev, "seal") == ["ox"] and names(ev, "jutsu") == ["a"]


def seals(engine, *timed):
    """Feed confirmed seals directly, e.g. ("ox", 1.0)."""
    return [e for name, t in timed for e in engine._add(t, name)]


LIBRARY = (("ember", "tiger hare monkey"), ("stone", "ox hare tiger"), ("storm", "snake monkey tiger"))


def test_one_brief_wrong_seal_is_forgiven_and_does_not_start_another_jutsu():
    # From the live log of 2026-12-25: this used to fire storm instead of ember.
    ev = seals(make(*LIBRARY), ("tiger", 43.7), ("hare", 44.9), ("snake", 46.0), ("monkey", 46.5))
    assert names(ev, "resume") == ["tiger hare"] and names(ev, "jutsu") == ["ember"]


def test_slow_or_repeated_wrong_seals_still_reset():
    ev = seals(make(*LIBRARY), ("tiger", 0), ("hare", 1), ("ox", 2), ("monkey", 3.5))
    assert names(ev, "jutsu") == []
    ev = seals(make(*LIBRARY), ("tiger", 0), ("hare", 1), ("ox", 2), ("snake", 2.4), ("monkey", 2.8))
    assert names(ev, "jutsu") == []


def test_only_one_wrong_seal_per_sequence():
    e = make(("long", "ox hare tiger monkey"))
    ev = seals(e, ("ox", 0), ("hare", 1), ("snake", 2), ("tiger", 2.4), ("snake", 3.4), ("monkey", 3.8))
    assert names(ev, "resume") == ["ox hare"] and names(ev, "jutsu") == []


def test_wrong_seal_after_the_first_seal_is_forgiven():
    # Live log of v004: ox to hare was briefly read as snake in five Stone Rampart tries.
    ev = seals(make(*LIBRARY), ("ox", 70.0), ("snake", 71.0), ("hare", 71.3), ("tiger", 72.9))
    assert names(ev, "jutsu") == ["stone"]


def test_leftover_seal_does_not_hijack_a_new_sequence():
    ev = seals(make(*LIBRARY), ("tiger", 0), ("ox", 0.5), ("hare", 1.2), ("tiger", 2.2))
    assert names(ev, "jutsu") == ["stone"]


def test_preview_locks_like_a_real_jutsu():
    e = make(("a", "ox"), effect=2.0)
    assert e.preview(0.0, "a") and not e.preview(1.0, "a") and not e.preview(5.0, "nope")
    ev, _ = feed(e, ("ox", 1.0))
    assert names(ev, "jutsu") == []
