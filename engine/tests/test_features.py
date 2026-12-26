import numpy as np
import pytest

from jutsu_engine.vision.features import (
    FEATURE_DIM,
    OFF_CROSS,
    OFF_PRESENT,
    OFF_SLOT0,
    OFF_SLOT1,
    OFF_WRIST_DIST,
    HAND_BLOCK,
    assign_slots,
    build_feature_vector,
    feature_names,
    finger_angles,
    normalize_hand,
)

WIDTH = 640


def make_hand(seed: int = 0) -> np.ndarray:
    """A plausible-looking hand: wrist at the origin, five slightly curved fingers (pixel units)."""
    rng = np.random.default_rng(seed)
    pts = np.zeros((21, 3), dtype=np.float32)
    bases = [(-40, -30), (-25, -80), (0, -85), (22, -80), (42, -70)]
    for f, (bx, by) in enumerate(bases):
        for k in range(4):
            idx = 1 + f * 4 + k
            pts[idx] = (bx * (1 + 0.1 * k), by - 22 * k, -4 * k)
    pts += rng.normal(0, 0.5, pts.shape).astype(np.float32)
    return pts


def place(pts: np.ndarray, x: float, y: float, scale: float = 1.0) -> np.ndarray:
    out = pts.copy() * scale
    out[:, 0] += x
    out[:, 1] += y
    return out


def test_vector_has_fixed_length_for_all_hand_counts():
    h = make_hand()
    for hands in ([], [place(h, 200, 300)], [place(h, 200, 300), place(make_hand(1), 440, 300)]):
        vec = build_feature_vector(hands, WIDTH)
        assert vec.shape == (FEATURE_DIM,)
        assert vec.dtype == np.float32
        assert np.isfinite(vec).all()


def test_feature_names_match_dim():
    assert len(feature_names()) == FEATURE_DIM


def test_normalisation_ignores_position_and_distance():
    h = make_hand()
    near = normalize_hand(place(h, 100, 100, scale=1.0))
    far_and_moved = normalize_hand(place(h, 400, 250, scale=0.4))
    assert np.allclose(near, far_and_moved, atol=1e-4)


def test_normalisation_keeps_rotation_information():
    h = make_hand()
    theta = np.deg2rad(40)
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]],
                   dtype=np.float32)
    rotated = h @ rot.T
    assert not np.allclose(normalize_hand(h), normalize_hand(rotated), atol=1e-2)


def test_two_hand_vector_is_independent_of_input_order_and_distance():
    a, b = place(make_hand(1), 150, 300), place(make_hand(2), 450, 300)
    v1 = build_feature_vector([a, b], WIDTH)
    v2 = build_feature_vector([b, a], WIDTH)
    assert np.array_equal(v1, v2)

    # Same pose twice as far from the camera (everything scaled about the image origin by 0.5).
    a_far, b_far = a * 0.5, b * 0.5
    v3 = build_feature_vector([a_far, b_far], WIDTH)
    assert np.allclose(v1[OFF_CROSS:OFF_WRIST_DIST + 1], v3[OFF_CROSS:OFF_WRIST_DIST + 1], atol=1e-3)
    assert np.allclose(v1[OFF_SLOT0:OFF_SLOT1 + HAND_BLOCK], v3[OFF_SLOT0:OFF_SLOT1 + HAND_BLOCK], atol=1e-3)


def test_missing_hand_is_zero_filled_with_flags():
    left_only = build_feature_vector([place(make_hand(), 150, 300)], WIDTH)
    assert left_only[OFF_PRESENT] == 1.0 and left_only[OFF_PRESENT + 1] == 0.0
    assert np.all(left_only[OFF_SLOT1:OFF_SLOT1 + HAND_BLOCK] == 0)
    assert np.all(left_only[OFF_CROSS:OFF_WRIST_DIST + 1] == 0)

    # A single hand always lands in slot 0, wherever it is on screen (no jump near the centre).
    right_side = build_feature_vector([place(make_hand(), 500, 300)], WIDTH)
    centre = build_feature_vector([place(make_hand(), 320, 300)], WIDTH)
    assert right_side[OFF_PRESENT] == 1.0 and right_side[OFF_PRESENT + 1] == 0.0
    assert np.allclose(right_side, centre, atol=1e-4)


def test_no_hands_gives_all_zeros():
    assert not build_feature_vector([], WIDTH).any()


def test_slots_are_ordered_left_to_right():
    a, b = place(make_hand(1), 500, 300), place(make_hand(2), 100, 300)
    slots = assign_slots([a, b], WIDTH)
    assert slots[0][0, 0] < slots[1][0, 0]


def test_touching_hands_have_smaller_cross_distances():
    apart = build_feature_vector([place(make_hand(1), 100, 300), place(make_hand(2), 540, 300)], WIDTH)
    close = build_feature_vector([place(make_hand(1), 270, 300), place(make_hand(2), 370, 300)], WIDTH)
    assert close[OFF_WRIST_DIST] < apart[OFF_WRIST_DIST]
    assert close[OFF_CROSS:OFF_WRIST_DIST].mean() < apart[OFF_CROSS:OFF_WRIST_DIST].mean()


def test_degenerate_input_does_not_crash_or_produce_nan():
    zeros = np.zeros((21, 3), dtype=np.float32)
    vec = build_feature_vector([zeros, zeros.copy()], WIDTH)
    assert np.isfinite(vec).all()
    assert np.isfinite(finger_angles(zeros)).all()


def test_straight_finger_has_larger_angle_than_bent_finger():
    straight = make_hand()
    bent = straight.copy()
    # Curl the index finger tip points back toward the palm.
    bent[7] = bent[6] + np.array([30, 10, 0], dtype=np.float32)
    bent[8] = bent[7] + np.array([10, 25, 0], dtype=np.float32)
    s = finger_angles(straight)
    b = finger_angles(bent)
    index_joint_slice = slice(3, 6)
    assert b[index_joint_slice].sum() < s[index_joint_slice].sum()


@pytest.mark.parametrize("n_hands", [0, 1, 2])
def test_extra_hands_are_ignored(n_hands):
    hands = [place(make_hand(i), 100 + 150 * i, 300) for i in range(n_hands + 1)]
    vec = build_feature_vector(hands, WIDTH)
    assert vec.shape == (FEATURE_DIM,)
