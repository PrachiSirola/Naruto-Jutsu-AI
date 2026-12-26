"""Turn hand landmarks into one fixed-length feature vector per frame.

Input hands are (21, 3) arrays in pixel units (x = col, y = row, z = depth scaled like x).

Vector layout (FEATURE_DIM = 184):
    [  0: 63]  slot 0 hand (leftmost on screen): 21 points x (x, y, z), wrist-centred, size-scaled
    [ 63:126]  slot 1 hand (rightmost on screen), same layout
    [126:128]  presence flags for slot 0 and slot 1 (1.0 if that hand is detected)
    [128:153]  5x5 fingertip distances between slot 0 and slot 1 hands (0 if a hand is missing)
    [153:154]  wrist-to-wrist distance between the hands (0 if a hand is missing)
    [154:169]  finger bend angles slot 0 (5 fingers x 3 joints, scaled to 0..1)
    [169:184]  finger bend angles slot 1
Distances are divided by the average hand size so they do not depend on camera distance.
"""

from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
WRIST = 0
MIDDLE_MCP = 9
FINGERTIPS = (4, 8, 12, 16, 20)

# Landmark chain per finger, starting at the wrist.
FINGER_CHAINS = (
    (0, 1, 2, 3, 4),      # thumb
    (0, 5, 6, 7, 8),      # index
    (0, 9, 10, 11, 12),   # middle
    (0, 13, 14, 15, 16),  # ring
    (0, 17, 18, 19, 20),  # pinky
)

HAND_BLOCK = NUM_LANDMARKS * 3            # 63
ANGLES_PER_HAND = len(FINGER_CHAINS) * 3  # 15
CROSS_DIST = len(FINGERTIPS) ** 2         # 25

OFF_SLOT0 = 0
OFF_SLOT1 = HAND_BLOCK
OFF_PRESENT = 2 * HAND_BLOCK                  # 126
OFF_CROSS = OFF_PRESENT + 2                   # 128
OFF_WRIST_DIST = OFF_CROSS + CROSS_DIST       # 153
OFF_ANGLES0 = OFF_WRIST_DIST + 1              # 154
OFF_ANGLES1 = OFF_ANGLES0 + ANGLES_PER_HAND   # 169
FEATURE_DIM = OFF_ANGLES1 + ANGLES_PER_HAND   # 184

_EPS = 1e-6


def hand_scale(pts: np.ndarray) -> float:
    """Hand size = distance from wrist to the base of the middle finger (3D)."""
    return float(max(np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]), _EPS))


def normalize_hand(pts: np.ndarray) -> np.ndarray:
    """Centre on the wrist and divide by hand size. Rotation is intentionally kept."""
    pts = np.asarray(pts, dtype=np.float32).reshape(NUM_LANDMARKS, 3)
    centred = pts - pts[WRIST]
    return (centred / hand_scale(pts)).reshape(-1).astype(np.float32)


def finger_angles(pts: np.ndarray) -> np.ndarray:
    """Bend angle at 3 joints of each finger, as radians / pi in [0, 1] (1 = straight)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(NUM_LANDMARKS, 3)
    out = []
    for chain in FINGER_CHAINS:
        for k in range(3):
            prev_i, mid_i, next_i = chain[k], chain[k + 1], chain[k + 2]
            v1 = pts[prev_i] - pts[mid_i]
            v2 = pts[next_i] - pts[mid_i]
            denom = max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), _EPS)
            cos = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
            out.append(np.arccos(cos) / np.pi)
    return np.asarray(out, dtype=np.float32)


def assign_slots(hands: list[np.ndarray], image_width: int) -> list[np.ndarray | None]:
    """Place hands into 2 slots by on-screen position: slot 0 = left side, slot 1 = right side.

    Two hands: sorted by wrist x. One hand: always slot 0 (left or right is meaningless when
    the tracker merges touching hands). Extra hands beyond two are ignored.
    """
    slots: list[np.ndarray | None] = [None, None]
    valid = [np.asarray(h, dtype=np.float32).reshape(NUM_LANDMARKS, 3) for h in hands][:2]
    if len(valid) == 2:
        valid.sort(key=lambda p: float(p[WRIST, 0]))
        slots[0], slots[1] = valid[0], valid[1]
    elif len(valid) == 1:
        # One hand (or two hands merged into one detection, e.g. palms pressed together):
        # always slot 0, so the vector never jumps between slots near the image centre.
        slots[0] = valid[0]
    return slots


def build_feature_vector(hands: list[np.ndarray], image_width: int) -> np.ndarray:
    """Build the fixed-length (FEATURE_DIM,) float32 vector for one frame."""
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    slots = assign_slots(hands, image_width)

    for slot, pts in enumerate(slots):
        if pts is None:
            continue
        block_off = OFF_SLOT0 if slot == 0 else OFF_SLOT1
        ang_off = OFF_ANGLES0 if slot == 0 else OFF_ANGLES1
        vec[block_off : block_off + HAND_BLOCK] = normalize_hand(pts)
        vec[OFF_PRESENT + slot] = 1.0
        vec[ang_off : ang_off + ANGLES_PER_HAND] = finger_angles(pts)

    a, b = slots
    if a is not None and b is not None:
        mean_scale = (hand_scale(a) + hand_scale(b)) / 2.0
        tips_a = a[list(FINGERTIPS)]
        tips_b = b[list(FINGERTIPS)]
        dists = np.linalg.norm(tips_a[:, None, :] - tips_b[None, :, :], axis=2) / mean_scale
        vec[OFF_CROSS : OFF_CROSS + CROSS_DIST] = dists.reshape(-1)
        vec[OFF_WRIST_DIST] = np.linalg.norm(a[WRIST] - b[WRIST]) / mean_scale

    return vec


def feature_names() -> list[str]:
    """Human-readable name for each position of the vector (useful for debugging and plots)."""
    names: list[str] = []
    for slot in (0, 1):
        for lm in range(NUM_LANDMARKS):
            for axis in "xyz":
                names.append(f"h{slot}_lm{lm}_{axis}")
    names += ["present_h0", "present_h1"]
    for i in range(len(FINGERTIPS)):
        for j in range(len(FINGERTIPS)):
            names.append(f"tipdist_h0f{i}_h1f{j}")
    names.append("wrist_dist")
    for slot in (0, 1):
        for f in range(len(FINGER_CHAINS)):
            for k in range(3):
                names.append(f"angle_h{slot}_f{f}_j{k}")
    assert len(names) == FEATURE_DIM
    return names
