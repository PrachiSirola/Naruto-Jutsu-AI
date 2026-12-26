"""Print what is in the dataset and warn about gaps (per class, per session)."""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from jutsu_engine.config import ALL_CLASSES, IDLE_LABEL, get_settings
from jutsu_engine.training.dataset import clean, load_dataset


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=int, default=300, help="frames wanted per class")
    p.add_argument("--min-sessions", type=int, default=5, help="sittings wanted per class")
    args = p.parse_args()

    s = get_settings()
    raw = load_dataset(s.samples_dir)
    if len(raw) == 0:
        print(f"No samples in {s.samples_dir}. Run: python scripts/record_samples.py")
        return 1
    ds = clean(raw)
    print(f"Samples folder: {s.samples_dir}")
    print(f"Frames: {len(raw)} recorded, {len(ds)} after dropping no-hand frames\n")

    print(f"{'class':<10}{'frames':>8}{'1-hand':>8}{'2-hand':>8}{'no-hand':>9}{'sessions':>10}")
    warnings = []
    for label in ALL_CLASSES:
        all_l = raw.y == label
        kept = ds.y == label
        n_all = int(all_l.sum())
        hc = raw.hands_count[all_l]
        sessions = len(set(raw.sessions[all_l]))
        print(f"{label:<10}{int(kept.sum()):>8}{int((hc == 1).sum()):>8}{int((hc == 2).sum()):>8}"
              f"{int((hc == 0).sum()):>9}{sessions:>10}")
        if n_all == 0:
            warnings.append(f"{label}: no samples yet")
            continue
        if kept.sum() < args.target:
            warnings.append(f"{label}: {int(kept.sum())} usable frames, target {args.target}")
        if sessions < args.min_sessions:
            warnings.append(f"{label}: {sessions} session(s), want {args.min_sessions}+ (vary light, distance, time)")
        if label != IDLE_LABEL and (hc == 0).mean() > 0.3:
            warnings.append(f"{label}: {(hc == 0).mean():.0%} of frames had no hands detected")

    per_session: dict[str, int] = defaultdict(int)
    for sess in raw.sessions:
        per_session[sess] += 1
    print("\nFrames per session:")
    for sess in sorted(per_session):
        print(f"  {sess}: {per_session[sess]}")

    print()
    if warnings:
        print("Gaps to fix:")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("Dataset meets the targets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
