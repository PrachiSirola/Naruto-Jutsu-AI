"""Phase 3: compare classifiers on unseen sessions, then save the best one."""

from __future__ import annotations

import argparse

import numpy as np

from jutsu_engine.config import ALL_CLASSES, IDLE_LABEL, get_settings
from jutsu_engine.training.dataset import clean, load_dataset
from jutsu_engine.training.train import MODEL_NAMES, evaluate, fit_final, save_model

TARGET_RECALL = 0.85
MIN_SESSIONS = 4  # validation leaves out up to 3 sessions at once


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exclude-take", action="append", default=[], metavar="FILE",
                   help="ignore this .npz file name (repeatable), e.g. a take with a wrong label")
    p.add_argument("--exclude-class", action="append", default=[], choices=ALL_CLASSES,
                   help="train without this class (repeatable), e.g. cross")
    p.add_argument("--recipe", choices=[n + a for n in MODEL_NAMES for a in ("", "+aug")],
                   help="skip the model comparison and use this one, e.g. svm_rbf (much faster)")
    p.add_argument("--no-save", action="store_true", help="only evaluate")
    args = p.parse_args()

    s = get_settings()
    ds = clean(load_dataset(s.samples_dir))
    unknown = set(args.exclude_take) - set(ds.takes)
    if unknown:
        p.error(f"no such take: {', '.join(sorted(unknown))}")
    ds = ds.subset(~np.isin(ds.takes, args.exclude_take))
    ds = ds.subset(~np.isin(ds.y, args.exclude_class))
    for c in ALL_CLASSES:
        n = len(set(ds.sessions[ds.y == c]))
        if n < MIN_SESSIONS and c not in args.exclude_class:
            print(f"Leaving out {c}: {n} session(s), needs {MIN_SESSIONS}+")
            ds = ds.subset(ds.y != c)
    print(f"{len(ds)} frames, {len(set(ds.sessions))} sessions. Every score is on unseen sessions.\n")

    recipe = (args.recipe.removesuffix("+aug"), args.recipe.endswith("+aug")) if args.recipe else None
    report = evaluate(ds, s.frame_width, recipe=recipe)
    classes = report["classes"]
    print(f"{'model':<20}{'accuracy':>9}{'macro':>8}" + "".join(f"{c:>8}" for c in classes))
    rows = list(report["candidates"].items()) + [("NESTED (honest)", report["nested"])]
    for name, r in rows:
        print(f"{name:<20}{r['accuracy']:>9.1%}{r['macro_recall']:>8.1%}"
              + "".join(f"{r['recall'][c]:>8.1%}" for c in classes))

    best = report["candidates"][report["best_label"]]
    print(f"\nBest: {report['best_label']}. Macro recall per test session:")
    for sess, v in best["per_session"].items():
        print(f"  {sess}: {v:.1%}")
    print("\nConfusion matrix of the best model (row = true, column = predicted):")
    print(" " * 8 + "".join(f"{c:>8}" for c in classes))
    for c, row in zip(classes, best["confusion"]):
        print(f"{c:<8}" + "".join(f"{v:>8}" for v in row))
    if best["confident_accuracy"] is not None:
        print(f"\nAt confidence >= 0.80: {best['confident_share']:.1%} of frames, "
              f"{best['confident_accuracy']:.1%} of them correct")

    low = [c for c in classes if c != IDLE_LABEL and report["nested"]["recall"][c] < TARGET_RECALL]
    print(f"Below the {TARGET_RECALL:.0%} recall target: {', '.join(low) or 'none'}")

    if not args.no_save:
        path, promoted = save_model(s.hand_model_path.parent, fit_final(ds, s.frame_width, report["best"]),
                                    report, ds)
        print(f"\nSaved {path}" + (" (now latest)" if promoted else " (NOT latest: worse than the current one, or it knows different seals)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
