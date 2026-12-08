"""Train / evaluate models from the command line.

    python train.py static              letters (imports the original dataset on first run)
    python train.py motion              motion signs recorded in Data Studio
    python train.py all                 both
    python train.py benchmark           original vs new pipeline on held-out data (writes reports/)

Reports (per-class precision/recall, confusion matrices) are written to ./reports.
"""
from __future__ import annotations

import argparse
import logging
import sys

from signlang import config
from signlang.config import MotionTrainConfig, StaticTrainConfig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["static", "motion", "all", "benchmark"])
    ap.add_argument("--classifier", default=None, help="static: extratrees | svc | logreg | et+lr")
    ap.add_argument("--exclude", nargs="*", default=None, help="static: classes to leave out (default: auto)")
    ap.add_argument("--no-eval", action="store_true", help="skip cross-validation (faster)")
    ap.add_argument("--epochs", type=int, default=None, help="motion: training epochs")
    ap.add_argument("--copies", type=int, default=20, help="motion: augmented copies per clip")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    try:
        if args.what in ("static", "all"):
            from signlang.training.train_static import DEFAULT_CLASSIFIER, auto_exclude, train_static
            exclude = set(args.exclude) if args.exclude is not None else auto_exclude()
            print("== Static letters ==")
            train_static(StaticTrainConfig(), classifier=args.classifier or DEFAULT_CLASSIFIER,
                         exclude=exclude, evaluate=not args.no_eval)
        if args.what in ("motion", "all"):
            from signlang.training.train_motion import train_motion
            cfg = MotionTrainConfig()
            if args.epochs:
                cfg.epochs = args.epochs
            print("== Motion signs ==")
            train_motion(cfg, copies=args.copies, evaluate=not args.no_eval)
        if args.what == "benchmark":
            from signlang.training.benchmark import run_benchmark
            print("== Benchmark: original vs new ==")
            run_benchmark()
    except Exception as exc:          # clear message instead of a traceback for expected problems
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        if "--debug" in sys.argv:
            raise
        return 1
    print(f"\nReports written to {config.REPORTS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
