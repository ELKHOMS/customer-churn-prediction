"""Command line.

python -m churn train                 # compare models, tune, save to models/
python -m churn predict customers.csv --out scored.csv
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import modeling
from .data import SchemaError, load_clean
from .predict import score


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m churn")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train, compare and save the model")
    t.add_argument("--tune-iter", type=int, default=20)
    t.add_argument("--cv", type=int, default=5)
    p = sub.add_parser("predict", help="score a CSV of customers")
    p.add_argument("file")
    p.add_argument("--out", default="predictions.csv")
    args = ap.parse_args(argv)

    if args.cmd == "train":
        res = modeling.train_and_select(load_clean(), tune_iter=args.tune_iter, cv_splits=args.cv)
        modeling.save(res)
        cols = ["model", "roc_auc", "pr_auc", "precision", "recall", "f1"]
        print("Cross-validation (training set, 5 folds):")
        print(res.cv_table[cols].round(3).to_string(index=False))
        m = res.test_metrics
        print(f"\nBest: {res.best_name}  threshold={res.threshold:.3f}  params={res.best_params}")
        print(
            f"Test set: ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  precision {m['precision']:.3f}  "
            f"recall {m['recall']:.3f}  F1 {m['f1']:.3f}"
        )
        print(f"Baseline PR-AUC (no model): {res.baseline_test_metrics['pr_auc']:.3f}")
        return 0

    model = modeling.load()
    try:
        raw = pd.read_csv(args.file)
        scored = score(model.pipeline, raw, model.threshold)
    except (SchemaError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    scored.to_csv(args.out, index=False)
    print(f"Scored {len(scored):,} customers -> {args.out}")
    print(scored["risk_band"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
