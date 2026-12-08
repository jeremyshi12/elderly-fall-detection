# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""Baseline fall-vs-ADL classifier: StandardScaler -> LogisticRegression.

Reads data/processed/windows.csv (from src/build_features.py) and evaluates
with StratifiedGroupKFold, so every window of a group (UP-Fall: subject,
UR Fall: sequence, since UR Fall has no subject IDs) lands in exactly one test
fold and never in the training folds. Metrics are computed on the pooled
out-of-fold predictions; recall on falls is the headline metric. The final
pipeline is refit on all windows and saved for later use.

Example:
    python src/train_baseline.py --dataset urfall
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from build_features import FEATURES

ROOT = Path(__file__).resolve().parent.parent


def make_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


def metrics(y, pred, prob):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, prob),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="urfall", choices=["urfall", "upfall"])
    parser.add_argument("--windows", type=Path, default=ROOT / "data" / "processed" / "windows.csv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metrics-out", type=Path, default=ROOT / "results" / "baseline_metrics.json")
    parser.add_argument("--cm-out", type=Path, default=ROOT / "results" / "baseline_confusion_matrix.png")
    parser.add_argument("--model-out", type=Path, default=ROOT / "models" / "baseline.joblib")
    args = parser.parse_args()

    df = pd.read_csv(args.windows)
    df = df[df["dataset"] == args.dataset].reset_index(drop=True)
    has_nan = df[FEATURES].isna().any(axis=1)
    dropped = {"fall": int((has_nan & (df["label"] == 1)).sum()), "adl": int((has_nan & (df["label"] == 0)).sum())}
    df = df[~has_nan].reset_index(drop=True)  # windows with < 2 detected frames have no geometry

    group_col = "subject_id" if args.dataset == "upfall" else "trial_id"
    X, y, groups = df[FEATURES].to_numpy(), df["label"].to_numpy(), df[group_col].astype(str).to_numpy()

    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    prob = np.zeros(len(df))
    folds = []
    for k, (tr, te) in enumerate(cv.split(X, y, groups)):
        assert not set(groups[tr]) & set(groups[te]), "group leaked between train and test"
        model = make_pipeline().fit(X[tr], y[tr])
        prob[te] = model.predict_proba(X[te])[:, 1]
        fold_pred = (prob[te] >= 0.5).astype(int)
        folds.append({"fold": k, "test_groups": sorted(set(groups[te])), "n_train": len(tr), "n_test": len(te),
                      "test_fall_windows": int(y[te].sum()),
                      **{m: round(v, 4) for m, v in metrics(y[te], fold_pred, prob[te]).items()}})
    pred = (prob >= 0.5).astype(int)
    pooled = metrics(y, pred, prob)
    cm = confusion_matrix(y, pred, labels=[0, 1])

    result = {
        "dataset": args.dataset,
        "model": "Pipeline(StandardScaler -> LogisticRegression(class_weight='balanced', max_iter=1000))",
        "evaluation": f"StratifiedGroupKFold(n_splits={args.folds}, shuffle=True, random_state={args.seed}), "
                      f"groups = {group_col}; metrics on pooled out-of-fold predictions, threshold 0.5",
        "group_column": group_col,
        "features": FEATURES,
        "n_windows": len(df), "fall_windows": int(y.sum()), "adl_windows": int((y == 0).sum()),
        "dropped_windows_with_nan": dropped,
        "headline_fall_recall": round(pooled["recall"], 4),
        "metrics": {m: round(v, 4) for m, v in pooled.items()},
        "confusion_matrix": {"labels": ["ADL", "Fall"], "rows_true_cols_pred": cm.tolist()},
        "per_fold": folds,
        "fold_mean_std": {m: [round(float(np.mean([f[m] for f in folds])), 4),
                              round(float(np.std([f[m] for f in folds])), 4)]
                          for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]},
    }
    args.metrics_out.write_text(json.dumps(result, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["ADL", "Fall"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Baseline LR, {args.dataset} (out-of-fold)\nfall recall = {pooled['recall']:.3f}")
    fig.tight_layout()
    fig.savefig(args.cm_out, dpi=150)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(make_pipeline().fit(X, y), args.model_out)
    print(json.dumps({k: result[k] for k in ["n_windows", "fall_windows", "adl_windows", "metrics"]}, indent=2))


if __name__ == "__main__":
    main()
