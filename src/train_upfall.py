# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""Step 3E: leave-one-subject-out (LOSO) training and evaluation on UP-Fall.

Data: UP-Fall windows from src/build_features.py (18 frames, ~1 s; windows with
no pose dropped). Evaluation: LeaveOneGroupOut by subject, 17 folds; each fold
trains on 16 subjects and tests on the held-out one.

Models: logistic regression, random forest, RBF SVC (Step 3C Part A settings)
and the PyTorch MLP (same architecture and settings as 3C, 3 training seeds;
its early-stopping split is by subject). Winner = highest mean fall recall
across subjects, tie-break on F1.

Also: per-activity predicted-fall rates (do standing/sitting false alarms go
away when the training data includes still ADL?), and reverse transfer: the
winner refit on all UP-Fall windows, saved to models/upfall_model.joblib, and
evaluated once on the 625 UR Fall windows.

Example:
    python src/train_upfall.py
    python src/train_upfall.py --models logreg rf svc   # without the MLP
"""

import argparse
import json
import time
import warnings

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

from build_features import FEATURES
from modeling import (METRICS, MODEL_NAMES, ROOT, WINDOWS, evaluate, fit_params_for, load_windows, make_model,
                      scores)
from upfall_check import ACTIVITIES

warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated")
UPFALL_WINDOWS = ROOT / "data" / "processed" / "windows_upfall.csv"
SEEDS = [0, 1, 2]


def per_activity_rates(df, pred):
    return {f"{int(a)} {ACTIVITIES[int(a)]}": round(float(pred[(df["activity_id"] == a).to_numpy()].mean()), 4)
            for a in sorted(df["activity_id"].unique())}


def run_model(name, df, X, y, groups, folds, subjects):
    """LOSO for one model; for the MLP, every number is the mean over SEEDS."""
    runs = []
    for seed in (SEEDS if name == "mlp" else [None]):
        make = (lambda: make_model("mlp", random_state=seed)) if name == "mlp" else (lambda: make_model(name))
        prob, per_fold = evaluate(make, X, y, folds, fit_params_for(name, groups))
        pred = (prob >= 0.5).astype(int)
        runs.append({
            "per_subject": {s: f for s, f in zip(subjects, per_fold)},
            "pooled": scores(y, pred, prob),
            "per_activity_predicted_fall": per_activity_rates(df, pred),
            "adl_false_alarm_rate": float(pred[y == 0].mean()),
        })
    avg = lambda vals: round(float(np.mean(vals)), 4)
    per_subject = {s: {m: avg([r["per_subject"][s][m] for r in runs]) for m in METRICS} for s in subjects}
    return {
        "seeds": len(runs),
        "mean_over_subjects": {m: avg([v[m] for v in per_subject.values()]) for m in METRICS},
        "std_over_subjects": {m: round(float(np.std([v[m] for v in per_subject.values()])), 4) for m in METRICS},
        "pooled": {m: avg([r["pooled"][m] for r in runs]) for m in METRICS},
        "adl_false_alarm_rate": avg([r["adl_false_alarm_rate"] for r in runs]),
        "per_activity_predicted_fall": {a: avg([r["per_activity_predicted_fall"][a] for r in runs])
                                        for a in runs[0]["per_activity_predicted_fall"]},
        "per_subject": per_subject,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    args = parser.parse_args()
    t0 = time.time()

    df = load_windows(UPFALL_WINDOWS, dataset="upfall")
    X, y, groups = df[FEATURES].to_numpy(), df["label"].to_numpy(), df["subject_id"].astype(int).to_numpy()
    folds = list(LeaveOneGroupOut().split(X, y, groups))
    subjects = [str(int(groups[te][0])) for _, te in folds]
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])

    results = {}
    for name in args.models:
        results[name] = run_model(name, df, X, y, groups, folds, subjects)
        r = results[name]["mean_over_subjects"]
        print(f"{name:6s} recall {r['recall']:.3f} f1 {r['f1']:.3f} precision {r['precision']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    ranked = sorted(results, key=lambda n: (results[n]["mean_over_subjects"]["recall"],
                                            results[n]["mean_over_subjects"]["f1"]), reverse=True)
    winner = ranked[0]
    margin = ({m: round(results[winner]["mean_over_subjects"][m] - results[ranked[1]]["mean_over_subjects"][m], 4)
               for m in ("recall", "f1")} if len(ranked) > 1 else None)

    # Reference: the frozen UR Fall model on the same UP-Fall windows (Step 3D)
    ur_ref = json.loads((ROOT / "results" / "upfall_external_check.json").read_text())
    ref = {"precision": ur_ref["metrics"]["precision"], "recall": ur_ref["metrics"]["recall"],
           "f1": ur_ref["metrics"]["f1"], "accuracy": ur_ref["metrics"]["accuracy"],
           "roc_auc": ur_ref["metrics"]["roc_auc"],
           "A7_standing_predicted_fall": ur_ref["per_activity"]["7 standing"]["rate_predicted_fall"],
           "A8_sitting_predicted_fall": ur_ref["per_activity"]["8 sitting"]["rate_predicted_fall"]}
    w = results[winner]
    still_fix = {
        "ur_trained_on_upfall": ref,
        "upfall_trained_loso": {"precision": w["pooled"]["precision"], "recall": w["pooled"]["recall"],
                                "f1": w["pooled"]["f1"], "accuracy": w["pooled"]["accuracy"],
                                "roc_auc": w["pooled"]["roc_auc"],
                                "A7_standing_predicted_fall": w["per_activity_predicted_fall"]["7 standing"],
                                "A8_sitting_predicted_fall": w["per_activity_predicted_fall"]["8 sitting"]},
    }

    # Reverse transfer: winner refit on all UP-Fall windows (seed 0 for the MLP), tested once on UR Fall
    final = make_model(winner, **({"random_state": 0} if winner == "mlp" else {}))
    final.fit(df[FEATURES], y, **fit_params_for(winner, groups))
    joblib.dump(final, ROOT / "models" / "upfall_model.joblib")
    ur = load_windows(WINDOWS, dataset="urfall")
    ur_prob = final.predict_proba(ur[FEATURES])[:, 1]
    ur_pred = (ur_prob >= 0.5).astype(int)
    reverse = {"train": f"UP-Fall, all {len(df)} windows, 17 subjects", "test": f"UR Fall, {len(ur)} windows",
               "model": f"{MODEL_NAMES[winner]}" + (" (seed 0)" if winner == "mlp" else ""),
               **{m: round(v, 4) for m, v in scores(ur["label"].to_numpy(), ur_pred, ur_prob).items()},
               "confusion_matrix": {"labels": ["ADL", "Fall"], "rows_true_cols_pred":
                                    confusion_matrix(ur["label"], ur_pred, labels=[0, 1]).tolist()}}

    out = {
        "data": f"UP-Fall Camera 1 trial 1, {len(df)} windows with pose ({int(y.sum())} fall / "
                f"{int((y == 0).sum())} ADL), 18 frames (~1 s), 17 subjects",
        "evaluation": "LeaveOneGroupOut by subject (17 folds), threshold 0.5; MLP numbers averaged over seeds "
                      f"{SEEDS}",
        "models_run": args.models,
        "winner_rule": "highest mean fall recall across subjects; tie-break on mean F1",
        "winner": winner, "runner_up": ranked[1] if len(ranked) > 1 else None, "margin_vs_runner_up": margin,
        "still_adl_comparison": still_fix,
        "reverse_transfer_upfall_to_urfall": reverse,
        "saved_model": "models/upfall_model.joblib",
        "models": {n: {"name": MODEL_NAMES[n], **r} for n, r in results.items()},
    }
    (ROOT / "results" / "upfall_loso_metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"winner {winner}, margin {margin}; reverse transfer recall {reverse['recall']} "
          f"precision {reverse['precision']} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
