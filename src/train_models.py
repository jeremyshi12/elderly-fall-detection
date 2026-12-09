# AI attribution: Initial implementation generated with Claude Code.
# Later changes by Jeremy Shi: dropped the unused OOF dict, reused the Part A
# runs in the seed check, one summarize() per tuned model. See ATTRIBUTION.md.
"""Step 3C: model comparison (Part A), tuning (Part B), explainability (Part D).

Part A  Logistic regression, random forest, RBF SVC and a PyTorch MLP on the same
        625 UR Fall windows and the same 5 sequence-grouped folds as the baseline.
        Winner = highest mean fall recall across folds; tie-break on F1.
Part B  GridSearchCV for logistic regression (the C sweep = regularization sweep)
        and the winner, nested: the inner CV is also grouped by sequence and only
        sees the outer training fold. The tuned winner is refit on all windows
        and saved to models/best_model.joblib.
Part D  Permutation importance of the tuned winner (on held-out folds) and the
        standardized logistic-regression coefficients.

Also writes the tuned winner's out-of-fold predictions for the error analysis.

Example:
    python src/train_models.py
"""

import json
import time
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from build_features import FEATURES
from modeling import (METRICS, MODEL_NAMES, ROOT, baseline_folds, evaluate, fit_params_for, load_windows,
                      make_model, scores, summarize)

RESULTS = ROOT / "results"
warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated")
GRIDS = {
    "logreg": {"clf__C": [0.01, 0.1, 1, 10]},
    "rf": {"n_estimators": [100, 300], "max_depth": [3, 5, 10, None]},
    "svc": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]},
    "mlp": {"clf__hidden": [16, 32, 64], "clf__lr": [1e-3, 1e-2], "clf__weight_decay": [1e-4, 1e-2]},
}
SCORING = {"f1": "f1", "recall": "recall", "roc_auc": "roc_auc"}
REFIT = "f1"  # recall alone rewards calling everything a fall; F1 keeps precision in the objective

# Reference categorical palette, slots 1-4
COLORS = {"logreg": "#2a78d6", "rf": "#eb6834", "svc": "#1baf7a", "mlp": "#eda100"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


def pick_winner(results):
    ranked = sorted(results, key=lambda n: (results[n]["mean"]["recall"], results[n]["mean"]["f1"]), reverse=True)
    w, r = ranked[0], ranked[1]
    margin = {m: round(results[w]["mean"][m] - results[r]["mean"][m], 4) for m in ("recall", "f1")}
    return w, r, margin


def grid_search(name, cv, X, y, groups):
    gs = GridSearchCV(make_model(name), GRIDS[name], scoring=SCORING, refit=REFIT, cv=cv,
                      n_jobs=1 if name in ("mlp", "rf") else -1)
    gs.fit(X, y, groups=groups, **fit_params_for(name, groups))
    return gs


def nested_tuning(name, X, y, groups, folds):
    """Outer = the baseline folds; inner = grouped 4-fold CV inside each outer training fold."""
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=1)
    prob, per_fold, chosen, models = np.zeros(len(y)), [], [], []
    for tr, te in folds:
        gs = grid_search(name, inner, X[tr], y[tr], groups[tr])
        prob[te] = gs.predict_proba(X[te])[:, 1]
        per_fold.append(scores(y[te], (prob[te] >= 0.5).astype(int), prob[te]))
        chosen.append({k: v for k, v in gs.best_params_.items()})
        models.append(gs.best_estimator_)
    return prob, per_fold, chosen, models


def grid_table(gs):
    cv = gs.cv_results_
    return [{"params": p, **{f"mean_{m}": round(float(cv[f"mean_test_{m}"][i]), 4) for m in SCORING}}
            for i, p in enumerate(cv["params"])]


def plot_comparison(results, path):
    labels = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall (falls)", "f1": "F1",
              "roc_auc": "ROC-AUC"}
    names = list(results)
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    width = 0.19
    for i, m in enumerate(METRICS):
        if m in ("recall", "f1"):  # highlight band behind the two decision metrics
            ax.axvspan(i - 0.46, i + 0.46, color="#f0efec", zorder=0, lw=0)
    for j, n in enumerate(names):
        xs = np.arange(len(METRICS)) + (j - 1.5) * width
        means = [results[n]["mean"][m] for m in METRICS]
        stds = [results[n]["std"][m] for m in METRICS]
        ax.bar(xs, means, width * 0.9, color=COLORS[n], label=MODEL_NAMES[n], zorder=2)
        ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor=INK2, elinewidth=1, capsize=2, zorder=3)
        for x, v, sd, m in zip(xs, means, stds, METRICS):
            if m in ("recall", "f1"):  # label sits above the error bar, so they never collide
                ax.text(x, v + sd + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK,
                        rotation=90)
    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels([labels[m] for m in METRICS], color=INK)
    for t in ax.get_xticklabels():
        if t.get_text() in ("Recall (falls)", "F1"):
            t.set_fontweight("bold")
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Mean across 5 sequence-grouped folds (± std)", color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=1)
    ax.tick_params(colors=MUTED)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), labelcolor=INK)
    ax.set_title("Model comparison on UR Fall windows (shaded: recall and F1 decide the winner)",
                 color=INK, fontsize=11, pad=30)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_importance(winner, perm, coefs, path):
    panels = [(f"{MODEL_NAMES[winner]} (tuned): permutation importance\nmean drop in ROC-AUC on held-out folds",
               perm, False)]
    if winner != "logreg":
        panels.append(("Logistic regression (tuned): coefficients\non standardized features", coefs, True))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.4), facecolor=SURFACE)
    for ax, (title, vals, signed) in zip(np.atleast_1d(axes), panels):
        top = sorted(vals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10][::-1]
        names, v = [k for k, _ in top], np.array([x for _, x in top])
        colors = [("#eb6834" if x > 0 else "#2a78d6") if signed else "#2a78d6" for x in v]
        ax.set_facecolor(SURFACE)
        ax.barh(names, v, color=colors, height=0.7, zorder=2)
        ax.axvline(0, color="#c3c2b7", lw=1)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=1)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        for t in ax.get_yticklabels():
            t.set_color(INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(title, color=INK, fontsize=10)
        if signed:
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color="#eb6834", label="pushes toward fall"),
                               Patch(color="#2a78d6", label="pushes toward ADL")],
                      frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8,
                      labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    t0 = time.time()
    df = load_windows()
    X, y, groups = df[FEATURES].to_numpy(), df["label"].to_numpy(), df["trial_id"].to_numpy()
    folds = baseline_folds(df)  # asserts identical test sequences to the 3B baseline

    # Part A: untuned comparison
    results = {}
    for name in MODEL_NAMES:
        prob, per_fold = evaluate(lambda: make_model(name), X, y, folds, fit_params_for(name, groups))
        results[name] = summarize(per_fold, y, prob)
        print(f"A {name:6s} recall {results[name]['mean']['recall']:.3f} f1 {results[name]['mean']['f1']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    base = json.loads((RESULTS / "baseline_metrics.json").read_text())["fold_mean_std"]
    assert abs(results["logreg"]["mean"]["recall"] - base["recall"][0]) < 1e-3, "logreg differs from baseline"
    winner, runner_up, margin = pick_winner(results)
    # the MLP depends on its random init; LR is deterministic, so its Part A run stands for all
    # 5 "seeds", and the MLP's seed 0 is exactly the Part A run — only seeds 1-4 are new work
    logreg_entry = {m: [results["logreg"]["mean"][m]] * 3 for m in ("recall", "f1")}
    mlp_seeds = [results["mlp"]["mean"]]
    for seed in range(1, 5):
        prob, per_fold = evaluate(lambda: make_model("mlp", random_state=seed), X, y, folds,
                                  fit_params_for("mlp", groups))
        mlp_seeds.append(summarize(per_fold, y, prob)["mean"])
    mlp_entry = {m: [round(float(np.mean([s[m] for s in mlp_seeds])), 4),
                     round(float(min(s[m] for s in mlp_seeds)), 4),
                     round(float(max(s[m] for s in mlp_seeds)), 4)] for m in ("recall", "f1")}
    seed_check = {"mlp": mlp_entry, "logreg": logreg_entry}  # key order kept stable in the JSON
    comparison = {
        "data": f"UR Fall, {len(df)} windows ({int(y.sum())} fall / {int((y == 0).sum())} ADL), 14 features",
        "folds": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0) by sequence, identical to 3B",
        "threshold": 0.5, "winner_rule": "highest mean fall recall; tie-break on mean F1",
        "winner": winner, "runner_up": runner_up, "margin_vs_runner_up": margin,
        "models": {n: {"name": MODEL_NAMES[n], **r} for n, r in results.items()},
        "seed_check_untuned_mean_min_max": seed_check,
    }
    (RESULTS / "model_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    plot_comparison(results, RESULTS / "model_comparison.png")
    print(f"winner {winner} (runner-up {runner_up}, margin {margin})", flush=True)

    # Part B: nested tuning of logreg + winner; final grid on all windows with the baseline folds
    tuning, tuned_models = {}, {}
    for name in dict.fromkeys(["logreg", winner]):
        prob, per_fold, chosen, fold_models = nested_tuning(name, X, y, groups, folds)
        final = grid_search(name, folds, df[FEATURES], y, groups)  # DataFrame keeps feature names
        tuned = summarize(per_fold, y, prob)
        tuning[name] = {
            "grid": GRIDS[name], "refit_metric": REFIT,
            "best_params_per_outer_fold": chosen,
            "final_best_params": final.best_params_,
            "final_grid_scores": grid_table(final),
            "untuned": results[name]["mean"],
            "tuned_nested": tuned["mean"],
            "tuned_nested_std": tuned["std"],
            "delta_tuned_minus_untuned": {m: round(tuned["mean"][m] - results[name]["mean"][m], 4)
                                          for m in METRICS},
        }
        tuned_models[name] = (final.best_estimator_, prob, fold_models)
        print(f"B {name:6s} best {final.best_params_} tuned recall {tuning[name]['tuned_nested']['recall']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    best_model, winner_prob, winner_fold_models = tuned_models[winner]
    joblib.dump(best_model, ROOT / "models" / "best_model.joblib")
    (RESULTS / "tuning_results.json").write_text(json.dumps({
        "evaluation": "nested CV: outer = the 5 baseline folds; inner = StratifiedGroupKFold(4) by sequence "
                      "within each outer training fold; final params chosen by GridSearchCV over the 5 baseline "
                      "folds on all windows",
        "winner": winner, "best_model_path": "models/best_model.joblib", "feature_order": FEATURES,
        "models": tuning}, indent=2) + "\n")

    # Error-analysis input: tuned winner's out-of-fold predictions
    fold_id = np.zeros(len(y), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_id[te] = k
    pd.DataFrame({"trial_id": df["trial_id"], "window_idx": df["window_idx"], "start_frame": df["start_frame"],
                  "label": y, "prob_fall": winner_prob.round(4), "pred": (winner_prob >= 0.5).astype(int),
                  "fold": fold_id}).to_csv(RESULTS / "winner_oof_predictions.csv", index=False)

    # Part D: permutation importance of the tuned winner on each held-out fold, averaged
    imp = np.zeros(len(FEATURES))
    for model, (_, te) in zip(winner_fold_models, folds):
        r = permutation_importance(model, X[te], y[te], scoring="roc_auc", n_repeats=20, random_state=0)
        imp += r.importances_mean / len(folds)
    perm = dict(zip(FEATURES, imp.round(4)))
    lr = tuned_models["logreg"][0]
    coefs = dict(zip(FEATURES, lr.named_steps["clf"].coef_[0].round(4)))
    (RESULTS / "feature_importance.json").write_text(json.dumps({
        "winner_permutation_importance_roc_auc_drop": dict(sorted(perm.items(), key=lambda kv: -kv[1])),
        "logreg_standardized_coefficients": dict(sorted(coefs.items(), key=lambda kv: -abs(kv[1]))),
        "note": "positive coefficient = pushes toward fall"}, indent=2, default=float) + "\n")
    plot_importance(winner, perm, coefs, RESULTS / "feature_importance.png")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
