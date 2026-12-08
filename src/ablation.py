# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""Step 3C Part C: ablation of the tuned winner on two independent axes.

Axis 1, feature set (30-frame windows, the 625 baseline windows and folds):
  (a) all 14 features, (b) without missingness features, (c) without
  speed/velocity features.
Axis 2, window length (all features): 15, 30 and 60 frames, stride = half the
  window, rebuilt by src/build_features.py --window. Every sequence keeps the
  fold it has in the baseline, so all rows share the same sequence-level folds.

The winner and its tuned hyperparameters come from results/tuning_results.json
and are held fixed (not re-tuned per cell). An MLP's result moves with its
random initialization, so for the MLP every cell is run with 5 training seeds
and reported as the mean (and spread) over seeds.

Example:
    python src/build_features.py --datasets urfall --window 15 \
        --output data/processed/windows_w15.csv --summary data/processed/windows_w15_summary.json
    python src/build_features.py --datasets urfall --window 60 \
        --output data/processed/windows_w60.csv --summary data/processed/windows_w60_summary.json
    python src/ablation.py
"""

import json

import numpy as np

from build_features import FEATURES
from modeling import (MODEL_NAMES, ROOT, baseline_folds, evaluate, fit_params_for, fold_of_sequence, folds_from_map,
                      load_windows, make_model, summarize)

MISSINGNESS = ["missing_rate", "longest_missing_run_s"]
SPEED = ["hip_vel_max_drop", "hip_vel_mean", "kp_speed_mean", "kp_speed_max"]
SEEDS = [0, 1, 2, 3, 4]


def run(df, features, folds, name, params):
    X, y, groups = df[features].to_numpy(), df["label"].to_numpy(), df["trial_id"].to_numpy()
    per_seed = []
    for seed in (SEEDS if name == "mlp" else [0]):
        seed_params = {**params, "clf__random_state": seed} if name == "mlp" else params
        prob, per_fold = evaluate(lambda: make_model(name).set_params(**seed_params), X, y, folds,
                                  fit_params_for(name, groups))
        per_seed.append(summarize(per_fold, y, prob)["mean"])
    out = {"n_windows": len(df), "fall_windows": int(y.sum()), "n_features": len(features), "seeds": len(per_seed)}
    for m in ("recall", "f1", "precision", "roc_auc"):
        vals = [s[m] for s in per_seed]
        out[m] = round(float(np.mean(vals)), 4)
        out[f"{m}_seed_range"] = [round(min(vals), 4), round(max(vals), 4)]
    return out


def main():
    tuning = json.loads((ROOT / "results" / "tuning_results.json").read_text())
    name = tuning["winner"]
    params = tuning["models"][name]["final_best_params"]
    df = load_windows()
    folds = baseline_folds(df)
    seq_fold = fold_of_sequence(df, folds)

    axis1 = {
        "a_all_features": run(df, FEATURES, folds, name, params),
        "b_without_missingness": run(df, [f for f in FEATURES if f not in MISSINGNESS], folds, name, params),
        "c_without_speed_velocity": run(df, [f for f in FEATURES if f not in SPEED], folds, name, params),
    }
    axis2 = {}
    for w in (15, 30, 60):
        path = ROOT / "data" / "processed" / ("windows.csv" if w == 30 else f"windows_w{w}.csv")
        dw = load_windows(path)
        dw = dw[dw["trial_id"].isin(seq_fold)].reset_index(drop=True)  # sequences without a window drop out
        axis2[f"{w}_frames"] = {"window_frames": w, "stride_frames": w // 2, "seconds": w / 30,
                                **run(dw, FEATURES, folds_from_map(dw, seq_fold), name, params)}
    for k, v in {**axis1, **axis2}.items():
        print(f"{k:26s} n={v['n_windows']:4d} recall {v['recall']:.3f} {v['recall_seed_range']} "
              f"f1 {v['f1']:.3f} {v['f1_seed_range']}")

    out = {
        "model": f"{MODEL_NAMES[name]} with tuned params {params} (fixed, not re-tuned per cell)",
        "evaluation": "mean over the 5 baseline sequence-grouped folds (then over 5 training seeds for the MLP); "
                      "threshold 0.5",
        "caveat": "hyperparameters were selected on these same folds, so absolute levels are optimistic; "
                  "compare cells with each other (see tuning_results.json for the unbiased nested estimate)",
        "removed_features": {"b_without_missingness": MISSINGNESS, "c_without_speed_velocity": SPEED},
        "axis1_feature_set": axis1,
        "axis2_window_length": axis2,
        "headline_missingness_delta": {m: round(axis1["b_without_missingness"][m] - axis1["a_all_features"][m], 4)
                                       for m in ("recall", "f1")},
    }
    (ROOT / "results" / "ablation.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
