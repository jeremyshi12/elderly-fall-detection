# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""External check: run models/best_model.joblib (trained on UR Fall only) on UP-Fall.

Uses the UP-Fall trials src/fetch_upfall.py has extracted (18-frame windows,
about 1 s, from src/build_features.py). If every trial is present it reports
full metrics, plus per-subject metrics: the model never saw any UP-Fall data,
so each subject is a held-out subject (leave-one-subject-out without retraining).
If only part is extracted, it reports what that part supports (fall recall
when the extracted set is almost all falls).

Example:
    python src/build_features.py --datasets upfall \
        --output data/processed/windows_upfall.csv --summary results/windows_summary.json
    python src/upfall_check.py
"""

import datetime
import json

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

from build_features import FEATURES
from modeling import ROOT, load_windows, scores  # modeling also makes the pickled TorchMLPClassifier importable

TOTAL_TRIALS = 187
ACTIVITIES = {1: "falling forward using hands", 2: "falling forward using knees", 3: "falling backwards",
              4: "falling sideward", 5: "falling sitting in empty chair", 6: "walking", 7: "standing",
              8: "sitting", 9: "picking up an object", 10: "jumping", 11: "laying"}


def rounded(d):
    return {k: round(float(v), 4) for k, v in d.items()}


def main():
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    raw = json.loads((ROOT / "results" / "windows_summary.json").read_text())["upfall"]
    df = load_windows(ROOT / "data" / "processed" / "windows_upfall.csv", dataset="upfall")
    df["prob"] = model.predict_proba(df[FEATURES])[:, 1]
    df["pred"] = (df["prob"] >= 0.5).astype(int)
    y, pred, prob = df["label"].to_numpy(), df["pred"].to_numpy(), df["prob"].to_numpy()
    extracted = len(list((ROOT / "data" / "pose" / "upfall").glob("*.done")))
    complete = extracted == TOTAL_TRIALS and (y == 0).sum() > 0

    per_activity = {}
    for a, g in df.groupby("activity_id"):
        per_activity[f"{int(a)} {ACTIVITIES[int(a)]}"] = {
            "label": "fall" if a <= 5 else "ADL", "trials": int(g["trial_id"].nunique()), "windows": len(g),
            "predicted_fall": int(g["pred"].sum()), "rate_predicted_fall": round(float(g["pred"].mean()), 4)}

    out = {
        "status": (f"COMPLETE: all {extracted}/{TOTAL_TRIALS} UP-Fall trials (Camera 1, trial 1) extracted, "
                   f"checked {datetime.datetime.now():%Y-%m-%d %H:%M}" if complete else
                   f"PARTIAL: {extracted}/{TOTAL_TRIALS} UP-Fall trials extracted as of "
                   f"{datetime.datetime.now():%Y-%m-%d %H:%M}; only fall recall is meaningful"),
        "model": "models/best_model.joblib: tuned PyTorch MLP trained on UR Fall only; no UP-Fall data seen",
        "data": "UP-Fall Camera 1, trial 1, 18-frame windows (~1 s), stride 9, max 20 windows per trial",
        "trials": int(df["trial_id"].nunique()), "subjects": int(df["subject_id"].nunique()),
        "windows_scored": len(df), "windows_without_pose_not_scored": raw["n_windows"] - len(df),
        "fall_windows": int(y.sum()), "adl_windows": int((y == 0).sum()),
        "fall_recall": round(float(pred[y == 1].mean()), 4),
        "per_activity": per_activity,
    }
    if complete:
        out["metrics"] = rounded(scores(y, pred, prob))
        out["confusion_matrix"] = {"labels": ["ADL", "Fall"],
                                   "rows_true_cols_pred": confusion_matrix(y, pred, labels=[0, 1]).tolist()}
        loso = {}
        for s, g in df.groupby("subject_id"):
            gy, gp, gprob = g["label"].to_numpy(), g["pred"].to_numpy(), g["prob"].to_numpy()
            loso[str(int(s))] = {"windows": len(g), **rounded(scores(gy, gp, gprob)),
                                 "adl_false_alarm_rate": round(float(gp[gy == 0].mean()), 4)}
        out["per_subject_held_out"] = loso
        out["per_subject_mean_std"] = {m: [round(float(np.mean([v[m] for v in loso.values()])), 4),
                                           round(float(np.std([v[m] for v in loso.values()])), 4)]
                                       for m in ("accuracy", "precision", "recall", "f1", "roc_auc")}
        out["note"] = ("Per-subject rows evaluate the frozen UR Fall model on each UP-Fall subject; every subject "
                       "is unseen, so this is leave-one-subject-out evaluation without retraining. A LOSO "
                       "experiment that trains on UP-Fall subjects would require retraining.")
    else:
        out["note"] = "Partial extraction; precision, F1 and ROC-AUC need the UP-Fall ADL trials."
    (ROOT / "results" / "upfall_external_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_subject_held_out"}, indent=2))


if __name__ == "__main__":
    main()
