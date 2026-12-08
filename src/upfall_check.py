# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""Step 3C Part F: run models/best_model.joblib (trained on UR Fall only) on UP-Fall.

Uses whatever UP-Fall trials src/fetch_upfall.py has extracted so far (18-frame
windows, about 1 s, from src/build_features.py). The extracted set is almost
all falls, so the headline is fall recall; per-activity counts are also listed.
Full metrics and leave-one-subject-out evaluation need the complete extraction.

Example:
    python src/build_features.py --datasets upfall \
        --output data/processed/windows_upfall.csv --summary data/processed/windows_upfall_summary.json
    python src/upfall_check.py
"""

import datetime
import json

import joblib
import numpy as np

from build_features import FEATURES
from modeling import ROOT, load_windows  # also makes the pickled TorchMLPClassifier importable


def main():
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    df = load_windows(ROOT / "data" / "processed" / "windows_upfall.csv", dataset="upfall")
    pred = (model.predict_proba(df[FEATURES])[:, 1] >= 0.5).astype(int)
    df["pred"] = pred
    falls = df[df["label"] == 1]
    per_activity = {}
    for a, g in df.groupby("activity_id"):
        per_activity[str(int(a))] = {"label": "fall" if a <= 5 else "ADL", "trials": int(g["trial_id"].nunique()),
                                     "windows": len(g), "predicted_fall": int(g["pred"].sum()),
                                     "rate_predicted_fall": round(float(g["pred"].mean()), 4)}
    raw = json.loads((ROOT / "data" / "processed" / "windows_upfall_summary.json").read_text())["upfall"]
    extracted = len(list((ROOT / "data" / "pose" / "upfall").glob("*.done")))
    out = {
        "status": f"PROVISIONAL external check: {extracted}/187 UP-Fall trials extracted as of "
                  f"{datetime.datetime.now():%Y-%m-%d %H:%M}, before the 12:00 cutoff; extraction is blocked by "
                  "Google Drive's download quota and retries every 30 min",
        "model": "models/best_model.joblib (trained on UR Fall only; no UP-Fall data seen in training)",
        "data": "UP-Fall Camera 1, trial 1, 18-frame windows (~1 s), stride 9, max 20 windows per trial",
        "trials": int(df["trial_id"].nunique()), "subjects": int(df["subject_id"].nunique()),
        "windows": len(df), "windows_dropped_nan": raw["n_windows"] - len(df),
        "fall_windows": len(falls), "adl_windows": int((df["label"] == 0).sum()),
        "fall_recall": round(float(falls["pred"].mean()), 4),
        "fall_recall_per_subject": {str(int(s)): round(float(g["pred"].mean()), 4)
                                    for s, g in falls.groupby("subject_id")},
        "per_activity": per_activity,
        "note": "Only fall recall is meaningful here; the single ADL trial (S1 A9) is too small for precision, "
                "F1 or ROC-AUC.",
    }
    (ROOT / "results" / "upfall_external_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "fall_recall_per_subject"}, indent=2))
    print("per-subject recall", out["fall_recall_per_subject"], "| spread", np.ptp(list(out["fall_recall_per_subject"].values())))


if __name__ == "__main__":
    main()
