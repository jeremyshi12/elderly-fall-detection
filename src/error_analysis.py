# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""Step 3C Part E: error analysis of the tuned winner's out-of-fold predictions.

Reads results/winner_oof_predictions.csv (from src/train_models.py) and lists
every false negative and false positive window. For falls it also reports where
each missed window sits: in the first or second half of its sequence, and its
majority UR Fall posture phase from the dataset's own per-frame annotation
(urfall-cam0-falls.csv: -1 not lying, 0 falling, 1 lying). That annotation is
used only here, for analysis, never for training.

Example:
    curl -sSL -o data/urfall_meta/urfall-cam0-falls.csv \
        https://fenix.ur.edu.pl/~mkepski/ds/data/urfall-cam0-falls.csv
    python src/error_analysis.py
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WINDOW = 30
PHASES = {-1: "not_lying", 0: "falling", 1: "lying"}


def main():
    oof = pd.read_csv(ROOT / "results" / "winner_oof_predictions.csv")
    frames = {json.loads(p.read_text())["sequence"]: json.loads(p.read_text())["frames"]
              for p in (ROOT / "data" / "pose" / "urfall").glob("*.done")}
    ann_path = ROOT / "data" / "urfall_meta" / "urfall-cam0-falls.csv"
    ann = pd.read_csv(ann_path, header=None, usecols=[0, 1, 2], names=["seq", "frame", "phase"]) \
        if ann_path.exists() else None

    oof["seq_frames"] = oof["trial_id"].map(frames)
    oof["center_frame"] = oof["start_frame"] + WINDOW / 2
    oof["position"] = (oof["center_frame"] / oof["seq_frames"]).round(3)
    oof["first_half"] = oof["position"] < 0.5
    if ann is not None:
        phase = {(s, f): p for s, f, p in ann.itertuples(index=False)}
        def majority(row):
            seq = row.trial_id.replace("-cam0-rgb", "")
            got = [phase.get((seq, f)) for f in range(row.start_frame + 1, row.start_frame + WINDOW + 1)]
            got = [g for g in got if g is not None]
            return PHASES[Counter(got).most_common(1)[0][0]] if got else None
        oof["phase"] = [majority(r) if r.label == 1 else None for r in oof.itertuples()]

    falls, adl = oof[oof["label"] == 1], oof[oof["label"] == 0]
    fn, fp = falls[falls["pred"] == 0], adl[adl["pred"] == 1]
    cols = ["trial_id", "window_idx", "start_frame", "position", "prob_fall"]
    out = {
        "model": "tuned winner, out-of-fold (nested CV) predictions, threshold 0.5",
        "fall_windows": len(falls), "adl_windows": len(adl),
        "false_negatives": len(fn), "false_positives": len(fp),
        "fn_in_first_half_of_fall_sequence": int(fn["first_half"].sum()),
        "fall_windows_in_first_half": int(falls["first_half"].sum()),
        "recall_first_half": round(1 - fn["first_half"].sum() / max(falls["first_half"].sum(), 1), 4),
        "recall_second_half": round(1 - (~fn["first_half"]).sum() / max((~falls["first_half"]).sum(), 1), 4),
        "fn_per_fall_sequence": fn["trial_id"].value_counts().to_dict(),
        "fp_per_adl_sequence": fp["trial_id"].value_counts().to_dict(),
        "adl_sequences_with_fp": int(fp["trial_id"].nunique()), "adl_sequences": int(adl["trial_id"].nunique()),
        "fn_windows": fn[cols + (["phase"] if ann is not None else [])].to_dict("records"),
        "fp_windows": fp[cols].to_dict("records"),
    }
    if ann is not None:
        by_phase = {}
        for ph in PHASES.values():
            n, m = int((falls["phase"] == ph).sum()), int((fn["phase"] == ph).sum())
            by_phase[ph] = {"fall_windows": n, "missed": m, "recall": round(1 - m / n, 4) if n else None}
        out["fall_windows_by_majority_phase"] = by_phase
    (ROOT / "results" / "error_analysis.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("fn_windows", "fp_windows")}, indent=2))


if __name__ == "__main__":
    main()
