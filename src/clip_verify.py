# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""CLIP zero-shot verification of fall candidates (Step 3D Part C).

CLIP (HuggingFace transformers CLIPModel + CLIPProcessor, openai/clip-vit-base-patch32)
scores one video frame against four fixed text prompts. It is used only as a
verification layer, and it may suppress an alert only on POSITIVE counter-evidence:
the alert is vetoed if CLIP's top prompt on the final-watch frame is "a person
lying on a bed" or "a person standing or walking indoors". A top prompt of "an
empty room" means CLIP failed to see the person (small or at the frame edge), not
that nobody fell, so the alert stands. A verification layer must never suppress
an alert because it is uncertain.

Running this file evaluates CLIP on the center frames of the window families
documented in docs/error_analysis.md (false-positive patterns 4-6) and on true
fall windows from the falling and lying phases -> results/clip_eval.json.

Example:
    python src/clip_verify.py
"""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from error_analysis import load_phases, majority_phase

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "openai/clip-vit-base-patch32"
FLOOR, BED, UPRIGHT, EMPTY = (
    "a person lying on the floor",
    "a person lying on a bed",
    "a person standing or walking indoors",
    "an empty room",
)
PROMPTS = [FLOOR, BED, UPRIGHT, EMPTY]
VETO_PROMPTS = (BED, UPRIGHT)  # positive counter-evidence; only these can suppress an alert
WINDOW, CENTER = 30, 15  # UR Fall windows: 30 frames; center frame = start + 15

# False-positive families from docs/error_analysis.md: {sequence: window indices}, and the
# prompt that describes what is actually in those frames.
FP_FAMILIES = {
    "fp_walking_toward_camera": (UPRIGHT, {"adl-37": [3, 4, 5, 6, 7, 8, 9], "adl-36": [4, 5, 6, 7, 8, 9, 10, 11],
                                           "adl-13": [5, 6, 7, 8]}),
    "fp_lying_on_bed": (BED, {"adl-37": [14, 17, 18, 19, 20, 21], "adl-36": [14, 15]}),
    "fp_floor_on_purpose": (FLOOR, {"adl-33": [4, 6, 7, 8], "adl-35": [3, 4, 7, 8, 9, 10]}),
}


@lru_cache(maxsize=1)
def load_clip():
    torch.manual_seed(0)
    return CLIPModel.from_pretrained(MODEL_ID).eval(), CLIPProcessor.from_pretrained(MODEL_ID)


def vetoes(verdict):
    """True if CLIP's verdict is positive evidence against a fall (bed or upright); "empty room" never vetoes."""
    return verdict["top"] in VETO_PROMPTS


def frame_path(sequence, frame_idx):
    """Path of a UR Fall frame by 0-based index (file -001.png is frame 0); clamps to the last frame."""
    seq = sequence if sequence.endswith("-cam0-rgb") else f"{sequence}-cam0-rgb"
    files = sorted((ROOT / "data" / "urfall" / seq).glob("*.png"))
    return files[min(frame_idx, len(files) - 1)]


def classify_images(images):
    """CLIP softmax over PROMPTS for RGB PIL images. Returns [{prompt: prob, ..., "top": prompt}]."""
    model, processor = load_clip()
    with torch.no_grad():
        logits = model(**processor(text=PROMPTS, images=images, return_tensors="pt", padding=True)).logits_per_image
    out = []
    for row in logits.softmax(dim=-1).tolist():
        scores = dict(zip(PROMPTS, (round(x, 4) for x in row)))
        out.append({**scores, "top": max(scores, key=scores.get)})
    return out


def classify(paths, batch_size=16):
    """classify_images() for image files, in batches."""
    out = []
    for i in range(0, len(paths), batch_size):
        out += classify_images([Image.open(p).convert("RGB") for p in paths[i:i + batch_size]])
    return out


def evaluate_family(name, truth, rows):
    """rows: [(sequence, window_idx, start_frame)]. Top-1 accuracy against `truth` plus per-frame detail."""
    paths = [frame_path(s, st + CENTER) for s, _, st in rows]
    res = classify(paths)
    detail = [{"sequence": s, "window_idx": w, "center_frame": st + CENTER, **r} for (s, w, st), r in zip(rows, res)]
    tops = pd.Series([r["top"] for r in res]).value_counts().to_dict()
    summary = {"truth_prompt": truth, "frames": len(res),
               "top1_matches_truth": sum(r["top"] == truth for r in res),
               "top1_accuracy": round(sum(r["top"] == truth for r in res) / len(res), 4),
               "top_prompt_counts": tops,
               "floor_is_top": sum(r["top"] == FLOOR for r in res)}
    if truth == BED:
        summary["bed_beats_floor"] = sum(r[BED] > r[FLOOR] for r in res)
    print(f"{name:26s} n={len(res):3d} top1 acc {summary['top1_accuracy']:.3f}  tops {tops}")
    return summary, detail


def main():
    oof = pd.read_csv(ROOT / "results" / "winner_oof_predictions.csv")
    start = {(t.replace("-cam0-rgb", ""), w): s for t, w, s in oof[["trial_id", "window_idx", "start_frame"]]
             .itertuples(index=False)}
    families, details = {}, {}
    for name, (truth, seqs) in FP_FAMILIES.items():
        rows = [(s, w, start[(s, w)]) for s, ws in seqs.items() for w in ws]
        families[name], details[name] = evaluate_family(name, truth, rows)

    phase = load_phases()
    tp = oof[(oof["label"] == 1) & (oof["pred"] == 1)].copy()
    tp["phase"] = [majority_phase(phase, t, s) for t, s in tp[["trial_id", "start_frame"]].itertuples(index=False)]
    for ph in ("falling", "lying"):
        sub = tp[tp["phase"] == ph]
        rows = [(t.replace("-cam0-rgb", ""), w, s) for t, w, s in sub[["trial_id", "window_idx", "start_frame"]]
                .itertuples(index=False)]
        families[f"tp_{ph}"], details[f"tp_{ph}"] = evaluate_family(f"tp_{ph}", FLOOR, rows)

    bed = families["fp_lying_on_bed"]
    out = {
        "model": f"{MODEL_ID} via transformers CLIPModel + CLIPProcessor, zero-shot, softmax over 4 prompts",
        "prompts": PROMPTS,
        "frames": "center frame (start + 15) of each 30-frame window",
        "families_source": "false-positive patterns 4-6 in docs/error_analysis.md; true positives = windows the "
                           "tuned MLP correctly called fall (out-of-fold), by majority UR Fall annotation phase",
        "headline_bed_vs_floor": f"{bed['bed_beats_floor']}/{bed['frames']} lying-on-bed frames score "
                                 f"'lying on a bed' above 'lying on the floor'",
        "families": families,
        "per_frame": details,
    }
    (ROOT / "results" / "clip_eval.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
