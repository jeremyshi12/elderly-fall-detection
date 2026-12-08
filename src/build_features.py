# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""Turn per-frame MediaPipe landmarks into fixed-length window features.

Reads data/pose/<dataset>/*.csv (+ .frames.csv sidecars written by
src/extract_pose.py) for each dataset present, cuts each trial into windows of
about 1 second with 50% overlap, and computes engineered features per window.
Every feature is defined in docs/feature_engineering.md.

Labels come from the trial name only (never from per-frame labels):
  UR Fall: fall-XX -> 1, adl-XX -> 0
  UP-Fall: SxxAyyT1C1, activity 1-5 -> 1 (fall), 6-11 -> 0 (ADL)

Outputs data/processed/windows.csv and results/windows_summary.json.
--window / --stride rebuild at another window length (used by src/ablation.py).

Example:
    python src/build_features.py
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# MediaPipe Pose landmark indices, by name (https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
N_LANDMARKS = 33

# Per dataset: image size (to undo x/y normalization), window and stride in frames (~1 s, 50% overlap),
# and an optional cap on windows per trial (evenly spaced) so long ADL trials do not swamp the falls.
DATASETS = {
    "urfall": {"width": 640, "height": 480, "window": 30, "stride": 15, "max_windows": None},
    "upfall": {"width": 640, "height": 480, "window": 18, "stride": 9, "max_windows": 20},
}
FEATURES = [
    "hip_height_mean", "hip_height_min", "hip_height_max", "hip_height_std",
    "hip_vel_max_drop", "hip_vel_mean",
    "torso_angle_mean", "torso_angle_max",
    "bbox_aspect_mean", "bbox_aspect_max",
    "kp_speed_mean", "kp_speed_max",
    "missing_rate", "longest_missing_run_s",
]


def parse_trial(dataset, name):
    """Return (subject_id, activity_id, label) from the trial name."""
    if dataset == "urfall":
        kind = name.split("-")[0]
        return None, kind, int(kind == "fall")
    m = re.fullmatch(r"S(\d+)A(\d+)T(\d+)C(\d+)", name)
    activity = int(m.group(2))
    return int(m.group(1)), activity, int(activity <= 5)


def load_trial(csv_path, width, height):
    """Return (xy [T,33,2] in pixels, NaN where no pose; timestamps_s [T])."""
    frames = pd.read_csv(csv_path.with_suffix(".frames.csv"))
    lm = pd.read_csv(csv_path, usecols=["frame_idx", "landmark_id", "x", "y"])
    xy = np.full((len(frames), N_LANDMARKS, 2), np.nan)
    f, j = lm["frame_idx"].to_numpy(dtype=int), lm["landmark_id"].to_numpy(dtype=int)  # int even if no pose at all
    xy[f, j, 0] = lm["x"].to_numpy() * width
    xy[f, j, 1] = lm["y"].to_numpy() * height
    return xy, frames["timestamp_ms"].to_numpy() / 1000.0


def mid(xy, a, b):
    return (xy[:, a] + xy[:, b]) / 2


def per_frame(xy):
    """Per-frame geometry in pixels: hip center, shoulder center, ankle center, body length."""
    hip, shoulder, ankle = mid(xy, L_HIP, R_HIP), mid(xy, L_SHOULDER, R_SHOULDER), mid(xy, L_ANKLE, R_ANKLE)
    torso = np.linalg.norm(shoulder - hip, axis=1)
    thigh = (np.linalg.norm(xy[:, L_HIP] - xy[:, L_KNEE], axis=1) + np.linalg.norm(xy[:, R_HIP] - xy[:, R_KNEE], axis=1)) / 2
    shin = (np.linalg.norm(xy[:, L_KNEE] - xy[:, L_ANKLE], axis=1) + np.linalg.norm(xy[:, R_KNEE] - xy[:, R_ANKLE], axis=1)) / 2
    return hip, shoulder, ankle, torso + thigh + shin


def longest_run(mask):
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def window_features(xy, t, hip, shoulder, ankle, body_len, frame_dt):
    """Features for one window; NaN geometry when the window has too few detected frames."""
    detected = ~np.isnan(hip[:, 0])
    f = {"missing_rate": 1 - detected.mean(), "longest_missing_run_s": longest_run(~detected) * frame_dt}
    idx = np.flatnonzero(detected)
    if len(idx) == 0:
        return {k: f.get(k, np.nan) for k in FEATURES}

    hip_height = (ankle[idx, 1] - hip[idx, 1]) / body_len  # image y points down
    f.update(hip_height_mean=hip_height.mean(), hip_height_min=hip_height.min(),
             hip_height_max=hip_height.max(), hip_height_std=hip_height.std())

    d = shoulder[idx] - hip[idx]
    torso_angle = np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1]))  # 0 = upright, 90 = horizontal
    f.update(torso_angle_mean=torso_angle.mean(), torso_angle_max=torso_angle.max())

    pts = xy[idx]
    aspect = (pts[:, :, 0].max(1) - pts[:, :, 0].min(1)) / (pts[:, :, 1].max(1) - pts[:, :, 1].min(1))
    f.update(bbox_aspect_mean=aspect.mean(), bbox_aspect_max=aspect.max())

    if len(idx) >= 2:  # velocities between consecutive detected frames
        dt = np.diff(t[idx])
        hip_vy = np.diff(hip[idx, 1]) / body_len / dt  # body lengths/s, positive = moving down
        speed = np.linalg.norm(np.diff(pts, axis=0), axis=2).mean(1) / body_len / dt
        f.update(hip_vel_max_drop=hip_vy.max(), hip_vel_mean=hip_vy.mean(),
                 kp_speed_mean=speed.mean(), kp_speed_max=speed.max())
    return {k: f.get(k, np.nan) for k in FEATURES}


def build_dataset(dataset, cfg, pose_dir):
    rows, trial_stats = [], []
    for done in sorted(pose_dir.glob("*.done")):  # only trials whose extraction finished
        csv_path = done.with_suffix(".csv")
        name = csv_path.stem
        subject, activity, label = parse_trial(dataset, name)
        xy, t = load_trial(csv_path, cfg["width"], cfg["height"])
        hip, shoulder, ankle, seg_len = per_frame(xy)
        detected = ~np.isnan(hip[:, 0])
        trial_stats.append({"trial_id": name, "subject_id": subject, "label": label,
                            "frames": len(t), "frames_with_pose": int(detected.sum())})
        if not detected.any():
            continue
        body_len = np.nanmedian(seg_len)  # one body-length estimate per trial, in pixels
        frame_dt = float(np.median(np.diff(t)))
        starts = list(range(0, len(t) - cfg["window"] + 1, cfg["stride"]))
        if cfg["max_windows"] and len(starts) > cfg["max_windows"]:
            keep = np.unique(np.linspace(0, len(starts) - 1, cfg["max_windows"]).round().astype(int))
            starts = [starts[i] for i in keep]
        for w, s in enumerate(starts):
            sl = slice(s, s + cfg["window"])
            feats = window_features(xy[sl], t[sl], hip[sl], shoulder[sl], ankle[sl], body_len, frame_dt)
            rows.append({"dataset": dataset, "trial_id": name, "subject_id": subject, "activity_id": activity,
                         "label": label, "window_idx": w, "start_frame": s, "start_s": round(t[s], 3),
                         "body_length_px": round(body_len, 2), **feats})
    return pd.DataFrame(rows), pd.DataFrame(trial_stats)


def summarize(df, trials, dataset, cfg):
    summary = {
        "window_frames": cfg["window"], "stride_frames": cfg["stride"], "max_windows_per_trial": cfg["max_windows"],
        "n_trials": len(trials), "n_windows": len(df),
        "fall_windows": int((df["label"] == 1).sum()), "adl_windows": int((df["label"] == 0).sum()),
        "windows_with_any_nan_feature": int(df[FEATURES].isna().any(axis=1).sum()),
        "frames": int(trials["frames"].sum()), "frames_with_pose": int(trials["frames_with_pose"].sum()),
    }
    summary["fall_to_adl_window_ratio"] = round(summary["fall_windows"] / max(summary["adl_windows"], 1), 3)
    summary["detection_rate_pct"] = round(100 * summary["frames_with_pose"] / summary["frames"], 2)
    if dataset == "upfall":
        per = {}
        for s, g in trials.groupby("subject_id"):
            w = df[df["subject_id"] == s]
            per[str(int(s))] = {"trials": len(g), "fall_trials": int(g["label"].sum()),
                                "windows": len(w), "fall_windows": int(w["label"].sum()),
                                "detection_rate_pct": round(100 * g["frames_with_pose"].sum() / g["frames"].sum(), 2)}
        summary["per_subject"] = per
    else:
        summary["per_subject"] = "UR Fall does not publish subject IDs; each sequence is its own group"
        summary["per_trial_windows"] = df.groupby("trial_id").size().to_dict()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pose-root", type=Path, default=ROOT / "data" / "pose")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "windows.csv")
    parser.add_argument("--summary", type=Path, default=ROOT / "results" / "windows_summary.json")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--window", type=int, help="override window length in frames (stride = half unless set)")
    parser.add_argument("--stride", type=int, help="override stride in frames")
    args = parser.parse_args()

    frames = []
    # merge into an existing summary so building one dataset keeps the other dataset's section
    summary = json.loads(args.summary.read_text()) if args.summary.exists() else {}
    for dataset in args.datasets:
        cfg = dict(DATASETS[dataset])
        if args.window:
            cfg["window"], cfg["stride"] = args.window, args.stride or args.window // 2
        pose_dir = args.pose_root / dataset
        if not pose_dir.is_dir():
            continue
        df, trials = build_dataset(dataset, cfg, pose_dir)
        frames.append(df)
        summary[dataset] = summarize(df, trials, dataset, cfg)
        s = summary[dataset]
        print(f"{dataset}: {s['n_trials']} trials, {s['n_windows']} windows "
              f"({s['fall_windows']} fall / {s['adl_windows']} ADL, ratio {s['fall_to_adl_window_ratio']})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(args.output, index=False, float_format="%.6f")
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
