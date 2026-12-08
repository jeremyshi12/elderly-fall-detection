# Setup

## Requirements

- Python 3.10+

## Installation

```bash
git clone git@github.com:jeremyshi12/elderly-fall-detection.git
cd elderly-fall-detection
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

_TODO: Where to download the dataset and where to place it under `data/`. Raw data files are not committed to the repo._

## Running

_TODO: Commands for training, evaluation, and launching the app in `app/`._

## Pose Sanity Check (MediaPipe on UR Fall)

Tested with Python 3.11.6, mediapipe 1.3.0 and opencv-contrib-python 5.1.0.95 on macOS (Apple Silicon, arm64). Use `opencv-contrib-python`, not `opencv-python`: mediapipe depends on the contrib build, and installing both breaks `import cv2`.

Exact commands run, from the repo root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# One fall and one ADL sequence from UR Fall (cam0 RGB frames, ~58 MB + ~69 MB)
mkdir -p data/urfall && cd data/urfall
for f in fall-01-cam0-rgb adl-01-cam0-rgb; do
  curl -sSL -o $f.zip "https://fenix.ur.edu.pl/~mkepski/ds/data/$f.zip" && unzip -q -o $f.zip && rm $f.zip
done
cd ../..

# MediaPipe Pose Landmarker (Full) model, the default, ~9.4 MB, gitignored
# (same as ./models/download_pose_model.sh; use `... lite` for the Lite model)
curl -sSL -o models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

# Extract pose (Tasks API PoseLandmarker, Full model, VIDEO mode, num_poses=1)
.venv/bin/python src/extract_pose.py data/urfall/fall-01-cam0-rgb \
  --output data/pose/fall-01-cam0-rgb.csv \
  --summary results/pose_sanity_summary.json \
  --sample-csv results/pose_sanity_sample.csv \
  --overlay results/pose_overlay.png --overlay-frame 120
.venv/bin/python src/extract_pose.py data/urfall/adl-01-cam0-rgb \
  --output data/pose/adl-01-cam0-rgb.csv \
  --summary results/pose_sanity_summary.json
```

`src/extract_pose.py` also accepts a video file instead of a frame folder. CSV columns: `frame_idx, landmark_id, x, y, z, visibility` (normalized image coordinates) plus `world_x, world_y, world_z` (world landmarks, meters). Full landmark CSVs go to `data/pose/` (gitignored). Only the summary, the overlay, and the 100-frame sample are committed to `results/`.

To use the Lite model instead, download it with `./models/download_pose_model.sh lite` and add `--model models/pose_landmarker_lite.task`. Why Full is the default: [docs/pose_model_comparison.md](docs/pose_model_comparison.md).

## Step 3B: Training Data, Features, Baseline

Datasets and why: [docs/dataset_inventory.md](docs/dataset_inventory.md). Features: [docs/feature_engineering.md](docs/feature_engineering.md). Library rule: [docs/tech_stack.md](docs/tech_stack.md).

Exact commands run, from the repo root (the Full pose model must already be in `models/`, see above):

```bash
# UR Fall: all 70 camera-0 sequences (~4.5 GB of frames kept in data/urfall/), pose -> data/pose/urfall/
.venv/bin/python src/fetch_urfall.py --workers 2

# UP-Fall: Camera 1, trial 1, 187 trials (~51.7 GB streamed zip by zip; zips deleted after pose extraction)
# Resumable; Drive-quota-blocked trials are retried every --retry-minutes until --stop-at.
# Runs used: --workers 3 (01:32), then --workers 1 --retry-minutes 30 while Drive's quota blocked downloads,
# then this command after the MiB size fix, which finished all 187 trials at 10:44.
.venv/bin/python src/fetch_upfall.py --workers 3 --retry-workers 2 --retry-minutes 10 --stop-at 2026-12-08T12:00

# Window features -> data/processed/windows.csv + results/windows_summary.json
.venv/bin/python src/build_features.py --datasets urfall

# Baseline: StandardScaler -> LogisticRegression, 5-fold StratifiedGroupKFold grouped by sequence
.venv/bin/python src/train_baseline.py --dataset urfall
```

Outputs: `results/baseline_metrics.json`, `results/baseline_confusion_matrix.png`, and the refit pipeline at **`models/baseline.joblib`** (gitignored; rerun the last command to recreate it). Load it with `joblib.load("models/baseline.joblib")`; it expects the 14 feature columns listed in `results/baseline_metrics.json`, in that order.

## Step 3C: Model Comparison, Tuning, Ablation, Error Analysis

Results: [docs/model_comparison.md](docs/model_comparison.md), [docs/ablation.md](docs/ablation.md), [docs/error_analysis.md](docs/error_analysis.md). All runs are deterministic (fixed seeds); rerunning gives byte-identical JSON.

```bash
# Part A + B + D: compare LR / RF / SVC / PyTorch MLP on the baseline folds, nested GridSearchCV,
# feature importance; refits the tuned winner -> models/best_model.joblib (gitignored)
.venv/bin/python src/train_models.py

# Part C: ablation (rebuild 15- and 60-frame windows first)
.venv/bin/python src/build_features.py --datasets urfall --window 15 \
  --output data/processed/windows_w15.csv --summary data/processed/windows_w15_summary.json
.venv/bin/python src/build_features.py --datasets urfall --window 60 \
  --output data/processed/windows_w60.csv --summary data/processed/windows_w60_summary.json
.venv/bin/python src/ablation.py

# Part E: error analysis (uses UR Fall's per-frame posture annotation, for analysis only)
mkdir -p data/urfall_meta
curl -sSL -o data/urfall_meta/urfall-cam0-falls.csv https://fenix.ur.edu.pl/~mkepski/ds/data/urfall-cam0-falls.csv
.venv/bin/python src/error_analysis.py

# Part F: UP-Fall external check on whatever UP-Fall trials are extracted
# (adds an "upfall" section to results/windows_summary.json; the "urfall" section is kept)
.venv/bin/python src/build_features.py --datasets upfall \
  --output data/processed/windows_upfall.csv --summary results/windows_summary.json
.venv/bin/python src/upfall_check.py
```

`models/best_model.joblib` is the tuned PyTorch MLP inside a scikit-learn `Pipeline`. Load it with `src/` on the Python path (the MLP class is defined in `src/modeling.py`), then call `model.predict_proba(df[model.feature_names_in_])[:, 1]`.

## Step 3D: Alert State Machine and CLIP Verification

Results: [docs/alert_logic.md](docs/alert_logic.md). Uses the Step 3C out-of-fold predictions; nothing is retrained.

```bash
# transformers is used only for CLIP (installed by requirements.txt); the CLIP weights
# (openai/clip-vit-base-patch32) download to ~/.cache/huggingface on first use
.venv/bin/python -m pip install transformers

# Part C: CLIP on the error-analysis families -> results/clip_eval.json
.venv/bin/python src/clip_verify.py

# Parts A-C: naive vs state machine vs state machine + CLIP -> results/event_eval.json
.venv/bin/python src/evaluate_events.py
```

## Step 3E: UP-Fall Leave-One-Subject-Out

Results: [docs/upfall_loso.md](docs/upfall_loso.md). Needs `data/processed/windows_upfall.csv` (Step 3C Part F command above).

```bash
# LOSO (17 folds) for LR / RF / SVC / PyTorch MLP (3 seeds), still-ADL comparison, reverse transfer to UR Fall;
# refits the winner on all UP-Fall windows -> models/upfall_model.joblib (gitignored). Takes about 1 minute.
.venv/bin/python src/train_upfall.py
```

## Step 3F: Live App

How it works: [docs/app.md](docs/app.md). Commands: [README.md](README.md) Quick Start.

**Trained models are committed.** `models/best_model.joblib` (13.6 KB) and `models/upfall_model.joblib` (14.0 KB) are well under 10 MB, so they are force-added (`git add -f`, since `*.joblib` is gitignored) and the app runs straight after cloning. They were saved with scikit-learn 1.9.1 and PyTorch 2.15.0; with other versions, regenerate them:

```bash
.venv/bin/python src/train_models.py    # -> models/best_model.joblib  (UR Fall, tuned MLP)
.venv/bin/python src/train_upfall.py    # -> models/upfall_model.joblib (UP-Fall, MLP)
```

Loading either model needs `src/` on the Python path (the MLP class lives in `src/modeling.py`); `app/app.py` handles this.

```bash
# Self-test (headless): UR Fall fall-01 must alert, adl-01 must not -> results/app_selftest.json
.venv/bin/python app/app.py --selftest
```
