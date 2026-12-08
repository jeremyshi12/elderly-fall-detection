# Setup

## Requirements

- **Python 3.11 or newer.** The pinned NumPy, pandas, scikit-learn and PyTorch versions need it. Tested with Python 3.11.6 (python.org build) on macOS, Apple Silicon (arm64).
- `git`, `curl` and `unzip`.
- A webcam for live use; not needed for the self-test.
- **Disk:**
  - about 1.7 GB for the venv;
  - about 600 MB for the CLIP weights, downloaded once into `~/.cache/huggingface/`;
  - about 120 MB for the two UR Fall clips the self-test uses.

## From a Fresh Clone to a Running App

Run everything from the repo root.

### 1. Clone

```bash
git clone git@github.com:jeremyshi12/elderly-fall-detection.git
cd elderly-fall-detection
```

### 2. Download the Pose Model

```bash
./models/download_pose_model.sh      # -> models/pose_landmarker_full.task (MediaPipe Pose Landmarker Full, ~9.4 MB, gitignored)
```

The app also downloads this file itself if it is missing, using Python's `urllib`. That download can fail with `CERTIFICATE_VERIFY_FAILED`: the python.org builds of Python on macOS ship without root certificates until `Install Certificates.command` (in the Python application folder) is run. This happened on our machine. The script uses `curl` and avoids the problem. Inside the venv, `export SSL_CERT_FILE="$(python -m certifi)"` also fixes it.

### 3. Create the Environment

```bash
python3 -m venv .venv                # python3 must be 3.11 or newer: check with python3 --version
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions used for every result. Two packages need care:
- **transformers** (5.27.0) is there for CLIP only.
- **OpenCV:** install `opencv-contrib-python`, not `opencv-python`. MediaPipe depends on the contrib build, and having both installed breaks `import cv2`.

The trained models (`models/best_model.joblib`, `models/upfall_model.joblib`) are committed. They were saved with scikit-learn 1.9.1 and PyTorch 2.15.0, the pinned versions.

### 4. Get the Two Self-Test Clips (UR Fall, ~58 MB + ~69 MB)

```bash
mkdir -p data/urfall && cd data/urfall
for f in fall-01-cam0-rgb adl-01-cam0-rgb; do
  curl -sSL -o $f.zip "https://fenix.ur.edu.pl/~mkepski/ds/data/$f.zip" && unzip -q -o $f.zip && rm $f.zip
done
cd ../..
```

### 5. Run the Self-Test

```bash
python app/app.py --selftest
```

- **What it does:** runs headless with the UR Fall model, normal sensitivity and CLIP on.
- **Expected result:** `fall-01` must alert and `adl-01` must not. It ends with `self-test PASSED` and writes `results/app_selftest.json`.
- **Log noise:** MediaPipe's `WARNING`/`INFO` lines are normal.
- **CLIP download:** on the first run, the app downloads the CLIP weights (`openai/clip-vit-base-patch32`, about 600 MB, once) into `~/.cache/huggingface/hub/`. Later runs load CLIP from the cache in about 1 s. `--no-clip` skips CLIP, and with it the download, but the self-test always uses CLIP.

### 6. Run the App

```bash
python app/app.py                                   # webcam 0, UP-Fall model, normal sensitivity, CLIP on; press q to quit
python app/app.py --source path/to/video.mp4        # a video file
python app/app.py --source data/urfall/fall-01-cam0-rgb --model models/best_model.joblib   # a frame folder, UR Fall model
python app/app.py --sensitivity elderly --no-clip   # threshold 0.35, 6 s watch, no CLIP check
python app/app.py --headless --source path/to/video.mp4   # console log only, no window
```

On macOS, the first webcam run asks for camera permission for the terminal app. Every option and the assumptions behind it are in [docs/app.md](docs/app.md).

**Fresh-clone check (2026-12-08):** we ran steps 1–5 in a clean clone with a new venv built from this `requirements.txt`:
- `pip check` reported no broken requirements;
- the download script fetched the pose model;
- the self-test passed, and its output matched the committed `results/app_selftest.json` apart from wall-clock times.

CLIP was already cached on that machine, so the first-run CLIP download was not repeated in that check.

## Data

Raw data is never committed: `data/` is gitignored. The app needs no data. The self-test needs only the two clips in step 4. Rebuilding the results needs:

| Data | Size | How to get it |
| --- | --- | --- |
| UR Fall, all 70 camera-0 sequences | ~4.5 GB of frames, kept in `data/urfall/` | `python src/fetch_urfall.py --workers 2` (downloads, unzips, extracts pose to `data/pose/urfall/`) |
| UR Fall posture annotation (error analysis, CLIP evaluation and event timing only) | about 230 KB | one `curl`, see Step 3C below |
| UP-Fall, Camera 1, trial 1, 187 trials | ~51.7 GB streamed zip by zip; zips deleted after pose extraction | `python src/fetch_upfall.py`, see Step 3B below. It is resumable, and Google Drive's per-file download quota can pause it for hours |

Dataset details and the reasons for these choices: [docs/dataset_inventory.md](docs/dataset_inventory.md). Sources and citations: [ATTRIBUTION.md](ATTRIBUTION.md).

## Reproducing the Results, Step by Step

These are the exact commands that produced every file in `results/`, in project order. Each step depends on the outputs of the steps before it. All runs use fixed seeds; Step 3C reruns give byte-identical JSON.

### Pose Sanity Check (MediaPipe on UR Fall)

Tested with Python 3.11.6, mediapipe 1.3.0 and opencv-contrib-python 5.1.0.95 on macOS (Apple Silicon, arm64).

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

- **Input:** `src/extract_pose.py` also accepts a video file instead of a frame folder.
- **CSV columns:** `frame_idx, landmark_id, x, y, z, visibility` (normalized image coordinates) plus `world_x, world_y, world_z` (world landmarks, meters).
- **Outputs:** full landmark CSVs go to `data/pose/` (gitignored). Only the summary, the overlay and the 100-frame sample are committed to `results/`.

To use the Lite model instead, download it with `./models/download_pose_model.sh lite` and add `--model models/pose_landmarker_lite.task`. Why Full is the default: [docs/pose_model_comparison.md](docs/pose_model_comparison.md).

### Step 3B: Training Data, Features, Baseline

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

**Outputs:**
- `results/baseline_metrics.json` and `results/baseline_confusion_matrix.png`.
- The refit pipeline at **`models/baseline.joblib`** (gitignored; rerun the last command to recreate it). Load it with `joblib.load("models/baseline.joblib")`. It expects the 14 feature columns listed in `results/baseline_metrics.json`, in that order.

### Step 3C: Model Comparison, Tuning, Ablation, Error Analysis

Results: [docs/model_comparison.md](docs/model_comparison.md), [docs/ablation.md](docs/ablation.md), [docs/error_analysis.md](docs/error_analysis.md). All runs are deterministic (fixed seeds); rerunning gives byte-identical JSON.

```bash
# Part A + B + D: compare LR / RF / SVC / PyTorch MLP on the baseline folds, nested GridSearchCV,
# feature importance; refits the tuned winner -> models/best_model.joblib (committed)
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

`models/best_model.joblib` is the tuned PyTorch MLP inside a scikit-learn `Pipeline`. To use it:
1. Put `src/` on the Python path (the MLP class is defined in `src/modeling.py`).
2. Call `model.predict_proba(df[model.feature_names_in_])[:, 1]`.

### Step 3D: Alert State Machine and CLIP Verification

Results: [docs/alert_logic.md](docs/alert_logic.md). Uses the Step 3C out-of-fold predictions; nothing is retrained. `transformers` (CLIP only) is installed by `requirements.txt`. The CLIP weights (`openai/clip-vit-base-patch32`, about 600 MB) download to `~/.cache/huggingface/` on first use.

```bash
# Part C: CLIP on the error-analysis families -> results/clip_eval.json
.venv/bin/python src/clip_verify.py

# Parts A-C: naive vs state machine vs state machine + CLIP -> results/event_eval.json
.venv/bin/python src/evaluate_events.py
```

### Step 3E: UP-Fall Leave-One-Subject-Out

Results: [docs/upfall_loso.md](docs/upfall_loso.md). Needs `data/processed/windows_upfall.csv` (Step 3C Part F command above).

```bash
# LOSO (17 folds) for LR / RF / SVC / PyTorch MLP (3 seeds), still-ADL comparison, reverse transfer to UR Fall;
# refits the winner on all UP-Fall windows -> models/upfall_model.joblib (committed). Takes about 1 minute.
.venv/bin/python src/train_upfall.py
```

### Step 3F: Live App

How it works: [docs/app.md](docs/app.md). Commands: steps 5 and 6 above.

**Trained models are committed:**
- `models/best_model.joblib` (13.6 KB) and `models/upfall_model.joblib` (14.0 KB) are well under 10 MB. `*.joblib` is gitignored, so they are force-added with `git add -f`, and the app runs straight after cloning.
- They were saved with scikit-learn 1.9.1 and PyTorch 2.15.0. With other versions, regenerate them:

```bash
.venv/bin/python src/train_models.py    # -> models/best_model.joblib  (UR Fall, tuned MLP)
.venv/bin/python src/train_upfall.py    # -> models/upfall_model.joblib (UP-Fall, MLP)
```

Loading either model needs `src/` on the Python path (the MLP class lives in `src/modeling.py`); `app/app.py` handles this.
