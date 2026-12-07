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

Tested with Python 3.11.6 and mediapipe 1.3.0 on macOS (Apple Silicon, arm64).

Exact commands run, from the repo root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install mediapipe

# One fall and one ADL sequence from UR Fall (cam0 RGB frames, ~58 MB + ~69 MB)
mkdir -p data/urfall && cd data/urfall
for f in fall-01-cam0-rgb adl-01-cam0-rgb; do
  curl -sSL -o $f.zip "https://fenix.ur.edu.pl/~mkepski/ds/data/$f.zip" && unzip -q -o $f.zip && rm $f.zip
done
cd ../..

# MediaPipe Pose Landmarker (Lite) model, ~5.5 MB, gitignored
# (same as ./models/download_pose_model.sh)
curl -sSL -o models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task

# Extract pose (Tasks API PoseLandmarker, VIDEO mode, num_poses=1)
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
