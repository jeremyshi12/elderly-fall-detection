# Elderly Fall Detection

A machine learning system that detects falls among elderly people from video, so caregivers can be alerted quickly when someone falls.

## What it Does

_TODO: One-paragraph summary of the project — what problem it solves, the approach, and the key result._

## Quick Start

Full installation and the commands that rebuild every result: [SETUP.md](SETUP.md). The trained models (`models/upfall_model.joblib`, `models/best_model.joblib`) are in the repo, so the app runs right after cloning. The MediaPipe pose model and the CLIP weights download automatically on first use.

```bash
git clone git@github.com:jeremyshi12/elderly-fall-detection.git
cd elderly-fall-detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Live webcam (default: UP-Fall model, normal sensitivity, CLIP check on); press q to quit
python app/app.py

# A video file
python app/app.py --source path/to/video.mp4

# A folder of frames, e.g. a UR Fall sequence (download: see SETUP.md), with the UR Fall model
python app/app.py --source data/urfall/fall-01-cam0-rgb --model models/best_model.joblib

# Options: --sensitivity elderly (threshold 0.35, 6 s watch), --no-clip, --headless
python app/app.py --sensitivity elderly --no-clip

# Self-test, no webcam needed: fall-01 must alert, adl-01 must not -> results/app_selftest.json
# (needs data/urfall/fall-01-cam0-rgb and data/urfall/adl-01-cam0-rgb, see SETUP.md)
python app/app.py --selftest
```

How the app works and the assumptions behind it: [docs/app.md](docs/app.md).

## Video Links

- Demo video: _TODO_
- Technical walkthrough: _TODO_

## Evaluation

_TODO: Quantitative results (metrics, tables, plots in `results/`) and qualitative analysis._

## Individual Contributions

_TODO: If working in a group, describe each member's contributions._
