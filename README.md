# Elderly Fall Detection

A machine learning system that detects falls from video, so a caregiver can be alerted when someone falls and does not get back up.

## Overview

A fall is most dangerous when nobody knows it happened. This project watches a single fixed camera, and an ordinary laptop webcam is enough. It raises an alert when a person goes down and stays down.

It works from the body's skeleton rather than the raw image:
1. MediaPipe turns each frame into 33 body landmarks.
2. A small PyTorch MLP judges each second of movement.
3. A state machine waits to confirm that the person has not got back up.
4. Before an alert goes out, a zero-shot CLIP model takes one look at the scene. It can cancel the alert if it clearly sees the person on a bed or standing.

Everything runs locally, and no video is saved or sent anywhere. It runs as a desktop app or as a small web app in the browser.

This is a course prototype trained on acted falls, not a medical device ([comparison with commercial systems](docs/related_work.md)).

## Directory

```
elderly-fall-detection/
├── app/            desktop app (app.py) and local web app (web_app.py, templates/)
├── src/            data download, pose extraction, features, training, evaluation
├── models/         trained models (.joblib) and the pose-model download script
├── results/        metrics (JSON/CSV) and figures behind every number below
├── docs/           detailed write-ups of each experiment and design decision
├── data/           datasets and extracted poses (not committed; see SETUP.md)
├── videos/         demo recordings
├── SETUP.md        full setup, data downloads, and commands that reproduce every result
└── ATTRIBUTION.md  datasets, libraries, pretrained models and AI-tool use
```

## Installation

You need Python 3.11 or newer.

```bash
git clone https://github.com/jeremyshi12/elderly-fall-detection.git
cd elderly-fall-detection
./models/download_pose_model.sh             # MediaPipe pose model (~9 MB)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The trained models are already in `models/`, so there is nothing to train first. CLIP downloads its weights on its first run (about 600 MB, once). Dataset downloads and the commands that rebuild every result are in [SETUP.md](SETUP.md).

## Usage

```bash
python app/web_app.py      # web app: open http://127.0.0.1:5000 (live camera or video upload)
python app/app.py          # desktop app on webcam 0; press q to quit
```

| Desktop app option | What it does |
| --- | --- |
| `--source` | webcam index (default `0`), a video file, or a folder of frames |
| `--model` | `models/upfall_model.joblib` (default) or `models/best_model.joblib` (UR Fall) |
| `--sensitivity` | `normal` (threshold 0.5, 10 s watch) or `elderly` (threshold 0.35, 6 s watch) |
| `--no-clip` / `--headless` | skip the CLIP check / no video window |
| `--selftest` | quick check on two UR Fall clips, no webcam needed |

Open the web app at `127.0.0.1`, not `localhost`: on macOS, AirPlay also uses port 5000. When using a camera, stand back so your whole body is in the frame. More detail: [docs/app.md](docs/app.md) and [docs/web_app.md](docs/web_app.md).

## Sample Usage

The desktop app, run headless on a UR Fall clip with the UR Fall model (log trimmed; the clip download is in [SETUP.md](SETUP.md), step 4):

```
$ python app/app.py --source data/urfall/fall-01-cam0-rgb --model models/best_model.joblib --headless
[14:06:20] t=   1.47s NORMAL -> CANDIDATE (window p_fall=0.70)
[14:06:21] t=   1.97s CANDIDATE -> WATCH (window p_fall=0.70)
[14:06:22] t=   5.30s end of input during WATCH: holding the last state for 6.5s (END_OF_CLIP_POLICY=hold_last)
[14:06:22] t=  11.47s WATCH -> ALERT (window p_fall=0.89)
[14:06:23] t=  11.47s *** FALL ALERT *** (CLIP: a person lying on the floor)
```

The person falls about a second in, and a 10 s watch begins. The clip ends at 5.3 s, so the last state is held until the watch would have ended. CLIP sees a person on the floor, so the alert stands. Uploading the same clip to the web app gives the verdict **FALL ALERT**, the event list, and an annotated MP4 to download.

## Methodology

1. **Pose.** MediaPipe Pose Landmarker (Full) finds 33 landmarks in each frame.
2. **Window features.** Every 0.5 s, the last second of poses becomes 14 features, measured in body lengths so camera distance matters less:
   - hip height and how fast the hips drop;
   - torso angle;
   - the shape of the body's bounding box;
   - joint speed;
   - how often the pose went missing.
3. **Classification.** A classifier gives each window a fall probability. Labels come from the clip name only, so every window of a fall clip counts as a fall.
4. **Alert logic.** A fall-like window opens a 10 s watch. Three normal windows in a row cancel it. At the end, at least 3 of the last 5 windows must still look like a fall.
5. **CLIP check.** CLIP may cancel an alert only on positive evidence: a person on a bed, or a person standing or walking. If it answers "an empty room", it could not see the person, so the alert stands.

**Evaluation:**
- **Splits:** no clip (UR Fall, 5 folds) or subject (UP-Fall, leave-one-subject-out) appears in both training and test.
- **Metric:** fall recall is the headline metric, because missing a fall costs more than a false alarm.
- **Reproducibility:** all runs use fixed seeds.

## Models Evaluated

| Model | Setup |
| --- | --- |
| Logistic regression (baseline) | standardised features, L2 penalty, balanced class weights |
| Random forest | 100 trees, balanced class weights |
| SVM | RBF kernel, balanced class weights |
| **PyTorch MLP** (winner) | 14 → 32 → 32 → 1, dropout 0.2, Adam, early stopping, class-weighted loss |

The MLP won on both datasets, and it is what the apps use. Two trained versions ship in `models/`:
- `upfall_model.joblib` (UP-Fall) is the default, because it copes with people standing or sitting still.
- `best_model.joblib` (UR Fall).

MediaPipe and CLIP are used pretrained, without fine-tuning.

## Datasets

| Dataset | What we used | Split |
| --- | --- | --- |
| [UR Fall](http://fenix.ur.edu.pl/~mkepski/ds/uf.html) | 70 camera-0 clips (30 falls, 40 everyday activities), 30 fps | 5 folds grouped by clip |
| [UP-Fall](https://sites.google.com/up.edu.mx/har-up/) | Camera 1, trial 1: 17 subjects × 11 activities, 187 trials, ~18 fps | leave-one-subject-out |

Neither dataset is redistributed here. Two more sources were examined and set aside:
- a UP-Fall skeleton release on Zenodo, which has falls only;
- OmniFall, which has labels only.

More detail: [docs/dataset_inventory.md](docs/dataset_inventory.md). Citations: [ATTRIBUTION.md](ATTRIBUTION.md).

## Frameworks and Libraries

| Library | Role |
| --- | --- |
| MediaPipe | pretrained pose estimation |
| scikit-learn | baseline models, preprocessing, cross-validation, tuning, metrics |
| PyTorch | the custom MLP |
| Hugging Face Transformers | CLIP (`openai/clip-vit-base-patch32`), used zero-shot |
| OpenCV | video input, webcam, overlays |
| NumPy, pandas, matplotlib | data handling and figures |
| Flask | the local web app |

Versions are pinned in [requirements.txt](requirements.txt).

## Result Summary

| Window classifier (PyTorch MLP) | Precision | Recall (falls) | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| UR Fall, 5 folds grouped by clip | 0.562 | 0.738 | 0.634 | 0.863 |
| UP-Fall, leave-one-subject-out (mean of 17) | 0.831 | 0.938 | 0.878 | 0.946 |

| Alerts on UR Fall (offline replay) | Falls alerted (of 30) | Everyday clips with a false alert (of 40) |
| --- | --- | --- |
| Every fall-like window alerts | 29 | 27 |
| State machine | 27 | 7 |
| State machine + CLIP | 27 | 5 |

**Main findings:**
- **The alert logic matters most for false alarms.** The state machine cuts false-alarm clips from 27 to 7, at the cost of two missed falls. CLIP removes two more without losing a real fall. The price is an alert about 10 s after the fall.
- **Training data mattered more than the choice of model.** UR Fall barely contains anyone holding still. Its model therefore called 99% of UP-Fall's standing windows falls; trained on UP-Fall, that dropped to 0.5%.
- **The models transfer poorly between datasets.** The UP-Fall model scores F1 0.447 on UR Fall.
- **One hypothesis failed.** We expected a disappearing pose to signal a fall, but removing those features changed recall by only +0.001.

**Limitations:**
- Every fall in the data is acted by young adults, so nothing has been validated on elderly people.
- Lying down on purpose is still the main false alarm.
- UR Fall clips are shorter than the 10 s watch, so the full watch has only been exercised live.

The details of each experiment are in [docs/](docs/).

## Future Work

- **Longer recordings.** UR Fall clips are shorter than the watch, so every offline alert relied on the end-of-clip rule. Multi-minute recordings would let us measure false alerts per hour and tune the watch length from data.
- **Telling a fall from lying down.** In a 1 s window the two look alike. Looking back 3–10 s at how fast and how controlled the descent was could separate them; 2 s windows already raised F1 from 0.625 to 0.687.
- **A sharper CLIP check.** CLIP sees the whole frame shrunk to 224 px, and it answered "an empty room" for 11 of the 27 true falls. Cropping to the pose's bounding box, and adding a "sitting on a chair" prompt, should help.
- **Data from older adults.** Care-setting recordings with consent and ethics review, or supervised simulated falls, would show whether the system holds up for the people it is meant for.
- **Baby fall prediction.** This needs a data audit before any modelling:
  - there is no public labelled dataset of infant falls that we know of;
  - MediaPipe is unchecked on infant bodies;
  - a baby on the floor is normal, so the task would shift from detecting falls to predicting them.
