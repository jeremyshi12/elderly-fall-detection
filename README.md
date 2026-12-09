# Elderly Fall Detection

A machine learning system that detects falls from video, so a caregiver can be alerted when someone falls and does not get back up.

## What it Does

A fall is most dangerous when nobody knows it happened. This project watches a single fixed camera, and an ordinary laptop webcam is enough. It raises an alert when a person goes down and stays down.

It works from the body's skeleton rather than the raw image:
1. MediaPipe turns each frame into 33 body landmarks.
2. A small PyTorch MLP judges each second of movement.
3. A state machine waits to confirm that the person has not got back up.
4. Before an alert goes out, a zero-shot CLIP model takes one look at the scene. It can cancel the alert if it clearly sees the person on a bed or standing.

Everything runs locally, and no video leaves your computer. It runs as a desktop app or as a small web app in the browser.
- **Desktop app:** never writes video to disk.
- **Web app, live camera:** frames go only to the local server and are not stored.
- **Web app, uploads:** the uploaded file is saved to a temporary file during analysis and deleted as soon as the analysis finishes. The annotated copy offered for download stays in a temporary folder until the web app is stopped.

This is a course prototype trained on acted falls, not a medical device ([comparison with commercial systems](docs/related_work.md)).

### How It Works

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

## Quick Start

You need Python 3.11 or newer.

```bash
# Install, starting with the pose-model download
git clone https://github.com/jeremyshi12/elderly-fall-detection.git
cd elderly-fall-detection
./models/download_pose_model.sh             # MediaPipe pose model (~9 MB)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Desktop self-test: fall-01 must alert and adl-01 must not (uses two UR Fall sample clips, ~120 MB)
mkdir -p data/urfall && cd data/urfall
for f in fall-01-cam0-rgb adl-01-cam0-rgb; do
  curl -sSL -o $f.zip "https://fenix.ur.edu.pl/~mkepski/ds/data/$f.zip" && unzip -q -o $f.zip && rm $f.zip
done
cd ../..
python app/app.py --selftest

# Desktop app on the webcam (press q to quit)
python app/app.py

# Web app, live camera or video upload: open http://127.0.0.1:5000
python app/web_app.py
```

The trained models are already in `models/`, so there is nothing to train first. CLIP downloads its weights on its first run (about 600 MB, once).
- **Use `127.0.0.1`, not `localhost`:** on macOS, AirPlay also uses port 5000.
- **When using a camera,** stand back so your whole body is in the frame.

More detail:
- desktop app options: [docs/app.md](docs/app.md);
- the web app: [docs/web_app.md](docs/web_app.md);
- dataset downloads and the commands that rebuild every result: [SETUP.md](SETUP.md).

## Video Links

- [Demo video](https://www.youtube.com/watch?v=5JJJsdG8W9o) · [Download MP4](videos/demo.mp4)
- [Technical walkthrough](https://youtu.be/_PnP3dloWWs) · [Download MP4](videos/technical-walkthrough.mp4)

## Evaluation

- **Splits:** no clip (UR Fall, 5 folds) or subject (UP-Fall, leave-one-subject-out) appears in both training and test.
- **Metric:** fall recall is the headline metric, because missing a fall costs more than a false alarm.
- **Reproducibility:** all runs use fixed seeds.

### Datasets

| Dataset | What we used | Split |
| --- | --- | --- |
| [UR Fall](http://fenix.ur.edu.pl/~mkepski/ds/uf.html) | 70 camera-0 clips (30 falls, 40 everyday activities), 30 fps | 5 folds grouped by clip |
| [UP-Fall](https://sites.google.com/up.edu.mx/har-up/) | Camera 1, trial 1: 17 subjects × 11 activities, 187 trials, ~18 fps | leave-one-subject-out |

Neither dataset is redistributed here. Two more sources were examined and set aside:
- a UP-Fall skeleton release on Zenodo, which has falls only;
- OmniFall, which has labels only.

More detail: [docs/dataset_inventory.md](docs/dataset_inventory.md). Citations: [ATTRIBUTION.md](ATTRIBUTION.md).

### Models Evaluated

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

### Results

| Window classifier (PyTorch MLP) | Precision | Recall (falls) | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| UR Fall, 5 folds grouped by clip | 0.562 | 0.738 | 0.634 | 0.863 |
| UP-Fall, leave-one-subject-out (mean of 17) | 0.831 | 0.938 | 0.878 | 0.946 |

The alert results below are an **offline replay of recorded clips**: the alert logic was run over out-of-fold window predictions for the 70 recorded UR Fall clips. They were not measured in the live app.

| Alerts on UR Fall (offline replay) | Falls alerted (of 30) | Everyday clips with a false alert (of 40) |
| --- | --- | --- |
| Every fall-like window alerts | 29 | 27 |
| State machine | 27 | 7 |
| State machine + CLIP | 27 | 5 |

**Main findings:**
- **The alert logic matters most for false alarms.** In the offline replay, the state machine cuts false-alarm clips from 27 to 7, at the cost of two missed falls. CLIP removes two more without losing a real fall.
- **The alert delay is simulated.** The price of the watch is a **simulated median alert delay of 10.2 s under the end-of-clip rule**. UR Fall clips end before the 10 s watch does, so the replay holds the last state until the watch would have ended. This is not a measured live latency.
- **Training data mattered more than the choice of model.** UR Fall barely contains anyone holding still. Its model therefore called 99% of UP-Fall's standing windows falls; trained on UP-Fall, that dropped to 0.5%.

The details of each experiment are in [docs/](docs/).

### Limitations

- Every fall in the data is acted by young adults, so nothing has been validated on elderly people.
- Lying down on purpose is still the main false alarm.
- UR Fall clips are shorter than the 10 s watch, so the full watch has only been exercised live.

### Future Work

- **Longer recordings.** UR Fall clips are shorter than the watch, so every offline alert relied on the end-of-clip rule. Multi-minute recordings would let us measure false alerts per hour and tune the watch length from data.
- **Telling a fall from lying down.** In a 1 s window the two look alike. Looking back 3–10 s at how fast and how controlled the descent was could separate them; 2 s windows already raised F1 from 0.625 to 0.687.
- **A sharper CLIP check.** CLIP sees the whole frame shrunk to 224 px, and it answered "an empty room" for 11 of the 27 true falls. Cropping to the pose's bounding box, and adding a "sitting on a chair" prompt, should help.
- **Data from older adults.** Care-setting recordings with consent and ethics review, or supervised simulated falls, would show whether the system holds up for the people it is meant for.

More detail: [docs/future_work.md](docs/future_work.md).

## Individual Contributions

This was a solo project by Jeremy Shi, who:
- chose the problem, the datasets and the evaluation design;
- set the requirements for each step;
- reviewed and ran all of the code;
- wrote the live detector's windowing methods (`add_frame`, `_score_window` and `finish` in `app/app.py`);
- rewrote the UP-Fall download and quota handling;
- diagnosed and specified the later fixes.

Claude Code generated the initial implementations and the first drafts of the documentation, and Muse helped with planning and review. [ATTRIBUTION.md](ATTRIBUTION.md) gives the full breakdown.

## Project Structure

```
elderly-fall-detection/
├── app/            desktop app (app.py) and local web app (web_app.py, templates/)
├── src/            data download, pose extraction, features, training, evaluation
├── models/         trained models (.joblib) and the pose-model download script
├── results/        metrics (JSON/CSV) and figures behind every number in this README
├── docs/           detailed write-ups of each experiment and design decision
├── data/           datasets and extracted poses (not committed; see SETUP.md)
├── notebooks/      reserved for exploration notebooks (none committed)
├── videos/         demo recordings
├── SETUP.md        full setup, data downloads, and commands that reproduce every result
└── ATTRIBUTION.md  datasets, libraries, pretrained models and AI-tool use
```

### Frameworks and Libraries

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
