# Elderly Fall Detection

A machine learning system that detects falls among elderly people from video, so caregivers can be alerted quickly when someone falls.

## What it Does

Someone who falls and cannot get up needs help quickly, and that requires someone to know about the fall. This project watches one fixed camera, such as an ordinary laptop webcam, and raises an alert when a person falls and stays down. Every step runs locally:

1. **Webcam → skeleton.** MediaPipe Pose Landmarker (Full) turns each video frame into 33 body landmarks.
2. **Skeleton → window features.** Every 0.5 s, the last second of skeletons is summarised as 14 numbers:
   - how low the hips are and how fast they drop;
   - how far the torso tilts;
   - how wide the body's bounding box is;
   - how fast the joints move;
   - how often the pose was lost.

   Distances are measured in body lengths, so the features depend less on how far the person is from the camera.
3. **Features → fall probability.** A small PyTorch MLP, inside a scikit-learn pipeline, scores each window from 0 to 1.
4. **Recovery state machine.** One fall-like window only opens a *candidate*, and the app then watches for 10 s:
   - if the person is seen recovering (3 normal windows in a row), the candidate is cancelled;
   - at the end of the watch, an alert is raised only if at least 3 of the last 5 windows still look like a fall.
5. **CLIP check.** When the state machine raises an alert, CLIP (pretrained, used zero-shot) looks at the current frame once. It can cancel the alert only on positive counter-evidence: the person is lying on a bed, or standing or walking. If CLIP cannot tell, the alert stands.
6. **Alert.** An on-screen banner and a timestamped console log.

**Privacy: the system reasons over skeleton coordinates.** The fall decision (steps 2–4) is made from 33 body points per frame; the classifier and the state machine never see an image. Only the CLIP check looks at pixels: once per alert, on this computer, and `--no-clip` turns it off. The app does not save, upload or stream video.

**Key results** (details under [Evaluation](#evaluation)):
- On UR Fall (30 fall clips and 40 everyday-activity clips), the state machine cuts the everyday clips that raise a false alert from 27 to 7, and the CLIP check cuts them to 5. 27 of the 30 falls still raise an alert.
- Trained on UP-Fall and tested on each of 17 subjects it never saw, the window classifier reaches a mean fall recall of 0.938 and F1 of 0.878.

This is a course prototype, not a medical device. Where it sits among commercial systems: [docs/related_work.md](docs/related_work.md).

## Quick Start

Full installation, data downloads and the commands that rebuild every result: [SETUP.md](SETUP.md). The trained models (`models/upfall_model.joblib`, `models/best_model.joblib`) are in the repo, so the app runs right after cloning.

You need Python 3.11 or newer.

```bash
git clone git@github.com:jeremyshi12/elderly-fall-detection.git
cd elderly-fall-detection
./models/download_pose_model.sh            # MediaPipe Pose Landmarker (Full), ~9.4 MB
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Self-test, no webcam needed: fall-01 must alert, adl-01 must not -> results/app_selftest.json
# (needs data/urfall/fall-01-cam0-rgb and data/urfall/adl-01-cam0-rgb, see SETUP.md)
python app/app.py --selftest

# Live webcam (default: UP-Fall model, normal sensitivity, CLIP check on); press q to quit
python app/app.py

# A video file
python app/app.py --source path/to/video.mp4

# A folder of frames, e.g. a UR Fall sequence, with the UR Fall model
python app/app.py --source data/urfall/fall-01-cam0-rgb --model models/best_model.joblib

# Options: --sensitivity elderly (threshold 0.35, 6 s watch), --no-clip, --headless
python app/app.py --sensitivity elderly --no-clip
```

The first run with CLIP downloads its weights (`openai/clip-vit-base-patch32`, about 600 MB, once). How the app works and the assumptions behind it: [docs/app.md](docs/app.md).

## Video Links

- Demo video: _TODO (Jeremy): add the link after recording._
- Technical walkthrough: _TODO (Jeremy): add the link after recording._

## Evaluation

Every number below is in a file in [`results/`](results/) and explained in [`docs/`](docs/). Fall recall is the headline metric, because a missed fall costs more than a false alarm. No split puts windows from the same clip (UR Fall) or the same subject (UP-Fall) in both training and test.

### Window Classifier on UR Fall

- **Data:** 70 clips, 625 one-second windows (156 fall / 469 ADL, i.e. activities of daily living).
- **Evaluation:** 5 folds grouped by clip, threshold 0.5, mean ± std across folds.
- **Models:** logistic regression, random forest, RBF SVC and a PyTorch MLP.

Details: [docs/model_comparison.md](docs/model_comparison.md).

| Model | Precision | Recall (falls) | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| **PyTorch MLP (winner)** | 0.562 ± 0.075 | **0.738 ± 0.076** | **0.634 ± 0.054** | 0.863 ± 0.068 |
| Logistic regression (baseline, runner-up) | 0.496 ± 0.053 | 0.648 ± 0.057 | 0.558 ± 0.028 | 0.806 ± 0.027 |

- **Tuning:** after nested hyperparameter tuning, the honest estimate for the saved model is recall 0.731, F1 0.632. Tuning did not improve the MLP.
- **Seed check:** the MLP depends on its random seed. Over 5 seeds the untuned MLP averages recall 0.705, so its lead over logistic regression is smaller than this single run shows.
- **Missed falls:** 30 of the 42 missed fall windows are the walk *before* the fall. These windows carry the clip's "fall" label but look like ADL ([docs/error_analysis.md](docs/error_analysis.md)).

![Model comparison on UR Fall](results/model_comparison.png)

### UP-Fall, Leave-One-Subject-Out

- **Data:** 17 subjects × 11 activities, 3,385 windows.
- **Evaluation:** 17 folds; each tests one subject the model never saw. The MLP won again, out of the same four models.

Details: [docs/upfall_loso.md](docs/upfall_loso.md).

| PyTorch MLP (3 seeds) | Precision | Recall (falls) | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| Mean ± std over 17 held-out subjects | 0.831 ± 0.088 | **0.938 ± 0.050** | **0.878 ± 0.058** | 0.946 ± 0.047 |
| Worst subject (S13) | 0.757 | 0.778 | 0.767 | 0.883 |

- **UP-Fall's still ADL fixes the UR Fall model's main failure.** UR Fall has almost no one holding still, so the UR Fall-trained model calls standing a fall in 99.1% of UP-Fall windows and sitting in 96.8%. The UP-Fall-trained model gets this down to 0.5% and 6.8%.
- **Lying down on purpose is still called a fall in 95.9% of windows.**
- **The four best subjects (F1 0.926–0.991) are a data artifact.** MediaPipe barely tracked their lying-down trial, so their hardest ADL was never scored.

### Event-Level Alerts on UR Fall

- **Inputs:** each window's prediction comes from a model that never saw its clip (out-of-fold), and is fed through the alert logic.
- **Counting:** an ADL clip counts as a false alert if it raises any alert.

Details: [docs/alert_logic.md](docs/alert_logic.md).

| Method | Falls with an alert (of 30) | ADL clips with a false alert (of 40) | Total false alerts |
| --- | --- | --- | --- |
| Naive: every fall window is an alert | 29 | 27 | 93 |
| State machine | 27 | 7 | 7 |
| **State machine + CLIP veto** | **27** | **5** | **5** |

- **CLIP vetoed 2 ADL alerts and 0 true falls.** The two were a person lying on a bed and a person standing.
- **An earlier, stricter CLIP rule was dropped.** It also cancelled alerts whenever CLIP saw "an empty room". That cut false alerts to 1, but it lost 11 real falls in which the person was too small or too close to the frame edge for CLIP. It is kept only as an ablation.
- **The state machine alerts a median of 10.2 s after the fall starts, by design**, because it waits to confirm the person stays down. The naive method alerts sooner, but 10 of its 29 alerts fire before the fall has even started.

### Transfer Between Datasets

Each cell gives recall / precision / F1 / ROC-AUC, pooled over windows ([docs/upfall_loso.md](docs/upfall_loso.md)):

| Train ↓ / Test → | UR Fall (625 windows) | UP-Fall (3,385 windows) |
| --- | --- | --- |
| **UR Fall** | 0.731 / 0.551 / 0.628 / 0.848 *(nested CV by clip)* | 0.876 / 0.524 / 0.656 / 0.785 |
| **UP-Fall** | 0.571 / 0.368 / 0.447 / 0.694 | 0.939 / 0.826 / 0.879 / 0.949 *(LOSO by subject)* |

Neither direction transfers well:
- **UR Fall → UP-Fall** keeps recall but calls still, upright people fallen.
- **UP-Fall → UR Fall** loses both recall and precision. It learned "on the floor" better than "falling", and UR Fall's lying-down ADL clips become false alarms.

### Ablation Headlines

UR Fall, tuned MLP, mean of 5 seeds ([docs/ablation.md](docs/ablation.md)). The hyperparameters were chosen on these same folds, so compare the rows with each other, not with the tables above.

| Change | Recall (falls) | F1 | Reading |
| --- | --- | --- | --- |
| All 14 features, 1 s windows | 0.760 | 0.625 | reference |
| Without the 2 missingness features | 0.761 | 0.646 | no loss: **hypothesis rejected** (below) |
| Without the 4 speed/velocity features | 0.676 | 0.565 | motion carries real signal |
| 0.5 s windows | 0.677 | 0.555 | too short to hold a drop and a landing |
| 2 s windows | 0.767 | 0.687 | better F1, but only 287 windows (59 fall) and a later alert; 1 s kept |

**Rejected hypothesis: missing pose is not a fall signal.**
- **The idea:** pose models lose people lying on the floor, so we expected a pose that keeps disappearing to point to a fall. Two features measure how much of each window has no pose.
- **The result:** on UR Fall, removing them changes recall by +0.001 and F1 by +0.022, both within the spread between seeds.
- **Why it fails:**
  - Windows with no pose at all never reach the classifier, and 74 of the 75 such windows were an empty room in ADL clips, not a fallen person.
  - MediaPipe Full tracked the person in 92.6% of fall frames.
  - Among the windows that remain, ADL actually has the higher missing rate.
- **What we kept:** the deployed models still include the two features, since removing them gave no reliable gain either.

**App self-test:** `python app/app.py --selftest` passes; `fall-01` alerts and `adl-01` does not. This only checks that the app is wired correctly, not its accuracy: the UR Fall model was trained on these clips ([docs/app.md](docs/app.md)).

### Limitations

- **Trained on young actors, not elderly people.** Both datasets are falls acted out by young, healthy volunteers. Older adults move and fall differently, and nothing here has been validated on them, including the `elderly` sensitivity setting.
- **Lying down on purpose is the main remaining false alarm.** In a 1 s skeleton window it looks like the end of a fall:
  - UP-Fall's lying-down activity is called a fall in 96% of windows.
  - The 5 UR Fall false alerts that remain are people sitting still (3) or lying on a low bed (2).
  - CLIP removes these alerts only when it clearly sees a bed or an upright person.
- **The full 10 s watch is demonstrated live, not in the offline evaluation.**
  - UR Fall clips are 1.8–13.3 s long, and fall clips average 3.3 s, shorter than the watch itself.
  - Every offline alert therefore relied on the end-of-clip rule, which holds the last prediction until the watch would end.
  - So the offline numbers test the recovery cancel, not the whole watch.
- **Models transfer poorly between datasets** (table above). A new camera, room or population will cost accuracy, and a new setting needs its own data.
- **One person, one fixed camera.** The pose model sometimes loses a person who is lying down, and a window without a pose cannot start or extend a watch.

What we would do next: [docs/future_work.md](docs/future_work.md).

## Individual Contributions

Jeremy Shi completed this project alone, with no teammates. That covers:
- choosing the problem and the datasets;
- planning each step of the pipeline and its evaluation;
- making the design decisions recorded in `docs/`;
- reviewing and running all of the code, and checking the results.

The code and documentation were written with AI assistance: Claude Code, with planning and review in Muse. [ATTRIBUTION.md](ATTRIBUTION.md) lists what each tool did.
