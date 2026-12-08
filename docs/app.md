# Live App

Code: [`app/app.py`](../app/app.py). It reuses the project code rather than copying it:

| Step | Reused from |
| --- | --- |
| Pose (MediaPipe Pose Landmarker **Full**, VIDEO mode) and skeleton drawing | `make_landmarker`, `iter_frames`, `draw_skeleton` in [`src/extract_pose.py`](../src/extract_pose.py) |
| Window features | `per_frame`, `window_features` in [`src/build_features.py`](../src/build_features.py): the same functions that built the training windows |
| Model loading | `load_model` in [`src/modeling.py`](../src/modeling.py) |
| Alert logic | `AlertStateMachine` in [`src/alert_logic.py`](../src/alert_logic.py) (the class `run()` uses for the offline evaluation) |
| CLIP check | `classify_images`, `vetoes` in [`src/clip_verify.py`](../src/clip_verify.py) |

## Usage

```bash
python app/app.py                                         # webcam 0, UP-Fall model, normal sensitivity, CLIP on
python app/app.py --source path/to/video.mp4              # a video file
python app/app.py --source data/urfall/fall-01-cam0-rgb --model models/best_model.joblib   # a folder of frames
python app/app.py --sensitivity elderly --no-clip         # options can be combined
python app/app.py --selftest                              # headless UR Fall check -> results/app_selftest.json
```

| Option | Meaning |
| --- | --- |
| `--source` | webcam index (default `0`), a video file, or a folder of PNG/JPG frames |
| `--model` | `models/upfall_model.joblib` (default) or `models/best_model.joblib` |
| `--sensitivity` | `normal` (default) or `elderly`, see below |
| `--no-clip` | skip the CLIP check at alert time (faster startup; CLIP takes about 1 s to load once cached) |
| `--headless` | no video window; console log only |
| `--fps` | frame rate for a frame folder whose file names are not timestamps (default 30, UR Fall) |
| `--process-fps` | override the model's processing frame rate (see assumptions) |

Press **q** in the video window to quit.

## What You See and What Is Logged

- **Video:** the skeleton overlay on every processed frame.
- **Top banner:** the state, colour-coded: `NORMAL`, `CANDIDATE - WATCH n.n s left`, `FALL ALERT`, or `ALERT SUPPRESSED by CLIP (<prompt>)`.
- **Bottom panel:**
  - the current window's p_fall, the sensitivity mode with its threshold, and the model file;
  - the session counts: windows processed, candidates seen, alerts raised, alerts suppressed;
  - **exploratory mobility indicators**: the window's mean keypoint speed (body lengths/s) and how long the person has been still (consecutive windows below 0.1 body lengths/s). **These are exploratory indicators, not a medical assessment.**
- **Console:** every state transition with a timestamp (wall clock plus stream time), every alert, and every `ALERT suppressed by CLIP: <prompt>`.

**CLIP at alert time:** when the state machine raises an ALERT, CLIP runs once on the current frame. The alert is suppressed only on positive counter-evidence, i.e. when the top prompt is "a person lying on a bed" or "a person standing or walking indoors". "An empty room" never suppresses an alert ([`alert_logic.md`](alert_logic.md)).

## Sensitivity Modes (Risk-Stratified Thresholds)

| Mode | Window fall threshold | Watch after a candidate | Vote / recovery |
| --- | --- | --- | --- |
| `normal` | 0.50 | 10 s (20 windows) | ≥ 3 of last 5 fall windows / 3 ADL windows cancel |
| `elderly` | 0.35 | 6 s (12 windows) | same |

The `elderly` mode is a **settings choice, not a medical claim**: for someone a caregiver considers at higher risk, it trades more false alarms for catching a fall sooner and from weaker evidence. A lower threshold starts more candidates, and a shorter watch raises the alert about 4 s earlier. The thresholds were not tuned or validated on elderly people; neither dataset contains elderly participants.

## Assumptions We Had to Make

1. **Windows are 1 s long by time, scored every 0.5 s** (`WINDOW_S`, `STRIDE_S`). A window is every processed frame in the last second: at 30 fps that is 30 frames, exactly the training windows. The first window is scored when the buffer holds 1 s of frames (frame 29 at 30 fps), then every 0.5 s. On UR Fall frames the app's windows end on exactly the same frames as the training windows (29, 44, …, 149), and its probabilities match the offline features within about 0.03 on `fall-01`.
2. **Processing frame rate follows the model:**
   - `best_model.joblib` (UR Fall, 30 fps): up to 30 fps.
   - `upfall_model.joblib` (UP-Fall, about 18 fps): faster frames are skipped down to that rate, so per-frame velocities are computed over similar time steps as in training. On a 30 fps source this keeps every second frame (15 fps).
   - `--process-fps` overrides this. Features are in physical units (body lengths per second, seconds), so window length does not depend on fps, but velocity noise does.
3. **Body length is a running estimate.** Training normalised each trial by the median body length over *all* its frames, which a live app cannot know in advance. The app uses the median over all frames seen so far. Early windows can therefore differ from training: on `adl-01` the person enters far from the camera, and early probabilities differ by up to about 0.2 until the estimate settles.
4. **End of a recorded input** (video file or frame folder): if the input ends during a watch, the app applies the state machine's documented end-of-clip policy (`hold_last`), as the offline evaluation does: the last known window label is held until the watch would end. The console says when this happens. A webcam has no end, so this never applies live. Recorded clips shorter than the watch (UR Fall clips are 2–13 s) can only alert through this rule.
5. **Timestamps:**
   - webcam: wall-clock time;
   - video file: its frame rate;
   - frame folder: capture times in the file names when present (UP-Fall), otherwise `--fps` (UR Fall: 30).

## Self-Test (`python app/app.py --selftest`)

Headless, UR Fall model (`best_model.joblib`), normal sensitivity, CLIP on. Results: [`results/app_selftest.json`](../results/app_selftest.json).

| Clip | Expected | Got | Event log |
| --- | --- | --- | --- |
| `fall-01` | alert | **alert, PASS** | candidate at 1.47 s (p_fall 0.70); watch; input ends at 5.3 s; held state → ALERT at 11.47 s; CLIP: "a person lying on the floor" (alert stands) |
| `adl-01` | no alert | **no alert, PASS** | candidate at 4.47 s (p_fall 0.69, the person crouches down low); the last window (p_fall 0.20) starts a recovery; input ends; held state → cancelled at 5.97 s |

**Be careful reading this:**
- **It is a smoke test of the app's plumbing, not an accuracy test.** `best_model.joblib` was trained on all UR Fall windows, including these two clips.
- **The first run of the self-test failed on `adl-01`.** That exposed an off-by-one bug: the app's windows ended one frame later than the training windows, so the clip's last window (frames 120–149) was never scored. After the fix the windows match training exactly and `adl-01` passes. The fix aligns the app with training; it is not a threshold change.
- **The `adl-01` pass is narrow.** The person ends the clip crouching, which the model scores as a fall (p 0.69). The no-alert result depends on the final window (p 0.20) and the end-of-clip rule. Crouching is a known false-alarm pattern (`adl-13` in [`error_analysis.md`](error_analysis.md)).

**The default model on the same clips** (not part of the pass/fail test; matches the 2 × 2 transfer results in [`upfall_loso.md`](upfall_loso.md)):
- `upfall_model.joblib`, normal mode, on `fall-01` (fed as a video file): **no alert**. The lying frames lose their pose, and the last scored window (p 0.10) cancels the watch.
- `upfall_model.joblib`, elderly mode, on `adl-01`: **alert** on the crouch (p 0.98).

The UP-Fall model is the default because it is far more precise on still, upright people (standing and sitting false alarms 0.5% / 6.8% vs 99% / 97% for the UR Fall model). It transfers poorly to UR Fall's camera and clips, though: recall 0.571 on UR Fall windows. Choose `--model models/best_model.joblib` for UR Fall-like footage.

## Limitations

- One person, one fixed camera. MediaPipe tracks a single pose (`num_poses=1`).
- Lying people are often lost by the pose model (UR Fall `fall-01`, UP-Fall laying trials). A window with no pose gives no prediction and cannot start or extend a watch.
- Lying down on a bed or the floor on purpose is still the main false alarm; CLIP suppresses it only when it sees the bed.
- CLIP takes about 1 s to load at startup once its weights are cached (the first run downloads them), and about 0.03 s per alert check (measured on an Apple M5 CPU).
