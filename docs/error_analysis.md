# Error Analysis

Code: [`src/error_analysis.py`](../src/error_analysis.py). Raw numbers and every window: [`results/error_analysis.json`](../results/error_analysis.json); per-window predictions: [`results/winner_oof_predictions.csv`](../results/winner_oof_predictions.csv).

**Predictions analysed:** the tuned PyTorch MLP's out-of-fold predictions from nested CV (each window is predicted by a model that never saw its sequence), threshold 0.5. To see *where* in a fall a missed window sits, we use UR Fall's own per-frame posture annotation for the fall sequences (`urfall-cam0-falls.csv`: not lying / falling / lying). It is used only for this analysis, never for training; training labels come from the sequence name.

## Headline Counts

| | Count |
| --- | --- |
| Fall windows / ADL windows | 156 / 469 |
| **False negatives** (missed fall windows) | **42** (recall 0.731) |
| **False positives** (ADL windows called fall) | **93**, spread over 27 of 40 ADL sequences |
| **FN windows in the first half of their fall sequence** | **30 of 42** |
| Recall, first half vs second half of fall sequences | 0.659 (58 / 88) vs 0.824 (56 / 68) |

| Majority phase of the fall window (UR Fall annotation) | Fall windows | Missed | Recall |
| --- | --- | --- | --- |
| Not lying (standing or walking before the fall) | 64 | **30** | **0.531** |
| Falling | 58 | 7 | 0.879 |
| Lying | 34 | 5 | 0.853 |

## False Negatives

| Fall sequence | Missed windows (index: majority phase, p_fall) | Missed / windows |
| --- | --- | --- |
| `fall-03` | 0: not lying, 0.35, 1: not lying, 0.44, 2: not lying, 0.46, 5: not lying, 0.33, 6: not lying, 0.12, 7: not lying, 0.08, 8: not lying, 0.08, 9: falling, 0.10, 11: lying, 0.39, 12: lying, 0.30 | 10 / 13 |
| `fall-09` | 0: not lying, 0.48, 1: not lying, 0.49, 2: not lying, 0.44, 3: not lying, 0.45, 4: not lying, 0.43, 5: not lying, 0.35, 6: not lying, 0.38, 7: not lying, 0.38 | 8 / 11 |
| `fall-05` | 0: not lying, 0.50, 1: not lying, 0.43, 2: not lying, 0.47, 7: lying, 0.08 | 4 / 9 |
| `fall-13` | 0: not lying, 0.48, 1: not lying, 0.45, 2: falling, 0.43, 3: falling, 0.37 | 4 / 4 |
| `fall-07` | 0: not lying, 0.47, 1: not lying, 0.48, 2: not lying, 0.50 | 3 / 9 |
| `fall-11` | 1: not lying, 0.28, 2: not lying, 0.20 | 2 / 7 |
| `fall-19` | 0: not lying, 0.42, 1: falling, 0.38 | 2 / 4 |
| `fall-20` | 0: not lying, 0.32, 1: falling, 0.39 | 2 / 6 |
| `fall-01` | 8: lying, 0.01 | 1 / 9 |
| `fall-02` | 0: not lying, 0.41 | 1 / 6 |
| `fall-10` | 5: lying, 0.09 | 1 / 7 |
| `fall-12` | 1: falling, 0.36 | 1 / 6 |
| `fall-15` | 1: falling, 0.33 | 1 / 3 |
| `fall-21` | 0: not lying, 0.40 | 1 / 2 |
| `fall-29` | 2: not lying, 0.43 | 1 / 5 |

Window *i* covers frames 15·*i* to 15·*i* + 29 (0-based).

### Pattern 1: Weak labels on the walk before the fall (30 of 42 FNs)

Every window of a fall sequence is labelled "fall", including the walking before it. 30 of the 42 missed windows are mostly *not lying* frames, and 26 of those 30 sit in the first half of their sequence. Recall on these pre-fall windows is 0.531, against 0.879 on falling and 0.853 on lying windows.

- **`fall-03`** is the extreme case: by UR Fall's annotation, frames 1–147 of 215 are walking toward and away from the camera, the fall is frames 148–177, and the person lies from frame 178. Seven of its missed windows (0–8) are that walk.
- **`fall-09`** is the same: frames 1–120 of 185 are walking, and all 8 misses (windows 0–7, p_fall 0.35–0.49) are before the fall starts at frame 121.

The model is right that these windows look like ADL. The errors come from the labels, not the detector. A per-window label from the posture annotation, or scoring only windows that overlap the fall, would remove most of them.

### Pattern 2: Lying windows the model misses (5 FNs)

- **Pose lost:** in `fall-01` window 8 (frames 120–149) MediaPipe found a pose in only 40% of frames (missing rate 0.60), and the model gives it p_fall 0.01. `fall-10` window 5 is the same (missing rate 0.57, p_fall 0.09). These are the lying frames the pose model loses (see [`pose_model_comparison.md`](pose_model_comparison.md)). The few frames that remain are not enough to show a lying body, and missingness does not rescue them (see [`ablation.md`](ablation.md)).
- **Pose found but still missed:** `fall-03` windows 11–12 (p 0.39, 0.30) and `fall-05` window 7 (p 0.08) have full detection. In `fall-03` the person falls backwards and lies along the camera's line of sight with their legs raised. The torso is foreshortened, so it looks nearly upright: max torso angle 23–27° while lying. The box is also narrower than in the lying windows the model catches (`bbox_aspect_max` 2.03 vs a median of 2.55).

### Pattern 3: The falling phase itself (7 FNs)

Seven windows that are mostly *falling* are missed: early windows of short sequences (`fall-13` 2–3, `fall-12` 1, `fall-15` 1, `fall-19` 1, `fall-20` 1) and `fall-03` 9. Six of the seven sit between p 0.33 and 0.43. Their *peak* hip drop is no slower than in the falling windows the model catches (median `hip_vel_max_drop` 1.81 vs 1.60 body lengths/s). The window *average* is lower (median `hip_vel_mean` 0.27 vs 0.43), because the drop is a short burst inside an otherwise slow second.

## False Positives

| ADL sequence | False-positive windows (index) | FP / windows |
| --- | --- | --- |
| `adl-37` | 3, 4, 5, 6, 7, 8, 9, 14, 17, 18, 19, 20, 21 | 13 / 21 |
| `adl-36` | 4, 5, 6, 7, 8, 9, 10, 11, 14, 15 | 10 / 16 |
| `adl-33` | 0, 1, 2, 4, 6, 7, 8 | 7 / 12 |
| `adl-13` | 5, 6, 7, 8, 11, 12 | 6 / 13 |
| `adl-35` | 3, 4, 7, 8, 9, 10 | 6 / 17 |
| `adl-07` | 1, 8, 9, 10 | 4 / 11 |
| `adl-10` | 15, 16, 17, 18 | 4 / 19 |
| `adl-14` | 5, 6, 7, 10 | 4 / 11 |
| `adl-19` | 7, 8, 9, 10 | 4 / 9 |
| `adl-34` | 2, 3, 7, 8 | 4 / 11 |
| `adl-38` | 2, 3, 4, 13 | 4 / 14 |
| `adl-09` | 2, 3, 4 | 3 / 9 |
| `adl-11` | 2, 17, 18 | 3 / 19 |
| `adl-29` | 4, 5, 6 | 3 / 7 |
| `adl-08` | 2, 9 | 2 / 11 |
| `adl-15` | 5, 6 | 2 / 14 |
| `adl-17` | 8, 10 | 2 / 11 |
| `adl-21` | 10, 11 | 2 / 12 |
| `adl-25` | 4, 5 | 2 / 6 |
| `adl-02`, `adl-03`, `adl-04`, `adl-05`, `adl-23`, `adl-30`, `adl-31`, `adl-32` | one each: 3, 5, 8, 4, 6, 16, 10, 6 | 1 each |

The five worst sequences hold **42 of the 93 FPs**. We checked each against its frames and its per-window features.

### Pattern 4: Walking toward the camera (19 FPs: `adl-37` 3–9, `adl-36` 4–11, `adl-13` 5–8)

In `adl-37` and `adl-36` the person enters at the far door and walks toward the camera. In `adl-37` their apparent height grows from 202 to 385 px across windows 3–9, and the hip center moves down the image from y = 216 to 295 px. That downward image motion reads as a slow hip drop: `hip_vel_mean` is +0.06 to +0.19 body lengths/s in these windows, against a median of 0.008 in correctly classified ADL windows. Body length is one fixed number per sequence, so as the person grows in the image their normalized hip height also inflates (0.37 → 0.69 in `adl-37`).

`adl-13` windows 5–8 are the same approach (apparent height 255 → 321 px) in a dark room. Here the hips move up the image, so the cue is the growing scale, not a fake drop.

Normalizing by a per-window body length, or using MediaPipe's world landmarks (in metres), would remove most of this pattern.

### Pattern 5: Lying down on a bed (8 FPs: `adl-37` 14, 17–21; `adl-36` 14–15)

Both clips end with the person sitting on the bed (`adl-37` window 14, hip velocity +0.23) and lying down on it. The lying windows have `bbox_aspect_max` 1.1–1.9 and torso angle up to 61°, and p_fall reaches 0.89 (`adl-37` window 21). In 2-D pose, lying on a bed looks the same as lying on the floor. Nothing in our features knows where the floor is.

### Pattern 6: Getting down to the floor on purpose (10 FPs: `adl-33` 4, 6–8; `adl-35` 3–4, 7–10)

In `adl-33` the person sits down on the floor (windows 6–8: `bbox_aspect_max` up to 3.24, torso angle 104°, p_fall 0.92–0.97). In `adl-35` the person goes down on hands and knees and lies on the floor behind an armchair. The end posture really is a person on the floor, so posture features alone cannot separate it from a fall. Only the descent itself can: controlled here, uncontrolled in a fall.

### Pattern 7: Smaller cases (5 FPs)

- **`adl-33` windows 0–2** (p 0.56–0.63) are the person standing still by the door. Our best explanation: this person spends much of the clip on the floor, where body segments are foreshortened, so the sequence's body-length estimate is too small. That inflates their standing hip height to 0.66, against a median of 0.55 in correctly classified ADL windows.
- **`adl-13` windows 11–12** are a crouch to pick something up (torso angle 55–57°, hip velocity +0.25 to +0.33 body lengths/s).

### Pattern 8: Many errors sit near the threshold

29 of the 93 FPs have p_fall below 0.6, and 20 of the 42 FNs have p_fall of 0.4 or more, so moving the threshold trades one error for the other almost one for one. A better fix than a single-window threshold is to use the sequence of windows: require several consecutive fall windows, or a fall-like window followed by lying-like windows. That would also cut the isolated single-window FPs in 8 ADL sequences.
