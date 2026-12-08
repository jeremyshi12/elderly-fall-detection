# Feature Engineering

Code: [`src/build_features.py`](../src/build_features.py). Input: per-frame MediaPipe Pose landmarks from [`src/extract_pose.py`](../src/extract_pose.py) (Full model). Output: one row per window in `data/processed/windows.csv`.

## Labels

Every trial records exactly one activity, so each window takes its trial's label. **Labels come from the trial name only, never from any per-frame label column.**

| Dataset | Trial name | Fall (label 1) | ADL (label 0) |
| --- | --- | --- | --- |
| UR Fall | `fall-XX-cam0-rgb` / `adl-XX-cam0-rgb` | `fall-*` | `adl-*` |
| UP-Fall | `SxxAyyT1C1` (subject, activity, trial, camera) | activity 1–5 | activity 6–11 |

`subject_id` (UP-Fall only; UR Fall publishes none) and `activity_id` are kept as columns so evaluation can group by subject.

## Joints Used

Both datasets go through the same MediaPipe Pose Landmarker, so the joints are MediaPipe's 33 landmarks. The features use these, by name:

| Joint | MediaPipe index |
| --- | --- |
| Left / right shoulder | 11 / 12 |
| Left / right hip | 23 / 24 |
| Left / right knee | 25 / 26 |
| Left / right ankle | 27 / 28 |
| All 33 landmarks | 0–32 (bounding box and keypoint speed only) |

*Hip center* = midpoint of the two hips; *shoulder center* and *ankle center* are defined the same way.

## Coordinates and Normalization

- MediaPipe's image landmarks are normalized to [0, 1] separately in x (by width) and y (by height). We multiply back by the image size (640 × 480 for both datasets) so distances and angles are in true pixel proportions. Image y points **down**.
- **Body length L** (pixels): for each detected frame, torso length (shoulder center to hip center) + mean thigh length (hip to knee) + mean shin length (knee to ankle); L is the **median over all detected frames of the trial**. Summing body segments keeps L roughly the same whether the person stands or lies, and one value per trial makes features comparable across subjects and camera distances.
- Heights, velocities and speeds are divided by L.
- Time comes from each frame's timestamp: UR Fall frames are 1/30 s apart; UP-Fall timestamps are read from the file names (irregular, about 18 fps).

## Windows

| Dataset | Window | Stride | Cap per trial |
| --- | --- | --- | --- |
| UR Fall (30 fps) | 30 frames (1.0 s) | 15 frames | none |
| UP-Fall (~18 fps) | 18 frames (~1.0 s) | 9 frames | 20 windows, evenly spaced |

Windows never cross trials. UP-Fall ADL trials (walking, standing, sitting, laying) are up to about 6× longer than fall trials, so each trial keeps at most 20 windows, chosen evenly across the trial (`numpy.linspace` over the window start positions), so long ADL trials do not swamp the falls.

## Features (per window)

"Detected frames" are frames of the window in which MediaPipe found a pose.

| Feature | Definition |
| --- | --- |
| `hip_height_mean`, `_min`, `_max`, `_std` | Hip height = (ankle center y − hip center y) / L, per detected frame: how far the hips are above the ankles, in body lengths. About 0.45 when standing, about 0 when lying. Mean, min, max and standard deviation over the window. |
| `hip_vel_max_drop` | Hip vertical velocity between consecutive detected frames = Δ(hip center y) / L / Δt, in body lengths per second, positive = moving **down**. Maximum over the window (the fastest drop). |
| `hip_vel_mean` | Mean of the same hip vertical velocity over the window. |
| `torso_angle_mean`, `_max` | Angle in degrees between the hip→shoulder vector and straight up in the image: 0° upright, 90° horizontal, 180° upside down. Mean and max over detected frames. |
| `bbox_aspect_mean`, `_max` | Width / height of the box around all 33 landmarks, per detected frame. Below 1 when upright, above 1 when lying. Mean and max. |
| `kp_speed_mean`, `kp_speed_max` | Keypoint speed between consecutive detected frames = mean over the 33 landmarks of the displacement / L / Δt (body lengths per second). Mean and max over the window. |
| `missing_rate` | Fraction of the window's frames with no detected pose. |
| `longest_missing_run_s` | Longest run of consecutive undetected frames in the window × the trial's median frame interval, in seconds. Comparable across 30 fps and 18 fps data. |

Missing frames are informative: in both datasets MediaPipe tends to lose the person while they lie on the floor after a fall (see [`pose_model_comparison.md`](pose_model_comparison.md)). Windows with no detected frame have only the two missing-frame features; windows with one detected frame have no velocity features. Those windows stay in `windows.csv` with NaN geometry. The baseline drops them and reports how many it dropped per class.
