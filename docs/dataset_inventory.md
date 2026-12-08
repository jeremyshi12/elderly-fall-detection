# Dataset Inventory

Four sources were examined. Two are used: **UR Fall** (baseline, all 70 sequences) and **UP-Fall raw camera footage** (Camera 1, trial 1, all 17 subjects). The other two could not support a fall-vs-ADL classifier.

| Source | Used? | Why |
| --- | --- | --- |
| UR Fall, camera 0 RGB | **Yes**, baseline | 30 falls + 40 ADL, small download, direct links |
| UP-Fall raw camera frames (official site) | **Yes**, Camera 1, trial 1 | 17 subjects, 5 falls + 6 ADL, so splits can be subject-disjoint |
| UP-Fall 3D skeletons (Zenodo 12773013) | No | Falls only (activities 1–5), 5 subjects |
| OmniFall (Hugging Face) | No | Labels only; no pose data, and no frames for UP-Fall |

All pose data in this project comes from our own MediaPipe Pose Landmarker (Full) run, so both used datasets share the same 33-joint layout ([`feature_engineering.md`](feature_engineering.md)).

## UR Fall (used for the baseline)

- **Source:** http://fenix.ur.edu.pl/~mkepski/ds/uf.html (Kwolek & Kepski, 2014). Direct per-sequence zips, no login.
- **Downloaded:** every camera-0 RGB sequence, `fall-01..30-cam0-rgb` and `adl-01..40-cam0-rgb` (falls also have a camera 1, which ADL lack, so only camera 0 is used). Script: [`src/fetch_urfall.py`](../src/fetch_urfall.py).
- **Format:** one zip per sequence of PNG frames, 640 × 480 RGB, 30 fps, named `<sequence>-NNN.png`.
- **Encoding:** the sequence name is the only label. `fall-XX` = fall, `adl-XX` = activity of daily living. There is one fall or one activity per sequence.
- **Subjects:** **not published per sequence.** Evaluation therefore groups by sequence: all windows of a sequence are in the same fold. This prevents window leakage but does not guarantee subject-disjoint folds, because the same actor may appear in several sequences.

### UR Fall counts (camera 0, extracted with MediaPipe Full)

| | Sequences | Frames | Frames per sequence (min / max / mean) | Frames with pose | Detection rate |
| --- | --- | --- | --- | --- | --- |
| Falls | 30 | 2,995 | 55 / 215 / 100 | 2,774 | 92.6% |
| ADL | 40 | 8,941 | 70 / 400 / 224 | 7,036 | 78.7% |
| **Total** | 70 | 11,936 | 55 / 400 / 171 | 9,810 | 82.2% |

Lowest detection: `adl-19-cam0-rgb` 45%, `adl-22-cam0-rgb` 48%, `adl-23-cam0-rgb` 53%.

## UP-Fall raw camera footage (Camera 1, trial 1)

- **Source:** official UP-Fall site, https://sites.google.com/up.edu.mx/har-up/ (Martínez-Villaseñor et al., 2019). The download page links one Google Drive file per subject × activity × trial × file type. We parsed 6,706 links. Each trial has `DataSet`, `Features1&0.5`, `Features2&1`, `Features3&1.5`, `Camera1`, `Camera2`, `Camera1_OF`, `Camera2_OF` and resized optical-flow files.
- **Design:** 17 subjects × 11 activities × 3 trials × 2 cameras.
- **Activities** (from the UP-Fall paper; the download page shows only numbers): falls 1 forward using hands, 2 forward using knees, 3 backwards, 4 sideward, 5 sitting in an empty chair; ADL 6 walking, 7 standing, 8 sitting, 9 picking up an object, 10 jumping, 11 laying.
- **Encoding:** Drive file names are `Subject{s}Activity{a}Trial{t}Camera{c}.zip`. We store each trial as `S{ss}A{aa}T{t}C{c}`. The binary label comes from the activity id in this name: 1–5 fall, 6–11 ADL.
- **Format** (checked on `Subject1Activity9Trial1Camera1.zip` before the bulk download): a zip of PNG frames, 640 × 480 RGB. Each file name is the capture time, e.g. `2018-07-04T12_21_15.988990.png`. The A9 check trial had 181 frames over 9.92 s, **about 18.1 fps, irregular** (frame gap median 48.6 ms, range 35.6–233.8 ms). Windows are therefore 18 frames (about 1 s) and velocities use the real timestamps.

### Measured download sizes

Sizes were read from Drive's response for each file without downloading (863 files, 0 errors; 357 exact, 506 rounded by Drive to the nearest MiB, about ±1%). **Correction (Step 3D):** Drive's rounded sizes such as "553M" are binary megabytes (MiB, 2²⁰ bytes). The first version of this table read them as 10⁶ bytes, which understated the 506 rounded files by 4.9% and made `src/fetch_upfall.py` reject correctly downloaded large ADL zips as too big. The CSV and the tables below are corrected. The full table with Drive IDs is [`upfall_measured_sizes.csv`](upfall_measured_sizes.csv).

| Footage | Zips | Size | Mean per zip |
| --- | --- | --- | --- |
| ADL (A6–A11), Camera 1, all trials | 304 | 129.3 GB | 425 MB |
| ADL (A6–A11), Camera 2, all trials | 304 | 122.0 GB | 401 MB |
| Falls (A1–A5), Camera 1, all trials | 255 | 24.0 GB | 94 MB |

| Camera 1, per activity (3 trials × 17 subjects) | Size | Mean per trial |
| --- | --- | --- |
| A1–A5 (falls) | about 4.8 GB each | about 94 MB |
| A6 walking | 28.5 GB | 559 MB |
| A7 standing | 28.0 GB | 549 MB |
| A8 sitting | 27.8 GB | 544 MB |
| A9 picking up | 4.6 GB | 90 MB |
| A10 jumping | 13.8 GB | 271 MB |
| A11 laying | 26.6 GB | 542 MB |

**Site gap, verified during measurement:** Subject 8, Activity 11 (laying), **trials 2 and 3** have no Camera 1 or Camera 2 link on the download page, so only 304 of the expected 306 ADL trials per camera exist. Trial 1 for Subject 8 Activity 11 is present, so the trial-1 subset is complete.

### Subset decision: Camera 1, trial 1, all 11 activities, all 17 subjects

**187 trials, 51.7 GB.** Why:
- All 17 subjects keep a real **subject-disjoint** (leave-one-subject-out) evaluation, which UR Fall cannot provide.
- All 11 activities keep the hard ADL negatives, especially **laying (A11)**, which looks like the end of a fall.
- One trial per subject × activity cuts the download to a third of Camera 1 (about 153.3 GB for all trials). The other trials repeat the same subject and activity, so they add less new variety per GB.
- One camera is enough for a single-camera system; Camera 2 would double the size for a second viewpoint of the same events.
- Processing is zip by zip (download, extract pose, delete the zip), so at most a few zips are on disk at once. Script: [`src/fetch_upfall.py`](../src/fetch_upfall.py), resumable, order: falls → A11 + A9 → A6/A7/A8/A10.

### UP-Fall extraction status (at the Step 3B commit, 2026-12-08 01:45)

- **42 / 187 trials extracted**: A1 and A2 for all 17 subjects, A3 for 7 subjects, and the A9 format-check trial (S1). 7,561 frames, 7,265 with pose (96.1%).
- **Blocked by Google Drive's download quota.** After about 4 GB, Drive started answering almost every file with "Too many users have viewed or downloaded this file recently … it may take up to 24 hours". This is Drive's limit, not a broken link; files that are blocked one minute can be served later. `src/fetch_upfall.py` defers blocked trials and retries every 30 minutes with one worker, and stops a retry pass after 3 quota hits in a row so it does not keep requesting files.
- **Still 42 / 187 at the Step 3C run (02:10):** the provisional external check in [`model_comparison.md`](model_comparison.md) uses these 42 trials.
- **Time gate:** if extraction is not complete by 12:00 on 2026-12-08, it stops expanding, and whatever has been extracted is used only as external validation; the project moves on to Step 3C with the UR Fall baseline. Final UP-Fall counts (trials, windows, fall:ADL ratio, per-subject detection) will be added here when extraction ends.

## UP-Fall 3D skeletons, Zenodo 12773013 (not used)

- **Source:** "3D skeletons UP-Fall Dataset", T. Koffi, Zenodo, doi:10.5281/zenodo.12773013, CC-BY-4.0 (also on GitHub, `Tresor-Koffi/3D_skeletons-UP-Fall-Dataset`, same 5 zips).
- **Integrity:** all 5 zips (`SUBJECT1..5.zip`, 4.0 MB total) pass `unzip -t` and match Zenodo's MD5 checksums. All 5 subjects are complete as published.
- **Format:** CSV per trial, columns `Joint1_X, Joint1_Y, Joint1_Z, …, Joint33_Z, LABEL` (100 columns). The 33 joints follow MediaPipe's landmark order: in a standing frame, y increases from nose (J1) to shoulders (J12, J13), hips (J24, J25), knees (J26, J27) and ankles (J28, J29). x and y are normalized image coordinates.
- **Encoding:** `C{camera}S{subject}A{activity}T{trial}.csv`; a few names are malformed (`CS3A4T2`, `3S3A4T1`, `C2S1_A1_T2`).
- **Contents:** 82 trials, **5 subjects** (S1 20 files, S2 22, S3 19, S4 5, S5 16), **activities 1–5 only (falls)**, every file exactly 100 frames. `LABEL` is a per-frame impact flag (1 = impact, 0 = non-impact; 5,658 / 2,542 frames), not a fall/ADL label.
- **Why not used:** with no ADL trials, a label taken from the activity id makes every window a fall, so a fall-vs-ADL classifier cannot be trained or evaluated.

## OmniFall (not used)

- **Source:** Hugging Face `simplexsigil2/omnifall`, CC-BY-NC-4.0.
- **Contents:** for the real ("staged") datasets, including UP-Fall, only temporal segment labels (`path, label, start, end, subject, cam, dataset`) that point to each original dataset's videos, which must be obtained separately; no pose or skeleton data. The only footage it hosts is OF-Syn, 12,000 synthetic clips (9.7 GB) without subject IDs.
- **Why not used:** it adds no pose data and no UP-Fall frames beyond what the official site provides.
