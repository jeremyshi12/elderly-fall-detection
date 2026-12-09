# Attribution

## Contributors

This project was built by Jeremy Shi with AI assistance. Claude Code (Anthropic) generated the initial implementations and the first drafts of the documentation and figures; the contributions below are Jeremy's, in his own words.

**Jeremy Shi (project author):**
- I chose the problem, the datasets and the evaluation design, and set the requirements for each step in the task commands.
- Contributed to `src/extract_pose.py`, `src/fetch_urfall.py`, `src/fetch_upfall.py`, `src/build_features.py`, `src/train_baseline.py`, `src/modeling.py`, `src/train_models.py`, `src/ablation.py`, `src/error_analysis.py`, `src/upfall_check.py`, `src/alert_logic.py`, `src/evaluate_events.py`, `src/clip_verify.py`, `src/train_upfall.py`, `app/app.py` and `models/download_pose_model.sh`, wrote the `FallDetector` methods `add_frame`, `_score_window` and `finish` in `app/app.py` , including the window-emission schedule that keeps live windows aligned with training.
- I rewrote the download and quota handling in `src/fetch_upfall.py`: I diagnosed Google Drive's per-file quota behaviour, added the deferred-retry passes, and found the MiB-vs-decimal size-check bug that had wrongly rejected 51 zips.
- For the later changes I diagnosed the issues, specified the fixes, and verified Claude Code's implementations: frame-interval filtering and stream-gap window scheduling in `app/app.py`; the fresh browser session on every camera start and the stale-response guards in `app/templates/web_app.html`; the seed-check reuse in `src/train_models.py`; single-pass cancellation counting in `src/evaluate_events.py`; the curl-failure path in `src/fetch_upfall.py`; the atomic model download in `src/extract_pose.py`.
- Checks I ran myself: I verified that the two logistic-baseline implementations give identical predictions and metrics on the 625 UR Fall windows.

**Claude Code:** wrote docs/ for result of my research and analysis, generated the initial implementation of `src/extract_pose.py`, `src/fetch_urfall.py`, `src/fetch_upfall.py`, `src/build_features.py`, `src/train_baseline.py`, `src/modeling.py`, `src/train_models.py`, `src/ablation.py`, `src/error_analysis.py`, `src/upfall_check.py`, `src/alert_logic.py`, `src/evaluate_events.py`, `src/clip_verify.py`, `src/train_upfall.py`, `app/app.py`, `app/web_app.py` (with its page `app/templates/web_app.html`) and `models/download_pose_model.sh`; wrote the first drafts of `README.md`, `SETUP.md`, the docs in `docs/` (including `related_work.md`, whose company descriptions were checked against each company's own website), this file and the figures in `results/`; also did the local shell, git and build work — the initial repository skeleton, the venv and the pinned `requirements.txt`, and the dataset measurement and downloads; executed the later changes from Jeremy's specifications.

**Muse:** planning for the timeline, review tasks, and give feedback on the progress.

Every file starts with a short attribution header pointing here.

## Datasets

- **UR Fall Detection Dataset** (University of Rzeszów) — http://fenix.ur.edu.pl/~mkepski/ds/uf.html
  - **Used:** all 70 camera-0 RGB sequences (30 falls, 40 ADL) for training and evaluation. `fall-01` and `adl-01` also serve the pose sanity check and the app self-test.
  - **Posture annotation** (`urfall-cam0-falls.csv`, same page): never used for training. It is used only to analyse errors, to pick true-fall frames by phase for the CLIP evaluation, and to time fall onset in the event evaluation.
  - Not redistributed in this repo; see the dataset page for usage terms.
  - **Citation:** B. Kwolek and M. Kepski, "Human fall detection on embedded platform using depth maps and wireless accelerometer," *Computer Methods and Programs in Biomedicine*, vol. 117, no. 3, pp. 489–501, 2014.

- **UP-Fall Detection Dataset** (Universidad Panamericana) — https://sites.google.com/up.edu.mx/har-up/
  - **Used:** Camera 1, trial 1 RGB frames for all 17 subjects and 11 activities (187 trials), downloaded trial by trial from the official site. Pose is extracted and the raw frames are deleted.
  - **Purpose:** the external check of the UR Fall model, and leave-one-subject-out training (`models/upfall_model.joblib`).
  - Not redistributed in this repo.
  - **Citation:** L. Martínez-Villaseñor, H. Ponce, J. Brieva, E. Moya-Albor, J. Núñez-Martínez, and C. Peñafort-Asturiano, "UP-Fall Detection Dataset: A Multimodal Approach," *Sensors*, vol. 19, no. 9, 1988, 2019. doi:10.3390/s19091988.

### Examined but not used

- **3D skeletons UP-Fall Dataset** (T. Koffi, Zenodo record 12773013, doi:10.5281/zenodo.12773013, CC-BY-4.0): downloaded and inventoried, not used for training. It contains only fall activities 1–5 (no ADL) for 5 subjects, so it cannot support a fall-vs-ADL classifier. See `docs/dataset_inventory.md`.
- **OmniFall** (Hugging Face `simplexsigil2/omnifall`, CC-BY-NC-4.0): checked, not used. For real recordings it provides only temporal labels that point to each original dataset's videos, no pose data.

## Pretrained Models

- **MediaPipe Pose Landmarker** (float16, pretrained by Google, Apache 2.0) — https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
  - Downloaded by `models/download_pose_model.sh` (or automatically by `src/extract_pose.py`), not committed. Used as is, not fine-tuned.
  - **Full** (`pose_landmarker_full.task`): the default model, used for all results and the app.
  - **Lite** (`pose_landmarker_lite.task`): optional via `--model`; used only for the comparison in `docs/pose_model_comparison.md`.
  - **Citation** (the BlazePose model family it builds on): V. Bazarevsky et al., "BlazePose: On-device Real-time Body Pose tracking," CVPR Workshop on Computer Vision for Augmented and Virtual Reality, 2020.
- **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`, OpenAI, MIT license) — https://huggingface.co/openai/clip-vit-base-patch32
  - Pretrained and used zero-shot with four fixed text prompts; not fine-tuned. Downloaded automatically on first use.
  - **Citation:** A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," ICML 2021.

The two trained models in `models/` (`best_model.joblib`, `upfall_model.joblib`) were trained by this project's own code.

## Libraries

Versions are the ones pinned in `requirements.txt`. Library rule: `docs/tech_stack.md`.

- **MediaPipe** 1.3.0 (Google, Apache 2.0) — https://github.com/google-ai-edge/mediapipe — Pose Landmarker Tasks API, including its landmark connection list for drawing the skeleton.
- **OpenCV** (`opencv-contrib-python` 5.1.0.95, Apache 2.0) — https://opencv.org — frame and video I/O, webcam capture, the app window, and drawing pose overlays and text. No OpenCV ML.
- **scikit-learn** 1.9.1 (BSD-3) — https://scikit-learn.org
  - Models and preprocessing: `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, `SVC`, `Pipeline`, and `BaseEstimator`/`ClassifierMixin` (to wrap the PyTorch MLP).
  - Splitting and tuning: `StratifiedGroupKFold`, `LeaveOneGroupOut`, `GridSearchCV`.
  - Analysis: `permutation_importance` and metrics.
- **joblib** 1.6.0 (BSD-3) — saving and loading the trained pipelines.
- **PyTorch** 2.15.0 (BSD-3) — https://pytorch.org — the custom MLP in `src/modeling.py` (`nn.Linear`, `nn.Dropout`, `BCEWithLogitsLoss`, Adam), and the backend that runs CLIP.
- **Hugging Face Transformers** 5.27.0 (Apache 2.0) — https://github.com/huggingface/transformers — `CLIPModel` and `CLIPProcessor` only, in `src/clip_verify.py`.
- **Pillow** 13.0.0 (MIT-CMU) — images passed to CLIP.
- **NumPy** 2.4.6, **pandas** 3.1.2 (BSD-3) — feature computation and data handling.
- **matplotlib** 3.11.2 (PSF-based license) — the figures in `results/` (confusion matrix, model comparison, feature importance).
- **Jupyter** 1.1.1 (BSD-3) — installed for exploration; no notebook is committed.
- **Flask** 3.1.3 (BSD-3) — https://flask.palletsprojects.com — the local web UI in `app/web_app.py` only; not ML.

No code was copied or adapted from external sources. The libraries and models above are used through their public APIs.
