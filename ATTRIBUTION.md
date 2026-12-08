# Attribution

## AI Tools

| Tool | How it was used |
| --- | --- |
| Claude Code (Anthropic) | Local shell/git/build work: generated the initial repository skeleton (directory structure, placeholder docs, `.gitignore`), set up the venv, measured and downloaded the datasets, and wrote `src/extract_pose.py`, `src/fetch_urfall.py`, `src/fetch_upfall.py`, `src/build_features.py`, `src/train_baseline.py`, `src/modeling.py`, `src/train_models.py`, `src/ablation.py`, `src/error_analysis.py`, `src/upfall_check.py`, `src/alert_logic.py`, `src/evaluate_events.py`, `src/clip_verify.py`, `src/train_upfall.py`, `app/app.py` and `models/download_pose_model.sh`, plus the docs in `docs/` and the figures in `results/`. |
| Muse | Planning, task commands, and review. |

_TODO: Add every further use of AI tools, with what was generated and what was modified by hand._

## Datasets

- **UR Fall Detection Dataset** (University of Rzeszów) — http://fenix.ur.edu.pl/~mkepski/ds/uf.html
  - Used: all 70 camera-0 RGB sequences (30 falls, 40 ADL) for training and evaluation, plus `fall-01`/`adl-01` for the pose sanity check. The per-frame posture annotation `urfall-cam0-falls.csv` from the same page is used only in the error analysis, never for training. Not redistributed in this repo; see the dataset page for usage terms.
  - Citation: B. Kwolek and M. Kepski, "Human fall detection on embedded platform using depth maps and wireless accelerometer," *Computer Methods and Programs in Biomedicine*, vol. 117, no. 3, pp. 489–501, 2014.

- **UP-Fall Detection Dataset** (Universidad Panamericana) — https://sites.google.com/up.edu.mx/har-up/
  - Used: Camera 1, trial 1 RGB frames for all 17 subjects and 11 activities (187 trials), downloaded trial by trial from the official site; pose is extracted and the raw frames are deleted. Used for the external check of the UR Fall model and for leave-one-subject-out training (`models/upfall_model.joblib`). Not redistributed in this repo.
  - Citation: L. Martínez-Villaseñor, H. Ponce, J. Brieva, E. Moya-Albor, J. Núñez-Martínez, and C. Peñafort-Asturiano, "UP-Fall Detection Dataset: A Multimodal Approach," *Sensors*, vol. 19, no. 9, 1988, 2019. doi:10.3390/s19091988.

### Examined but not used

- **3D skeletons UP-Fall Dataset** (T. Koffi, Zenodo record 12773013, doi:10.5281/zenodo.12773013, CC-BY-4.0): downloaded and inventoried, not used for training. It contains only fall activities 1–5 (no ADL) for 5 subjects, so it cannot support a fall-vs-ADL classifier. See `docs/dataset_inventory.md`.
- **OmniFall** (Hugging Face `simplexsigil2/omnifall`, CC-BY-NC-4.0): checked, not used. For real recordings it provides only temporal labels that point to each original dataset's videos, no pose data.

## Libraries and Code

- **MediaPipe** 1.3.0 (Google, Apache 2.0) — https://github.com/google-ai-edge/mediapipe — Pose Landmarker Tasks API.
- **Pose Landmarker models** (float16, pretrained by Google) — https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker — downloaded via `models/download_pose_model.sh`, not committed.
  - **Full** (`pose_landmarker_full.task`): the default model.
  - **Lite** (`pose_landmarker_lite.task`): optional via `--model`; used only for the comparison in `docs/pose_model_comparison.md`.
- **OpenCV** (`opencv-contrib-python` 5.1.0.95, Apache 2.0) — https://opencv.org — frame/video I/O and drawing pose overlays only.
- **scikit-learn** 1.9.1 (BSD-3) — https://scikit-learn.org — `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, `SVC`, `Pipeline`, `StratifiedGroupKFold`, `GridSearchCV`, `permutation_importance`, metrics. Models are saved with `joblib`, which ships with scikit-learn.
- **Hugging Face Transformers** 5.27.0 (Apache 2.0) — https://github.com/huggingface/transformers — `CLIPModel` and `CLIPProcessor` only, for CLIP verification in `src/clip_verify.py`.
- **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`, OpenAI, MIT license) — https://huggingface.co/openai/clip-vit-base-patch32 — pretrained, used zero-shot; not fine-tuned. Citation: A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," ICML 2021.
- **PyTorch** 2.15.0 (BSD-3) — https://pytorch.org — only for the custom MLP in `src/modeling.py` (`nn.Linear`, `nn.Dropout`, `BCEWithLogitsLoss`, Adam).
- **NumPy** 2.4.6, **pandas** 3.1.2 (BSD-3) — feature computation and data handling.
- **matplotlib** 3.11.2 (PSF-based license) — confusion matrix plot.

_TODO: Add further libraries, pretrained models, and any code adapted from external sources (with links)._
