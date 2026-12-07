# Attribution

## AI Tools

| Tool | How it was used |
| --- | --- |
| Claude Code (Anthropic) | Local shell/git/build work: generated the initial repository skeleton (directory structure, placeholder docs, `.gitignore`), set up the venv, downloaded the UR Fall sanity-check sequences, and wrote `src/extract_pose.py` and `models/download_pose_model.sh`. |
| Muse | Planning, task commands, and review. |

_TODO: Add every further use of AI tools, with what was generated and what was modified by hand._

## Datasets

- **UR Fall Detection Dataset** (University of Rzeszów) — http://fenix.ur.edu.pl/~mkepski/ds/uf.html
  - Used so far: `fall-01-cam0-rgb` and `adl-01-cam0-rgb` only (pose sanity check). Not redistributed in this repo; see the dataset page for usage terms.
  - Citation: B. Kwolek and M. Kepski, "Human fall detection on embedded platform using depth maps and wireless accelerometer," *Computer Methods and Programs in Biomedicine*, vol. 117, no. 3, pp. 489–501, 2014.

## Libraries and Code

- **MediaPipe** 1.3.0 (Google, Apache 2.0) — https://github.com/google-ai-edge/mediapipe — Pose Landmarker Tasks API.
- **Pose Landmarker models** (float16, pretrained by Google) — https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker — downloaded via `models/download_pose_model.sh`, not committed.
  - **Full** (`pose_landmarker_full.task`): the default model.
  - **Lite** (`pose_landmarker_lite.task`): optional via `--model`; used only for the comparison in `docs/pose_model_comparison.md`.
- **OpenCV** (`opencv-contrib-python` 5.1.0.95, Apache 2.0) — https://opencv.org — frame/video I/O and drawing pose overlays only.

_TODO: Add further libraries, pretrained models, and any code adapted from external sources (with links)._
