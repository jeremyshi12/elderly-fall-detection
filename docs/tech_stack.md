# Tech Stack Rule

This file is the canonical copy of the project's library rule, for any tool or contributor.

**Any new import outside this list requires a check against this file first.**

## ML Stack

| Library | Used for |
| --- | --- |
| NumPy, pandas | Data handling |
| scikit-learn | All classifiers, preprocessing, splitting, tuning, and metrics |
| PyTorch | The custom MLP only |
| matplotlib | Plots (ROC curves, training curves, figures) |

## Infrastructure (not ML models we train)

| Library | Used for |
| --- | --- |
| MediaPipe | Pretrained pose extraction (Pose Landmarker); no classifier from it |
| OpenCV | Frame/video I/O, drawing pose overlays, saving images; no OpenCV ML (`cv2.ml`, `cv2.dnn`) |
| CLIP | Verification layer (`src/clip_verify.py`). CLIP via HuggingFace transformers CLIPModel (class tooling, HW5). open_clip is not allowed. |
| transformers | Scoped to CLIP only (`CLIPModel`); not for any other model |
| Jupyter | Notebook exploration |
| Flask | Local web UI only, not ML (`app/web_app.py`) |

## Banned

- XGBoost, LightGBM
- TensorFlow, Keras
- YOLO / Ultralytics packages
- Any other ML library, including ready-made fall-detection libraries

**Reason:** models are restricted to methods covered in ECE386/CS372 so every design choice can be justified from course content.
