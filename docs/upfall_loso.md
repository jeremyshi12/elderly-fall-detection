# UP-Fall Leave-One-Subject-Out (LOSO)

Code: [`src/train_upfall.py`](../src/train_upfall.py). Numbers: [`results/upfall_loso_metrics.json`](../results/upfall_loso_metrics.json).

**Question:** the UR Fall model calls 99% of UP-Fall *standing* and 97% of *sitting* windows falls, because UR Fall has almost no still ADL ([`model_comparison.md`](model_comparison.md), Part F). Does training on UP-Fall, which has still ADL, fix that? And is the result subject-independent?

## Setup

- **Data:** UP-Fall Camera 1, trial 1, all 17 subjects × 11 activities. **3,385 windows** with a detected pose (1,520 fall / 1,865 ADL); the other 186 of the 3,571 windows have no pose and are dropped. Windows are 18 frames (~1 s), stride 9, at most 20 per trial ([`dataset_inventory.md`](dataset_inventory.md)).
- **Evaluation:** `LeaveOneGroupOut` by subject. There are 17 folds: each trains on 16 subjects and tests on the held-out one, and no subject appears on both sides. Threshold 0.5.
- **Models:** the Step 3C Part A settings, unchanged.
  - Logistic regression (`C=1`, balanced).
  - Random forest (100 trees, `balanced_subsample`).
  - RBF SVC (balanced, `probability=True`).
  - PyTorch MLP (14 → 32 → 32 → 1, dropout 0.2, Adam lr 1e-3, weight decay 1e-4, early stopping on a subject-disjoint fifth of the training subjects), averaged over **3 training seeds**.
- **Winner rule:** highest mean fall recall across the 17 subjects; tie-break on F1.

## Results: Mean Across the 17 Held-Out Subjects (± std)

| Model | Accuracy | Precision | **Recall (falls)** | **F1** | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.869 ± 0.050 | 0.830 ± 0.089 | 0.892 ± 0.056 | 0.857 ± 0.058 | 0.929 ± 0.040 |
| Random forest | 0.891 ± 0.067 | 0.861 ± 0.083 | 0.902 ± 0.099 | 0.879 ± 0.081 | 0.954 ± 0.041 |
| SVC (RBF) | 0.880 ± 0.049 | 0.841 ± 0.090 | 0.904 ± 0.049 | 0.869 ± 0.057 | 0.945 ± 0.035 |
| **PyTorch MLP** (3 seeds) | 0.885 ± 0.053 | 0.831 ± 0.088 | **0.938 ± 0.050** | **0.878 ± 0.058** | 0.946 ± 0.047 |

**Winner: the PyTorch MLP**, ahead of the runner-up SVC by **+0.034 recall** and **+0.009 F1**. All four models are close: F1 spans 0.857–0.879, and random forest has the best F1 and precision. The MLP wins on the recall-first rule. Pooled over all held-out windows, the MLP scores accuracy 0.884, precision 0.826, recall 0.939, F1 0.879, ROC-AUC 0.949.

### Per Subject (MLP, mean of 3 seeds)

| Subject | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| **S13 (worst F1)** | 0.757 | 0.778 | **0.767** | 0.883 |
| S2 | 0.683 | 0.952 | 0.795 | 0.829 |
| S4 | 0.743 | 0.906 | 0.816 | 0.974 |
| S1 | 0.796 | 0.924 | 0.855 | 0.919 |
| S3 | 0.800 | 0.921 | 0.856 | 0.880 |
| S10 | 0.801 | 0.933 | 0.862 | 0.966 |
| S6 | 0.774 | 0.973 | 0.862 | 0.992 |
| S16 | 0.801 | 0.947 | 0.867 | 0.934 |
| S7 | 0.836 | 0.911 | 0.872 | 0.947 |
| S14 | 0.792 | 0.979 | 0.875 | 0.926 |
| S17 | 0.802 | 0.971 | 0.878 | 0.910 |
| S8 | 0.812 | 0.962 | 0.881 | 0.983 |
| S9 | 0.812 | 0.978 | 0.887 | 0.983 |
| S5 | 0.974 | 0.882 | 0.926 | 0.971 |
| S11 | 0.972 | 0.962 | 0.967 | 0.979 |
| S12 | 0.973 | 0.970 | 0.972 | 0.997 |
| **S15 (best F1)** | 0.993 | 0.990 | **0.991** | 1.000 |

**The four best subjects are a data artifact, not easier people.** S15, S12, S11 and S5 are exactly the four subjects whose *laying* (A11) trial MediaPipe barely tracked (0–26 frames with pose out of about 1,100), so their laying windows were dropped before scoring. Laying is the model's main remaining false alarm (below), so these subjects lose their hardest ADL, and their precision jumps to 0.97–0.99. On the 13 subjects whose laying was scored, precision is 0.68–0.84. The worst subject, **S13**, has the lowest fall recall (0.778); S5 (0.882) is the only other subject below 0.9.

## Does Training with UP-Fall's Still ADL Fix the Standing/Sitting False Alarms? Yes.

Same 3,385 UP-Fall windows, threshold 0.5:

| | UR Fall-trained model (frozen, Step 3D) | **UP-Fall-trained MLP (LOSO)** |
| --- | --- | --- |
| Precision | 0.524 | **0.826** |
| Recall (falls) | 0.876 | 0.939 |
| F1 | 0.656 | 0.879 |
| ROC-AUC | 0.785 | 0.949 |
| **A7 standing called fall** | 99.1% | **0.5%** |
| **A8 sitting called fall** | 96.8% | **6.8%** |
| A9 picking up an object called fall | 81.3% | 5.6% |
| A11 laying called fall | 98.8% | **95.9%** |

Once the training data contains people holding still, the model stops reading stillness as a fall. Standing and sitting false alarms almost disappear, and precision rises from 0.524 to 0.826 without losing recall. All four LOSO models agree: standing ≤ 0.6% and sitting ≤ 6.8% for every model.

**What is left is laying.** About 249 of the MLP's roughly 300 false-alarm windows (83%) are A11 laying, which is still called a fall 96% of the time (random forest: 76%). Lying down on purpose and lying after a fall look the same in a 1-second pose window. Separating them needs the descent before it, which is what the state machine and CLIP verification in [`alert_logic.md`](alert_logic.md) are for.

## Transfer Between Datasets (2 × 2)

| Train ↓ / Test → | **UR Fall** (625 windows) | **UP-Fall** (3,385 windows) |
| --- | --- | --- |
| **UR Fall** | recall 0.731, precision 0.551, F1 0.628, ROC-AUC 0.848 *(tuned MLP, nested CV by sequence, Step 3C)* | recall 0.876, precision 0.524, F1 0.656, ROC-AUC 0.785 *(frozen `best_model.joblib`, Step 3D)* |
| **UP-Fall** | recall 0.571, precision 0.368, F1 0.447, ROC-AUC 0.694 *(`upfall_model.joblib`, refit on all UP-Fall, tested once)* | recall 0.939, precision 0.826, F1 0.879, ROC-AUC 0.949 *(MLP, LOSO by subject)* |

All four cells are pooled over windows, so the numbers are comparable.

**Reading.**
- **Neither dataset transfers well to the other**; each in-domain result beats the cross-domain one.
- **UR → UP** keeps recall but loses precision, because UR Fall has no still ADL.
- **UP → UR** loses both. Its fall recall on UR Fall depends on the phase: 0.94 on lying windows, 0.64 on falling windows and 0.31 on the pre-fall walking windows (the weak-label windows from [`error_analysis.md`](error_analysis.md), pattern 1). UP-Fall's fall trials end in several seconds of lying (in S1 A1, about 6 of 10 s), so the model has learned "on the floor" better than "about to fall".
- **Its 153 false-alarm windows on UR Fall** come from 34 of the 40 ADL clips. The most come from the lying-down clips: `adl-37` (13), `adl-31` (10), `adl-35` (10), `adl-11` (9), `adl-36` (8), `adl-10` (7). This is consistent with UP-Fall laying being called a fall.
- **The window features also differ by camera.** UP-Fall ADL has a median keypoint speed of 0.108 body lengths/s, against 0.602 for UR Fall ADL.

**For the app:** `models/upfall_model.joblib` (the MLP refit on all 3,385 UP-Fall windows, seed 0) is far more precise on UP-Fall-like scenes: a fixed camera with people often standing or sitting still. `models/best_model.joblib` (UR Fall) is better only on UR Fall itself. A deployed home camera sees a lot of standing and sitting, which is the failure that ruled out the UR Fall model (99% / 97% false alarms). That favours the UP-Fall model, with the state machine and CLIP handling the laying case. Both files are committed (since Step 3F); recreate them with `python src/train_models.py` and `python src/train_upfall.py`.
