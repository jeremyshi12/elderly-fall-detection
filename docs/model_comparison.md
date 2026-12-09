# Model Comparison, Tuning and Explainability

Code: [`src/train_models.py`](../src/train_models.py), shared pieces in [`src/modeling.py`](../src/modeling.py). Raw numbers: [`results/model_comparison.json`](../results/model_comparison.json), [`results/tuning_results.json`](../results/tuning_results.json), [`results/feature_importance.json`](../results/feature_importance.json).

## Setup (frozen for fairness)

- **Data:** the 625 UR Fall windows used by the baseline (30 frames, 1 s; 156 fall / 469 ADL), all 14 features from [`feature_engineering.md`](feature_engineering.md). No feature changes in the comparison.
- **Folds:** the baseline's 5 folds, `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)` grouped by sequence. `src/modeling.py` recreates them and asserts that every fold's test sequences match `results/baseline_metrics.json`. No sequence has windows in both train and test.
- **Metrics:** mean ± std across the 5 folds, threshold 0.5.
- **Models**, all scikit-learn except the MLP:
  - Logistic regression: `StandardScaler → LogisticRegression(class_weight="balanced", max_iter=1000)` (the 3B baseline).
  - Random forest: `RandomForestClassifier(class_weight="balanced_subsample")`, 100 trees.
  - SVC: `StandardScaler → SVC(kernel="rbf", probability=True, class_weight="balanced")`.
  - PyTorch MLP: `StandardScaler → 14 → 32 → 32 → 1`, ReLU, dropout 0.2, Adam (lr 1e-3, weight decay 1e-4), `BCEWithLogitsLoss` with `pos_weight` = ADL/fall ratio of the training fold (the same balancing as `class_weight="balanced"`). Early stopping (patience 25, max 300 epochs) on a sequence-disjoint fifth of each training fold. This is the project's only PyTorch code.

## Part A: Comparison

| Model | Accuracy | Precision | **Recall (falls)** | **F1** | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.742 ± 0.038 | 0.496 ± 0.053 | 0.648 ± 0.057 | 0.558 ± 0.028 | 0.806 ± 0.027 |
| Random forest | 0.823 ± 0.071 | 0.763 ± 0.209 | 0.469 ± 0.082 | 0.578 ± 0.126 | 0.847 ± 0.116 |
| SVC (RBF) | 0.789 ± 0.029 | 0.630 ± 0.123 | 0.456 ± 0.069 | 0.518 ± 0.041 | 0.810 ± 0.069 |
| **PyTorch MLP** | 0.786 ± 0.043 | 0.562 ± 0.075 | **0.738 ± 0.076** | **0.634 ± 0.054** | 0.863 ± 0.068 |

![Model comparison](../results/model_comparison.png)

**Winner (rule: highest mean fall recall, tie-break on F1): the PyTorch MLP**, ahead of the runner-up, logistic regression, by **+0.090 recall** (0.738 vs 0.648) and **+0.076 F1** (0.634 vs 0.558). No tie-break was needed. The random forest and SVC have the best accuracy and precision but miss more than half of the fall windows (recall 0.47 and 0.46), which is the wrong trade for a fall detector.

**Seed check.** Unlike the other three models, the MLP's result depends on its random initialization. Over 5 seeds the untuned MLP averages **recall 0.705** (range 0.630–0.758) and **F1 0.591** (range 0.540–0.636). Seed 0, used in the table, is near the top of that range. The MLP still beats logistic regression on average (+0.057 recall, +0.033 F1), so the winner does not change, but its worst seed (recall 0.630) is below logistic regression. The real margin is smaller and less certain than the single-run table suggests.

## Part B: Hyperparameter Tuning

`GridSearchCV`, **nested**: the outer loop is the 5 baseline folds; inside each outer training fold the grid is scored with `StratifiedGroupKFold(n_splits=4)` grouped by sequence, so the test fold is never seen during selection. Grid choice is by **F1**, with recall and ROC-AUC recorded. We tune on F1 rather than recall because recall alone rewards calling everything a fall; recall stays the headline metric for comparing models.

| Model | Grid | Chosen on all windows | Untuned recall / F1 | Tuned (nested) recall / F1 | Δ recall / Δ F1 |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | `C` ∈ {0.01, 0.1, 1, 10} | `C = 10` | 0.648 / 0.558 | 0.673 / 0.570 | **+0.025 / +0.012** |
| PyTorch MLP | hidden ∈ {16, 32, 64} × lr ∈ {1e-3, 1e-2} × weight decay ∈ {1e-4, 1e-2} | hidden 32, lr 1e-2, weight decay 1e-2 | 0.738 / 0.634 | 0.731 / 0.632 | **−0.007 / −0.002** |

**The logistic-regression `C` sweep is also the regularization sweep** (`C` is the inverse of the L2 penalty strength):

| `C` (L2 strength 1/C) | Mean F1 | Mean recall | Mean ROC-AUC |
| --- | --- | --- | --- |
| 0.01 (strongest) | 0.432 | 0.494 | 0.726 |
| 0.1 | 0.503 | 0.596 | 0.786 |
| 1 (default) | 0.558 | 0.648 | 0.806 |
| 10 (weakest) | **0.576** | **0.679** | **0.812** |

Every metric improves as regularization weakens: with 14 features and about 500 training windows, a linear model underfits more than it overfits. Four of the five outer folds chose `C = 10`.

**MLP tuning did not help.** Under nested CV the tuned MLP is within 0.01 of the untuned one on every metric. The outer folds chose four different settings (hidden 16, 32 and 64), a sign that the grid differences are within noise. The setting chosen on all windows (hidden 32, lr 1e-2, weight decay 1e-2) scores recall 0.815 / F1 0.647 on the 5 folds it was selected on, but that number is optimistic because those folds picked it. **Report the nested 0.731 / 0.632 as the grouped-CV result for the selected MLP after nested hyperparameter tuning.** Two caveats keep it from being fully unbiased: the MLP's hyperparameters are scored on these same outer folds, and the model type itself (MLP vs. the other three) was also chosen on them (Part A), so the estimate still slightly favors the winner. The default hidden size (32) is in the grid on purpose, so tuning could always fall back to the untuned setting.

**Saved model:** the tuned MLP, refit on all 625 windows → `models/best_model.joblib` (committed since Step 3F; recreate with `python src/train_models.py`). It was fit on a DataFrame, so `model.feature_names_in_` gives the column order. Loading it needs `src/` on the import path, because the MLP class lives in `src/modeling.py`.

## Part D: Explainability

![Feature importance](../results/feature_importance.png)

**Tuned MLP, permutation importance** (mean drop in ROC-AUC when one feature is shuffled in the held-out fold, 20 repeats, averaged over the 5 folds):

| Rank | Feature | ROC-AUC drop |
| --- | --- | --- |
| 1 | `bbox_aspect_max` | 0.155 |
| 2 | `hip_vel_mean` | 0.143 |
| 3 | `hip_vel_max_drop` | 0.106 |
| 4 | `kp_speed_mean` | 0.072 |
| 5 | `hip_height_max` | 0.053 |
| 6 | `kp_speed_max` | 0.051 |
| 7 | `torso_angle_mean` | 0.050 |
| 8 | `hip_height_mean` | 0.046 |
| 9 | `torso_angle_max` | 0.028 |
| 10 | `hip_height_min` | 0.027 |

The two missingness features rank 12th and 13th (0.022 and 0.017).

**Reading.**
- **The physics checks out.** The MLP leans on how wide the body becomes (`bbox_aspect_max`: a lying body is wider than tall), how fast and how far the hips move down (`hip_vel_mean`, `hip_vel_max_drop`), and overall motion (`kp_speed_mean`). Hip drop is the textbook fall signal, and here it is the second and third most important feature.
- **Torso angle matters less than expected** (7th and 9th). It measures the same thing as the box aspect ratio, a horizontal body, and the box aspect is the more robust of the two, because torso angle depends on only four landmarks.
- **Missingness is not a fall signal on UR Fall.** It is near the bottom of the ranking, and the logistic-regression coefficient on `missing_rate` points toward **ADL** (−2.35). The reason is in the data: the windows with no detected pose were the empty room at the start of ADL clips (74 of the 75 dropped windows were ADL), and among the kept windows ADL has the higher missing rate (0.072 vs 0.039 for falls). The ablation confirms this ([`ablation.md`](ablation.md)).

**Logistic regression (tuned, `C = 10`), standardized coefficients.** The largest are `bbox_aspect_max` +2.76 (toward fall), `hip_height_max` −2.60 (lower hips → fall), `missing_rate` −2.35, `longest_missing_run_s` +2.01, `bbox_aspect_mean` −1.77, `hip_vel_mean` +1.60 and `hip_vel_max_drop` −1.55. Several of these come in **correlated pairs with opposite signs** (missing rate vs longest missing run, mean vs max box aspect, mean vs max hip velocity). With weak regularization, the model balances one feature of a pair against the other, so read each pair's combined effect rather than one coefficient. The unpaired signals agree with the MLP: a wider body, lower hips and downward hip motion push toward fall.

## Part F: UP-Fall External Check (complete: 187 / 187 trials)

**What data was available:** all 187 UP-Fall trials (Camera 1, trial 1; 17 subjects × 11 activities) were extracted by 2026-12-08 10:44, before the 12:00 cutoff. One trial, S5 A11 (laying), has no detected pose in any frame, so it has no windows. 186 windows with no usable pose are not scored. They are mostly laying (60) and walking (59), plus 67 from falls A2–A4.

`models/best_model.joblib` (trained on UR Fall only; it never saw UP-Fall) is run on UP-Fall's 18-frame (~1 s) windows, capped at 20 per trial. Code: [`src/upfall_check.py`](../src/upfall_check.py); numbers: [`results/upfall_external_check.json`](../results/upfall_external_check.json).

| UP-Fall, all subjects | Windows | Accuracy | Precision | **Recall (falls)** | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Pooled | 3,385 (1,520 fall / 1,865 ADL) | 0.586 | 0.524 | **0.876** | 0.656 | 0.785 |
| Per subject, mean ± std (17 held-out subjects) | ~199 each | 0.585 ± 0.056 | 0.520 ± 0.051 | 0.875 ± 0.144 | 0.649 ± 0.072 | 0.786 ± 0.108 |

Confusion matrix [ADL, Fall]: [[653, 1212], [188, 1332]]. **The model calls 65% of ADL windows falls.**

**Per subject (leave-one-subject-out without retraining):** every UP-Fall subject is unseen by the model, so each row is a held-out subject. Fall recall ranges from 0.596 (S10) and 0.600 (S5) to 1.000 (S9, S14, S16). The ADL false-alarm rate is 0.57–0.72 for **every** subject, so the false alarms are not caused by a few unusual people. A LOSO experiment that *trains* on UP-Fall subjects would need retraining, which this step does not do.

| UP-Fall activity | Windows | Called fall |
| --- | --- | --- |
| A1 falling forward using hands | 315 | 99.7% |
| A2 falling forward using knees | 299 | 80.9% |
| A3 falling backwards | 295 | 85.4% |
| A4 falling sideward | 293 | 99.3% |
| A5 falling sitting in empty chair | 318 | 73.3% |
| A6 walking | 281 | 13.5% |
| **A7 standing** | 340 | **99.1%** |
| **A8 sitting** | 340 | **96.8%** |
| A9 picking up an object | 304 | 81.3% |
| A10 jumping | 340 | 1.2% |
| **A11 laying** | 260 | **98.8%** |

**Reading.**
- **Falls transfer well:** recall 0.876, highest for forward and sideward falls (A1, A4, above 99%), lowest for falling into a chair (A5, 73%), the gentlest of the five.
- **Standing and sitting still are the failure:** the model calls them falls 99% and 97% of the time. These windows are clearly upright (median hip height 0.55–0.57, box aspect 0.32–0.38), but they are almost motionless: median keypoint speed is 0.035–0.041 body lengths/s. UR Fall's ADL clips almost never contain a person holding still for a whole second: only 0.9% of its ADL training windows move that little (5th percentile 0.199). The model never learned that "still and upright" is normal, and stillness is what a person lying after a fall looks like. Walking (13.5%) and jumping (1.2%), which are full of motion, are rarely flagged.
- **Laying (98.8%) is the expected hard negative:** in 2-D pose, lying down on purpose looks like the end of a fall (error-analysis patterns 5 and 6). The state machine and CLIP are meant to handle this case, but on its own the window model cannot.
- **So UR Fall alone is not enough training data for a deployable model.** Its ADL clips lack long still periods. The fix is to train on UP-Fall ADL as well (for example, leave-one-subject-out training on UP-Fall plus UR Fall), which is beyond this frozen-model step.
