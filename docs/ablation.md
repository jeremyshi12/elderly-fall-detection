# Ablation

Code: [`src/ablation.py`](../src/ablation.py). Raw numbers: [`results/ablation.json`](../results/ablation.json).

**Model:** the tuned winner, a PyTorch MLP with hidden 32, lr 1e-2 and weight decay 1e-2, held fixed in every cell. **Folds:** the 5 baseline sequence-grouped folds; when windows are rebuilt at another length, every sequence keeps its baseline fold. **Seeds:** an MLP's score moves with its random initialization, so each cell is run with 5 training seeds and reported as the mean (range over seeds in brackets). Each seed's number is itself a mean over the 5 folds.

**Caveat:** the hyperparameters were chosen on these same folds, so absolute levels are optimistic. The nested estimate for the all-features model is recall 0.731 / F1 0.632 ([`model_comparison.md`](model_comparison.md)). Compare the cells with each other, not with that number.

## Axis 1: Feature Set (30-frame windows, 625 windows)

| Feature set | Features | Recall (falls) | F1 |
| --- | --- | --- | --- |
| (a) All features | 14 | 0.760 [0.725–0.815] | 0.625 [0.586–0.647] |
| **(b) Without missingness** (`missing_rate`, `longest_missing_run_s`) | 12 | **0.761** [0.725–0.802] | **0.646** [0.612–0.686] |
| (c) Without speed/velocity (`hip_vel_max_drop`, `hip_vel_mean`, `kp_speed_mean`, `kp_speed_max`) | 10 | 0.676 [0.636–0.726] | 0.565 [0.556–0.579] |

**Headline: the missingness-as-signal idea is worth nothing on UR Fall.** Removing the two missingness features changes recall by **+0.001** and F1 by **+0.022**, both inside the spread between seeds. The model does as well without them, or slightly better.

Why it fails here, from the data:
- **The strongest missingness windows never reach the model.** Windows with no detected pose have no geometry and are dropped before training. 74 of those 75 windows are ADL (an empty room before the person walks in), not people lying on the floor after a fall.
- **The windows that remain carry little missingness.** Only 16.7% of fall windows and 19.4% of ADL windows have any missing frame, and the ADL average missing rate is higher (0.072 vs 0.039).
- **MediaPipe Full rarely loses a fallen person on UR Fall.** The lying-phase loss we saw in `fall-01` (frames 127–145) is the exception: falls have 92.6% detection overall.

The idea might still matter on footage where the detector loses fallen people more often, or if windows with no pose are kept and given a value instead of being dropped. On this data, it adds nothing.

**Speed and velocity features carry real signal:** without them recall drops by **0.084** (0.760 → 0.676) and F1 by **0.060**, the largest effect on this axis and well outside the seed spread. This agrees with the permutation importance, where hip velocity ranks 2nd and 3rd.

## Axis 2: Window Length (all features, stride = half the window)

| Window | Duration | Windows (fall) | Recall (falls) | F1 |
| --- | --- | --- | --- | --- |
| 15 frames | 0.5 s | 1,367 (368) | 0.677 [0.590–0.718] | 0.555 [0.525–0.583] |
| **30 frames** (default) | 1.0 s | 625 (156) | 0.760 [0.725–0.815] | 0.625 [0.586–0.647] |
| 60 frames | 2.0 s | 287 (59) | 0.767 [0.709–0.847] | 0.687 [0.661–0.738] |

**Note on the 60-frame condition:** 3 fall clips contributed no windows and were excluded from this condition's evaluation. `fall-16`, `fall-21` and `fall-22` are only 55–56 frames long, shorter than one 60-frame window. The 60-frame row therefore covers 27 fall clips (and all 40 ADL clips), while the 15- and 30-frame rows cover all 30.

Half-second windows are clearly worse (recall −0.083, F1 −0.070 vs 1 s): they are too short to contain a whole drop-and-land, and velocities over 15 frames are noisier. Going from 1 s to 2 s keeps recall about the same (+0.007, within seed noise) and raises F1 by 0.062, mostly through precision (0.544 → 0.651), because a 2 s window more often contains both the drop and the lying that follows.

The 2 s numbers rest on far fewer windows (287, only 59 falls), and the longer window delays an alert. Each is a reason to keep **30 frames as the default** until UP-Fall gives more data to confirm the 60-frame gain.
