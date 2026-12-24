# KITTI VIO review (before restart fixes)

See the [restart evaluation](restarts.md) for the updated estimator and held-out sequence 07.

The integrated estimator produced severe scale outliers, particularly during initialization after IMU gaps. Treat these results as a failure of reliable metric localization. The estimator was reused with causal sample boundaries. No estimates were clipped or tuned using these scores. The existing config documents historical tuning on 00, so 00 is not a held-out test.

## Method

All runs used the full grayscale sequence, stride one, default ORB settings, and the same visual geometry. The time check used unit translations with the pose directory absent. Both scans finished before scoring. The fitted offset is added to the camera timestamp in seconds. The fit uses the entire drive, so only the zero-offset run is fully online. Offset fitting used visual rotation and gyro data only.

| Drive | Pairs | Offset (ms) | Rate RMS at zero (rad/s) | Rate RMS at fit (rad/s) |
|---|---:|---:|---:|---:|
| 00 | 4517 | +62.13 | 0.021296 | 0.015630 |
| 05 | 2686 | +58.51 | 0.015570 | 0.012259 |

The VIO pipeline reads only six OXTS channels plus timestamps and calibration. Ground truth was used by the separate evaluator and by the explicitly labeled ground_truth control. All other scale sources use it only for evaluation. The fitted Sim(3) multiplier maps the estimate to the reference. Translation and rotation drift use SE(3) alignment and KITTI 100–800 m segments. The half and double runs change constant_scale from 0.85 to 0.425 or 1.70 m per nominal 0.1 s, use the fitted timing and skip loop closure. All default runs use an 8.5 m/s prior for VIO.

## Trajectories

### Raw

| Run | SE(3) ATE (m) | Sim(3) ATE (m) | Sim(3) scale | Drift (%) | °/100 m | Observable | Loops |
|---|---:|---:|---:|---:|---:|---:|---:|
| 00-none | 80.73 | 53.46 | 0.75468 | 17.83 | 0.84 | — | 27 |
| 00-constant | 58.40 | 53.46 | 0.88786 | 10.64 | 0.84 | — | 27 |
| 00-ground_truth | 8.48 | 8.42 | 1.00525 | 1.56 | 0.84 | — | 30 |
| 00-zero | 1,518.95 | 183.75 | 0.03889 | 138.33 | 4.14 | 75.8% | 30 |
| 00-aligned | 2,398.64 | 185.78 | 0.02230 | 190.33 | 4.02 | 72.9% | 30 |
| 00-half | 2,166.08 | 178.05 | 0.03403 | 221.98 | 4.02 | 75.7% | 0 |
| 00-double | 2,692.41 | 186.66 | 0.01879 | 214.64 | 4.02 | 63.0% | 0 |
| 05-none | 44.16 | 37.65 | 0.87168 | 14.65 | 1.18 | — | 16 |
| 05-constant | 37.85 | 37.65 | 1.02550 | 10.47 | 1.18 | — | 16 |
| 05-ground_truth | 11.95 | 11.88 | 1.00804 | 2.33 | 1.18 | — | 18 |
| 05-zero | 270.40 | 112.90 | 0.31884 | 37.85 | 1.19 | 74.3% | 15 |
| 05-aligned | 1,023.72 | 109.20 | 0.10430 | 128.41 | 1.22 | 74.7% | 15 |
| 05-half | 388.18 | 94.74 | 0.25725 | 50.81 | 1.22 | 77.0% | 0 |
| 05-double | 248.94 | 83.68 | 0.37007 | 34.96 | 1.22 | 55.4% | 0 |

### Optimized

| Run | SE(3) ATE (m) | Sim(3) ATE (m) | Sim(3) scale | Drift (%) | °/100 m | Observable | Loops |
|---|---:|---:|---:|---:|---:|---:|---:|
| 00-none | 52.34 | 26.99 | 0.81044 | 17.08 | 3.43 | — | 27 |
| 00-constant | 29.21 | 27.26 | 0.94800 | 10.76 | 3.32 | — | 27 |
| 00-ground_truth | 2.78 | 2.78 | 1.00106 | 1.27 | 0.67 | — | 30 |
| 00-zero | 1,184.68 | 179.29 | 0.05875 | 158.76 | 33.25 | 75.8% | 30 |
| 00-aligned | 1,637.61 | 181.55 | 0.03969 | 184.47 | 33.41 | 72.9% | 30 |
| 05-none | 37.07 | 21.81 | 0.84193 | 14.93 | 3.17 | — | 16 |
| 05-constant | 21.62 | 21.56 | 0.98983 | 11.09 | 3.14 | — | 16 |
| 05-ground_truth | 3.75 | 3.64 | 1.00569 | 1.56 | 0.85 | — | 18 |
| 05-zero | 149.78 | 117.68 | 0.54302 | 49.15 | 21.98 | 74.3% | 15 |
| 05-aligned | 356.94 | 99.55 | 0.26994 | 92.83 | 24.09 | 74.7% | 15 |

## Does the flag predict accuracy?

The flag tests recent excitation. An observable estimate can still be grossly wrong. Check both the median and the tails. Percent errors use available estimates on steps with more than 5 cm of GT motion. Mean absolute error in metres includes stops. Missing estimates are counted in the denominator of the observable fraction and listed separately. The speed prior also affects the excitation test through its displacement noise floor.

| Run | State | Steps | Moving | Median absolute error (%) | P90 (%) | Within 20% (%) | MAE (m) | Signed path error (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 00-zero | observable | 3441 | 3422 | 3.96 | 32.38 | 87.08 | 1.75 | 210.44 |
| 00-zero | unobservable | 919 | 919 | 7.50 | 33.24 | 84.00 | 0.14 | -2.21 |
| 00-aligned | observable | 3310 | 3291 | 3.71 | 18.86 | 90.49 | 2.03 | 244.40 |
| 00-aligned | unobservable | 1044 | 1044 | 10.26 | 72.22 | 74.62 | 0.40 | 24.96 |
| 00-half | observable | 3437 | 3418 | 4.03 | 36.62 | 86.63 | 2.31 | 280.94 |
| 00-half | unobservable | 917 | 917 | 10.55 | 150.49 | 72.74 | 0.70 | 54.66 |
| 00-double | observable | 2862 | 2843 | 3.48 | 22.23 | 89.34 | 3.25 | 395.89 |
| 00-double | unobservable | 1492 | 1492 | 8.23 | 64.45 | 78.08 | 0.32 | 20.08 |
| 05-zero | observable | 2051 | 1979 | 5.39 | 34.27 | 86.00 | 1.14 | 134.60 |
| 05-zero | unobservable | 687 | 686 | 9.09 | 40.13 | 67.20 | 0.22 | -4.86 |
| 05-aligned | observable | 2062 | 1990 | 6.38 | 37.88 | 86.08 | 1.47 | 173.82 |
| 05-aligned | unobservable | 677 | 676 | 13.21 | 36.66 | 72.63 | 0.21 | -9.12 |
| 05-half | observable | 2126 | 2054 | 6.64 | 25.61 | 86.03 | 0.50 | 45.75 |
| 05-half | unobservable | 613 | 612 | 13.10 | 38.07 | 73.20 | 0.17 | -14.00 |
| 05-double | observable | 1528 | 1456 | 5.34 | 20.67 | 89.22 | 0.52 | 59.77 |
| 05-double | unobservable | 1211 | 1210 | 13.38 | 40.42 | 74.63 | 0.17 | -13.44 |

### How often does each group have extreme errors?

Each cell counts steps with absolute scale error above 100% among moving steps in that group. This uses a separate denominator for each state. Missing estimates and reference steps of 5 cm or less are excluded.

| Run | Observable | Unobservable |
|---|---:|---:|
| 00-zero | 252/3422 (7.36%) | 15/919 (1.63%) |
| 00-aligned | 133/3291 (4.04%) | 77/1044 (7.38%) |
| 00-half | 257/3418 (7.52%) | 97/917 (10.58%) |
| 00-double | 175/2843 (6.16%) | 111/1492 (7.44%) |
| 05-zero | 127/1979 (6.42%) | 12/686 (1.75%) |
| 05-aligned | 153/1990 (7.69%) | 9/676 (1.33%) |
| 05-half | 81/2054 (3.94%) | 3/612 (0.49%) |
| 05-double | 83/1456 (5.70%) | 14/1210 (1.16%) |

With the default speed prior, observable steps had smaller median percentage errors in all four runs. They had higher rates of extreme error on 00 at zero offset and on 05 at both offsets. The flag alone cannot certify reliable scale. These are descriptive comparisons within two drives. Adjacent steps share an estimation window.

## Lost coverage and extreme steps

The last column counts moving steps above 100% absolute percentage error that were labeled observable, divided by all moving steps above that error. Each missing scale gave zero raw translation. The existing VO fallback can repeat the previous rotation during a gap.

| Run | Missing steps | Missing travel (m) | Resets | Worst ending frame | Estimated (m) | GT (m) | Flag | Observable among extreme errors |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| 00-zero | 180 | 122.20 | 7 | 3009 | 1,759.37 | 0.74 | True | 252/267 |
| 00-aligned | 186 | 126.14 | 7 | 3012 | 1,585.73 | 0.81 | True | 133/210 |
| 00-half | 186 | 126.14 | 7 | 3022 | 1,673.38 | 0.97 | True | 257/354 |
| 00-double | 186 | 126.14 | 7 | 3023 | 1,792.39 | 0.99 | True | 175/286 |
| 05-zero | 22 | 14.65 | 1 | 89 | 61.84 | 1.05 | True | 127/139 |
| 05-aligned | 21 | 14.34 | 1 | 1614 | 322.52 | 1.06 | True | 153/162 |
| 05-half | 21 | 14.34 | 1 | 1601 | 55.39 | 1.04 | True | 81/84 |
| 05-double | 21 | 14.34 | 1 | 1589 | 32.50 | 0.95 | True | 83/97 |

## Where the errors concentrate

The table lists the two largest absolute path errors per run in nonoverlapping 100-transition blocks. The last block may be shorter. [All blocks](blocks.csv) use applied trajectory distances, including zero translation when scale is missing. [Contiguous segments](segments.csv) use the estimator's scale on each available step and split at every flag change or gap. A positive signed error means excess travel.

| Run | Frames | Applied (m) | GT (m) | Error (m) | Observable (%) | Missing |
|---|---|---:|---:|---:|---:|---:|
| 00-zero | 3000–3100 | 2,843.11 | 94.26 | 2,748.85 | 87.00 | 0 |
| 00-zero | 2300–2400 | 1,359.92 | 82.69 | 1,277.22 | 99.00 | 0 |
| 00-aligned | 3000–3100 | 5,415.90 | 94.26 | 5,321.64 | 86.00 | 0 |
| 00-aligned | 2100–2200 | 623.91 | 81.55 | 542.36 | 73.00 | 21 |
| 00-half | 3000–3100 | 4,377.50 | 94.26 | 4,283.24 | 92.00 | 0 |
| 00-half | 2300–2400 | 1,498.06 | 82.69 | 1,415.37 | 71.00 | 0 |
| 00-double | 3000–3100 | 5,958.19 | 94.26 | 5,863.93 | 95.00 | 0 |
| 00-double | 0–100 | 1,831.20 | 84.57 | 1,746.63 | 69.00 | 19 |
| 05-zero | 0–100 | 1,894.01 | 93.82 | 1,800.19 | 89.00 | 1 |
| 05-zero | 1500–1600 | 429.34 | 57.30 | 372.04 | 73.00 | 20 |
| 05-aligned | 1500–1600 | 1,142.96 | 57.30 | 1,085.66 | 74.00 | 19 |
| 05-aligned | 1600–1700 | 1,178.94 | 109.32 | 1,069.62 | 86.00 | 0 |
| 05-half | 1500–1600 | 801.06 | 57.30 | 743.76 | 73.00 | 19 |
| 05-half | 1600–1700 | 213.76 | 109.32 | 104.44 | 94.00 | 0 |
| 05-double | 1500–1600 | 645.53 | 57.30 | 588.23 | 73.00 | 19 |
| 05-double | 0–100 | 230.80 | 93.82 | 136.98 | 21.00 | 0 |

![KITTI 00 scale](scale-00.png)

![KITTI 05 scale](scale-05.png)

## Verification and limitations

The full suite passed 581 of 584 tests. All three failures also occurred with the original estimator and original test sources. Synthetic final accelerometer bias error was 0.03085 m/s² against a 0.03 limit. The noisy constant-velocity case flagged 89 of 250 tested steps observable and had median marginal relative speed sigma 0.0848. Median stop-and-accelerate error was 5.21% against a 3% limit. The original reversed-direction test had an arithmetic error, now corrected to half the squared 180-sigma residual.

The original and new binaries agreed byte for byte on saved trajectories, resolved configuration and non-timing diagnostic columns in an 80-frame comparison for each legacy strategy. The 300-frame KITTI parity tests passed for both sequences. Tests also exercised changed, corrupt and absent pose files, off-grid camera times, future IMU perturbations and truncation, stale samples, loop baselines and missing raw drives.

The full VIO benchmarks were launched before the final loop baseline guard was added. Reconstructing all four default VIO keyframe selections from the saved poses matched the reported counts and every accepted query index. Every accepted loop already used a local baseline free of missing scale. The guard only rejects candidates. Raw odometry is independent of loop closure.

The complete run directories are generated locally under outputs and excluded from version control. The plots and scores include all frames and use no GT-derived corrections to the saved VIO trajectories.
