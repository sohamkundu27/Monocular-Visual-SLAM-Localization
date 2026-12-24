# VIO restart evaluation

Zero-offset VIO beat constant on all three sequences. SE(3) ATE fell by 76% on 00, 0.9% on 05 and 52% on held-out 07. The fitted offset made both development scores worse and lost to constant on 05. The existing front end has a history of tuning on 00. Only 07 was held out.

## Diagnosis

Before changing the estimator, I replayed recorded camera directions and raw inertial measurements without poses. On 05 the original incremental solver jumped from 3.20 to 42.63 m/s in one frame. By frame 8 it reported 205.19 m/s as observable. In a replay around the 00 dropout it reported 100.06 m/s at frame 2993. Damped optimization on the same startup measurements avoided the jump.

A unit direction constrains heading but leaves distance weakly constrained. With a 30 m/s prior standard deviation, undamped updates could move a long way along that direction. Resetting at each gap repeated this problem and discarded learned bias and gravity orientation. Acceleration during the new gravity window could look like tilt. The old excitation calculation mixed directions from different revisions of the world frame, and dividing uncertainty by a runaway speed made the result look confident.

## Protocol

I froze the solver and settings before scoring. The original comparison used full, consecutive KITTI frames, raw odometry without loop closure, a 0.85 m constant baseline and an 8.5 m/s VIO initial speed guess. Estimation saw an image-only odometry root plus raw calibration, timestamps, accelerometer and gyro. Only the separate scorer read reference poses.

Zero offset is the primary causal comparison. The secondary checks reuse the GT-free whole-sequence `vio_tool align` fits of +62.13 ms for 00 and +58.51 ms for 05. Those calibrations use future frames. After scoring 00 and 05, I ran 07 once per method at zero offset. No parameter selection used reference poses.

## Raw odometry

ATE is RMSE in metres. SE(3) retains metric scale. The Sim(3) multiplier rescales the estimate. Drift uses SE(3) alignment.

| Run | SE(3) | Sim(3) | Multiplier | Drift % | °/100 m | Observable % |
|---|---:|---:|---:|---:|---:|---:|
| 00-constant | 58.4016 | 53.4629 | 0.8879 | 10.6399 | 0.8375 | — |
| 00-fitted | 15.2877 | 14.4985 | 1.0258 | 3.1796 | 0.8375 | 52.0 |
| 00-zero | 13.7674 | 13.5728 | 1.0121 | 3.1163 | 0.8375 | 51.9 |
| 05-constant | 37.8514 | 37.6503 | 1.0255 | 10.4707 | 1.1797 | — |
| 05-fitted | 38.6096 | 33.8080 | 1.1342 | 6.5535 | 1.1797 | 42.8 |
| 05-zero | 37.5237 | 33.5234 | 1.1197 | 6.3860 | 1.1797 | 42.5 |
| 07-constant | 18.5419 | 16.4005 | 0.9123 | 11.6275 | 2.0385 | — |
| 07-zero | 8.8499 | 8.4098 | 0.9706 | 4.6353 | 2.0385 | 60.5 |

## KITTI SE(3) ATE

Full-sequence RMSE in metres, with one rigid alignment per trajectory. Lower is better. VIO uses zero time offset and an 8.5 m/s initial guess. The constant baseline uses 0.85 m per step. The separate `ground_truth` baseline takes distances from the reference trajectory and still uses visual directions.

| Drive | Stage | none | constant | VIO | ground_truth |
|---|---|---:|---:|---:|---:|
| 00 | Raw | 80.73 | 58.40 | **13.77** | 8.48 |
| 00 | After loop closure | 52.34 | 29.21 | **11.93** | 2.78 |
| 05 | Raw | 44.16 | 37.85 | **37.52** | 11.95 |
| 05 | After loop closure | 37.07 | 21.62 | **18.58** | 3.75 |
| 07 | Raw | 30.78 | 18.54 | **8.85** | 5.81 |
| 07 | After loop closure | 44.68 | 27.97 | **8.85** | 2.81 |

VIO accepted 30 loops on 00, 17 on 05 and zero of 1,495 candidates on 07. On 07 the VIO trajectory therefore stayed unchanged. Both unit and constant scale got worse after their single accepted loop.

For this comparison I replayed the frozen per-frame VIO scales and availability flags through the camera front end and standard loop pipeline using a temporary replay adapter. All three raw VIO pose files matched the original runs byte for byte. This preserved the single held-out 07 VIO run. I rescored the saved 00 and 05 baselines and ran the three other scale modes on 07. No parameter was tuned on 07. Only the separate scoring step and the explicitly labeled reference baseline used reference poses to compute distances.

## Missing scale and error on 05

All withheld translations occurred at startup. Frame numbers are transition endpoints, with frame 0 as the origin. Each missing estimate contributes zero raw translation. Missing distance is the sum of reference step lengths, measured only after the run.

| Drive | Frames without scale | Waiting + converging | Missing distance |
|---|---|---:|---:|
| 00 | 1–21 of 4,540 | 19 + 2 | 18.21 m |
| 05 | 1–10 of 2,760 | 1 + 9 | 5.76 m |
| 07 | 1–32 of 1,100 | 1 + 31 | 6.78 m |

On 05 the ten withheld steps accounted for **5.76 m (3.3%)** of summed absolute step-length error. The other 2,750 steps accounted for **168.21 m (96.7%)** using actual trajectory increments, including stationary handling. The signed path deficit was 5.76 m withheld plus 118.91 m on the remaining steps.

ATE depends on alignment and accumulated direction error. To isolate the effect of each group I kept the visual directions from `none`, replaced selected step lengths with reference lengths offline, reintegrated and independently refit SE(3) on all 2,761 poses. The unchanged increments reproduce the raw VIO trajectory. No substitutions went into the estimator or loop closure.

| 05 scoring-only substitution | Raw SE(3) ATE |
|---|---:|
| Neither group | 37.524 m |
| Withheld steps only | 37.514 m |
| Published steps only | 11.951 m |
| Both groups | 11.945 m |

Correcting the withheld steps alone saves **0.010 m** of ATE. Correcting published steps alone saves **25.572 m**. These effects overlap. Averaging the two possible correction orders assigns 0.008 m and 25.570 m respectively to the gap above the visual trajectory with reference distances. The startup displacement largely acts like a common translation, which alignment can absorb. One serious local failure remains on 05, where the first ten frames after the main gap underestimate travel by 89%.

## Availability and consistency

All counts refer to transitions except resets. Waiting and convergence withhold scale. Coasting and inconsistent estimates cannot be observable. These counts can overlap.

| Run | Resets | Waiting | Converging | Coasting | Inconsistent | Missing |
|---|---:|---:|---:|---:|---:|---:|
| 00-fitted | 0 | 19 | 2 | 129 | 207 | 21 |
| 00-zero | 0 | 19 | 2 | 125 | 220 | 21 |
| 05-fitted | 0 | 0 | 16 | 16 | 127 | 16 |
| 05-zero | 0 | 1 | 9 | 16 | 122 | 10 |
| 07-zero | 0 | 1 | 31 | 0 | 103 | 32 |

## Scale error by flag

Percentage errors use absolute per-step distance error divided by reference travel for steps over 5 cm. Maximum absolute error includes stops. Missing steps are excluded here and included in ATE.

| Run | Flag | Moving steps | Median % | p90 % | Error >100% (count) | Max error (m) |
|---|---|---:|---:|---:|---:|---:|
| 00-fitted | observable | 2348 | 1.96 | 8.77 | 0 | 0.25 |
| 00-fitted | unobservable | 2152 | 3.92 | 26.58 | 5 | 0.974 |
| 00-zero | observable | 2342 | 1.98 | 9.77 | 0 | 0.204 |
| 00-zero | unobservable | 2158 | 3.9 | 24.51 | 29 | 4.844 |
| 05-fitted | observable | 1118 | 1.86 | 13.23 | 0 | 0.286 |
| 05-fitted | unobservable | 1553 | 5.14 | 30.74 | 2 | 0.498 |
| 05-zero | observable | 1112 | 2.46 | 13.53 | 0 | 0.254 |
| 05-zero | unobservable | 1565 | 5.08 | 26.31 | 0 | 0.513 |
| 07-zero | observable | 612 | 4.98 | 23.06 | 0 | 0.171 |
| 07-zero | unobservable | 379 | 8.28 | 31.66 | 0 | 0.289 |

## Gaps in the zero-offset runs

Frames are transition endpoints. Each row compares total estimated travel with reference travel during a contiguous set of bridged transitions and in the following second (up to ten frames, ending before the next gap). Positive error indicates excess travel. A dash indicates insufficient travel or missing scale.

| Drive | Frames | Reference m | Gap error % | Following error % |
|---|---|---:|---:|---:|
| 00 | 348–363 | 11.27 | -2.55 | -13.68 |
| 00 | 1914–1928 | 8.55 | +23.95 | +63.23 |
| 00 | 1956–1970 | 6.83 | -40.71 | -16.23 |
| 00 | 2116–2131 | 9.34 | -11.71 | -26.41 |
| 00 | 2276–2291 | 12.39 | -29.76 | -43.27 |
| 00 | 2688–2702 | 6.22 | +3.82 | -10.89 |
| 00 | 2945–2960 | 16.78 | -0.27 | +5.32 |
| 00 | 2966–2981 | 11.32 | -0.91 | +3.69 |
| 05 | 1344–1344 | 0.95 | -0.61 | -0.50 |
| 05 | 1500–1515 | 11.31 | -5.31 | -88.90 |

## Remaining limitations

- The estimator still publishes occasional large steps after convergence. At frame 80 on 00 it reported 5.56 m against 0.72 m of reference travel. The step was marked inconsistent, included in the trajectory and scored without clipping.
- On 05 the first ten steps after the main gap underestimated travel by 89%. The fitted multiplier of 1.12 for zero-offset VIO also shows a residual scale deficit.
- Observable steps had lower median and p90 errors on every drive. The flag cannot guarantee accuracy. On 07 the observable p90 was still 23%.
- Short gaps preserved state on 00 and 05. Sequence 07 had no coasting transitions. The long-gap restart and delayed publication were exercised synthetically.
- The default incremental solver retains the full graph. Throughput fell as the drive progressed.

## Verification

All 586 tests passed with the original numerical limits. The synthetic excited-motion test measured 0.92% median and 2.14% p90 error. The stop test measured 2.05% median error. Constant-speed relative uncertainty was 0.48. The GT-independence test used a stationary fixture with a flow threshold matching its synthetic IMU.

The 00 and 05 constant trajectories matched the prior raw trajectories byte for byte. Across all VIO runs, missing estimates contributed zero translation. No missing, bridged or inconsistent estimate was marked observable. The frozen benchmark binary retained an extra uncertainty diagnostic removed in final cleanup. This diagnostic affected neither the solution nor the flag.

Use the [scoring instructions](../../vio.md#offline-calibration-and-scoring) with the run directories to regenerate the trajectory, flag and contiguous-segment CSV files.
