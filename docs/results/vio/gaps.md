# VIO scale errors on KITTI 05

**The full target was missed.** Raw SE(3) ATE got worse on 00. VIO beat constant on both held-out drives and improved on 07, but the raw advantage on 05 was only 3.9%. See the [five-drive comparison](#frozen-benchmark).

## Diagnosis on the original estimator

I used the zero-offset run from [the restart evaluation](restarts.md) at `d2ba807`. The camera and IMU replay had no access to poses. A separate scorer used the reference poses to label motion and measure error. Frame numbers denote the end of each transition.

**Most of the missing travel occurred on straight stretches.** Of the 124.60 m net deficit, 97.63 m came from unobservable straight motion outside gaps and their first ten recovery frames. The largest gap had a distinct failure at its end. A single bad visual direction pulled the speed estimate down from 6.55 to 2.66 m/s at frame 1515 and then to 0.84 m/s at 1516.

### Travel by motion and confidence

The first six rows partition all 2,760 steps. Assign missing estimates first, then bridged transitions, then the ten steps following each gap. For remaining steps, classify reference travel ≤5 cm as stopped and rotation over 0.5° per frame as turning. These cutoffs apply only to diagnosis. The final two rows group the same published steps by flag. Distances use reported scale, counting missing steps as zero. The trajectory builder also suppresses small translations at detected stops, so the path deficit from actual trajectory increments differs by 0.06 m.

| Category | Steps | Reference m | VIO m | Signed error m | Sum of absolute errors m |
|---|---:|---:|---:|---:|---:|
| Missing | 10 | 5.76 | 0.00 | −5.76 | 5.76 |
| Bridged | 17 | 12.25 | 11.65 | −0.61 | 0.61 |
| First ten after each gap | 20 | 14.48 | 10.02 | −4.46 | 4.46 |
| Straight | 1,944 | 1,772.59 | 1,663.89 | −108.70 | 138.13 |
| Turning | 696 | 400.13 | 395.21 | −4.92 | 24.70 |
| Stopped | 73 | 0.37 | 0.21 | −0.16 | 0.26 |
| **All** | **2,760** | **2,205.58** | **2,080.98** | **−124.60** | **173.91** |
| Observable | 1,174 | 818.57 | 807.85 | −10.72 | 35.97 |
| Published, unobservable | 1,576 | 1,381.25 | 1,273.12 | −108.13 | 132.18 |

All 20 post-gap steps were unobservable. Frames 1345–1354 lost 0.05 m, while frames 1516–1525 lost 4.41 m out of 4.96 m. The latter followed a 16-step coast, frames 1500–1515, which itself lost 0.60 m out of 11.31 m. The car was slowing and the visual front end continued to report erratic directions afterwards.

### One change at a time

I captured full-precision, unit-direction camera transforms before scale application and replayed the original estimator through frame 1800 with the same visual statuses. The control reproduced published scales within 0.000005 m at the trace precision. Each row varies one input or prior from the control. Columns show estimated minus reference travel in metres. These are sensitivity tests, not estimates of the physical sensor biases.

| Diagnostic change | 1–100 | 101–1499 | 1500–1515 | 1516–1525 | 1526–1800 |
|---|---:|---:|---:|---:|---:|
| Control | −29.70 | −16.22 | −0.60 | −4.41 | −56.31 |
| Accelerometer bias prior sigma 0.01 → 0.1 m/s² | −13.46 | +16.41 | −0.49 | −4.41 | −42.22 |
| Initial tilt sigma floor 2° → 20° | +5.47 | −13.99 | −0.60 | −4.41 | −58.11 |
| Camera timestamp offset +58.51 ms | −25.42 | −36.57 | −0.95 | −0.55 | −65.16 |
| Gap noise multiplier 10 → 1 | −29.70 | −16.67 | −1.53 | −0.31 | −79.85 |
| Replace only direction 1515 with 1514, retain rotation | −29.70 | −16.22 | −0.18 | +0.68 | −59.21 |
| Speed guess 8.5 → 4.25 m/s | −29.55 | −16.32 | −0.60 | −4.38 | −56.59 |

The offset row uses the saved full-drive gyro/visual alignment experiment. It changes sample availability as well as integration time and is an offline diagnostic. The gap multiplier affects both the interior gap at 1344 and the main coast. The tests use fixed frame intervals across runs. No diagnostic setting or substituted direction went into production.

The bias and tilt priors matter most at startup. Neither explained the abrupt collapse. The visual direction at 1515 deviated 14.41° from the reference direction, compared with 0.86° and 1.07° on its neighbours. Changing that one input reversed the immediate shortfall but left a large error on the following stretch. Speed uncertainty had grown to 2.56 m/s just before that frame. The post-fit flag detected the contradiction only after the solver had changed speed.

### Two failures reproduced without poses

- GTSAM 4.2's essential-matrix constraint reports its residual in the measured direction's tangent basis but linearizes only the predicted essential matrix. Near camera-forward motion, a change in the least-aligned axis can rotate the basis by roughly 90°. Using the adjacent visual directions at 1514 and 1515 as prediction and measurement gives a normalized dot product of −0.009 between the supplied and finite-difference cost gradients. This is a derivative error independent of any KITTI score. The fix differentiates the same rotation and unit-direction residual in the measured coordinates.
- Even with corrected derivatives, a 15° visual perturbation at the end of a synthetic 1.5 s gap changed the following step by 90.8% relative to a clean replay. During coasting only, the existing five-sigma consistency check now also runs against the predicted direction before optimization. A contradictory bearing gets zero weight while the rotation remains active. This uses the existing 1 mm minimum for a usable predicted displacement. No scale is clipped. A real abrupt change of heading during an outage can also trigger this check.

Both new synthetic tests failed when linked against the original estimator and passed after the fix. The derivative test checks both poses against central differences with a 1e−7 tolerance. The coast test compares eleven steps against a clean replay with the existing 20% relative uncertainty budget. All 588 local tests passed with unchanged prior test limits.

## Which change helped on 05?

I froze the combined fix before running the full sequences. To separate the effects, I also linked the original estimator with only the corrected factor, then the original factor with only the coast check. These additional 05 replays used the same full-precision visual input. For the two isolated changes I integrated each emitted scale along the saved unit visual steps and fitted SE(3) offline. This reconstruction matches the original and combined raw trajectories to within 1e−9 m. The isolated runs were diagnostic only.

| Change | Raw ATE m | Travel error 1500–1515 m | 1516–1525 m | 1526–1800 m | Whole drive m |
|---|---:|---:|---:|---:|---:|
| Original | 37.52 | −0.60 | −4.41 | −56.31 | −124.60 |
| Derivative only | 28.86 | −0.13 | −4.16 | −35.21 | −86.25 |
| Coast check only | 36.87 | −0.18 | +0.69 | −59.32 | −123.18 |
| Both, frozen | 36.37 | +0.22 | +0.61 | −57.71 | −103.36 |

The coast check prevented the immediate speed collapse. **It also gave back much of the full-drive improvement from the derivative fix.** The frozen run estimated 5.57 m for 4.96 m of travel in frames 1516–1525, changing −88.9% to +12.3%. The first ten frames after the smaller gap changed from −0.50% to +0.40%. The initial 100-frame deficit fell from 29.70 to 23.78 m.

The next failure starts during slow motion. In frames 1526–1550, 15 of 25 visual directions were off by more than 5°, reaching 70°. By frame 1551 VIO emitted 0.08 m against 0.27 m of travel. On frames 1601–1775 the median visual direction error was only 0.68°, but none of the steps was observable. Estimated travel was 134.44 m against 181.96 m. An accurate direction alone cannot recover the lost speed on this stretch. The replay does not isolate one cause for the persistent speed error.

| 05 category | Original signed error m | Frozen signed error m |
|---|---:|---:|
| Straight | −108.70 | −95.26 |
| Turning | −4.92 | −3.03 |
| Stopped | −0.16 | −0.19 |
| Observable | −10.72 | −9.20 |
| Published, unobservable | −108.13 | −88.41 |

The flag partitions changed. Median absolute percentage error on observable moving steps improved from 2.46% to 1.84%, but p90 rose from 13.53% to 14.11%. On unobservable moving steps the median improved from 5.08% to 4.37% and p90 rose from 26.31% to 27.77%.

## Frozen benchmark

All four modes used full-sequence `run_slam` with standard loop settings. I froze the executable, camera offset (0 s), speed guess (8.5 m/s) and existing thresholds before scoring. Only 09 and 10 were held out, each run once per mode. The image-only dataset root had no pose directory. Only the separate `ground_truth` control used the pose-equipped root, and `tools/score_vio.py` read reference poses after estimation. VIO used camera geometry, calibration, timestamps and six raw IMU channels. No threshold or variant was selected by ATE.

SE(3) ATE RMSE in metres, lower is better. No accepted loops means the final trajectory equals the raw trajectory.

| Drive | Stage | none | constant | VIO | ground_truth |
|---|---|---:|---:|---:|---:|
| 00 | Raw | 80.73 | 58.40 | **14.36** | 8.48 |
| 00 | After loop closure | 52.34 | 29.21 | **9.22** | 2.78 |
| 05 | Raw | 44.16 | 37.85 | **36.37** | 11.95 |
| 05 | After loop closure | 37.07 | 21.62 | **16.77** | 3.75 |
| 07 | Raw | 30.78 | 18.54 | **7.77** | 5.81 |
| 07 | After loop closure | 44.68 | 27.97 | **7.77** | 2.81 |
| 09 | Raw | 35.15 | 58.91 | **5.27** | 2.74 |
| 09 | After loop closure | 36.21 | 58.92 | **4.96** | 4.31 |
| 10 | Raw | 42.13 | 28.32 | **7.01** | 3.52 |
| 10 | After loop closure | 42.13 | 28.32 | **7.01** | 3.52 |

- **00 regressed on raw ATE** from 13.77 to 14.36 m. After 30 loops, ATE improved from 11.93 to 9.22 m. Frame 80 changed from 5.56 to 0.35 m against 0.72 m reference. Total absolute step error fell from 253.64 to 179.02 m, but the first 100 steps went from 25.33 m excess to 41.62 m short. The early excess used to offset later undertravel. The full distance deficit increased from 6.23 to 61.49 m. Gap errors also worsened in places, including frames 2688–2702 (+3.82% to +27.43%) and 2966–2981 (−0.91% to +12.75%).
- **05 improved modestly** from 37.52 to 36.37 m raw, 1.49 m (3.9%) better than constant. After 18 loops it improved from 18.58 to 16.77 m. The fitted Sim(3) multiplier is still 1.112.
- **07 improved** from 8.85 to 7.77 m with no VIO loops. Signed undertravel grew from 7.79 to 13.05 m. Loop closure made both constant and unit scale worse.
- **09 and 10 beat constant.** VIO accepted one loop on 09. That drive's other three modes all worsened after loop closure. No mode accepted loops on 10. Neither held-out drive had a bridged IMU gap, so these scores test generalization of the visual factor but provide no independent gap test.

All 18 raw and optimized control trajectory files on 00, 05 and 07 matched their saved predecessors byte for byte. VIO had zero resets. No missing, inconsistent or bridged step was marked observable. Missing steps had zero trajectory translation. The observable fractions for 00, 05, 07, 09 and 10 were 52.2%, 42.8%, 60.9%, 74.8% and 60.3% respectively.
