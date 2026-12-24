# Visual-inertial scale on KITTI

Use the odometry download for rectified `image_0` and the raw download for the matching drive. The raw root must contain the date directories with calibration files, sync `image_00/timestamps.txt`, and extract `oxts/{timestamps.txt,data/}`. Sequence 00 maps to 2011_10_03 drive 0027, 05 to 2011_09_30 drive 0018, 07 to 2011_09_30 drive 0027, 09 to 2011_09_30 drive 0033 and 10 to 2011_09_30 drive 0034.

```bash
export MVSLAM_KITTI_RAW=/path/to/raw
dataset=/path/to/dataset
build/run_slam -s 00 --dataset-path "$dataset" --set odometry.scale_source=vio \
    --set imu.time_offset_s=0 --no-plots -o outputs/00-vio
```

The equivalent YAML settings are

```yaml
odometry:
  scale_source: vio
  constant_scale: 0.85
imu:
  raw_root: /path/to/raw
  time_offset_s: 0.0
  smoother: isam2
```

A configured raw root takes precedence over the environment. The fixed initial speed guess is `constant_scale / 0.1` m/s at KITTI's nominal 10 Hz. This prior can influence estimates when motion provides little information about speed. The graph uses measured time intervals for integration. Only ax, ay, az, wx, wy and wz are parsed from OXTS.

## Startup and IMU gaps

The estimator receives one rotation and unit translation direction, stop, or visual failure per transition. It publishes each displacement once. The default solver uses damped Levenberg–Marquardt on the growing prefix for `imu.lag_s` (3 seconds) and transfers the entire graph to iSAM2 with Dogleg steps. Every update ends at the current frame, including during startup.

- `waiting_for_imu` requires a dense past gravity window. `converging` withholds scale until three consecutive visual or stop updates with fresh IMU agree with the prediction. A missing scale preserves the current visual rotation and contributes zero translation.
- `imu.max_gap_s` limits the age of a camera-boundary sample. Interior gaps with fresh endpoints receive inflated integration noise.
- For stale endpoints, the estimator carries world velocity, orientation and bias in the same graph for up to `imu.max_coast_s` (2 seconds). A constant-velocity model with white acceleration noise couples consecutive positions and velocities. The rotation and bias random walks allow uncertainty to grow. Vision still contributes rotation or a stop. For predicted travel of at least 1 mm, the graph checks the visual direction against the velocity prediction before fitting. If they differ by more than five configured direction standard deviations, the graph gives that direction zero weight and marks the estimate inconsistent. The trajectory builder still uses the front end’s visual direction. No synthetic OXTS samples are inserted. Set the limit to zero to disable coasting.
- Longer gaps and solver failures clear convergence and excitation. A new solution must meet the same startup checks. Neither restart nor coasting reads ground truth.

## Confidence

In `diagnostics.csv`, each row describes the transition ending at the indicated frame. Check `scale_note` and `imu_bridged_gap` for interruptions. A converged estimate can be unobservable. Scale is never clipped to pass these checks.

The consistency check compares speed and displacement with the inertial prediction and checks visual rotation and direction residuals within five configured standard deviations. The excitation check compares directions in a common camera frame using integrated rotations. Direction spread must exceed the noise floor unless a stop provides independent information. Gap intervals clear the excitation window. `scale_observable` additionally requires convergence, consistency, usable visual information and sufficiently small relative uncertainty. The observable fraction counts all transitions, including missing ones in the denominator.

The C++ result retains the raw solver marginal in `speed_sigma`. The separate excitation test guards against overconfidence on a straight road.

## Offline calibration and scoring

To check timing without GT, use a directory containing only a link to the odometry sequences. The standard non-VIO pipeline otherwise loads any available poses for evaluation.

```bash
images=$(mktemp -d)
ln -s "$(realpath "$dataset/sequences")" "$images/sequences"
build/run_vo -s 00 --dataset-path "$images" --set odometry.scale_source=none \
    --no-plots -o outputs/00-visual
build/vio_tool align --sequence 00 --run outputs/00-visual --raw-root "$MVSLAM_KITTI_RAW"
```

Use the full sequence at stride one for this scan. The offset is added to the camera stamp. A run using the fitted offset has access to a calibration derived from the entire sequence. Keep the zero-offset run separate when assessing causality.

VIO skips pose-file loading and evaluation. After runs finish, use the standalone evaluator or the NumPy helper for full sequences. The helper takes one or more run directories with unique names.

```bash
python3 tools/score_vio.py --dataset "$dataset" --out outputs/comparison outputs/00-vio
```

- `trajectories.csv` contains raw and available optimized ATE RMSE, the Sim(3) multiplier applied to the estimate, and KITTI drift after SE(3) alignment.
- `observability.csv` compares VIO step estimates with GT distances by flag. Missing estimates are counted separately. Percentage errors use steps with GT travel over 5 cm to avoid dividing by near-zero motion. Absolute errors include stops.
- `segments.csv` splits each drive into contiguous stretches with the same flag or missing scale. Signed path error is 100 times the estimated distance divided by reference distance, minus 100. Frame bounds include both end poses.

[View the original pre-fix KITTI 00 and 05 evaluation.](results/vio/report.md)

[See the 05 diagnosis, regression tests and held-out 09 and 10 results.](results/vio/gaps.md)
