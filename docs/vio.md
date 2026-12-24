# Visual-inertial scale on KITTI

Use the odometry download for rectified `image_0` and the raw download for the matching drive. The raw root must contain the date directories with calibration files, sync `image_00/timestamps.txt`, and extract `oxts/{timestamps.txt,data/}`. Sequence 00 maps to 2011_10_03 drive 0027 and 05 to 2011_09_30 drive 0018.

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

The front end feeds each relative rotation and translation direction, stop, or failed visual measurement to the smoother in frame order. The returned displacement magnitude is frozen for that transition. Initialization uses a past gravity window. At each camera timestamp in IMU time the estimator holds the latest inertial sample for up to `imu.max_gap_s`. A stale endpoint makes scale unavailable. An interior gap with fresh endpoints receives inflated integration noise.

In `diagnostics.csv` each row describes the transition ending at the indicated frame. A missing `scale_m` gives zero translation. Check `scale_note` for initialization, reset and covariance diagnostics, and `imu_bridged_gap` for interior gaps. A finite scale can still be unobservable. The excitation test behind `scale_observable` is a heuristic. The value of `scale_observable_fraction` in `metrics.json` counts all transitions, including missing ones in the denominator. Loop closure uses the same metre thresholds as metric odometry and requires a continuous local baseline to measure loop depth.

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

[View the KITTI 00 and 05 evaluation, including failure cases.](results/vio/report.md)
