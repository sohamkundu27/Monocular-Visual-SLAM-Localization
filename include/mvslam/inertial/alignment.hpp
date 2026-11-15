// Initial gravity alignment and a ground-truth-free check of the IMU/camera
// calibration.
//
// Gravity alignment
// -----------------
// A strapdown accelerometer measures specific force ``f = R_wi^T (a - g)``.
// Averaged over a short window, the vehicle's own acceleration is small next
// to gravity, so ``f / |f|`` is the "up" direction in the IMU frame. That
// fixes roll and pitch; heading is unobservable from gravity and is set to
// zero (it is a gauge freedom of the whole problem). Any residual forward
// acceleration in the window tilts the estimate by ~atan(a/g) -- 1.7 deg for
// 0.3 m/s^2 -- which is why the VIO prior on the first attitude is loose
// (imu.initial_tilt_sigma_deg) and the smoother refines it. OXTS roll/pitch
// are never used.
//
// Gyro vs. visual rotation
// ------------------------
// The front end estimates every relative rotation from the images alone; the
// gyro, rotated into the camera frame with the KITTI extrinsics, measures
// the same quantity. Comparing the two per transition validates axes,
// extrinsics and time alignment without touching ground truth: a wrong axis
// shows up as a low or negative per-axis correlation, a time offset as a
// shift of the best-matching lag, and a constant per-axis difference is a
// first estimate of the gyro bias.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "mvslam/compat/pyjson.hpp"
#include "mvslam/inertial/imu_data.hpp"

namespace mvslam {

struct GravityAlignment {
    /// Rotation taking IMU-frame vectors into a gravity-aligned world frame
    /// (z up, heading such that the IMU x axis projects onto world +x).
    Eigen::Matrix3d R_world_imu = Eigen::Matrix3d::Identity();
    Eigen::Vector3d mean_specific_force = Eigen::Vector3d::Zero();
    std::int64_t n_samples = 0;
    /// Stamp of the first sample averaged.
    std::int64_t window_start_ns = 0;
    /// Angle between the measured up direction and the IMU z axis.
    double tilt_deg = 0.0;
    /// ``|mean f| - g``: a large value means the window was not quasi-static.
    double norm_residual = 0.0;

    Json to_dict() const;
};

/// Average the specific force over the ``window_s`` seconds that start at
/// the first sample at or after ``t_start_ns`` (on KITTI 00 the stream has a
/// 1.9 s dropout right at the start, so the window cannot simply begin at the
/// first frame). Throws ValueError when the window holds no samples or the
/// mean specific force is near zero.
GravityAlignment estimate_gravity_alignment(const ImuSamples& samples, std::int64_t t_start_ns,
                                            double window_s, double gravity = 9.81);

/// Body-frame rotation accumulated over a segment (midpoint rule), i.e. the
/// rotation of the IMU at the segment's end expressed in its frame at the
/// start, ``R_start_end``. ``gyro_bias`` is subtracted first.
Eigen::Matrix3d integrate_gyro(const ImuSamples& segment,
                               const Eigen::Vector3d& gyro_bias = Eigen::Vector3d::Zero());

/// Per-transition comparison of gyro and visual rotation rates.
struct RotationRateComparison {
    /// Seconds added to the IMU sampling window (positive: IMU data later).
    double offset_s = 0.0;
    std::int64_t n_pairs = 0;
    /// Pearson correlation per camera axis (x right, y down, z forward).
    Eigen::Vector3d correlation = Eigen::Vector3d::Zero();
    /// RMS of (gyro - visual) rate, rad/s, all axes pooled.
    double rms_difference = 0.0;
    /// Mean (gyro - visual) rate per camera axis (rad/s): a gyro-bias estimate.
    Eigen::Vector3d mean_difference = Eigen::Vector3d::Zero();
    /// RMS of the visual rate per axis, for scale.
    Eigen::Vector3d visual_rms = Eigen::Vector3d::Zero();

    Json to_dict() const;
};

struct TimeOffsetScan {
    std::vector<RotationRateComparison> scan;
    /// Offset minimising the pooled RMS difference (parabolic refinement
    /// around the best grid point).
    double best_offset_s = 0.0;
    RotationRateComparison at_zero;
    RotationRateComparison at_best;

    Json to_dict() const;
};

/// Compare at a single offset. ``visual_rotations[i]`` is the front end's
/// ``R_i_{i+1}`` for transition i (nullopt to skip it); ``frame_times_ns``
/// has one entry per frame.
RotationRateComparison compare_gyro_with_visual(
    const ImuDataset& imu, const std::vector<std::optional<Eigen::Matrix3d>>& visual_rotations,
    double offset_s = 0.0);

/// Scan offsets in ``[-max_offset_s, max_offset_s]`` with ``step_s``.
TimeOffsetScan scan_time_offset(const ImuDataset& imu,
                                const std::vector<std::optional<Eigen::Matrix3d>>& visual_rotations,
                                double max_offset_s = 0.2, double step_s = 0.005);

}  // namespace mvslam
