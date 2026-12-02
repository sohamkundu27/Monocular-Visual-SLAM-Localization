// Synthetic inertial data from a smooth, analytically known 3D trajectory.
//
// Position and ZYX Euler angles of the IMU are sums of a polynomial (up to
// quadratic) and sinusoids, so velocity, acceleration, attitude and the
// body-frame angular rate are all exact closed forms. The generator then
// produces exactly what a strapdown IMU would measure:
//
//     accel = R_wi^T (a_w - g_w) + b_a + n_a,   g_w = (0, 0, -g)
//     gyro  = w_body                + b_g + n_g
//
// with white noise of the given continuous-time density (sigma_d =
// sigma_c / sqrt(dt)) and optional bias random walk. The world frame is z
// up, like the gravity-aligned frame of the VIO estimator.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "mvslam/inertial/imu_data.hpp"

namespace imu_synthetic {

/// c0 + c1 tau + c2 tau^2 + sum_k a_k sin(w_k t + p_k), with tau = t, or
/// tau = max(t - poly_start, 0) when poly_start is set (at rest, then the
/// polynomial motion starts: C1-continuous, acceleration steps).
struct Signal {
    double c0 = 0.0;
    double c1 = 0.0;
    double c2 = 0.0;
    std::optional<double> poly_start;
    std::vector<Eigen::Vector3d> waves;  ///< (amplitude, angular frequency, phase)

    double value(double t) const;
    double d1(double t) const;
    double d2(double t) const;
};

class SmoothTrajectory {
public:
    Signal x, y, z;
    Signal roll, pitch, yaw;  ///< R_wi = Rz(yaw) Ry(pitch) Rx(roll)

    Eigen::Vector3d position(double t) const;
    Eigen::Vector3d velocity(double t) const;
    Eigen::Vector3d acceleration(double t) const;
    Eigen::Matrix3d rotation(double t) const;
    /// Angular rate in the body (IMU) frame.
    Eigen::Vector3d omega_body(double t) const;
    /// T_world_imu.
    Eigen::Matrix4d pose(double t) const;

    /// Car-like drive with speed changes, turns and small pitch/roll, rich
    /// enough to make metric scale observable from direction-only vision.
    static SmoothTrajectory excited(double speed = 8.0);
    /// Straight line at constant speed and attitude: scale is unobservable.
    static SmoothTrajectory constant_velocity(double speed = 8.0);
    /// At rest with a fixed attitude.
    static SmoothTrajectory stationary(double roll = 0.0, double pitch = 0.0, double yaw = 0.0);
};

struct ImuNoise {
    double accel_density = 0.0;     ///< m/s^2/sqrt(Hz)
    double gyro_density = 0.0;      ///< rad/s/sqrt(Hz)
    double accel_bias_walk = 0.0;   ///< m/s^3/sqrt(Hz)
    double gyro_bias_walk = 0.0;    ///< rad/s^2/sqrt(Hz)
    Eigen::Vector3d accel_bias = Eigen::Vector3d::Zero();
    Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
    std::uint64_t seed = 1;
};

/// Samples at ``rate_hz`` over ``[t0, t1]``; stamps are ``t_offset_ns +
/// round(t * 1e9)``.
mvslam::ImuSamples generate_imu(const SmoothTrajectory& trajectory, double t0, double t1, double rate_hz,
                                double gravity = 9.81, const ImuNoise& noise = {},
                                std::int64_t t_offset_ns = 0);

/// KITTI-like camera/IMU extrinsic: camera z forward = IMU x, camera x
/// right = -IMU y, camera y down = -IMU z, IMU ~1.1 m behind and 0.75 m
/// below the camera (the real 2011_10_03 calibration, rounded).
Eigen::Matrix4d kitti_like_T_cam_imu();

/// T_world_cam = T_world_imu * T_imu_cam.
Eigen::Matrix4d camera_pose(const SmoothTrajectory& trajectory, double t, const Eigen::Matrix4d& T_cam_imu);

// -- On-disk KITTI raw fixture ---------------------------------------------- //

/// Inverse of parse_kitti_timestamp_ns (UTC, 9 fractional digits).
std::string format_kitti_timestamp(std::int64_t ns);

/// Verbatim calibration of 2011_10_03 (calib_imu_to_velo, calib_velo_to_cam,
/// and the R_rect_00 line of calib_cam_to_cam).
extern const char* const kImuToVelo20111003;
extern const char* const kVeloToCam20111003;
extern const char* const kCamToCam20111003;

/// Write ``<root>/<date>/...`` for one drive: the three calib files, the sync
/// image_00 timestamps and the extract OXTS stream (one record per sample;
/// the non-inertial fields are filled with ``filler`` so tests can prove they
/// are never read).
void write_raw_drive(const std::filesystem::path& root, const std::string& date, const std::string& drive,
                     const std::vector<std::int64_t>& image_times_ns, const mvslam::ImuSamples& samples,
                     const std::string& filler = "0.0");

/// T_cam_imu implied by the 2011_10_03 calibration texts above.
Eigen::Matrix4d kitti_20111003_T_cam_imu();

}  // namespace imu_synthetic
