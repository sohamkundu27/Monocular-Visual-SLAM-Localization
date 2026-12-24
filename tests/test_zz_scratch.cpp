// Tests for the visual-inertial factor graph and the causal VIO estimator
// (inertial/vio_graph, inertial/vio_estimator), all on synthetic data with
// exactly known motion. No Python counterpart.
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <random>

#include <gtsam/geometry/EssentialMatrix.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include "mvslam/compat/numpy.hpp"
#include "mvslam/errors.hpp"
#include "mvslam/geometry/transforms.hpp"
#include "mvslam/inertial/vio_estimator.hpp"
#include "mvslam/inertial/vio_graph.hpp"
#include "support/imu_synthetic.hpp"

using namespace mvslam;
using imu_synthetic::SmoothTrajectory;
namespace {

constexpr double kDeg = M_PI / 180.0;

/// Camera-origin velocity in the world frame by central differences.
Eigen::Vector3d camera_velocity(const SmoothTrajectory& traj, double t, const Eigen::Matrix4d& T_cam_imu) {
    const double h = 1e-5;
    const Eigen::Vector3d a = imu_synthetic::camera_pose(traj, t - h, T_cam_imu).topRightCorner<3, 1>();
    const Eigen::Vector3d b = imu_synthetic::camera_pose(traj, t + h, T_cam_imu).topRightCorner<3, 1>();
    return (b - a) / (2 * h);
}

struct Prediction {
    double position_error = 0.0;
    double velocity_error = 0.0;
    double rotation_error = 0.0;
};

/// Preintegrate [t0, t0+dt] and predict the end state from the true start.
[[maybe_unused]] Prediction predict_camera(const SmoothTrajectory& traj, double t0, double dt,
                          const std::optional<Eigen::Matrix4d>& body_P_sensor, const Eigen::Matrix4d& T_cam_imu,
                          bool body_is_camera) {
    const auto samples = imu_synthetic::generate_imu(traj, t0, t0 + dt, 1000.0);
    const auto params = make_preintegration_params(ImuNoiseModel{}, body_P_sensor);
    const auto pim = preintegrate(params, samples, gtsam::imuBias::ConstantBias());
    auto state_at = [&](double t) {
        if (body_is_camera) {
            return gtsam::NavState(gtsam::Pose3(imu_synthetic::camera_pose(traj, t, T_cam_imu)),
                                   camera_velocity(traj, t, T_cam_imu));
        }
        return gtsam::NavState(gtsam::Pose3(traj.pose(t)), traj.velocity(t));
    };
    const gtsam::NavState start = state_at(t0);
    const gtsam::NavState truth = state_at(t0 + dt);
    const gtsam::NavState pred = pim.predict(start, gtsam::imuBias::ConstantBias());
    Prediction out;
    out.position_error = (pred.position() - truth.position()).norm();
    out.velocity_error = (pred.velocity() - truth.velocity()).norm();
    out.rotation_error = rotation_angle_rad(Eigen::Matrix3d(pred.attitude().matrix().transpose() *
                                                            truth.attitude().matrix()));
    return out;
}

/// A synthetic drive seen by a 10 Hz camera and a 100 Hz IMU.
struct VioScenario {
    std::shared_ptr<const ImuDataset> imu;
    std::vector<std::optional<Eigen::Matrix4d>> relative;  ///< unit translation
    std::vector<bool> stationary;
    std::vector<double> true_scale;
    imu_synthetic::ImuNoise noise;
};

VioScenario make_scenario(const SmoothTrajectory& traj, double duration_s, double imu_start_s = 0.0,
                          double rotation_noise_deg = 0.05, double direction_noise_deg = 0.3,
                          std::uint64_t seed = 7) {
    VioScenario sc;
    const Eigen::Matrix4d T_cam_imu = imu_synthetic::kitti_like_T_cam_imu();
    sc.noise.accel_density = 0.01;
    sc.noise.gyro_density = 5e-4;
    sc.noise.accel_bias = Eigen::Vector3d(0.02, -0.015, 0.01);
    sc.noise.gyro_bias = Eigen::Vector3d(5e-5, -3e-5, 2e-5);
    sc.noise.seed = seed;
    auto samples = imu_synthetic::generate_imu(traj, imu_start_s, duration_s + 1.5, 100.0, 9.81, sc.noise);
    std::vector<std::int64_t> times;
    const double t_first = 1.0;
    const auto n = static_cast<int>(std::llround(duration_s / 0.1));
    for (int k = 0; k <= n; ++k) {
        times.push_back(static_cast<std::int64_t>(std::llround((t_first + 0.1 * k) * 1e9)));
    }
    std::mt19937_64 rng(seed + 1);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int k = 0; k < n; ++k) {
        const double ta = t_first + 0.1 * k;
        const Eigen::Matrix4d T = relative_pose(imu_synthetic::camera_pose(traj, ta, T_cam_imu),
                                                imu_synthetic::camera_pose(traj, ta + 0.1, T_cam_imu));
        const Eigen::Vector3d t = T.topRightCorner<3, 1>();
        sc.true_scale.push_back(t.norm());
        if (t.norm() < 1e-4) {
            sc.relative.emplace_back(Eigen::Matrix4d(se3_from_rt(T.topLeftCorner<3, 3>(), Eigen::Vector3d::Zero())));
            sc.stationary.push_back(true);
            continue;
        }
        const Eigen::Vector3d dr(normal(rng), normal(rng), normal(rng));
        const Eigen::Vector3d dd(normal(rng), normal(rng), normal(rng));
        const Eigen::Matrix3d R = T.topLeftCorner<3, 3>() * so3_exp(dr * rotation_noise_deg * kDeg);
        const Eigen::Vector3d dir = so3_exp(dd * direction_noise_deg * kDeg) * t.normalized();
        sc.relative.emplace_back(se3_from_rt(R, dir));
        sc.stationary.push_back(false);
    }
    sc.imu = std::make_shared<ImuDataset>(std::move(samples), times, T_cam_imu);
    return sc;
}

VioParams scenario_params(const VioScenario& sc) {
    VioParams p;
    p.noise.accel_noise_density = 0.01;
    p.noise.gyro_noise_density = 5e-4;
    p.noise.accel_bias_random_walk = 1e-4;
    p.noise.gyro_bias_random_walk = 1e-6;
    p.initial_accel_bias_sigma = 0.05;
    p.initial_gyro_bias_sigma = 2e-3;
    p.visual_rotation_sigma_rad = 0.05 * kDeg;
    p.visual_direction_sigma_rad = 0.3 * kDeg;
    p.lag_s = 3.0;
    p.initial_speed_guess = 5.0;
    (void)sc;
    return p;
}

std::vector<VioStepResult> run_vio(const VioScenario& sc, const VioParams& params,
                                   std::optional<std::size_t> n_transitions = std::nullopt) {
    VioEstimator vio(sc.imu, params);
    const std::size_t n = n_transitions.value_or(sc.relative.size());
    for (std::size_t i = 0; i < n; ++i) {
        vio.add_transition(static_cast<std::int64_t>(i), sc.relative[i], sc.stationary[i]);
    }
    return vio.history();
}

/// |s_est/s_true - 1| for transitions in [first, end) that have a scale.
std::vector<double> scale_errors(const std::vector<VioStepResult>& history, const VioScenario& sc, std::size_t first) {
    std::vector<double> out;
    for (std::size_t i = first; i < history.size(); ++i) {
        if (history[i].scale && sc.true_scale[i] > 0.05) {
            out.push_back(std::fabs(*history[i].scale / sc.true_scale[i] - 1.0));
        }
    }
    return out;
}

}  // namespace

TEST(Scratch, Explore) {
    struct Case { const char* name; SmoothTrajectory traj; double dur; };
    SmoothTrajectory stop; stop.x.c2 = 0.5; stop.x.poly_start = 4.0;
    for (auto c : {Case{"excited", SmoothTrajectory::excited(8.0), 40.0}, Case{"constvel", SmoothTrajectory::constant_velocity(8.0), 30.0}, Case{"stop", stop, 16.0}}) {
      for (int variant = 0; variant < 8; ++variant) { if (std::string(c.name) != "stop" && variant >= 4) continue;
        const bool clean = variant == 2 || variant == 3; const bool vis_clean = variant >= 2;
        VioScenario sc = make_scenario(c.traj, c.dur, 0.0, vis_clean ? 0.0 : 0.05, vis_clean ? 0.0 : 0.3);
        VioParams p = scenario_params(sc);
        p.smoother = (variant % 2) ? "isam2" : "fixed_lag"; if (variant >= 6) p.compensate_angular_acceleration = false; if (variant >= 6) { auto s = imu_synthetic::generate_imu(c.traj, 0.0, c.dur + 1.5, 100.0, 9.81, sc.noise); sc.imu = std::make_shared<ImuDataset>(s, sc.imu->frame_times_ns(), sc.imu->T_cam_imu()); }
        if (clean) {
          auto s = imu_synthetic::generate_imu(c.traj, 0.0, c.dur + 1.5, 100.0, 9.81, {});
          sc.imu = std::make_shared<ImuDataset>(s, sc.imu->frame_times_ns(), sc.imu->T_cam_imu());
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto h = run_vio(sc, p);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const auto err = scale_errors(h, sc, 100 < h.size()/2 ? 100 : 40);
        std::vector<double> rs; int obs = 0; for (auto& r : h) { rs.push_back(r.excitation_sigma); obs += r.observable; }
        if (std::string(c.name) == "constvel" && !clean) { std::printf("   obs idx:"); for (std::size_t i = 0; i < h.size(); i += 10) { int o = 0; for (std::size_t q = i; q < std::min(h.size(), i + 10); ++q) o += h[q].observable; std::printf(" %d", o); } std::printf("\n   sig:"); for (std::size_t i = 0; i < h.size(); i += 20) std::printf(" %.2f", h[i].excitation_sigma); std::printf("\n"); }
        if (p.smoother == "isam2" && !clean) { for (std::size_t i = 0; i < h.size(); ++i) if (h[i].scale && std::fabs(*h[i].scale / sc.true_scale[i] - 1) > 0.5) { std::printf("   bad i=%zu s=%.3f true=%.3f\n", i, *h[i].scale, sc.true_scale[i]); break; } }
        std::printf("%-9s %-9s %s: med err %.4f p90 %.4f | rel sigma med %.3f obs %d/%zu | last speed %.3f sig %.3f | ab %.3f %.3f %.3f | %.2fs\n", c.name, p.smoother.c_str(), variant < 2 ? "noisy" : (variant < 4 ? "clean" : (variant < 6 ? "imu-noisy-only" : "imu-noisy-noeuler")),
            np::median(err), np::percentile(err, 90), np::median(rs), obs, h.size(), h.back().speed, h.back().speed_sigma,
            h.back().accel_bias.x(), h.back().accel_bias.y(), h.back().accel_bias.z(), secs);
      }
    }
}
