// Tests for the visual-inertial factor graph and the causal VIO estimator
// (inertial/vio_graph, inertial/vio_estimator), all on synthetic data with
// exactly known motion. No Python counterpart.
#include <gtest/gtest.h>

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
Prediction predict_camera(const SmoothTrajectory& traj, double t0, double dt,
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
    // Accelerometer bias ~2 mg; gyro bias ~10 deg/h (5x the RT3000
    // datasheet's in-run stability, i.e. pessimistic).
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

// --------------------------------------------------------------------------- //
// Preintegration
// --------------------------------------------------------------------------- //

TEST(Preintegration, ConstantAccelerationMatchesClosedForm) {
    // Level IMU, constant 1 m/s^2 forward, initial velocity 3 m/s: the
    // midpoint rule is exact for this motion.
    SmoothTrajectory traj;
    traj.x.c1 = 3.0;
    traj.x.c2 = 0.5;
    const auto samples = imu_synthetic::generate_imu(traj, 0.0, 1.0, 100.0);
    const auto pim = preintegrate(make_preintegration_params(ImuNoiseModel{}, std::nullopt), samples,
                                  gtsam::imuBias::ConstantBias());
    EXPECT_NEAR(pim.deltaTij(), 1.0, 1e-12);
    const gtsam::NavState pred =
        pim.predict(gtsam::NavState(gtsam::Pose3(), gtsam::Vector3(3, 0, 0)), gtsam::imuBias::ConstantBias());
    EXPECT_NEAR((pred.position() - gtsam::Point3(3.5, 0, 0)).norm(), 0.0, 1e-9);
    EXPECT_NEAR((pred.velocity() - gtsam::Vector3(4, 0, 0)).norm(), 0.0, 1e-9);
    EXPECT_NEAR(rotation_angle_rad(Eigen::Matrix3d(pred.attitude().matrix())), 0.0, 1e-12);
}

TEST(Preintegration, KnownBiasIsRemoved) {
    SmoothTrajectory traj;
    traj.x.c1 = 2.0;
    imu_synthetic::ImuNoise noise;
    noise.accel_bias = Eigen::Vector3d(0.1, -0.2, 0.05);
    noise.gyro_bias = Eigen::Vector3d(0.01, 0.0, -0.02);
    const auto samples = imu_synthetic::generate_imu(traj, 0.0, 1.0, 100.0, 9.81, noise);
    const gtsam::imuBias::ConstantBias bias(noise.accel_bias, noise.gyro_bias);
    const auto pim = preintegrate(make_preintegration_params(ImuNoiseModel{}, std::nullopt), samples, bias);
    const gtsam::NavState pred = pim.predict(gtsam::NavState(gtsam::Pose3(), gtsam::Vector3(2, 0, 0)), bias);
    EXPECT_NEAR((pred.position() - gtsam::Point3(2, 0, 0)).norm(), 0.0, 1e-9);
    EXPECT_NEAR(rotation_angle_rad(Eigen::Matrix3d(pred.attitude().matrix())), 0.0, 1e-12);
}

TEST(Preintegration, TracksASmoothThreeDimensionalTrajectory) {
    // IMU as the body: one 10 Hz frame interval of the excited drive.
    const auto traj = SmoothTrajectory::excited();
    for (double t0 : {2.0, 7.3, 15.1}) {
        const Prediction p = predict_camera(traj, t0, 0.1, std::nullopt, Eigen::Matrix4d::Identity(), false);
        EXPECT_LT(p.position_error, 1e-5) << t0;
        EXPECT_LT(p.velocity_error, 1e-4) << t0;
        EXPECT_LT(p.rotation_error, 1e-7) << t0;
    }
}

TEST(Preintegration, BodyPSensorIsTheImuPoseInTheCameraFrame) {
    // Camera as the body, IMU 1.4 m away. With body_P_sensor = T_cam_imu
    // the camera state is predicted up to GTSAM's unmodelled Euler term
    // (dw/dt x r); the opposite convention is wrong by orders of magnitude.
    const auto traj = SmoothTrajectory::excited();
    const Eigen::Matrix4d T_cam_imu = imu_synthetic::kitti_like_T_cam_imu();
    for (double t0 : {2.0, 7.3, 15.1}) {
        const Prediction right = predict_camera(traj, t0, 0.1, T_cam_imu, T_cam_imu, true);
        const Prediction wrong = predict_camera(traj, t0, 0.1, invert_se3(T_cam_imu), T_cam_imu, true);
        EXPECT_LT(right.rotation_error, 1e-7) << t0;
        EXPECT_LT(right.position_error, 1e-3) << t0;
        EXPECT_LT(right.velocity_error, 2e-2) << t0;
        EXPECT_GT(wrong.rotation_error, 100 * right.rotation_error + 1e-4) << t0;
        EXPECT_GT(wrong.velocity_error, 5 * right.velocity_error) << t0;
    }
}

// --------------------------------------------------------------------------- //
// Visual factor: rotation + unit direction only
// --------------------------------------------------------------------------- //

TEST(VisualFactor, IsInvariantToTranslationMagnitude) {
    const Eigen::Matrix4d T_ij = se3_from_rt(so3_exp(Eigen::Vector3d(0.01, 0.05, -0.02)), Eigen::Vector3d(0.1, 0.05, 3.0));
    const auto factor = make_visual_factor(vio_keys::X(0), vio_keys::X(1), T_ij, 0.1 * kDeg, 1.0 * kDeg, 0.0);
    const gtsam::Pose3 Xi(gtsam::Rot3(so3_exp(Eigen::Vector3d(0.2, -0.1, 0.3))), gtsam::Point3(5, -2, 1));
    for (double s : {0.01, 0.5, 1.0, 7.0}) {
        const Eigen::Matrix4d scaled = se3_from_rt(T_ij.topLeftCorner<3, 3>(), T_ij.topRightCorner<3, 1>() * s);
        gtsam::Values v;
        v.insert(vio_keys::X(0), Xi);
        v.insert(vio_keys::X(1), Xi * gtsam::Pose3(scaled));
        EXPECT_NEAR(factor->error(v), 0.0, 1e-16) << s;
    }
}

TEST(VisualFactor, DirectionJacobianMatchesResidualAcrossUnit3BasisChange) {
    // Two nearly forward directions can have different least-aligned axes.
    // The residual and its derivative must both use the measurement's basis.
    const auto measurement = se3_from_rt(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.2, -0.04, 1));
    const auto factor = make_visual_factor(0, 1, measurement, 1, 1, 0);
    using Factor = gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Pose3>;
    const auto* visual = dynamic_cast<const Factor*>(factor.get());
    ASSERT_NE(visual, nullptr);
    const gtsam::Pose3 a(gtsam::Rot3::Rz(0.4), gtsam::Point3(1, 2, 3));
    const auto b = a * gtsam::Pose3(gtsam::Rot3::Ry(0.02), gtsam::Point3(-0.01, -0.02, 0.8));
    gtsam::Matrix ha, hb;
    visual->evaluateError(a, b, ha, hb);
    constexpr double h = 1e-6;
    for (int k = 0; k < 6; ++k) {
        gtsam::Vector6 delta = gtsam::Vector6::Zero();
        delta[k] = h;
        const gtsam::Vector da = (visual->evaluateError(a.retract(delta), b) -
                                  visual->evaluateError(a.retract(-delta), b)) / (2 * h);
        const gtsam::Vector db = (visual->evaluateError(a, b.retract(delta)) -
                                  visual->evaluateError(a, b.retract(-delta))) / (2 * h);
        EXPECT_LT((da - ha.col(k)).norm(), 1e-7) << k;
        EXPECT_LT((db - hb.col(k)).norm(), 1e-7) << k;
    }
}

TEST(VisualFactor, PenalisesReversedDirectionAndRotationError) {
    const Eigen::Matrix4d T_ij = se3_from_rt(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0, 0, 1));
    const auto factor = make_visual_factor(vio_keys::X(0), vio_keys::X(1), T_ij, 0.1 * kDeg, 1.0 * kDeg, 0.0);
    gtsam::Values v;
    v.insert(vio_keys::X(0), gtsam::Pose3());
    v.insert(vio_keys::X(1), gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0, 0, -1)));
    // Backwards is 180 standard deviations. GTSAM returns half the squared error.
    EXPECT_NEAR(factor->error(v), 0.5 * 180.0 * 180.0, 1e-6);
    // A 1-degree direction error costs 0.5 * 1^2 (error() is half the
    // squared Mahalanobis distance); a 0.1-degree rotation error likewise.
    v.update(vio_keys::X(1), gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(std::sin(kDeg), 0, std::cos(kDeg))));
    EXPECT_NEAR(factor->error(v), 0.5, 1e-3);
    v.update(vio_keys::X(1), gtsam::Pose3(gtsam::Rot3::Ry(0.1 * kDeg), gtsam::Point3(0, 0, 1)));
    EXPECT_NEAR(factor->error(v), 0.5, 1e-3);
    EXPECT_THROW(make_visual_factor(vio_keys::X(0), vio_keys::X(1), Eigen::Matrix4d::Identity(), 1, 1, 0),
                 ValueError);
}

// --------------------------------------------------------------------------- //
// Fixed-lag smoother
// --------------------------------------------------------------------------- //

TEST(FixedLag, MarginalizationIsExactForALinearGaussianChain) {
    // Vector3 random walk with absolute measurements: linear, so the
    // marginal prior is exact and the window must reproduce the batch
    // solution for the newest variable at every step.
    std::mt19937_64 rng(3);
    std::normal_distribution<double> normal(0.0, 1.0);
    gtsam::NonlinearFactorGraph all;
    gtsam::Values all_values;
    FixedLagSmoother smoother(1.0, 20);
    const auto step_noise = gtsam::noiseModel::Isotropic::Sigma(3, 0.5);
    const auto meas_noise = gtsam::noiseModel::Isotropic::Sigma(3, 2.0);
    for (int k = 0; k < 60; ++k) {
        gtsam::NonlinearFactorGraph f;
        gtsam::Values v;
        const gtsam::Key key = gtsam::Symbol('p', static_cast<std::uint64_t>(k));
        if (k == 0) {
            f.emplace_shared<gtsam::PriorFactor<gtsam::Vector3>>(key, gtsam::Vector3::Zero(),
                                                                 gtsam::noiseModel::Isotropic::Sigma(3, 1.0));
        } else {
            const gtsam::Key prev = gtsam::Symbol('p', static_cast<std::uint64_t>(k - 1));
            f.emplace_shared<gtsam::BetweenFactor<gtsam::Vector3>>(prev, key, gtsam::Vector3(1, 0.5, -0.2), step_noise);
        }
        f.emplace_shared<gtsam::PriorFactor<gtsam::Vector3>>(
            key, gtsam::Vector3(k + normal(rng), 0.5 * k + normal(rng), -0.2 * k + normal(rng)), meas_noise);
        v.insert(key, gtsam::Vector3(gtsam::Vector3::Zero()));
        smoother.update(f, v, {{key, 0.1 * k}});
        all.push_back(f);
        all_values.insert(v);
        const gtsam::Values batch = gtsam::LevenbergMarquardtOptimizer(all, all_values).optimize();
        EXPECT_NEAR((smoother.estimate().at<gtsam::Vector3>(key) - batch.at<gtsam::Vector3>(key)).norm(), 0.0, 1e-8)
            << k;
        all_values = batch;
    }
    EXPECT_LE(smoother.window_size(), 11U);
    EXPECT_GT(smoother.n_marginalized(), 40);
    EXPECT_THROW(FixedLagSmoother(0.0), ValueError);
}

// --------------------------------------------------------------------------- //
// Scale observability on synthetic drives
// --------------------------------------------------------------------------- //

TEST(VioScale, RecoversMetricScaleFromDirectionOnlyVisionWithExcitation) {
    const VioScenario sc = make_scenario(SmoothTrajectory::excited(8.0), 40.0);
    const auto history = run_vio(sc, scenario_params(sc));
    ASSERT_EQ(history.size(), sc.relative.size());
    ASSERT_TRUE(history.front().initialized);
    EXPECT_FALSE(history.front().scale);
    EXPECT_EQ(history.front().note, "converging");
    ASSERT_TRUE(history[100].scale);
    // Skip a 10 s warm-up, then demand percent-level scale.
    const std::vector<double> err = scale_errors(history, sc, 100);
    ASSERT_GT(err.size(), 250U);
    EXPECT_LT(np::median(err), 0.02);
    EXPECT_LT(np::percentile(err, 90), 0.05);
    std::int64_t observable = 0;
    for (std::size_t i = 100; i < history.size(); ++i) {
        observable += history[i].observable ? 1 : 0;
    }
    EXPECT_GT(static_cast<double>(observable), 0.9 * static_cast<double>(history.size() - 100));
    // The accelerometer bias is recovered too (within ~0.02 m/s^2).
    EXPECT_LT((history.back().accel_bias - sc.noise.accel_bias).norm(), 0.03);
}

TEST(VioScale, ReportsWeakObservabilityAtConstantVelocity) {
    // A straight line at constant speed: every visual direction is the
    // same and the IMU sees only gravity, so any speed fits. The estimator
    // must say so rather than claim a scale.
    const VioScenario sc = make_scenario(SmoothTrajectory::constant_velocity(8.0), 30.0);
    const auto history = run_vio(sc, scenario_params(sc));
    std::int64_t observable = 0;
    std::vector<double> relative_sigma;
    for (std::size_t i = 50; i < history.size(); ++i) {
        observable += history[i].observable ? 1 : 0;
        relative_sigma.push_back(history[i].speed_sigma / std::max(history[i].speed, 1.0));
    }
    EXPECT_EQ(observable, 0);
    EXPECT_GT(np::median(relative_sigma), 0.2);
}

TEST(VioScale, StopsMakeScaleObservableOnAStraightRoad) {
    // At rest for 3 s, then accelerating straight ahead at 1 m/s^2: the
    // directions alone say nothing about scale, but the vision-detected stop
    // pins the velocity to zero and the accelerometer integrates from there.
    SmoothTrajectory traj;
    traj.x.c2 = 0.5;
    traj.x.poly_start = 4.0;  // x = 0.5 (t - 4)^2 after t = 4 s, at rest before
    // Frames start at t = 1 s, so transitions 0-29 are exact stops, which
    // make_scenario marks stationary (as the front end's flow test would).
    VioScenario sc = make_scenario(traj, 16.0);
    ASSERT_TRUE(sc.stationary[0] && sc.stationary[29] && !sc.stationary[31]);
    VioParams params = scenario_params(sc);
    const auto with_stop = run_vio(sc, params);
    params.zero_velocity_updates = false;
    const auto without = run_vio(sc, params);
    const std::vector<double> err_stop = scale_errors(with_stop, sc, 40);
    const std::vector<double> err_none = scale_errors(without, sc, 40);
    ASSERT_GT(err_stop.size(), 80U);
    EXPECT_LT(np::median(err_stop), 0.03);
    EXPECT_LT(np::median(err_stop), np::median(err_none));
}

TEST(VioScale, WaitsForPastInertialDataBeforeInitializing) {
    // The KITTI 00 situation: the IMU stream only starts 1.5 s after the
    // first frame. No scale may be produced before half a second of *past*
    // inertial data exists at a frame.
    const VioScenario sc = make_scenario(SmoothTrajectory::excited(8.0), 10.0, 2.5);
    const auto history = run_vio(sc, scenario_params(sc));
    // Frames are at 1.0 + 0.1 k; IMU from 2.5 s; window 0.5 s -> k = 20.
    for (std::size_t i = 0; i < 20; ++i) {
        EXPECT_FALSE(history[i].scale.has_value()) << i;
        EXPECT_EQ(history[i].note, "waiting_for_imu") << i;
    }
    EXPECT_FALSE(history[20].scale);
    EXPECT_EQ(history[20].note, "converging");
    EXPECT_TRUE(history.back().scale);
    EXPECT_TRUE(history[20].initialized);
}

TEST(VioScale, IsCausal) {
    // The estimate for transition i must not change when later data exists:
    // run on a sequence cut after frame 150 and on the full sequence.
    const VioScenario sc = make_scenario(SmoothTrajectory::excited(8.0), 30.0);
    const auto full = run_vio(sc, scenario_params(sc));
    const auto cut = run_vio(sc, scenario_params(sc), 150);
    for (std::size_t i = 0; i < 150; ++i) {
        ASSERT_EQ(full[i].scale.has_value(), cut[i].scale.has_value());
        if (full[i].scale) {
            EXPECT_EQ(*full[i].scale, *cut[i].scale) << i;  // bit-identical
        }
    }
}

TEST(VioScale, IsDeterministic) {
    const VioScenario sc = make_scenario(SmoothTrajectory::excited(8.0), 15.0);
    const auto a = run_vio(sc, scenario_params(sc));
    const auto b = run_vio(sc, scenario_params(sc));
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].scale, b[i].scale);
        EXPECT_EQ(a[i].speed_sigma, b[i].speed_sigma);
    }
}

TEST(VioScale, TransitionsMustArriveInOrder) {
    const VioScenario sc = make_scenario(SmoothTrajectory::excited(8.0), 2.0);
    VioEstimator vio(sc.imu, scenario_params(sc));
    EXPECT_THROW(vio.add_transition(1, sc.relative[1], false), ValueError);
    VioParams bad = scenario_params(sc);
    bad.lag_s = 0.1;
    EXPECT_THROW(VioEstimator(sc.imu, bad), ValueError);
}

TEST(VioScale, OffGridCameraIsIndependentOfFutureImu) {
    auto sc = make_scenario(SmoothTrajectory::excited(8.0), 2.0);
    auto times = sc.imu->frame_times_ns();
    for (auto& t : times) t += 4'000'000;
    auto samples = sc.imu->samples();
    const auto extrinsic = sc.imu->T_cam_imu();
    const auto prefix = [&] {
        sc.imu = std::make_shared<ImuDataset>(samples, times, extrinsic);
        return run_vio(sc, scenario_params(sc), 10);
    };
    const auto full = prefix();
    ASSERT_TRUE(full.back().scale);
    for (auto& s : samples) {
        if (s.t_ns > times[10]) {
            s.accel.setConstant(200);
            s.gyro.setConstant(2);
        }
    }
    const auto changed = prefix();
    while (samples.back().t_ns > times[10]) samples.pop_back();
    const auto cut = prefix();
    for (std::size_t i = 0; i < full.size(); ++i) {
        EXPECT_EQ(full[i].scale, changed[i].scale);
        EXPECT_EQ(full[i].scale, cut[i].scale);
        EXPECT_EQ(full[i].observable, cut[i].observable);
    }
}

TEST(VioScale, ShortGapCarriesNavigationStateAndLongGapRestarts) {
    auto sc = make_scenario(SmoothTrajectory::excited(8.0), 14.0);
    auto samples = sc.imu->samples();
    const auto times = sc.imu->frame_times_ns();
    samples.erase(std::remove_if(samples.begin(), samples.end(), [&](const auto& sample) {
        return (sample.t_ns > times[50] && sample.t_ns < times[65]) ||
               (sample.t_ns > times[80] && sample.t_ns < times[110]);
    }), samples.end());
    sc.imu = std::make_shared<ImuDataset>(samples, times, sc.imu->T_cam_imu());
    VioEstimator vio(sc.imu, scenario_params(sc));
    for (int i = 0; i < 140; ++i) vio.add_transition(i, sc.relative[i], false);
    const auto& h = vio.history();
    ASSERT_TRUE(h[49].scale);
    for (int i = 50; i < 65; ++i) {
        EXPECT_TRUE(h[i].coasting);
        EXPECT_TRUE(h[i].scale);
        EXPECT_FALSE(h[i].observable);
    }
    EXPECT_LT(std::abs(h[50].speed - h[49].speed), 1.0);
    EXPECT_LT((h[50].accel_bias - h[49].accel_bias).norm(), 0.01);
    EXPECT_LT((h[50].gyro_bias - h[49].gyro_bias).norm(), 0.001);
    EXPECT_GT(h[50].speed_sigma, h[49].speed_sigma);
    EXPECT_TRUE(h[65].scale);
    EXPECT_FALSE(h[65].coasting);
    EXPECT_TRUE(h[99].coasting);
    EXPECT_FALSE(h[100].scale);
    EXPECT_EQ(h[100].note, "imu_unavailable");
    EXPECT_EQ(h[114].note, "waiting_for_imu");
    for (int i : {115, 116}) {
        EXPECT_TRUE(h[i].initialized);
        EXPECT_FALSE(h[i].scale);
        EXPECT_FALSE(h[i].observable);
        EXPECT_EQ(h[i].note, "converging");
    }
    EXPECT_TRUE(h.back().scale);
    EXPECT_EQ(vio.summary().at("n_resets"), 1);
    EXPECT_EQ(vio.summary().at("n_initializations"), 2);
}

TEST(VioScale, ContradictoryVisualDirectionCannotBeObservable) {
    auto sc = make_scenario(SmoothTrajectory::excited(8.0), 14.0);
    VioEstimator vio(sc.imu, scenario_params(sc));
    for (int i = 0; i < 130; ++i) vio.add_transition(i, sc.relative[i], false);
    ASSERT_TRUE(vio.history().back().observable);
    sc.relative[130]->topRightCorner<3, 1>() *= -1;
    const auto& rejected = vio.add_transition(130, sc.relative[130], false);
    EXPECT_FALSE(rejected.consistent);
    EXPECT_FALSE(rejected.observable);
    EXPECT_EQ(rejected.note, "inconsistent");
}

TEST(VioScale, BadDirectionAtEndOfCoastDoesNotCollapseSpeed) {
    auto sc = make_scenario(SmoothTrajectory::excited(8.0), 10.0);
    auto samples = sc.imu->samples();
    const auto times = sc.imu->frame_times_ns();
    samples.erase(std::remove_if(samples.begin(), samples.end(), [&](const auto& s) {
        return s.t_ns > times[60] && s.t_ns < times[75];
    }), samples.end());
    sc.imu = std::make_shared<ImuDataset>(samples, times, sc.imu->T_cam_imu());
    auto params = scenario_params(sc);
    const auto clean = run_vio(sc, params);
    auto direction = sc.relative[74]->topRightCorner<3, 1>();
    direction = Eigen::AngleAxisd(-15 * kDeg, Eigen::Vector3d::UnitY()) * direction;
    const auto noisy = run_vio(sc, params);
    ASSERT_TRUE(noisy[74].coasting);
    EXPECT_FALSE(noisy[74].observable);
    for (int i = 74; i < 85; ++i) {
        ASSERT_TRUE(noisy[i].scale && clean[i].scale);
        EXPECT_LT(std::abs(*noisy[i].scale / *clean[i].scale - 1), params.max_relative_scale_sigma) << i;
    }
}
