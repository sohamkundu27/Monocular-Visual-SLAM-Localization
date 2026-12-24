#include "mvslam/inertial/vio_estimator.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Eigenvalues>
#include <gtsam/navigation/NavState.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include "mvslam/compat/pyformat.hpp"
#include "mvslam/config.hpp"
#include "mvslam/errors.hpp"
#include "mvslam/utils/logging.hpp"

namespace mvslam {

namespace {

const Logger& logger() {
    static const Logger instance = get_logger("monocular_slam.inertial.vio");
    return instance;
}

constexpr double kDeg = M_PI / 180.0;

using vio_keys::B;
using vio_keys::V;
using vio_keys::X;

Json vec(const Eigen::Vector3d& v, int digits) {
    Json out = Json::array();
    for (int k = 0; k < 3; ++k) {
        out.push_back(std::isfinite(v(k)) ? py::make_float(py::round(v(k), digits)) : Json(nullptr));
    }
    return out;
}

// Continuous white acceleration model for a frame without usable IMU.
// Position conditional on the endpoint velocities has variance q dt^3/12.
// A broad rotational random walk keeps attitude connected even if vision
// also fails. The usual visual factor supplies rotation and direction.
class CoastFactor final : public gtsam::NoiseModelFactor4<gtsam::Pose3, gtsam::Vector3,
                                                           gtsam::Pose3, gtsam::Vector3> {
    double dt_;

    static gtsam::SharedNoiseModel model(double dt, double inflation) {
        // Allow road-vehicle changes of speed and heading during data loss.
        const double sigma_v = 0.2 * inflation * std::sqrt(dt);
        gtsam::Vector9 sigmas;
        sigmas << Eigen::Vector3d::Constant(0.03 * inflation * std::sqrt(dt)),
                  Eigen::Vector3d::Constant(sigma_v * dt / std::sqrt(12.0)),
                  Eigen::Vector3d::Constant(sigma_v);
        return gtsam::noiseModel::Diagonal::Sigmas(sigmas);
    }

public:
    CoastFactor(std::int64_t i, double dt, double inflation)
        : NoiseModelFactorN(model(dt, inflation), X(i), V(i), X(i + 1), V(i + 1)), dt_(dt) {}

    gtsam::Vector evaluateError(const gtsam::Pose3& a, const gtsam::Vector3& va,
                                const gtsam::Pose3& b, const gtsam::Vector3& vb,
                                boost::optional<gtsam::Matrix&> ha = boost::none,
                                boost::optional<gtsam::Matrix&> hva = boost::none,
                                boost::optional<gtsam::Matrix&> hb = boost::none,
                                boost::optional<gtsam::Matrix&> hvb = boost::none) const override {
        gtsam::Matrix3 da, db, log;
        const auto rotation = a.rotation().between(b.rotation(), da, db);
        gtsam::Vector9 error;
        error << gtsam::Rot3::Logmap(rotation, log),
                 b.translation() - a.translation() - 0.5 * dt_ * (va + vb), vb - va;
        // Pose3 uses local translation increments. Velocities are world-frame.
        if (ha) {
            ha->setZero(9, 6);
            ha->topLeftCorner<3, 3>() = log * da;
            ha->block<3, 3>(3, 3) = -a.rotation().matrix();
        }
        if (hb) {
            hb->setZero(9, 6);
            hb->topLeftCorner<3, 3>() = log * db;
            hb->block<3, 3>(3, 3) = b.rotation().matrix();
        }
        if (hva) {
            hva->setZero(9, 3);
            hva->middleRows<3>(3) = -0.5 * dt_ * gtsam::I_3x3;
            hva->bottomRows<3>() = -gtsam::I_3x3;
        }
        if (hvb) {
            hvb->setZero(9, 3);
            hvb->middleRows<3>(3) = -0.5 * dt_ * gtsam::I_3x3;
            hvb->bottomRows<3>() = gtsam::I_3x3;
        }
        return error;
    }
};

}  // namespace

VioParams VioParams::from_config(const Config& config, double nominal_frame_dt_s) {
    const ImuConfig& c = config.imu;
    VioParams p;
    p.noise = ImuNoiseModel::from_config(c);
    p.init_window_s = c.init_window_s;
    p.initial_velocity_sigma = c.initial_velocity_sigma;
    p.initial_accel_bias_sigma = c.initial_accel_bias_sigma;
    p.initial_gyro_bias_sigma = c.initial_gyro_bias_sigma;
    p.initial_tilt_sigma_rad = c.initial_tilt_sigma_deg * kDeg;
    p.visual_rotation_sigma_rad = c.visual_rotation_sigma_deg * kDeg;
    p.visual_direction_sigma_rad = c.visual_direction_sigma_deg * kDeg;
    p.visual_huber_k = c.visual_huber_k;
    p.zero_velocity_updates = c.zero_velocity_updates;
    p.zero_velocity_sigma = c.zero_velocity_sigma;
    p.smoother = c.smoother;
    p.lag_s = c.lag_s;
    p.max_iterations = static_cast<int>(c.max_iterations);
    p.max_gap_s = c.max_gap_s;
    p.gap_noise_scale = c.gap_noise_scale;
    p.max_coast_s = c.max_coast_s;
    p.observability_window_s = c.observability_window_s;
    p.max_relative_scale_sigma = c.max_relative_scale_sigma;
    p.initial_speed_guess = nominal_frame_dt_s > 0 ? config.odometry.constant_scale / nominal_frame_dt_s : 8.0;
    return p;
}

VioEstimator::VioEstimator(std::shared_ptr<const ImuDataset> imu, VioParams params)
    : imu_(std::move(imu)), params_(params) {
    if (!imu_) {
        throw ValueError("VioEstimator needs an ImuDataset");
    }
    if (!(params_.max_coast_s >= 0 && std::isfinite(params_.max_coast_s)) ||
        !(params_.gap_noise_scale >= 1 && std::isfinite(params_.gap_noise_scale))) {
        throw ValueError("imu.max_coast_s must be nonnegative and imu.gap_noise_scale at least one");
    }
    if (params_.lag_s < 0.25) {
        throw ValueError("imu.lag_s must be at least 0.25 s (two frame intervals)");
    }
    make_smoother(params_.smoother, params_.lag_s, params_.max_iterations);  // validates the name
    const Eigen::Matrix4d T_cam_imu = imu_->T_cam_imu();
    preintegration_ = make_preintegration_params(params_.noise, T_cam_imu);
    bridging_ = make_preintegration_params(params_.noise.inflated(params_.gap_noise_scale), T_cam_imu);
}

double VioEstimator::time_s(std::int64_t k) const {
    const auto& t = imu_->frame_times_ns();
    return static_cast<double>(t[static_cast<std::size_t>(k)] - t.front()) / 1e9;
}

std::optional<Eigen::Matrix4d> VioEstimator::pose(std::int64_t k) const {
    if (!smoother_ || !smoother_->estimate().exists(X(k))) {
        return std::nullopt;
    }
    return smoother_->estimate().at<gtsam::Pose3>(X(k)).matrix();
}

void VioEstimator::reset(const std::string& reason) {
    if (smoother_ || !pending_values_.empty()) {
        n_resets_ += 1;
        reset_reasons_.push_back(reason);
        logger().warning("VIO state reset (" + reason + "); scale is unavailable until re-initialization");
    }
    coast_start_ns_.reset();
    stable_updates_ = 0;
    converged_ = false;
    smoother_.reset();
    latest_.reset();
    excitation_.clear();
    pending_factors_ = gtsam::NonlinearFactorGraph();
    pending_values_.clear();
}

bool VioEstimator::try_initialize(std::int64_t k) {
    const auto& times = imu_->frame_times_ns();
    const std::int64_t t_k = times[static_cast<std::size_t>(k)];
    const auto window_ns = static_cast<std::int64_t>(std::llround(params_.init_window_s * 1e9));
    // Past data only: the gravity window ends at frame k, and must be dense.
    bool gap = false;
    const auto window = imu_->causal_segment(t_k - window_ns, t_k, params_.max_gap_s, gap);
    if (window.empty() || gap) return false;
    if (imu_->causal_segment(t_k, times[static_cast<std::size_t>(k + 1)], params_.max_gap_s, gap).empty()) {
        return false;
    }
    const GravityAlignment g =
        estimate_gravity_alignment(window, t_k - window_ns, params_.init_window_s, params_.noise.gravity);
    gravity_ = g;

    const Eigen::Matrix3d R_cam_imu = imu_->T_cam_imu().topLeftCorner<3, 3>();
    const Eigen::Matrix3d R_world_cam = g.R_world_imu * R_cam_imu.transpose();
    const gtsam::Pose3 X0(gtsam::Rot3(R_world_cam), gtsam::Point3(0, 0, 0));

    // Roll/pitch uncertainty: at least the configured sigma, widened by the
    // acceleration the window may have contained (|f|^2 = g^2 + a_h^2 for a
    // horizontal acceleration a_h), which tilts the estimate by atan(a_h/g).
    const double f2 = g.mean_specific_force.squaredNorm();
    const double g2 = params_.noise.gravity * params_.noise.gravity;
    const double tilt_bound = std::atan(std::sqrt(std::max(0.0, f2 - g2)) / params_.noise.gravity);
    const double tilt_sigma = std::max(params_.initial_tilt_sigma_rad, tilt_bound);
    // Heading and position are gauge freedoms: pin them. Pose3 tangent
    // coordinates are in the body (camera) frame, rotation first.
    const Eigen::Vector3d up_cam = R_world_cam.transpose() * Eigen::Vector3d::UnitZ();
    const double yaw_sigma = 1e-3;
    Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Zero();
    cov.topLeftCorner<3, 3>() = tilt_sigma * tilt_sigma * (Eigen::Matrix3d::Identity() - up_cam * up_cam.transpose()) +
                                yaw_sigma * yaw_sigma * up_cam * up_cam.transpose();
    cov.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * 1e-6;

    pending_factors_ = gtsam::NonlinearFactorGraph();
    pending_values_.clear();
    pending_factors_.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(X(k), X0,
                                                                     gtsam::noiseModel::Gaussian::Covariance(cov));
    // The velocity prior is added with the first transition, whose visual
    // direction gives it a heading (see add_transition).
    gtsam::Vector6 bias_sigmas;
    bias_sigmas << Eigen::Vector3d::Constant(params_.initial_accel_bias_sigma),
        Eigen::Vector3d::Constant(params_.initial_gyro_bias_sigma);
    pending_factors_.emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(
        B(k), gtsam::imuBias::ConstantBias(), gtsam::noiseModel::Diagonal::Sigmas(bias_sigmas));
    pending_values_.insert(X(k), X0);
    pending_values_.insert(V(k), gtsam::Vector3(gtsam::Vector3::Zero()));
    pending_values_.insert(B(k), gtsam::imuBias::ConstantBias());
    smoother_ = make_smoother(params_.smoother, params_.lag_s, params_.max_iterations);
    latest_ = k;
    n_initializations_ += 1;
    logger().info(py::sprintf(
        "VIO initialized at frame %lld (t=%.2f s): gravity from %lld accelerometer samples, tilt %.2f deg, "
        "|f|-g = %.3f m/s^2, roll/pitch prior sigma %.2f deg. Scale is not observable until the motion "
        "excites it (turns, stops).",
        static_cast<long long>(k), time_s(k), static_cast<long long>(g.n_samples), g.tilt_deg, g.norm_residual,
        tilt_sigma / kDeg));
    return true;
}

const VioStepResult& VioEstimator::add_transition(std::int64_t i, const std::optional<Eigen::Matrix4d>& relative,
                                                  bool stationary) {
    const auto n_frames = static_cast<std::int64_t>(imu_->frame_times_ns().size());
    if (i != static_cast<std::int64_t>(history_.size())) {
        throw ValueError("VioEstimator transitions must be added in order (expected " +
                         std::to_string(history_.size()) + ", got " + std::to_string(i) + ")");
    }
    if (i + 1 >= n_frames) {
        throw IndexError("transition " + std::to_string(i) + " has no frame " + std::to_string(i + 1));
    }
    VioStepResult r;
    r.transition = i;
    if (!latest_ && !try_initialize(i)) {
        r.note = "waiting_for_imu";
        history_.push_back(r);
        return history_.back();
    }
    r.initialized = true;

    const auto& times = imu_->frame_times_ns();
    const std::int64_t t_i = times[static_cast<std::size_t>(i)];
    const std::int64_t t_j = times[static_cast<std::size_t>(i + 1)];
    const double dt = static_cast<double>(t_j - t_i) / 1e9;
    const ImuSamples segment = imu_->causal_segment(t_i, t_j, params_.max_gap_s, r.bridged_gap);
    const bool missing = segment.size() < 2;
    if (!missing) coast_start_ns_.reset();
    else if (!coast_start_ns_) coast_start_ns_ = t_i;
    if (coast_start_ns_ && static_cast<double>(t_j - *coast_start_ns_) / 1e9 > params_.max_coast_s) {
        reset("no inertial data for transition " + std::to_string(i));
        r.initialized = false;
        r.note = "imu_unavailable";
        history_.push_back(r);
        return history_.back();
    }

    const std::int64_t j = i + 1;
    const bool first = !pending_values_.empty();
    const gtsam::Values& current = first ? pending_values_ : smoother_->estimate();
    const gtsam::Pose3 X_i = current.at<gtsam::Pose3>(X(i));
    gtsam::Vector3 V_i = current.at<gtsam::Vector3>(V(i));
    const auto B_i = current.at<gtsam::imuBias::ConstantBias>(B(i));
    if (first) {
        // Near-flat velocity prior, centred on the nominal speed along the
        // first visual direction (camera forward if vision failed, zero if
        // the vehicle is standing still). It also seeds the optimizer away
        // from the direction factor's zero-translation singularity.
        Eigen::Vector3d heading = Eigen::Vector3d::UnitZ();
        if (relative && !stationary) {
            heading = relative->topRightCorner<3, 1>().normalized();
        }
        V_i = stationary ? Eigen::Vector3d::Zero()
                         : Eigen::Vector3d(X_i.rotation().matrix() * heading * params_.initial_speed_guess);
        pending_values_.update(V(i), V_i);
        pending_factors_.emplace_shared<gtsam::PriorFactor<gtsam::Vector3>>(
            V(i), V_i, gtsam::noiseModel::Isotropic::Sigma(3, params_.initial_velocity_sigma));
    }

    gtsam::NonlinearFactorGraph factors = first ? pending_factors_ : gtsam::NonlinearFactorGraph();
    gtsam::Values values = first ? pending_values_ : gtsam::Values();
    std::map<gtsam::Key, double> stamps;
    if (first) {
        stamps = {{X(i), time_s(i)}, {V(i), time_s(i)}, {B(i), time_s(i)}};
        pending_factors_ = gtsam::NonlinearFactorGraph();
        pending_values_.clear();
    }
    Eigen::Matrix3d relative_rotation = Eigen::Matrix3d::Identity();
    gtsam::Pose3 X_j;
    gtsam::Vector3 V_j;
    if (missing) {
        r.coasting = r.bridged_gap = true;
        r.note = "coasting";
        factors.emplace_shared<CoastFactor>(i, dt, params_.gap_noise_scale);
        gtsam::Vector6 sigmas;
        sigmas << Eigen::Vector3d::Constant(params_.noise.accel_bias_random_walk),
                  Eigen::Vector3d::Constant(params_.noise.gyro_bias_random_walk);
        sigmas *= std::sqrt(dt) * params_.gap_noise_scale;
        factors.emplace_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(
            B(i), B(j), gtsam::imuBias::ConstantBias(), gtsam::noiseModel::Diagonal::Sigmas(sigmas));
        X_j = gtsam::Pose3(X_i.rotation(), X_i.translation() + V_i * dt);
        V_j = V_i;
    } else {
        const auto pim = preintegrate(r.bridged_gap ? bridging_ : preintegration_, segment, B_i,
                                       params_.compensate_angular_acceleration);
        factors.emplace_shared<gtsam::CombinedImuFactor>(X(i), V(i), X(j), V(j), B(i), B(j), pim);
        relative_rotation = pim.deltaRij().matrix();
        const auto predicted = pim.predict(gtsam::NavState(X_i, V_i), B_i);
        X_j = predicted.pose();
        V_j = predicted.v();
    }
    const double predicted_speed = V_j.norm();
    const double predicted_distance = (X_j.translation() - X_i.translation()).norm();
    const double min_direction_cosine = std::cos(5 * params_.visual_direction_sigma_rad);
    const bool has_direction = predicted_distance >= 1e-3;
    bool reject_direction = false;
    if (stationary && params_.zero_velocity_updates) {
        // A vision-detected stop: zero velocity and no motion. Unlike the
        // direction factor this is well-defined at zero translation.
        r.zero_velocity = true;
        const auto zv = gtsam::noiseModel::Isotropic::Sigma(3, params_.zero_velocity_sigma);
        factors.emplace_shared<gtsam::PriorFactor<gtsam::Vector3>>(V(j), gtsam::Vector3::Zero(), zv);
        gtsam::Vector6 sigmas;
        sigmas << Eigen::Vector3d::Constant(params_.visual_rotation_sigma_rad),
            Eigen::Vector3d::Constant(params_.zero_velocity_sigma * dt);
        factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(i), X(j), gtsam::Pose3(),
                                                                  gtsam::noiseModel::Diagonal::Sigmas(sigmas));
        X_j = X_i;
        V_j = gtsam::Vector3::Zero();
    } else if (relative && !stationary) {
        r.visual_factor = true;
        // A coast has no acceleration measurement. A bad bearing can pull
        // speed towards zero before the post-fit consistency check sees it.
        // Apply the same angular test to the prediction and retain rotation.
        if (r.coasting && has_direction) {
            const Eigen::Vector3d predicted = X_i.rotation().unrotate(V_i).normalized();
            reject_direction = predicted.dot(relative->topRightCorner<3, 1>().normalized()) < min_direction_cosine;
        }
        const double direction_sigma = reject_direction ? std::numeric_limits<double>::infinity()
                                                        : params_.visual_direction_sigma_rad;
        factors.push_back(make_visual_factor(X(i), X(j), *relative, params_.visual_rotation_sigma_rad,
                                             direction_sigma, params_.visual_huber_k));
        if (!has_direction) {
            const Eigen::Vector3d t = relative->topRightCorner<3, 1>().normalized();
            X_j = X_i * gtsam::Pose3(gtsam::Rot3(Eigen::Matrix3d(relative->topLeftCorner<3, 3>())),
                                     gtsam::Point3(t * params_.initial_speed_guess * dt));
        }
    }
    values.insert(X(j), X_j);
    values.insert(V(j), V_j);
    values.insert(B(j), B_i);
    stamps[X(j)] = time_s(j);
    stamps[V(j)] = time_s(j);
    stamps[B(j)] = time_s(j);

    try {
        smoother_->update(factors, values, stamps);
    } catch (const std::exception& e) {
        reset(std::string("solver failure: ") + e.what());
        r.initialized = false;
        r.note = "solver_failure";
        history_.push_back(r);
        return history_.back();
    }
    latest_ = j;

    const gtsam::Values& est = smoother_->estimate();
    const gtsam::Point3 p_i = est.at<gtsam::Pose3>(X(i)).translation();
    const gtsam::Point3 p_j = est.at<gtsam::Pose3>(X(j)).translation();
    r.scale = (p_j - p_i).norm();
    const gtsam::Vector3 v = est.at<gtsam::Vector3>(V(j));
    r.speed = v.norm();
    const auto bias = est.at<gtsam::imuBias::ConstantBias>(B(j));
    r.accel_bias = bias.accelerometer();
    r.gyro_bias = bias.gyroscope();
    if (params_.compute_covariance) {
        try {
            const Eigen::Matrix3d cov = smoother_->marginal_covariance(V(j));
            const Eigen::Vector3d u = r.speed > 1e-6 ? Eigen::Vector3d(v / r.speed) : Eigen::Vector3d::UnitX();
            r.speed_sigma = std::sqrt(std::max(0.0, u.dot(cov * u)));
        } catch (const std::exception&) {
            r.note = "covariance_unavailable";
        }
    }

    // Store only geometry available at this frame for the excitation test.
    ExcitationTerm term;
    term.t_start_s = time_s(i);
    term.dt = dt;
    // Express the window in the newest camera frame using measured
    // rotations. Comparing world directions saved at different solver
    // linearizations mistakes gravity/heading revisions for real turns.
    for (auto& e : excitation_) {
        if (e.direction) e.direction = relative_rotation.transpose() * *e.direction;
    }
    if (r.visual_factor && !r.bridged_gap) {
        term.direction = relative_rotation.transpose() * relative->topRightCorner<3, 1>().normalized();
    }
    term.stop = r.zero_velocity;
    term.length = *r.scale;
    // Dead reckoning contains no fresh metric evidence.
    if (r.bridged_gap) excitation_.clear();
    else excitation_.push_back(term);
    const double horizon = time_s(j) - params_.observability_window_s;
    excitation_.erase(excitation_.begin(),
                      std::find_if(excitation_.begin(), excitation_.end(),
                                   [&](const ExcitationTerm& e) { return e.t_start_s >= horizon; }));
    const auto& pose_i = est.at<gtsam::Pose3>(X(i));
    const auto& pose_j = est.at<gtsam::Pose3>(X(j));
    r.excitation_sigma = excitation_relative_sigma(pose_j.rotation().unrotate(v));
    const double speed_ref = std::max(r.speed, 0.5);

    // Compare the newly optimized solution with the causal prediction.
    // Require agreement of speed and displacement, not merely a turn.
    const double tolerance = params_.max_relative_scale_sigma * std::max(predicted_speed, 0.5);
    const double innovation = std::abs(r.speed - predicted_speed);
    const double residual = std::abs(*r.scale - predicted_distance) / dt;
    r.consistent = std::isfinite(r.speed) && std::isfinite(*r.scale) &&
                   innovation <= tolerance && residual <= tolerance;
    if (r.visual_factor) {
        const auto fitted = pose_i.between(pose_j);
        const double cosine = fitted.translation().normalized().dot(relative->topRightCorner<3, 1>().normalized());
        const Eigen::Matrix3d visual = relative->topLeftCorner<3, 3>();
        const double angle = Eigen::AngleAxisd(visual.transpose() * fitted.rotation().matrix()).angle();
        r.consistent = r.consistent && !reject_direction && cosine >= min_direction_cosine &&
                       angle <= 5 * params_.visual_rotation_sigma_rad;
    }
    stable_updates_ = r.consistent && !r.bridged_gap && (r.visual_factor || r.zero_velocity)
                          ? stable_updates_ + 1 : 0;
    if (stable_updates_ >= 3) converged_ = true;
    r.converged = converged_;
    if (!r.converged) {
        r.note = "converging";
        r.scale.reset();
    } else if (!r.consistent) {
        r.note = "inconsistent";
    }
    r.observable = r.converged && r.consistent && !r.bridged_gap &&
                   (r.zero_velocity || r.visual_factor) &&
                   r.excitation_sigma <= params_.max_relative_scale_sigma &&
                   (!params_.compute_covariance || r.speed_sigma <= params_.max_relative_scale_sigma * speed_ref);
    history_.push_back(r);
    return history_.back();
}

double VioEstimator::excitation_relative_sigma(const Eigen::Vector3d& velocity) const {
    // A change in the initial velocity v_a changes each displacement by
    // dt_m times that change. Vision says the displacement is parallel to its
    // direction u_m: (I - u u^T)(v_a dt_m + c_m) = 0, an equation in v_a
    // whose information is (I - u u^T) dt^2 / sigma^2. A stop says
    // the current velocity is zero outright. On a straight road every u_m is the same and
    // the information has no component along the motion -- unobservable.
    if (excitation_.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    const double sa2 = params_.noise.accel_noise_density * params_.noise.accel_noise_density;
    const double sd = params_.visual_direction_sigma_rad;
    const double t_a = excitation_.front().t_start_s;
    // Noise alone spreads per-frame directions by ~sd, which reads as a
    // little "turning" information along the motion. Two defences: smooth
    // the common-frame directions over +-kHalfWidth frames (genuine heading
    // changes are smooth over a second, noise is not), and remove the
    // remaining expected bias (errors-in-variables): a noisy direction
    // u = u0 + d with per-axis variance s^2 has
    // E[I - u u^T] = (I - u0 u0^T)(1 - s^2) + 2 s^2 u0 u0^T.
    constexpr std::ptrdiff_t kHalfWidth = 5;
    const auto n_terms = static_cast<std::ptrdiff_t>(excitation_.size());
    // Reject apparent turns that are indistinguishable from direction noise.
    // A stop supplies independent speed information even on a straight road.
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    int directions = 0;
    bool stopped = false;
    for (const auto& e : excitation_) {
        stopped |= e.stop;
        if (e.direction) {
            mean += *e.direction;
            ++directions;
        }
    }
    if (!stopped && (directions < 2 || 2.0 * (1.0 - mean.norm() / directions) <= 9.0 * sd * sd)) {
        return std::numeric_limits<double>::infinity();
    }
    Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
    for (std::ptrdiff_t idx = 0; idx < n_terms; ++idx) {
        const ExcitationTerm& e = excitation_[static_cast<std::size_t>(idx)];
        const double elapsed = e.t_start_s - t_a;
        if (e.direction) {
            Eigen::Vector3d smoothed = Eigen::Vector3d::Zero();
            int count = 0;
            for (std::ptrdiff_t q = std::max<std::ptrdiff_t>(0, idx - kHalfWidth);
                 q <= std::min(n_terms - 1, idx + kHalfWidth); ++q) {
                const auto& d = excitation_[static_cast<std::size_t>(q)].direction;
                if (d) {
                    smoothed += *d;
                    ++count;
                }
            }
            const Eigen::Vector3d u = smoothed.normalized();
            const double s2 = sd * sd / static_cast<double>(count);
            const Eigen::Matrix3d P = Eigen::Matrix3d::Identity() - (1.0 + 2.0 * s2) * u * u.transpose();
            // Direction noise in metres, plus the inertial velocity random
            // walk accumulated since the window start, over this interval.
            // The length is floored at the nominal displacement: when scale
            // is unobservable the estimate can drift towards zero, and a
            // shrunken length would otherwise shrink the noise and fake
            // confidence -- the very failure this test exists to catch.
            const double length = std::max(e.length, params_.initial_speed_guess * e.dt);
            const double sigma2 = std::pow(sd * length, 2) +
                                  sa2 * std::max(elapsed, e.dt) * e.dt * e.dt;
            info += P * e.dt * e.dt / sigma2;
        }
        if (e.stop) {
            info += Eigen::Matrix3d::Identity() /
                    (params_.zero_velocity_sigma * params_.zero_velocity_sigma + sa2 * (elapsed + e.dt));
        }
    }
    const double speed = velocity.norm();
    Eigen::Vector3d u = speed > 1e-6 ? Eigen::Vector3d(velocity / speed) : Eigen::Vector3d::UnitX();
    if (speed <= 1e-6 && excitation_.back().direction) {
        u = *excitation_.back().direction;
    }
    // The correction can leave tiny negative eigenvalues: clamp, then invert.
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(0.5 * (info + info.transpose()));
    Eigen::Vector3d inv = Eigen::Vector3d::Zero();
    for (int k = 0; k < 3; ++k) {
        inv(k) = 1.0 / (std::max(eig.eigenvalues()(k), 0.0) + 1e-12);
    }
    const Eigen::Matrix3d cov = eig.eigenvectors() * inv.asDiagonal() * eig.eigenvectors().transpose();
    const double sigma = std::sqrt(std::max(0.0, u.dot(cov * u)));
    // Relative to the estimated speed, floored at 0.5 m/s so that a genuine
    // stop (speed ~0, sigma ~0 from the zero-velocity update) is not divided
    // by zero, while a speed that has collapsed while unobservable is not
    // flattered by a large floor.
    return sigma / std::max(speed, 0.5);
}

Json VioEstimator::summary() const {
    std::int64_t n_scale = 0;
    std::int64_t n_observable = 0;
    std::int64_t n_waiting = 0;
    std::int64_t n_zero_velocity = 0;
    std::int64_t n_bridged = 0;
    std::int64_t n_visual = 0;
    std::optional<std::int64_t> first_scale;
    std::optional<std::int64_t> first_observable;
    for (const auto& r : history_) {
        n_scale += r.scale ? 1 : 0;
        n_observable += r.observable ? 1 : 0;
        n_waiting += r.note == "waiting_for_imu" ? 1 : 0;
        n_zero_velocity += r.zero_velocity ? 1 : 0;
        n_bridged += r.bridged_gap ? 1 : 0;
        n_visual += r.visual_factor ? 1 : 0;
        if (r.scale && !first_scale) {
            first_scale = r.transition;
        }
        if (r.observable && !first_observable) {
            first_observable = r.transition;
        }
    }
    Json out = Json::object();
    out["n_transitions"] = static_cast<std::int64_t>(history_.size());
    out["n_with_scale"] = n_scale;
    out["n_observable"] = n_observable;
    out["n_waiting_for_imu"] = n_waiting;
    out["n_converging"] = std::count_if(history_.begin(), history_.end(),
                                         [](const auto& r) { return r.note == "converging"; });
    out["n_coasting"] = std::count_if(history_.begin(), history_.end(),
                                      [](const auto& r) { return r.coasting; });
    out["n_inconsistent"] = std::count_if(history_.begin(), history_.end(),
                                          [](const auto& r) { return r.initialized && !r.consistent; });
    out["n_zero_velocity_updates"] = n_zero_velocity;
    out["n_visual_factors"] = n_visual;
    out["n_bridged_gap_transitions"] = n_bridged;
    out["first_scale_transition"] = first_scale ? Json(*first_scale) : Json(nullptr);
    out["first_observable_transition"] = first_observable ? Json(*first_observable) : Json(nullptr);
    out["n_initializations"] = n_initializations_;
    out["n_resets"] = n_resets_;
    out["reset_reasons"] = reset_reasons_;
    out["gravity_alignment"] = gravity_ ? gravity_->to_dict() : Json(nullptr);
    if (!history_.empty() && history_.back().scale) {
        out["final_accel_bias"] = vec(history_.back().accel_bias, 5);
        out["final_gyro_bias"] = vec(history_.back().gyro_bias, 6);
    }
    out["smoother"] = params_.smoother;
    if (params_.smoother == "isam2") out["bootstrap_s"] = params_.lag_s;
    out["lag_s"] = params_.smoother == "fixed_lag" ? py::make_float(params_.lag_s) : Json(nullptr);
    out["smoother_iterations"] = smoother_ ? Json(smoother_->total_iterations()) : Json(nullptr);
    return out;
}

}  // namespace mvslam
