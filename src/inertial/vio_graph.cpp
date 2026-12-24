#include "mvslam/inertial/vio_graph.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <gtsam/geometry/EssentialMatrix.h>
#include <gtsam/linear/GaussianBayesNet.h>
#include <gtsam/linear/GaussianFactorGraph.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/LinearContainerFactor.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/slam/EssentialMatrixConstraint.h>

#include "mvslam/config.hpp"
#include "mvslam/errors.hpp"

namespace mvslam {

ImuNoiseModel ImuNoiseModel::from_config(const ImuConfig& imu) {
    ImuNoiseModel n;
    n.accel_noise_density = imu.accel_noise_density;
    n.gyro_noise_density = imu.gyro_noise_density;
    n.accel_bias_random_walk = imu.accel_bias_random_walk;
    n.gyro_bias_random_walk = imu.gyro_bias_random_walk;
    n.integration_sigma = imu.integration_sigma;
    n.gravity = imu.gravity;
    return n;
}

ImuNoiseModel ImuNoiseModel::inflated(double factor) const {
    ImuNoiseModel n = *this;
    n.accel_noise_density *= factor;
    n.gyro_noise_density *= factor;
    n.integration_sigma *= factor;
    return n;
}

PreintegrationParamsPtr make_preintegration_params(const ImuNoiseModel& noise,
                                                   const std::optional<Eigen::Matrix4d>& T_body_imu) {
    auto p = gtsam::PreintegrationCombinedParams::MakeSharedU(noise.gravity);
    const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
    p->accelerometerCovariance = I * noise.accel_noise_density * noise.accel_noise_density;
    p->gyroscopeCovariance = I * noise.gyro_noise_density * noise.gyro_noise_density;
    p->integrationCovariance = I * noise.integration_sigma * noise.integration_sigma;
    p->biasAccCovariance = I * noise.accel_bias_random_walk * noise.accel_bias_random_walk;
    p->biasOmegaCovariance = I * noise.gyro_bias_random_walk * noise.gyro_bias_random_walk;
    // CombinedImuFactor already estimates bias and its random walk. GTSAM
    // adds this matrix per sample as extra white noise, including on gyro.
    p->biasAccOmegaInt.setZero();
    if (T_body_imu) {
        p->body_P_sensor = gtsam::Pose3(*T_body_imu);
    }
    return p;
}

gtsam::PreintegratedCombinedMeasurements preintegrate(const PreintegrationParamsPtr& params,
                                                      const ImuSamples& segment,
                                                      const gtsam::imuBias::ConstantBias& bias,
                                                      bool compensate_angular_acceleration) {
    gtsam::PreintegratedCombinedMeasurements pim(params, bias);
    // Lever arm in the sensor frame, r_s = R_sb * r_b, where r_b is the IMU
    // position in the body frame (body_P_sensor's translation).
    Eigen::Vector3d euler_term = Eigen::Vector3d::Zero();
    if (compensate_angular_acceleration && params->body_P_sensor && segment.size() >= 2) {
        const Eigen::Vector3d arm_sensor = params->body_P_sensor->rotation().matrix().transpose() *
                                           Eigen::Vector3d(params->body_P_sensor->translation());
        // GTSAM removes the centripetal term w x (w x r) but not the Euler
        // term dw/dt x r. Expressed in the sensor frame it is
        // (dw_s/dt) x r_s, with a constant gyro bias cancelling in dw/dt.
        // Differencing consecutive 100 Hz samples would inject ~1 m/s^2 of
        // noise per sample (gyro noise / dt * |r|), so one dw/dt is used per
        // frame interval, from 3-sample gyro means at both ends. Its velocity
        // effect, (w_end - w_start) x r_s, still telescopes across
        // consecutive intervals.
        const std::size_t m = std::min<std::size_t>(3, segment.size() / 2);
        Eigen::Vector3d w0 = Eigen::Vector3d::Zero();
        Eigen::Vector3d w1 = Eigen::Vector3d::Zero();
        double t0 = 0.0;
        double t1 = 0.0;
        for (std::size_t k = 0; k < m; ++k) {
            w0 += segment[k].gyro;
            t0 += static_cast<double>(segment[k].t_ns - segment.front().t_ns) / 1e9;
            w1 += segment[segment.size() - 1 - k].gyro;
            t1 += static_cast<double>(segment[segment.size() - 1 - k].t_ns - segment.front().t_ns) / 1e9;
        }
        const double span = (t1 - t0) / static_cast<double>(m);
        if (span > 0) {
            const Eigen::Vector3d omega_dot = (w1 - w0) / (static_cast<double>(m) * span);
            euler_term = omega_dot.cross(arm_sensor);
        }
    }
    for (std::size_t k = 1; k < segment.size(); ++k) {
        const double dt = static_cast<double>(segment[k].t_ns - segment[k - 1].t_ns) / 1e9;
        if (dt <= 0) {
            continue;
        }
        const Eigen::Vector3d acc = 0.5 * (segment[k].accel + segment[k - 1].accel) - euler_term;
        const Eigen::Vector3d omega = 0.5 * (segment[k].gyro + segment[k - 1].gyro);
        pim.integrateMeasurement(acc, omega, dt);
    }
    return pim;
}

namespace {

// GTSAM 4.2's EssentialMatrixConstraint differentiates the predicted
// essential matrix but omits the derivative of measured.localCoordinates.
// Unit3 can choose different tangent bases even for adjacent directions.
class VisualFactor final : public gtsam::EssentialMatrixConstraint {
public:
    using EssentialMatrixConstraint::EssentialMatrixConstraint;

    gtsam::NonlinearFactor::shared_ptr clone() const override {
        return boost::make_shared<VisualFactor>(*this);
    }

    gtsam::Vector evaluateError(const gtsam::Pose3& a, const gtsam::Pose3& b,
                                boost::optional<gtsam::Matrix&> ha = boost::none,
                                boost::optional<gtsam::Matrix&> hb = boost::none) const override {
        if (!ha && !hb) return EssentialMatrixConstraint::evaluateError(a, b);

        gtsam::Matrix6 da, db;
        const auto pose = a.between(b, da, db);
        gtsam::Matrix3 dr;
        gtsam::Vector5 residual;
        residual.head<3>() = measured().rotation().localCoordinates(pose.rotation(), boost::none, dr);
        const auto& direction = measured().direction();
        const gtsam::Unit3 predicted(pose.translation());
        residual.tail<2>() = direction.localCoordinates(predicted);

        // For measured m, predicted u and c=m.u, the direction residual
        // is B_m^T u f(c), f(c)=acos(c)/sqrt(1-c²). Differentiate in 3D
        // before projecting into the measurement's fixed tangent basis.
        const Eigen::Vector3d m = direction.unitVector(), u = predicted.unitVector();
        const double c = m.dot(u);
        const double sin2 = 1 - c * c;
        gtsam::Matrix56 jac = gtsam::Matrix56::Zero();
        jac.topLeftCorner<3, 3>() = dr;
        // At the antipode the log map has no unique direction of descent.
        if (c >= 0 || sin2 >= std::numeric_limits<double>::epsilon()) {
            const bool small = sin2 < std::numeric_limits<double>::epsilon();
            const double f = small ? 1.0 : std::acos(c) / std::sqrt(sin2);
            const double df = small ? -1.0 / 3 : (c * f - 1) / sin2;
            const Eigen::Matrix3d du = (Eigen::Matrix3d::Identity() - u * u.transpose()) *
                                        pose.rotation().matrix() / pose.translation().norm();
            jac.bottomRightCorner<2, 3>() = direction.basis().transpose() *
                (f * Eigen::Matrix3d::Identity() + df * u * m.transpose()) * du;
        }
        if (ha) *ha = jac * da;
        if (hb) *hb = jac * db;
        return residual;
    }
};

}  // namespace

gtsam::NonlinearFactor::shared_ptr make_visual_factor(gtsam::Key i, gtsam::Key j, const Eigen::Matrix4d& T_i_j,
                                                      double sigma_rotation_rad, double sigma_direction_rad,
                                                      double huber_k) {
    const Eigen::Vector3d t = T_i_j.topRightCorner<3, 1>();
    if (!(t.norm() > 0)) {
        throw ValueError("visual factor needs a non-zero translation direction");
    }
    const gtsam::EssentialMatrix E(gtsam::Rot3(Eigen::Matrix3d(T_i_j.topLeftCorner<3, 3>())),
                                   gtsam::Unit3(gtsam::Point3(t)));
    gtsam::Vector5 sigmas;
    sigmas << sigma_rotation_rad, sigma_rotation_rad, sigma_rotation_rad, sigma_direction_rad, sigma_direction_rad;
    gtsam::SharedNoiseModel model = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
    if (huber_k > 0) {
        model = gtsam::noiseModel::Robust::Create(gtsam::noiseModel::mEstimator::Huber::Create(huber_k), model);
    }
    return boost::make_shared<VisualFactor>(i, j, E, model);
}

// --------------------------------------------------------------------------- //
// FixedLagSmoother
// --------------------------------------------------------------------------- //

FixedLagSmoother::FixedLagSmoother(double lag_s, int max_iterations)
    : lag_s_(lag_s), max_iterations_(max_iterations) {
    if (!(lag_s > 0)) {
        throw ValueError("fixed-lag smoother needs a positive lag");
    }
}

void FixedLagSmoother::update(const gtsam::NonlinearFactorGraph& factors, const gtsam::Values& values,
                              const std::map<gtsam::Key, double>& times) {
    for (const auto& f : factors) {
        if (f) {
            graph_.push_back(f);
        }
    }
    values_.insert(values);
    for (const auto& [key, t] : times) {
        times_[key] = t;
    }

    gtsam::LevenbergMarquardtParams lm;
    lm.maxIterations = max_iterations_;
    gtsam::LevenbergMarquardtOptimizer optimizer(graph_, values_, lm);
    values_ = optimizer.optimize();
    total_iterations_ += static_cast<std::int64_t>(optimizer.iterations());

    double newest = -std::numeric_limits<double>::infinity();
    for (const auto& [key, t] : times_) {
        newest = std::max(newest, t);
    }
    gtsam::KeyVector departing;
    for (const auto& [key, t] : times_) {
        if (t < newest - lag_s_) {
            departing.push_back(key);
        }
    }
    if (!departing.empty()) {
        marginalize(departing);
    }
}

void FixedLagSmoother::marginalize(const gtsam::KeyVector& keys) {
    const gtsam::KeySet departing(keys.begin(), keys.end());
    gtsam::NonlinearFactorGraph involved;
    std::vector<std::size_t> involved_slots;
    for (std::size_t slot = 0; slot < graph_.size(); ++slot) {
        const auto& f = graph_[slot];
        if (!f) {
            continue;
        }
        const bool touches = std::any_of(f->keys().begin(), f->keys().end(),
                                         [&](gtsam::Key k) { return departing.count(k) > 0; });
        if (touches) {
            involved.push_back(f);
            involved_slots.push_back(slot);
        }
    }
    const auto linear = involved.linearize(values_);
    const auto [bayes_net, remaining] =
        linear->eliminatePartialSequential(gtsam::Ordering(keys), gtsam::EliminateQR);
    (void)bayes_net;

    gtsam::NonlinearFactorGraph kept;
    for (std::size_t slot = 0, next = 0; slot < graph_.size(); ++slot) {
        if (next < involved_slots.size() && involved_slots[next] == slot) {
            ++next;
            continue;
        }
        if (graph_[slot]) {
            kept.push_back(graph_[slot]);
        }
    }
    for (const auto& gf : *remaining) {
        if (!gf || gf->empty()) {
            continue;
        }
        gtsam::Values linearization_point;
        for (const gtsam::Key k : gf->keys()) {
            linearization_point.insert(k, values_.at(k));
        }
        kept.push_back(boost::make_shared<gtsam::LinearContainerFactor>(gf, linearization_point));
    }
    graph_ = kept;
    for (const gtsam::Key k : keys) {
        values_.erase(k);
        times_.erase(k);
    }
    n_marginalized_ += static_cast<std::int64_t>(keys.size());
}

Eigen::MatrixXd FixedLagSmoother::marginal_covariance(gtsam::Key key) const {
    const gtsam::Marginals marginals(graph_, values_);
    return marginals.marginalCovariance(key);
}

// --------------------------------------------------------------------------- //
// Isam2Smoother
// --------------------------------------------------------------------------- //

Isam2Smoother::Isam2Smoother(int extra_updates, double relinearize_threshold,
                             double bootstrap_s, int max_iterations)
    : bootstrap_s_(bootstrap_s), extra_updates_(extra_updates) {
    if (bootstrap_s > 0) {
        // Solve the weakly constrained startup prefix with damped LM.
        // Retain all factors until the handoff, including for strided frames.
        bootstrap_ = std::make_unique<FixedLagSmoother>(std::numeric_limits<double>::infinity(), max_iterations);
    }
    gtsam::ISAM2Params params;
    params.optimizationParams = gtsam::ISAM2DoglegParams();
    params.relinearizeThreshold = relinearize_threshold;
    params.relinearizeSkip = 1;
    params.factorization = gtsam::ISAM2Params::QR;
    isam_ = std::make_unique<gtsam::ISAM2>(params);
}

void Isam2Smoother::update(const gtsam::NonlinearFactorGraph& factors, const gtsam::Values& values,
                           const std::map<gtsam::Key, double>& times) {
    if (bootstrap_) {
        const auto by_time = [](const auto& a, const auto& b) { return a.second < b.second; };
        if (times.empty()) throw ValueError("iSAM2 bootstrap requires timestamps");
        const auto bounds = std::minmax_element(times.begin(), times.end(), by_time);
        if (!first_time_) first_time_ = bounds.first->second;
        bootstrap_->update(factors, values, times);
        estimate_ = bootstrap_->estimate();
        total_updates_ = bootstrap_->total_iterations();
        if (bounds.second->second - *first_time_ < bootstrap_s_) return;
        isam_->update(bootstrap_->graph(), estimate_);
        bootstrap_.reset();
    } else {
        isam_->update(factors, values);
    }
    total_updates_ += 1;
    for (int k = 0; k < extra_updates_; ++k) {
        isam_->update();
        total_updates_ += 1;
    }
    estimate_ = isam_->calculateEstimate();
}

Eigen::MatrixXd Isam2Smoother::marginal_covariance(gtsam::Key key) const {
    return bootstrap_ ? bootstrap_->marginal_covariance(key) : isam_->marginalCovariance(key);
}

std::unique_ptr<CausalSmoother> make_smoother(const std::string& kind, double lag_s, int max_iterations) {
    if (kind == "fixed_lag") {
        return std::make_unique<FixedLagSmoother>(lag_s, max_iterations);
    }
    if (kind == "isam2") {
        return std::make_unique<Isam2Smoother>(1, 0.01, lag_s, max_iterations);
    }
    throw ValueError("Unknown imu.smoother '" + kind + "'. Expected 'fixed_lag' or 'isam2'");
}

}  // namespace mvslam
