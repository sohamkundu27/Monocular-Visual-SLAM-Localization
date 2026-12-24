// Building blocks of the visual-inertial factor graph (GTSAM 4.2.2).
//
// State per frame k (all in a gravity-aligned world frame, z up):
//
//     X(k)  Pose3   T_world_cam       -- the *camera* is the body frame
//     V(k)  Vector3 camera-origin velocity in the world frame
//     B(k)  imuBias::ConstantBias  accelerometer + gyro bias (IMU frame)
//
// Factors
// -------
// * CombinedImuFactor between consecutive frames. The IMU is not at the
//   camera, so the preintegration params carry ``body_P_sensor = T_cam_imu``
//   (the IMU pose in the camera frame). GTSAM then rotates the measurements
//   into the camera frame and removes the centripetal term w x (w x r) of
//   the lever arm; it does *not* remove the Euler term (dw/dt) x r, which
//   on a car (|r| = 1.4 m, |dw/dt| <~ 0.3 rad/s^2) is a few 0.1 m/s^2 for
//   short transients -- enough to bias the accelerometer-bias estimate by
//   the same amount and the scale by several percent on a synthetic weave.
//   preintegrate() therefore removes it from the accelerometer before
//   handing samples to GTSAM. The synthetic tests quantify both terms and
//   show that the opposite convention (sensor_P_body) is clearly wrong.
// * The front end's relative pose as a 5-DoF constraint: full rotation plus
//   unit translation direction, via gtsam::EssentialMatrixConstraint. Its
//   error is ``E_meas.localCoordinates(E(X_i^-1 X_j))`` where E(.) keeps the
//   rotation and *normalises* the translation, so it is invariant to the
//   translation magnitude -- exactly the information monocular vision has.
//   It is singular for a zero predicted translation, so stationary
//   transitions use a zero-velocity update instead (see VioEstimator).
// * Priors: the first pose (gauge: position and heading tight, roll/pitch
//   at the accelerometer-tilt uncertainty), a near-flat velocity prior and
//   bias priors from the datasheet.
//
// Metric scale is never measured directly. It enters only through the IMU:
// the accelerometer fixes changes of velocity in metres per second, while
// vision fixes the *direction* of every displacement. Scale is therefore
// observable only while the velocity direction changes (turns), at
// vision-detected stops (zero velocity), or through accelerations that are
// not parallel to the motion. Driving straight at constant speed it is
// not. The estimator checks excitation separately from marginal covariance.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include <Eigen/Core>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

#include "mvslam/inertial/imu_data.hpp"

namespace mvslam {

struct ImuConfig;

namespace vio_keys {
inline gtsam::Key X(std::int64_t k) { return gtsam::Symbol('x', static_cast<std::uint64_t>(k)); }
inline gtsam::Key V(std::int64_t k) { return gtsam::Symbol('v', static_cast<std::uint64_t>(k)); }
inline gtsam::Key B(std::int64_t k) { return gtsam::Symbol('b', static_cast<std::uint64_t>(k)); }
}  // namespace vio_keys

/// Continuous-time IMU noise model.
struct ImuNoiseModel {
    double accel_noise_density = 0.02;
    double gyro_noise_density = 1e-3;
    double accel_bias_random_walk = 1e-3;
    double gyro_bias_random_walk = 1e-5;
    double integration_sigma = 1e-4;
    double gravity = 9.81;

    static ImuNoiseModel from_config(const ImuConfig& imu);
    /// White-noise densities multiplied by ``factor`` (used to bridge
    /// dropouts); bias random walks unchanged.
    ImuNoiseModel inflated(double factor) const;
};

using PreintegrationParamsPtr = boost::shared_ptr<gtsam::PreintegrationCombinedParams>;

/// Navigation frame z up (``n_gravity = (0, 0, -g)``). With ``T_body_imu``
/// set, states are of that body (the camera) and measurements are of the
/// IMU at pose ``T_body_imu`` in the body frame.
PreintegrationParamsPtr make_preintegration_params(const ImuNoiseModel& noise,
                                                   const std::optional<Eigen::Matrix4d>& T_body_imu);

/// Preintegrate a segment (as returned by ImuDataset::segment) with the
/// midpoint rule: each sub-interval uses the mean of its two end samples.
/// With a lever arm in ``params->body_P_sensor`` and
/// ``compensate_angular_acceleration``, the Euler term that GTSAM leaves out
/// is removed from the accelerometer first (see the header comment).
gtsam::PreintegratedCombinedMeasurements preintegrate(const PreintegrationParamsPtr& params,
                                                      const ImuSamples& segment,
                                                      const gtsam::imuBias::ConstantBias& bias,
                                                      bool compensate_angular_acceleration = true);

/// Rotation + unit-direction factor between X(i) and X(j) from the front
/// end's ``T_i_j`` (translation normalised here). Sigmas in radians; a
/// Huber kernel at ``huber_k`` sigmas when ``huber_k > 0``.
gtsam::NonlinearFactor::shared_ptr make_visual_factor(gtsam::Key i, gtsam::Key j, const Eigen::Matrix4d& T_i_j,
                                                      double sigma_rotation_rad, double sigma_direction_rad,
                                                      double huber_k);

/// An incremental estimator that is fed factors in time order. Both
/// implementations are causal: the estimate after an update depends only on
/// what has been added so far.
class CausalSmoother {
public:
    virtual ~CausalSmoother() = default;
    /// Add factors and initial values for new variables (with their times).
    virtual void update(const gtsam::NonlinearFactorGraph& factors, const gtsam::Values& values,
                        const std::map<gtsam::Key, double>& times) = 0;
    virtual const gtsam::Values& estimate() const = 0;
    /// Marginal covariance of one variable (tangent space).
    virtual Eigen::MatrixXd marginal_covariance(gtsam::Key key) const = 0;
    /// Optimizer iterations (or relinearizing updates) run so far.
    virtual std::int64_t total_iterations() const = 0;
    virtual std::string name() const = 0;
};

/// Fixed-lag smoother: Levenberg-Marquardt over a sliding window, with
/// states older than the lag marginalized into a Gaussian prior.
///
/// Marginalization follows BatchFixedLagSmoother (gtsam_unstable, which is
/// not part of this build): every factor touching a departing variable is
/// linearized at the current estimate, the departing variables are
/// eliminated (QR), and the resulting factors on the remaining variables are
/// kept as LinearContainerFactors -- a prior with a fixed linearization
/// point. For a linear-Gaussian model the window solution then equals the
/// full batch solution exactly (tested).
///
/// Caveat, measured on synthetic data: when scale is unobservable (straight
/// line, constant speed) the window relinearizes the remaining states while
/// the marginal prior stays at its old point, which injects spurious
/// information along the unobservable direction (the classic first-estimate
/// Jacobian problem). The speed then wanders *and* its covariance shrinks.
/// Isam2Smoother keeps the full history and does not have this problem.
class FixedLagSmoother : public CausalSmoother {
public:
    explicit FixedLagSmoother(double lag_s, int max_iterations = 10);

    /// Optimize the window after adding, then marginalize variables older
    /// than ``newest - lag``.
    void update(const gtsam::NonlinearFactorGraph& factors, const gtsam::Values& values,
                const std::map<gtsam::Key, double>& times) override;

    const gtsam::Values& estimate() const override { return values_; }
    const gtsam::NonlinearFactorGraph& graph() const { return graph_; }
    Eigen::MatrixXd marginal_covariance(gtsam::Key key) const override;
    std::size_t window_size() const { return times_.size(); }
    std::int64_t n_marginalized() const { return n_marginalized_; }
    double lag_s() const { return lag_s_; }
    std::int64_t total_iterations() const override { return total_iterations_; }
    std::string name() const override { return "fixed_lag"; }

private:
    void marginalize(const gtsam::KeyVector& keys);

    double lag_s_;
    int max_iterations_;
    gtsam::NonlinearFactorGraph graph_;
    gtsam::Values values_;
    std::map<gtsam::Key, double> times_;
    std::int64_t n_marginalized_ = 0;
    std::int64_t total_iterations_ = 0;
};

/// Incremental Dogleg over the full history. Optional damped startup solves
/// the growing prefix at each frame before transferring the graph to iSAM2.
/// No published displacement is revised when later frames arrive.
class Isam2Smoother : public CausalSmoother {
public:
    explicit Isam2Smoother(int extra_updates = 1, double relinearize_threshold = 0.01,
                           double bootstrap_s = 0.0, int max_iterations = 10);

    void update(const gtsam::NonlinearFactorGraph& factors, const gtsam::Values& values,
                const std::map<gtsam::Key, double>& times) override;
    const gtsam::Values& estimate() const override { return estimate_; }
    Eigen::MatrixXd marginal_covariance(gtsam::Key key) const override;
    std::int64_t total_iterations() const override { return total_updates_; }
    std::string name() const override { return "isam2"; }

private:
    std::unique_ptr<gtsam::ISAM2> isam_;
    std::unique_ptr<FixedLagSmoother> bootstrap_;
    double bootstrap_s_;
    std::optional<double> first_time_;
    gtsam::Values estimate_;
    int extra_updates_;
    std::int64_t total_updates_ = 0;
};

/// "fixed_lag" or "isam2"; throws ValueError otherwise.
std::unique_ptr<CausalSmoother> make_smoother(const std::string& kind, double lag_s, int max_iterations);

}  // namespace mvslam
