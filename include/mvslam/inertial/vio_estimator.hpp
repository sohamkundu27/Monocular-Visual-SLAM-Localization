// Causal visual-inertial estimator that supplies monocular scale.
//
// The front end hands over, one transition at a time and in frame order,
// what it measured from the images: a full relative rotation plus a
// unit-norm translation direction (or "stationary", or nothing). The
// estimator adds the inertial factor for that frame interval and the visual
// constraint, updates a causal smoother, and reports the scale of the
// transition as the norm of the *optimized* relative translation between the
// two newest camera poses:
//
//     s_i = || p(i+1) - p(i) ||     evaluated right after frame i+1 is added
//
// so s_i uses inertial and visual data up to frame i+1 only -- never later
// data, and never ground truth.
//
// Initialization and warm-up
// --------------------------
// The state is created at the first frame k whose preceding ``init_window_s``
// of inertial data is available and dense. Roll and pitch come from the mean
// accelerometer reading over that past window; the prior on them is
// loosened by the excess of |f| over g, which bounds the vehicle
// acceleration that may have tilted the estimate. Transitions before
// initialization get no scale ("waiting_for_imu"); the front end then
// treats them as failed rather than inventing a magnitude.
//
// Withhold scale until three consecutive consistent visual/inertial
// updates after each initialization. Short gaps preserve the state with
// inflated process noise. A converged scale may still be unobservable.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "mvslam/compat/pyjson.hpp"
#include "mvslam/inertial/alignment.hpp"
#include "mvslam/inertial/imu_data.hpp"
#include "mvslam/inertial/vio_graph.hpp"

namespace mvslam {

struct Config;

struct VioParams {
    ImuNoiseModel noise;
    double init_window_s = 0.5;
    double initial_velocity_sigma = 30.0;
    double initial_accel_bias_sigma = 0.01;
    double initial_gyro_bias_sigma = 1e-3;
    double initial_tilt_sigma_rad = 2.0 * M_PI / 180.0;
    double visual_rotation_sigma_rad = 0.1 * M_PI / 180.0;
    double visual_direction_sigma_rad = 1.0 * M_PI / 180.0;
    double visual_huber_k = 1.345;
    bool zero_velocity_updates = true;
    double zero_velocity_sigma = 0.01;
    std::string smoother = "isam2";
    double lag_s = 3.0;
    int max_iterations = 10;
    double max_gap_s = 0.05;
    double gap_noise_scale = 10.0;
    double max_coast_s = 2.0;
    double observability_window_s = 5.0;
    double max_relative_scale_sigma = 0.2;
    /// Nominal speed: odometry.constant_scale per nominal frame interval.
    /// Mean of the near-flat initial velocity prior (along the first visual
    /// direction) and starting point of the optimizer.
    double initial_speed_guess = 8.0;
    /// Compute the marginal covariance of the newest velocity each frame
    /// for diagnostics. Costs one factorization of the window.
    bool compute_covariance = true;
    /// Remove the lever-arm Euler term before preintegration (see
    /// inertial/vio_graph). Off only for ablations.
    bool compensate_angular_acceleration = true;

    static VioParams from_config(const Config& config, double nominal_frame_dt_s);
};

/// What the estimator concluded for one transition.
struct VioStepResult {
    std::int64_t transition = 0;
    std::optional<double> scale;
    double speed = std::numeric_limits<double>::quiet_NaN();
    /// Marginal speed sigma along the velocity direction (m/s) from the smoother.
    double speed_sigma = std::numeric_limits<double>::quiet_NaN();
    /// Relative speed sigma of the excitation test (see ImuConfig); the
    /// basis of ``observable``. Infinite when the window has no excitation.
    double excitation_sigma = std::numeric_limits<double>::infinity();
    bool initialized = false;
    bool consistent = false;
    bool converged = false;
    bool coasting = false;
    bool observable = false;
    bool zero_velocity = false;
    bool visual_factor = false;
    /// Either an interior gap with inflated noise, or a coast interval.
    bool bridged_gap = false;
    Eigen::Vector3d accel_bias = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
    Eigen::Vector3d gyro_bias = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
    std::string note;
};

class VioEstimator {
public:
    VioEstimator(std::shared_ptr<const ImuDataset> imu, VioParams params);

    /// Feed transition ``i`` (frame i -> i+1). Calls must come in order
    /// 0, 1, 2, ... . ``relative`` is the front end's T_i_{i+1} (unit
    /// translation) when two-view geometry succeeded; ``stationary`` marks a
    /// vision-detected stop.
    const VioStepResult& add_transition(std::int64_t i, const std::optional<Eigen::Matrix4d>& relative,
                                        bool stationary);

    const std::vector<VioStepResult>& history() const { return history_; }
    const std::optional<GravityAlignment>& gravity() const { return gravity_; }
    const VioParams& params() const { return params_; }
    /// Current camera pose estimate of frame k, if it is still in the window.
    std::optional<Eigen::Matrix4d> pose(std::int64_t k) const;

    /// Aggregate counters for metrics.json.
    Json summary() const;

private:
    /// One transition's contribution to the excitation test.
    struct ExcitationTerm {
        double t_start_s = 0.0;
        double dt = 0.0;
        std::optional<Eigen::Vector3d> direction;           ///< direction in newest camera frame
        bool stop = false;
        double length = 0.0;  ///< estimated displacement (m)
    };
    double excitation_relative_sigma(const Eigen::Vector3d& velocity) const;

    bool try_initialize(std::int64_t k);
    void reset(const std::string& reason);
    double time_s(std::int64_t k) const;

    std::shared_ptr<const ImuDataset> imu_;
    VioParams params_;
    PreintegrationParamsPtr preintegration_;
    PreintegrationParamsPtr bridging_;
    std::unique_ptr<CausalSmoother> smoother_;
    std::optional<std::int64_t> latest_;
    std::optional<std::int64_t> coast_start_ns_;
    int stable_updates_ = 0;
    bool converged_ = false;
    /// Priors and values of a freshly initialized state, committed together
    /// with its first transition (whose visual direction seeds the velocity
    /// guess).
    gtsam::NonlinearFactorGraph pending_factors_;
    gtsam::Values pending_values_;
    std::optional<GravityAlignment> gravity_;
    std::vector<VioStepResult> history_;
    std::vector<ExcitationTerm> excitation_;
    std::int64_t n_initializations_ = 0;
    std::int64_t n_resets_ = 0;
    std::vector<std::string> reset_reasons_;
};

}  // namespace mvslam
