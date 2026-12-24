#include "mvslam/odometry/scale.hpp"

#include <algorithm>
#include <cmath>

#include "mvslam/compat/numpy.hpp"
#include "mvslam/compat/pyformat.hpp"
#include "mvslam/config.hpp"
#include "mvslam/datasets/kitti.hpp"
#include "mvslam/errors.hpp"
#include "mvslam/inertial/vio_estimator.hpp"
#include "mvslam/utils/logging.hpp"

namespace mvslam {

namespace {

const Logger& logger() {
    static const Logger instance = get_logger("monocular_slam.odometry.scale");
    return instance;
}

class VioScale final : public ScaleEstimator {
public:
    VioScale(std::shared_ptr<const ImuDataset> imu, const VioParams& params)
        : imu_(std::move(imu)), estimator_(imu_, params) {}

    std::string name() const override { return "vio"; }
    std::optional<double> scale_for(std::int64_t i) const override {
        const auto& steps = estimator_.history();
        if (i < 0 || static_cast<std::size_t>(i) >= steps.size()) return std::nullopt;
        return steps[static_cast<std::size_t>(i)].scale;
    }

    ScaleResult add_transition(std::int64_t i, const std::optional<Eigen::Matrix4d>& relative,
                               bool stationary) override {
        const auto& step = estimator_.add_transition(i, relative, stationary);
        return {step.scale, step.observable, step.note, step.bridged_gap};
    }

    Json describe() const override {
        Json out = ScaleEstimator::describe();
        out["imu"] = imu_->describe();
        out["initial_speed_guess_m_s"] = estimator_.params().initial_speed_guess;
        out["vio"] = estimator_.summary();
        return out;
    }

private:
    std::shared_ptr<const ImuDataset> imu_;
    VioEstimator estimator_;
};

}  // namespace

Json ScaleEstimator::describe() const {
    Json out = Json::object();
    out["strategy"] = name();
    out["uses_ground_truth"] = uses_ground_truth();
    return out;
}

ConstantScale::ConstantScale(double value) : value_(value) {
    if (value <= 0) {
        throw ValueError("constant scale must be positive, got " + py::repr(value));
    }
}

Json ConstantScale::describe() const {
    Json out = ScaleEstimator::describe();
    out["value_m"] = py::make_float(value_);
    return out;
}

GroundTruthScale::GroundTruthScale(std::vector<double> scales, double min_scale, double max_scale)
    : scales_(std::move(scales)), min_scale_(min_scale), max_scale_(max_scale) {
    for (double s : scales_) {
        if (!std::isfinite(s)) {
            throw ValueError("Ground-truth scales contain non-finite values");
        }
    }
    const auto n_clipped = std::count_if(scales_.begin(), scales_.end(),
                                         [this](double s) { return s > max_scale_; });
    if (n_clipped) {
        logger().warning(py::sprintf("%ld ground-truth steps exceed max_scale=%.2f m and will be clipped",
                                     static_cast<long>(n_clipped), max_scale_));
    }
}

std::optional<double> GroundTruthScale::scale_for(std::int64_t transition_index) const {
    if (!(0 <= transition_index && transition_index < static_cast<std::int64_t>(scales_.size()))) {
        return std::nullopt;
    }
    const double value = scales_[static_cast<std::size_t>(transition_index)];
    if (value < min_scale_) {
        // The vehicle is effectively stationary; there is no motion to scale.
        return 0.0;
    }
    return std::min(std::max(value, min_scale_), max_scale_);
}

Json GroundTruthScale::describe() const {
    Json out = ScaleEstimator::describe();
    out["n_transitions"] = static_cast<std::int64_t>(scales_.size());
    out["median_step_m"] = scales_.empty() ? Json(nullptr) : py::make_float(np::median(scales_));
    return out;
}

std::unique_ptr<ScaleEstimator> build_scale_estimator(const Config& config,
                                                      const KittiOdometryDataset* dataset) {
    const auto source = config.odometry.normalized_scale_source();
    if (source == "vio") {
        if (!dataset || dataset->camera() != "image_0") {
            throw ValueError("vio requires the KITTI image_0 dataset for camera-0 extrinsics");
        }
        if (!std::isfinite(config.odometry.constant_scale) || config.odometry.constant_scale <= 0) {
            throw ValueError("vio needs a finite positive odometry.constant_scale for initialization");
        }
        const auto& c = config.imu;
        auto imu = std::make_shared<ImuDataset>(ImuDataset::load(
            resolve_raw_root(c.raw_root), dataset->sequence(), dataset->frame_ids(), c.time_offset_s, c.max_gap_s));
        // KITTI nominal camera cadence. Never estimate a prior from future frame times.
        return std::make_unique<VioScale>(imu, VioParams::from_config(config, 0.1));
    }
    if (source == "none") {
        return std::make_unique<UnitScale>();
    }
    if (source == "constant") {
        return std::make_unique<ConstantScale>(config.odometry.constant_scale);
    }
    if (source == "ground_truth") {
        std::optional<std::vector<double>> scales;
        if (dataset != nullptr) {
            scales = dataset->ground_truth_scales();
        }
        if (!scales) {
            logger().warning("scale_source='ground_truth' requested but sequence " +
                             config.dataset.sequence +
                             " has no ground truth; falling back to unit scale (evaluate with sim3 "
                             "alignment)");
            return std::make_unique<UnitScale>();
        }
        logger().info(
            "Scale strategy: ground truth (EVALUATION AID -- absolute scale is not recovered from "
            "the images; see README 'Monocular scale ambiguity')");
        return std::make_unique<GroundTruthScale>(std::move(*scales), config.odometry.min_scale,
                                                  config.odometry.max_scale);
    }
    throw ValueError("Unknown scale_source '" + config.odometry.scale_source +
                     "'. Expected one of: 'ground_truth', 'constant', 'none', 'vio'");
}

}  // namespace mvslam
