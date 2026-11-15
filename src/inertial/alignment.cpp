#include "mvslam/inertial/alignment.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <Eigen/Geometry>

#include "mvslam/compat/pyformat.hpp"
#include "mvslam/errors.hpp"
#include "mvslam/geometry/transforms.hpp"

namespace mvslam {

namespace {

Json vec_json(const Eigen::Vector3d& v, int digits) {
    Json out = Json::array();
    for (int k = 0; k < 3; ++k) {
        out.push_back(std::isfinite(v(k)) ? py::make_float(py::round(v(k), digits)) : Json(nullptr));
    }
    return out;
}

double pearson(const std::vector<double>& a, const std::vector<double>& b) {
    const auto n = static_cast<double>(a.size());
    if (a.size() < 2) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double ma = 0.0;
    double mb = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        ma += a[k];
        mb += b[k];
    }
    ma /= n;
    mb /= n;
    double sab = 0.0;
    double saa = 0.0;
    double sbb = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        sab += (a[k] - ma) * (b[k] - mb);
        saa += (a[k] - ma) * (a[k] - ma);
        sbb += (b[k] - mb) * (b[k] - mb);
    }
    return (saa > 0 && sbb > 0) ? sab / std::sqrt(saa * sbb) : std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

Json GravityAlignment::to_dict() const {
    Json out = Json::object();
    out["n_samples"] = n_samples;
    out["mean_specific_force"] = vec_json(mean_specific_force, 5);
    out["tilt_deg"] = py::make_float(py::round(tilt_deg, 4));
    out["norm_residual"] = py::make_float(py::round(norm_residual, 5));
    return out;
}

GravityAlignment estimate_gravity_alignment(const ImuSamples& samples, std::int64_t t_start_ns,
                                            double window_s, double gravity) {
    GravityAlignment out;
    const auto first = std::find_if(samples.begin(), samples.end(),
                                    [&](const ImuSample& s) { return s.t_ns >= t_start_ns; });
    if (first == samples.end()) {
        throw ValueError("No IMU samples in the gravity-alignment window");
    }
    const std::int64_t t0_ns = first->t_ns;
    const std::int64_t t1_ns = t0_ns + static_cast<std::int64_t>(std::llround(window_s * 1e9));
    out.window_start_ns = t0_ns;
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (auto it = first; it != samples.end(); ++it) {
        const ImuSample& s = *it;
        if (s.t_ns <= t1_ns) {
            sum += s.accel;
            out.n_samples += 1;
        }
    }
    if (out.n_samples == 0) {
        throw ValueError("No IMU samples in the gravity-alignment window");
    }
    out.mean_specific_force = sum / static_cast<double>(out.n_samples);
    const double norm = out.mean_specific_force.norm();
    if (norm < 0.5 * gravity) {
        throw ValueError(py::sprintf("Mean specific force %.3f m/s^2 is too small for gravity alignment", norm));
    }
    out.norm_residual = norm - gravity;
    const Eigen::Vector3d up = out.mean_specific_force / norm;
    // World axes expressed in the IMU frame: z = up, x = IMU x projected onto
    // the horizontal plane (zero heading), y completes a right-handed frame.
    Eigen::Vector3d x = Eigen::Vector3d::UnitX() - up * up.x();
    if (x.norm() < 1e-6) {
        x = Eigen::Vector3d::UnitY() - up * up.y();
    }
    x.normalize();
    const Eigen::Vector3d y = up.cross(x);
    Eigen::Matrix3d R_imu_world;
    R_imu_world.col(0) = x;
    R_imu_world.col(1) = y;
    R_imu_world.col(2) = up;
    out.R_world_imu = R_imu_world.transpose();
    out.tilt_deg = std::acos(std::clamp(up.z(), -1.0, 1.0)) * 180.0 / M_PI;
    return out;
}

Eigen::Matrix3d integrate_gyro(const ImuSamples& segment, const Eigen::Vector3d& gyro_bias) {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    for (std::size_t k = 1; k < segment.size(); ++k) {
        const double dt = static_cast<double>(segment[k].t_ns - segment[k - 1].t_ns) / 1e9;
        const Eigen::Vector3d w = 0.5 * (segment[k].gyro + segment[k - 1].gyro) - gyro_bias;
        R = R * so3_exp(w * dt);
    }
    return project_to_so3(R);
}

Json RotationRateComparison::to_dict() const {
    Json out = Json::object();
    out["offset_s"] = py::make_float(py::round(offset_s, 5));
    out["n_pairs"] = n_pairs;
    out["correlation_cam_xyz"] = vec_json(correlation, 4);
    out["rms_difference_rad_s"] = py::make_float(py::round(rms_difference, 6));
    out["mean_difference_rad_s"] = vec_json(mean_difference, 6);
    out["visual_rms_rad_s"] = vec_json(visual_rms, 6);
    return out;
}

Json TimeOffsetScan::to_dict() const {
    Json out = Json::object();
    out["best_offset_s"] = py::make_float(py::round(best_offset_s, 5));
    out["at_zero"] = at_zero.to_dict();
    out["at_best"] = at_best.to_dict();
    Json curve = Json::array();
    for (const auto& c : scan) {
        curve.push_back(Json::array({py::make_float(py::round(c.offset_s, 5)),
                                     py::make_float(py::round(c.rms_difference, 6))}));
    }
    out["rms_vs_offset"] = curve;
    return out;
}

RotationRateComparison compare_gyro_with_visual(
    const ImuDataset& imu, const std::vector<std::optional<Eigen::Matrix3d>>& visual_rotations,
    double offset_s) {
    const auto& times = imu.frame_times_ns();
    const Eigen::Matrix3d R_cam_imu = imu.T_cam_imu().topLeftCorner<3, 3>();
    const auto offset_ns = static_cast<std::int64_t>(std::llround(offset_s * 1e9));
    std::array<std::vector<double>, 3> gyro_rates;
    std::array<std::vector<double>, 3> visual_rates;
    RotationRateComparison out;
    out.offset_s = offset_s;
    const std::size_t n = std::min(visual_rotations.size(), times.size() > 0 ? times.size() - 1 : 0);
    for (std::size_t i = 0; i < n; ++i) {
        if (!visual_rotations[i]) {
            continue;
        }
        const std::int64_t t0 = times[i] + offset_ns;
        const std::int64_t t1 = times[i + 1] + offset_ns;
        const ImuSamples seg = imu.segment(t0, t1);
        if (seg.size() < 2) {
            continue;
        }
        const double dt = static_cast<double>(times[i + 1] - times[i]) / 1e9;
        const Eigen::Matrix3d R_imu = integrate_gyro(seg);
        const Eigen::Vector3d w_gyro = so3_log(R_cam_imu * R_imu * R_cam_imu.transpose()) / dt;
        const Eigen::Vector3d w_vis = so3_log(*visual_rotations[i]) / dt;
        for (int a = 0; a < 3; ++a) {
            gyro_rates[static_cast<std::size_t>(a)].push_back(w_gyro(a));
            visual_rates[static_cast<std::size_t>(a)].push_back(w_vis(a));
        }
    }
    out.n_pairs = static_cast<std::int64_t>(gyro_rates[0].size());
    double sq = 0.0;
    for (int a = 0; a < 3; ++a) {
        const auto& g = gyro_rates[static_cast<std::size_t>(a)];
        const auto& v = visual_rates[static_cast<std::size_t>(a)];
        out.correlation(a) = pearson(g, v);
        double mean = 0.0;
        double vis_sq = 0.0;
        for (std::size_t k = 0; k < g.size(); ++k) {
            mean += g[k] - v[k];
            sq += (g[k] - v[k]) * (g[k] - v[k]);
            vis_sq += v[k] * v[k];
        }
        out.mean_difference(a) = g.empty() ? 0.0 : mean / static_cast<double>(g.size());
        out.visual_rms(a) = g.empty() ? 0.0 : std::sqrt(vis_sq / static_cast<double>(g.size()));
    }
    out.rms_difference = out.n_pairs ? std::sqrt(sq / (3.0 * static_cast<double>(out.n_pairs)))
                                     : std::numeric_limits<double>::quiet_NaN();
    return out;
}

TimeOffsetScan scan_time_offset(const ImuDataset& imu,
                                const std::vector<std::optional<Eigen::Matrix3d>>& visual_rotations,
                                double max_offset_s, double step_s) {
    TimeOffsetScan out;
    const auto steps = static_cast<int>(std::llround(max_offset_s / step_s));
    std::size_t best = 0;
    for (int k = -steps; k <= steps; ++k) {
        out.scan.push_back(compare_gyro_with_visual(imu, visual_rotations, k * step_s));
        if (out.scan.back().rms_difference < out.scan[best].rms_difference) {
            best = out.scan.size() - 1;
        }
        if (k == 0) {
            out.at_zero = out.scan.back();
        }
    }
    double offset = out.scan[best].offset_s;
    if (best > 0 && best + 1 < out.scan.size()) {
        // Parabola through the best grid point and its neighbours.
        const double a = out.scan[best - 1].rms_difference;
        const double b = out.scan[best].rms_difference;
        const double c = out.scan[best + 1].rms_difference;
        const double denom = a - 2 * b + c;
        if (denom > 0) {
            offset += 0.5 * step_s * (a - c) / denom;
        }
    }
    out.best_offset_s = offset;
    out.at_best = compare_gyro_with_visual(imu, visual_rotations, offset);
    return out;
}

}  // namespace mvslam
