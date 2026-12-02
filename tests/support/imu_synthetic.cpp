#include "support/imu_synthetic.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <fstream>
#include <random>

#include "mvslam/compat/pyformat.hpp"
#include "mvslam/geometry/transforms.hpp"

namespace imu_synthetic {

namespace {

/// Polynomial time and whether the polynomial is active (moving).
std::pair<double, bool> poly_time(const Signal& s, double t) {
    if (!s.poly_start) {
        return {t, true};
    }
    return {std::max(t - *s.poly_start, 0.0), t > *s.poly_start};
}

}  // namespace

double Signal::value(double t) const {
    const auto [tau, active] = poly_time(*this, t);
    (void)active;
    double v = c0 + c1 * tau + c2 * tau * tau;
    for (const auto& w : waves) {
        v += w(0) * std::sin(w(1) * t + w(2));
    }
    return v;
}

double Signal::d1(double t) const {
    const auto [tau, active] = poly_time(*this, t);
    double v = active ? c1 + 2 * c2 * tau : 0.0;
    for (const auto& w : waves) {
        v += w(0) * w(1) * std::cos(w(1) * t + w(2));
    }
    return v;
}

double Signal::d2(double t) const {
    const auto [tau, active] = poly_time(*this, t);
    (void)tau;
    double v = active ? 2 * c2 : 0.0;
    for (const auto& w : waves) {
        v -= w(0) * w(1) * w(1) * std::sin(w(1) * t + w(2));
    }
    return v;
}

Eigen::Vector3d SmoothTrajectory::position(double t) const { return {x.value(t), y.value(t), z.value(t)}; }
Eigen::Vector3d SmoothTrajectory::velocity(double t) const { return {x.d1(t), y.d1(t), z.d1(t)}; }
Eigen::Vector3d SmoothTrajectory::acceleration(double t) const { return {x.d2(t), y.d2(t), z.d2(t)}; }

Eigen::Matrix3d SmoothTrajectory::rotation(double t) const {
    const double r = roll.value(t);
    const double p = pitch.value(t);
    const double h = yaw.value(t);
    Eigen::Matrix3d Rz;
    Rz << std::cos(h), -std::sin(h), 0, std::sin(h), std::cos(h), 0, 0, 0, 1;
    Eigen::Matrix3d Ry;
    Ry << std::cos(p), 0, std::sin(p), 0, 1, 0, -std::sin(p), 0, std::cos(p);
    Eigen::Matrix3d Rx;
    Rx << 1, 0, 0, 0, std::cos(r), -std::sin(r), 0, std::sin(r), std::cos(r);
    return Rz * Ry * Rx;
}

Eigen::Vector3d SmoothTrajectory::omega_body(double t) const {
    // Body rates of R = Rz(yaw) Ry(pitch) Rx(roll).
    const double r = roll.value(t);
    const double p = pitch.value(t);
    const double dr = roll.d1(t);
    const double dp = pitch.d1(t);
    const double dh = yaw.d1(t);
    return {dr - dh * std::sin(p), dp * std::cos(r) + dh * std::sin(r) * std::cos(p),
            -dp * std::sin(r) + dh * std::cos(r) * std::cos(p)};
}

Eigen::Matrix4d SmoothTrajectory::pose(double t) const { return mvslam::se3_from_rt(rotation(t), position(t)); }

SmoothTrajectory SmoothTrajectory::excited(double speed) {
    SmoothTrajectory s;
    // Weaving drive along +x with speed changes, turns and gentle bumps.
    s.x.c1 = speed;
    s.x.waves = {Eigen::Vector3d(2.5, 0.7, 0.0), Eigen::Vector3d(1.0, 1.3, 0.5)};
    s.y.waves = {Eigen::Vector3d(4.0, 0.5, 0.3), Eigen::Vector3d(1.2, 1.1, 1.0)};
    s.z.waves = {Eigen::Vector3d(0.3, 0.9, 0.2)};
    s.yaw.waves = {Eigen::Vector3d(0.4, 0.5, 0.0), Eigen::Vector3d(0.1, 1.2, 0.7)};
    s.pitch.waves = {Eigen::Vector3d(0.03, 0.8, 0.1)};
    s.roll.waves = {Eigen::Vector3d(0.02, 1.0, 0.4)};
    return s;
}

SmoothTrajectory SmoothTrajectory::constant_velocity(double speed) {
    SmoothTrajectory s;
    s.x.c1 = speed;
    return s;
}

SmoothTrajectory SmoothTrajectory::stationary(double roll, double pitch, double yaw) {
    SmoothTrajectory s;
    s.roll.c0 = roll;
    s.pitch.c0 = pitch;
    s.yaw.c0 = yaw;
    return s;
}

mvslam::ImuSamples generate_imu(const SmoothTrajectory& trajectory, double t0, double t1, double rate_hz,
                                double gravity, const ImuNoise& noise, std::int64_t t_offset_ns) {
    std::mt19937_64 rng(noise.seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    auto gaussian3 = [&]() { return Eigen::Vector3d(normal(rng), normal(rng), normal(rng)); };
    const double dt = 1.0 / rate_hz;
    const Eigen::Vector3d g_world(0.0, 0.0, -gravity);
    Eigen::Vector3d b_a = noise.accel_bias;
    Eigen::Vector3d b_g = noise.gyro_bias;
    mvslam::ImuSamples out;
    const auto n = static_cast<std::int64_t>(std::floor((t1 - t0) * rate_hz + 1e-9));
    for (std::int64_t k = 0; k <= n; ++k) {
        const double t = t0 + static_cast<double>(k) * dt;
        mvslam::ImuSample s;
        s.t_ns = t_offset_ns + static_cast<std::int64_t>(std::llround(t * 1e9));
        const Eigen::Matrix3d R = trajectory.rotation(t);
        s.accel = R.transpose() * (trajectory.acceleration(t) - g_world) + b_a;
        s.gyro = trajectory.omega_body(t) + b_g;
        if (noise.accel_density > 0) {
            s.accel += gaussian3() * noise.accel_density / std::sqrt(dt);
        }
        if (noise.gyro_density > 0) {
            s.gyro += gaussian3() * noise.gyro_density / std::sqrt(dt);
        }
        out.push_back(s);
        if (noise.accel_bias_walk > 0) {
            b_a += gaussian3() * noise.accel_bias_walk * std::sqrt(dt);
        }
        if (noise.gyro_bias_walk > 0) {
            b_g += gaussian3() * noise.gyro_bias_walk * std::sqrt(dt);
        }
    }
    return out;
}

Eigen::Matrix4d kitti_like_T_cam_imu() {
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    // Rows: camera axes in IMU coordinates.
    T.topLeftCorner<3, 3>() << 0, -1, 0,  //
        0, 0, -1,                         //
        1, 0, 0;
    T.topRightCorner<3, 1>() << -0.33, 0.75, -1.09;
    return T;
}

Eigen::Matrix4d camera_pose(const SmoothTrajectory& trajectory, double t, const Eigen::Matrix4d& T_cam_imu) {
    return trajectory.pose(t) * mvslam::invert_se3(T_cam_imu);
}

std::string format_kitti_timestamp(std::int64_t ns) {
    const std::int64_t ns_per_day = 86'400LL * 1'000'000'000LL;
    std::int64_t days = ns / ns_per_day;
    std::int64_t rem = ns % ns_per_day;
    if (rem < 0) {
        rem += ns_per_day;
        days -= 1;
    }
    // civil_from_days (Howard Hinnant).
    days += 719468;
    const std::int64_t era = (days >= 0 ? days : days - 146096) / 146097;
    const std::int64_t doe = days - era * 146097;
    const std::int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    std::int64_t y = yoe + era * 400;
    const std::int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const std::int64_t mp = (5 * doy + 2) / 153;
    const std::int64_t d = doy - (153 * mp + 2) / 5 + 1;
    const std::int64_t m = mp + (mp < 10 ? 3 : -9);
    y += m <= 2 ? 1 : 0;
    const std::int64_t secs = rem / 1'000'000'000LL;
    const std::int64_t frac = rem % 1'000'000'000LL;
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%04lld-%02lld-%02lld %02lld:%02lld:%02lld.%09lld",
                  static_cast<long long>(y), static_cast<long long>(m), static_cast<long long>(d),
                  static_cast<long long>(secs / 3600), static_cast<long long>((secs / 60) % 60),
                  static_cast<long long>(secs % 60), static_cast<long long>(frac));
    return buffer;
}

const char* const kImuToVelo20111003 =
    "calib_time: 25-May-2012 16:47:16\n"
    "R: 9.999976e-01 7.553071e-04 -2.035826e-03 -7.854027e-04 9.998898e-01 -1.482298e-02 2.024406e-03 "
    "1.482454e-02 9.998881e-01\n"
    "T: -8.086759e-01 3.195559e-01 -7.997231e-01\n";
const char* const kVeloToCam20111003 =
    "calib_time: 15-Mar-2012 11:45:23\n"
    "R: 7.967514e-03 -9.999679e-01 -8.462264e-04 -2.771053e-03 8.241710e-04 -9.999958e-01 9.999644e-01 "
    "7.969825e-03 -2.764397e-03\n"
    "T: -1.377769e-02 -5.542117e-02 -2.918589e-01\n"
    "delta_f: 0.000000e+00 0.000000e+00\n"
    "delta_c: 0.000000e+00 0.000000e+00\n";
const char* const kCamToCam20111003 =
    "calib_time: 09-Jan-2012 14:00:15\n"
    "corner_dist: 9.950000e-02\n"
    "S_rect_00: 1.241000e+03 3.760000e+02\n"
    "R_rect_00: 9.999454e-01 7.259129e-03 -7.519551e-03 -7.292213e-03 9.999638e-01 -4.381729e-03 "
    "7.487471e-03 4.436324e-03 9.999621e-01\n"
    "P_rect_00: 7.188560e+02 0.000000e+00 6.071928e+02 0.000000e+00 0.000000e+00 7.188560e+02 "
    "1.852157e+02 0.000000e+00 0.000000e+00 0.000000e+00 1.000000e+00 0.000000e+00\n";

void write_raw_drive(const std::filesystem::path& root, const std::string& date, const std::string& drive,
                     const std::vector<std::int64_t>& image_times_ns, const mvslam::ImuSamples& samples,
                     const std::string& filler) {
    namespace fs = std::filesystem;
    const fs::path date_dir = root / date;
    const std::string name = date + "_drive_" + drive;
    fs::create_directories(date_dir / (name + "_sync") / "image_00");
    fs::create_directories(date_dir / (name + "_extract") / "oxts" / "data");
    auto write = [](const fs::path& path, const std::string& text) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << text;
    };
    write(date_dir / "calib_imu_to_velo.txt", kImuToVelo20111003);
    write(date_dir / "calib_velo_to_cam.txt", kVeloToCam20111003);
    write(date_dir / "calib_cam_to_cam.txt", kCamToCam20111003);
    std::string stamps;
    for (const auto t : image_times_ns) {
        stamps += format_kitti_timestamp(t) + "\n";
    }
    write(date_dir / (name + "_sync") / "image_00" / "timestamps.txt", stamps);
    std::string oxts_stamps;
    for (std::size_t k = 0; k < samples.size(); ++k) {
        const auto& s = samples[k];
        oxts_stamps += format_kitti_timestamp(s.t_ns) + "\n";
        std::string record;
        for (int f = 0; f < mvslam::kOxtsFieldCount; ++f) {
            std::string value = filler;
            if (f >= mvslam::kOxtsAx && f < mvslam::kOxtsAx + 3) {
                value = mvslam::py::repr(s.accel(f - mvslam::kOxtsAx));
            } else if (f >= mvslam::kOxtsWx && f < mvslam::kOxtsWx + 3) {
                value = mvslam::py::repr(s.gyro(f - mvslam::kOxtsWx));
            }
            record += (f ? " " : "") + value;
        }
        char file[32];
        std::snprintf(file, sizeof(file), "%010zu.txt", k);
        write(date_dir / (name + "_extract") / "oxts" / "data" / file, record + "\n");
    }
    write(date_dir / (name + "_extract") / "oxts" / "timestamps.txt", oxts_stamps);
}

Eigen::Matrix4d kitti_20111003_T_cam_imu() {
    Eigen::Matrix4d T_velo_imu = Eigen::Matrix4d::Identity();
    T_velo_imu.topLeftCorner<3, 3>() << 9.999976e-01, 7.553071e-04, -2.035826e-03, -7.854027e-04, 9.998898e-01,
        -1.482298e-02, 2.024406e-03, 1.482454e-02, 9.998881e-01;
    T_velo_imu.topRightCorner<3, 1>() << -8.086759e-01, 3.195559e-01, -7.997231e-01;
    Eigen::Matrix4d T_cam_velo = Eigen::Matrix4d::Identity();
    T_cam_velo.topLeftCorner<3, 3>() << 7.967514e-03, -9.999679e-01, -8.462264e-04, -2.771053e-03, 8.241710e-04,
        -9.999958e-01, 9.999644e-01, 7.969825e-03, -2.764397e-03;
    T_cam_velo.topRightCorner<3, 1>() << -1.377769e-02, -5.542117e-02, -2.918589e-01;
    Eigen::Matrix4d R_rect = Eigen::Matrix4d::Identity();
    R_rect.topLeftCorner<3, 3>() << 9.999454e-01, 7.259129e-03, -7.519551e-03, -7.292213e-03, 9.999638e-01,
        -4.381729e-03, 7.487471e-03, 4.436324e-03, 9.999621e-01;
    return R_rect * T_cam_velo * T_velo_imu;
}

}  // namespace imu_synthetic
