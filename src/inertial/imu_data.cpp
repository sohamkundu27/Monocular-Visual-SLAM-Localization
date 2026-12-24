#include "mvslam/inertial/imu_data.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>

#include "mvslam/compat/numpy.hpp"
#include "mvslam/compat/pyformat.hpp"
#include "mvslam/errors.hpp"
#include "mvslam/utils/logging.hpp"

namespace mvslam {

namespace {

const Logger& logger() {
    static const Logger instance = get_logger("monocular_slam.inertial.imu_data");
    return instance;
}

constexpr std::int64_t kNsPerSecond = 1'000'000'000;

/// Days since 1970-01-01 for a proleptic Gregorian date (Howard Hinnant's
/// days_from_civil), so the parse is independent of the process time zone.
std::int64_t days_from_civil(std::int64_t y, std::int64_t m, std::int64_t d) {
    y -= m <= 2 ? 1 : 0;
    const std::int64_t era = (y >= 0 ? y : y - 399) / 400;
    const std::int64_t yoe = y - era * 400;
    const std::int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const std::int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

/// Parse exactly ``width`` decimal digits at ``pos``.
std::int64_t digits(const std::string& s, std::size_t pos, std::size_t width, const std::string& text) {
    if (pos + width > s.size()) {
        throw ValueError("Malformed KITTI timestamp: " + py::repr_str(text));
    }
    std::int64_t value = 0;
    for (std::size_t k = pos; k < pos + width; ++k) {
        if (!std::isdigit(static_cast<unsigned char>(s[k]))) {
            throw ValueError("Malformed KITTI timestamp: " + py::repr_str(text));
        }
        value = value * 10 + (s[k] - '0');
    }
    return value;
}

std::string strip(const std::string& s) {
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return "";
    }
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

/// ``key: v1 v2 ...`` lines of a KITTI raw calib file.
std::vector<double> calib_values(const std::filesystem::path& path, const std::string& key,
                                 std::size_t expected) {
    std::ifstream in(path);
    if (!in) {
        throw DatasetError("Calibration file not found: " + path.string());
    }
    std::string line;
    while (std::getline(in, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos || strip(line.substr(0, colon)) != key) {
            continue;
        }
        std::istringstream fields(line.substr(colon + 1));
        std::vector<double> values;
        std::string token;
        while (fields >> token) {
            const std::optional<double> v = py::parse_float(token);
            if (!v || !std::isfinite(*v)) {
                throw CalibrationError("Non-numeric value " + py::repr_str(token) + " for '" + key +
                                       "' in " + path.string());
            }
            values.push_back(*v);
        }
        if (values.size() != expected) {
            throw CalibrationError("'" + key + "' in " + path.string() + " has " +
                                   std::to_string(values.size()) + " values, expected " +
                                   std::to_string(expected));
        }
        return values;
    }
    throw CalibrationError("Key '" + key + "' not found in " + path.string());
}

/// ``R:`` (row-major 3x3) and ``T:`` of a rigid-transform calib file.
Eigen::Matrix4d rigid_from_calib(const std::filesystem::path& path) {
    const std::vector<double> R = calib_values(path, "R", 9);
    const std::vector<double> T = calib_values(path, "T", 3);
    Eigen::Matrix4d out = Eigen::Matrix4d::Identity();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out(r, c) = R[static_cast<std::size_t>(3 * r + c)];
        }
        out(r, 3) = T[static_cast<std::size_t>(r)];
    }
    return out;
}

}  // namespace

// --------------------------------------------------------------------------- //
// Parsing
// --------------------------------------------------------------------------- //

std::int64_t parse_kitti_timestamp_ns(const std::string& text) {
    const std::string s = strip(text);
    // YYYY-MM-DD hh:mm:ss[.f...]
    if (s.size() < 19 || s[4] != '-' || s[7] != '-' || s[10] != ' ' || s[13] != ':' || s[16] != ':') {
        throw ValueError("Malformed KITTI timestamp: " + py::repr_str(text));
    }
    const std::int64_t year = digits(s, 0, 4, text);
    const std::int64_t month = digits(s, 5, 2, text);
    const std::int64_t day = digits(s, 8, 2, text);
    const std::int64_t hour = digits(s, 11, 2, text);
    const std::int64_t minute = digits(s, 14, 2, text);
    const std::int64_t second = digits(s, 17, 2, text);
    if (month < 1 || month > 12 || day < 1 || day > 31 || hour > 23 || minute > 59 || second > 60) {
        throw ValueError("Out-of-range KITTI timestamp: " + py::repr_str(text));
    }
    std::int64_t fraction_ns = 0;
    if (s.size() > 19) {
        if (s[19] != '.' || s.size() == 20 || s.size() > 29) {
            throw ValueError("Malformed KITTI timestamp: " + py::repr_str(text));
        }
        const std::size_t width = s.size() - 20;
        fraction_ns = digits(s, 20, width, text);
        for (std::size_t k = width; k < 9; ++k) {
            fraction_ns *= 10;
        }
    }
    const std::int64_t days = days_from_civil(year, month, day);
    return ((days * 24 + hour) * 60 + minute) * 60 * kNsPerSecond + second * kNsPerSecond + fraction_ns;
}

std::vector<std::int64_t> load_kitti_timestamps(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw DatasetError("Timestamp file not found: " + path.string());
    }
    std::vector<std::int64_t> out;
    std::string line;
    while (std::getline(in, line)) {
        if (strip(line).empty()) {
            continue;
        }
        out.push_back(parse_kitti_timestamp_ns(line));
    }
    return out;
}

ImuSample parse_oxts_record(const std::string& line, std::int64_t t_ns) {
    std::istringstream fields(line);
    std::vector<std::string> tokens;
    std::string token;
    while (fields >> token) {
        tokens.push_back(token);
    }
    if (static_cast<int>(tokens.size()) != kOxtsFieldCount) {
        throw ValueError("OXTS record has " + std::to_string(tokens.size()) + " fields, expected " +
                         std::to_string(kOxtsFieldCount));
    }
    auto channel = [&](int column) {
        const std::optional<double> v = py::parse_float(tokens[static_cast<std::size_t>(column)]);
        if (!v || !std::isfinite(*v)) {
            throw ValueError("OXTS inertial field " + std::to_string(column) + " is not a finite number: " +
                             py::repr_str(tokens[static_cast<std::size_t>(column)]));
        }
        return *v;
    };
    ImuSample sample;
    sample.t_ns = t_ns;
    // Only these six fields are ever converted. Fields 0-10 (position,
    // attitude, velocities), 14-16 and 20-22 (the earth-levelled f/l/u
    // variants, which are computed with the fused roll/pitch) and 23-29
    // (accuracy and status) are not touched.
    sample.accel = Eigen::Vector3d(channel(kOxtsAx), channel(kOxtsAx + 1), channel(kOxtsAx + 2));
    sample.gyro = Eigen::Vector3d(channel(kOxtsWx), channel(kOxtsWx + 1), channel(kOxtsWx + 2));
    return sample;
}

// --------------------------------------------------------------------------- //
// Stream cleaning
// --------------------------------------------------------------------------- //

Json ImuStreamReport::to_dict() const {
    Json out = Json::object();
    out["n_raw"] = n_raw;
    out["n_kept"] = n_kept;
    out["n_out_of_order_dropped"] = n_out_of_order;
    out["n_gaps"] = n_gaps;
    out["max_gap_s"] = py::make_float(py::round(max_gap_s, 4));
    out["total_gap_s"] = py::make_float(py::round(total_gap_s, 4));
    out["median_dt_s"] = py::make_float(py::round(median_dt_s, 6));
    return out;
}

ImuSamples clean_imu_stream(const ImuSamples& raw, double gap_threshold_s, ImuStreamReport* report) {
    ImuStreamReport r;
    r.n_raw = static_cast<std::int64_t>(raw.size());
    std::vector<bool> keep(raw.size(), false);
    // A stamp <= a frame cutoff can only be removed by another stamp
    // <= that cutoff. Filtering therefore commutes with a timestamp cutoff.
    std::int64_t suffix_min = std::numeric_limits<std::int64_t>::max();
    for (std::size_t k = raw.size(); k-- > 0;) {
        if (raw[k].t_ns < suffix_min) {
            keep[k] = true;
            suffix_min = raw[k].t_ns;
        }
    }
    ImuSamples out;
    out.reserve(raw.size());
    for (std::size_t k = 0; k < raw.size(); ++k) {
        if (keep[k]) {
            out.push_back(raw[k]);
        }
    }
    r.n_kept = static_cast<std::int64_t>(out.size());
    r.n_out_of_order = r.n_raw - r.n_kept;
    std::vector<double> dts;
    dts.reserve(out.size());
    for (std::size_t k = 1; k < out.size(); ++k) {
        const double dt = static_cast<double>(out[k].t_ns - out[k - 1].t_ns) / 1e9;
        dts.push_back(dt);
        if (dt > gap_threshold_s) {
            r.n_gaps += 1;
            r.total_gap_s += dt;
            r.max_gap_s = std::max(r.max_gap_s, dt);
        }
    }
    r.median_dt_s = dts.empty() ? 0.0 : np::median(dts);
    if (report != nullptr) {
        *report = r;
    }
    return out;
}

// --------------------------------------------------------------------------- //
// Calibration and drive mapping
// --------------------------------------------------------------------------- //

Eigen::Matrix4d KittiRawCalibration::T_cam_imu() const { return R_rect_00 * T_cam0_velo * T_velo_imu; }

KittiRawCalibration KittiRawCalibration::from_directory(const std::filesystem::path& date_dir) {
    KittiRawCalibration calib;
    calib.T_velo_imu = rigid_from_calib(date_dir / "calib_imu_to_velo.txt");
    calib.T_cam0_velo = rigid_from_calib(date_dir / "calib_velo_to_cam.txt");
    const std::vector<double> R = calib_values(date_dir / "calib_cam_to_cam.txt", "R_rect_00", 9);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            calib.R_rect_00(r, c) = R[static_cast<std::size_t>(3 * r + c)];
        }
    }
    return calib;
}

std::string RawDriveMapping::drive_name() const { return date + "_drive_" + drive; }

const std::vector<RawDriveMapping>& kitti_odometry_raw_mapping() {
    // devkit_odometry/readme.txt, "Mapping between KITTI raw data and KITTI
    // odometry". Frame counts match the odometry sequences (00: 4541,
    // 01: 1101, 05: 2761, ...). Note that 2011_09_26_drive_0067 (sequence 03)
    // is not part of the public raw release.
    static const std::vector<RawDriveMapping> table = {
        {"00", "2011_10_03", "0027", 0, 4540}, {"01", "2011_10_03", "0042", 0, 1100},
        {"02", "2011_10_03", "0034", 0, 4660}, {"03", "2011_09_26", "0067", 0, 800},
        {"04", "2011_09_30", "0016", 0, 270},  {"05", "2011_09_30", "0018", 0, 2760},
        {"06", "2011_09_30", "0020", 0, 1100}, {"07", "2011_09_30", "0027", 0, 1100},
        {"08", "2011_09_30", "0028", 1100, 5170}, {"09", "2011_09_30", "0033", 0, 1590},
        {"10", "2011_09_30", "0034", 0, 1200},
    };
    return table;
}

std::optional<RawDriveMapping> raw_mapping_for(const std::string& sequence) {
    for (const auto& row : kitti_odometry_raw_mapping()) {
        if (row.sequence == sequence) {
            return row;
        }
    }
    return std::nullopt;
}

std::vector<std::filesystem::path> RawDrivePaths::missing() const {
    std::vector<std::filesystem::path> out;
    for (const auto* p : {&image_timestamps, &oxts_timestamps, &oxts_data_dir, &calib_imu_to_velo,
                          &calib_velo_to_cam, &calib_cam_to_cam}) {
        if (!std::filesystem::exists(*p)) {
            out.push_back(*p);
        }
    }
    return out;
}

RawDrivePaths raw_drive_paths(const std::filesystem::path& raw_root, const RawDriveMapping& mapping) {
    RawDrivePaths p;
    p.date_dir = raw_root / mapping.date;
    const std::string name = mapping.drive_name();
    p.image_timestamps = p.date_dir / (name + "_sync") / "image_00" / "timestamps.txt";
    p.oxts_timestamps = p.date_dir / (name + "_extract") / "oxts" / "timestamps.txt";
    p.oxts_data_dir = p.date_dir / (name + "_extract") / "oxts" / "data";
    p.calib_imu_to_velo = p.date_dir / "calib_imu_to_velo.txt";
    p.calib_velo_to_cam = p.date_dir / "calib_velo_to_cam.txt";
    p.calib_cam_to_cam = p.date_dir / "calib_cam_to_cam.txt";
    return p;
}

std::filesystem::path resolve_raw_root(const std::string& configured) {
    if (!configured.empty()) {
        return configured;
    }
    if (const char* env = std::getenv("MVSLAM_KITTI_RAW"); env != nullptr && *env != '\0') {
        return env;
    }
    return "/home/soham/datasets/kitti/raw";
}

// --------------------------------------------------------------------------- //
// ImuDataset
// --------------------------------------------------------------------------- //

ImuSample interpolate_sample(const ImuSample& a, const ImuSample& b, std::int64_t t_ns) {
    ImuSample out;
    out.t_ns = t_ns;
    if (b.t_ns == a.t_ns) {
        out.accel = a.accel;
        out.gyro = a.gyro;
        return out;
    }
    const double w = static_cast<double>(t_ns - a.t_ns) / static_cast<double>(b.t_ns - a.t_ns);
    out.accel = (1.0 - w) * a.accel + w * b.accel;
    out.gyro = (1.0 - w) * a.gyro + w * b.gyro;
    return out;
}

ImuDataset::ImuDataset(ImuSamples samples, std::vector<std::int64_t> frame_times_ns,
                       const Eigen::Matrix4d& T_cam_imu, double gap_threshold_s, ImuStreamReport report)
    : samples_(std::move(samples)),
      frame_times_ns_(std::move(frame_times_ns)),
      T_cam_imu_(T_cam_imu),
      gap_threshold_s_(gap_threshold_s),
      report_(report) {
    for (std::size_t k = 1; k < samples_.size(); ++k) {
        if (samples_[k].t_ns <= samples_[k - 1].t_ns) {
            throw ValueError("IMU samples must be strictly increasing in time (clean_imu_stream)");
        }
    }
    if (report_.n_raw == 0) {
        report_.n_raw = report_.n_kept = static_cast<std::int64_t>(samples_.size());
    }
}

ImuDataset ImuDataset::load(const std::filesystem::path& raw_root, const std::string& sequence,
                            const std::vector<std::int64_t>& frame_ids, double time_offset_s,
                            double gap_threshold_s) {
    const std::optional<RawDriveMapping> mapping = raw_mapping_for(sequence);
    if (!mapping) {
        throw DatasetError("No KITTI raw drive is mapped to odometry sequence " + sequence +
                           " (only 00-10 have raw counterparts)");
    }
    const RawDrivePaths paths = raw_drive_paths(raw_root, *mapping);
    const auto missing = paths.missing();
    if (!missing.empty()) {
        std::string message = "KITTI raw data for sequence " + sequence + " (" + mapping->drive_name() +
                              ") is incomplete under " + raw_root.string() + "; missing:";
        for (const auto& m : missing) {
            message += "\n  " + m.string();
        }
        throw DatasetError(message);
    }

    const std::vector<std::int64_t> image_ns = load_kitti_timestamps(paths.image_timestamps);
    if (static_cast<std::int64_t>(image_ns.size()) <= mapping->end_frame) {
        throw DatasetError(py::sprintf("%s has %zu image stamps but the odometry mapping needs frame %lld",
                                       paths.image_timestamps.c_str(), image_ns.size(),
                                       static_cast<long long>(mapping->end_frame)));
    }
    const auto offset_ns = static_cast<std::int64_t>(std::llround(time_offset_s * 1e9));
    std::vector<std::int64_t> frame_times;
    frame_times.reserve(frame_ids.size());
    for (const std::int64_t id : frame_ids) {
        const std::int64_t raw_index = mapping->start_frame + id;
        if (id < 0 || raw_index > mapping->end_frame) {
            throw DatasetError("Odometry frame " + std::to_string(id) + " is outside the raw mapping of " +
                               mapping->drive_name());
        }
        frame_times.push_back(image_ns[static_cast<std::size_t>(raw_index)] + offset_ns);
    }

    const std::vector<std::int64_t> oxts_ns = load_kitti_timestamps(paths.oxts_timestamps);
    ImuSamples raw;
    raw.reserve(oxts_ns.size());
    for (std::size_t k = 0; k < oxts_ns.size(); ++k) {
        const auto file = paths.oxts_data_dir / py::sprintf("%010zu.txt", k);
        std::ifstream in(file);
        if (!in) {
            throw DatasetError("Missing OXTS record " + file.string());
        }
        std::string line;
        std::getline(in, line);
        raw.push_back(parse_oxts_record(line, oxts_ns[k]));
    }
    ImuStreamReport report;
    ImuSamples cleaned = clean_imu_stream(raw, gap_threshold_s, &report);
    const KittiRawCalibration calib = KittiRawCalibration::from_directory(paths.date_dir);

    ImuDataset dataset(std::move(cleaned), std::move(frame_times), calib.T_cam_imu(), gap_threshold_s, report);
    dataset.mapping_ = mapping;
    dataset.root_ = raw_root;
    logger().info(py::sprintf(
        "Loaded raw IMU for sequence %s from %s: %lld samples (%lld out-of-order dropped), %lld gaps > %.0f ms "
        "(longest %.2f s)",
        sequence.c_str(), mapping->drive_name().c_str(), static_cast<long long>(report.n_kept),
        static_cast<long long>(report.n_out_of_order), static_cast<long long>(report.n_gaps),
        gap_threshold_s * 1000.0, report.max_gap_s));
    return dataset;
}

ImuSamples ImuDataset::segment(std::int64_t t0_ns, std::int64_t t1_ns) const {
    ImuSamples out;
    if (samples_.size() < 2 || t1_ns < t0_ns || t0_ns < samples_.front().t_ns || t1_ns > samples_.back().t_ns) {
        return out;
    }
    auto by_time = [](const ImuSample& s, std::int64_t t) { return s.t_ns < t; };
    // First sample at or after t0.
    auto lo = std::lower_bound(samples_.begin(), samples_.end(), t0_ns, by_time);
    auto sample_at = [&](decltype(lo) at_or_after, std::int64_t t) {
        if (at_or_after->t_ns == t) {
            return *at_or_after;
        }
        return interpolate_sample(*(at_or_after - 1), *at_or_after, t);
    };
    out.push_back(sample_at(lo, t0_ns));
    for (auto it = lo; it != samples_.end() && it->t_ns < t1_ns; ++it) {
        if (it->t_ns > t0_ns) {
            out.push_back(*it);
        }
    }
    if (t1_ns > t0_ns) {
        auto hi = std::lower_bound(samples_.begin(), samples_.end(), t1_ns, by_time);
        out.push_back(sample_at(hi, t1_ns));
    }
    return out;
}

ImuSamples ImuDataset::causal_segment(std::int64_t t0, std::int64_t t1, double max_gap,
                                       bool& bridged_gap) const {
    bridged_gap = false;
    auto after = [](std::int64_t t, const ImuSample& s) { return t < s.t_ns; };
    auto begin = std::upper_bound(samples_.begin(), samples_.end(), t0, after);
    if (begin == samples_.begin() || t1 <= t0) return {};
    auto end = std::upper_bound(begin, samples_.end(), t1, after);
    const auto limit = static_cast<std::int64_t>(std::llround(max_gap * 1e9));
    if (t0 - (begin - 1)->t_ns > limit || t1 - (end - 1)->t_ns > limit) return {};
    ImuSamples out{*(begin - 1)};
    out.front().t_ns = t0;
    for (auto it = begin; it != end; ++it) {
        if (it->t_ns - (it - 1)->t_ns > limit) bridged_gap = true;
        out.push_back(*it);
    }
    if (out.back().t_ns < t1) {
        out.push_back(out.back());
        out.back().t_ns = t1;
    }
    return out;
}

double ImuDataset::max_gap_s(std::int64_t t0_ns, std::int64_t t1_ns) const {
    if (samples_.size() < 2 || t0_ns < samples_.front().t_ns || t1_ns > samples_.back().t_ns) {
        return std::numeric_limits<double>::infinity();
    }
    auto by_time = [](const ImuSample& s, std::int64_t t) { return s.t_ns < t; };
    auto lo = std::lower_bound(samples_.begin(), samples_.end(), t0_ns, by_time);
    if (lo != samples_.begin() && lo->t_ns > t0_ns) {
        --lo;
    }
    double worst = 0.0;
    for (auto it = lo; it + 1 != samples_.end() && it->t_ns < t1_ns; ++it) {
        worst = std::max(worst, static_cast<double>((it + 1)->t_ns - it->t_ns) / 1e9);
    }
    return worst;
}

Json ImuDataset::describe() const {
    Json out = Json::object();
    out["drive"] = mapping_ ? Json(mapping_->drive_name()) : Json(nullptr);
    out["raw_root"] = root_.empty() ? Json(nullptr) : Json(root_.string());
    out["channels"] = Json::array({"ax", "ay", "az", "wx", "wy", "wz"});
    out["stream"] = report_.to_dict();
    out["n_frames"] = static_cast<std::int64_t>(frame_times_ns_.size());
    Json t = Json::array();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            t.push_back(py::make_float(T_cam_imu_(r, c)));
        }
    }
    out["T_cam_imu"] = t;
    return out;
}

}  // namespace mvslam
