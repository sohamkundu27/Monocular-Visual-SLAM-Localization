// Development tool for the visual-inertial scale source.
//
//   vio_tool align  --run DIR --sequence 00 [--raw-root R] [--offset S]
//
// DIR is the output directory of a scale-free run
// (run_slam --set odometry.scale_source=none --no-loop-closure), whose
// trajectory_raw.txt holds the front end's unit-translation relative poses
// and diagnostics.csv their status. ``align`` rotates the gyro into the
// camera frame with the KITTI extrinsics and compares it with the visual
// rotation rates, scanning the IMU-camera time offset. It reads no ground
// truth.
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "mvslam/compat/pyjson.hpp"
#include "mvslam/compat/pyformat.hpp"
#include "mvslam/geometry/pose.hpp"
#include "mvslam/geometry/transforms.hpp"
#include "mvslam/inertial/alignment.hpp"
#include "mvslam/inertial/imu_data.hpp"

using namespace mvslam;

namespace {

struct CachedFrontEnd {
    std::vector<std::optional<Eigen::Matrix4d>> relative;  ///< unit translation; nullopt unless "ok"
    std::vector<std::string> status;
};

CachedFrontEnd load_front_end(const std::filesystem::path& dir) {
    const Trajectory trajectory = Trajectory::load_kitti(dir / "trajectory_raw.txt");
    std::ifstream in(dir / "diagnostics.csv");
    if (!in) {
        throw std::runtime_error("missing " + (dir / "diagnostics.csv").string());
    }
    std::string line;
    std::getline(in, line);  // header
    CachedFrontEnd out;
    std::size_t i = 0;
    while (std::getline(in, line)) {
        std::stringstream fields(line);
        std::string index;
        std::string frame_id;
        std::string status;
        std::getline(fields, index, ',');
        std::getline(fields, frame_id, ',');
        std::getline(fields, status, ',');
        out.status.push_back(status);
        if (status == "ok") {
            out.relative.emplace_back(relative_pose(trajectory[i], trajectory[i + 1]));
        } else {
            out.relative.emplace_back(std::nullopt);
        }
        ++i;
    }
    return out;
}

std::map<std::string, std::string> parse_flags(int argc, char** argv, int first) {
    std::map<std::string, std::string> flags;
    for (int k = first; k + 1 < argc; k += 2) {
        flags[argv[k]] = argv[k + 1];
    }
    return flags;
}

int run_align(const std::map<std::string, std::string>& flags) {
    const std::filesystem::path run = flags.at("--run");
    const std::string sequence = flags.count("--sequence") ? flags.at("--sequence") : "00";
    const std::string raw_root = flags.count("--raw-root") ? flags.at("--raw-root") : "";
    const double offset = flags.count("--offset") ? std::stod(flags.at("--offset")) : 0.0;
    const CachedFrontEnd fe = load_front_end(run);
    std::vector<std::int64_t> frame_ids(fe.relative.size() + 1);
    for (std::size_t k = 0; k < frame_ids.size(); ++k) {
        frame_ids[k] = static_cast<std::int64_t>(k);
    }
    const ImuDataset imu = ImuDataset::load(resolve_raw_root(raw_root), sequence, frame_ids, offset);
    std::vector<std::optional<Eigen::Matrix3d>> rotations;
    for (const auto& r : fe.relative) {
        rotations.push_back(r ? std::optional<Eigen::Matrix3d>(r->topLeftCorner<3, 3>()) : std::nullopt);
    }
    const TimeOffsetScan scan = scan_time_offset(imu, rotations, 0.2, 0.005);
    Json out = Json::object();
    out["imu"] = imu.describe();
    Json s = scan.to_dict();
    s.erase("rms_vs_offset");
    out["scan"] = s;
    const auto t0 = imu.frame_times_ns().front();
    out["gravity_alignment_first_0.5s"] = estimate_gravity_alignment(imu.samples(), t0, 0.5).to_dict();
    std::cout << py::dumps(out, 2) << "\n";
    std::cout << "rms vs offset:";
    for (std::size_t k = 0; k < scan.scan.size(); k += 4) {
        std::cout << py::sprintf(" %+.3f:%.5f", scan.scan[k].offset_s, scan.scan[k].rms_difference);
    }
    std::cout << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: vio_tool align --run DIR [--sequence 00] [--raw-root R] [--offset S]\n";
            return 2;
        }
        const std::string command = argv[1];
        const auto flags = parse_flags(argc, argv, 2);
        if (command == "align") {
            return run_align(flags);
        }
        std::cerr << "unknown command " << command << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
