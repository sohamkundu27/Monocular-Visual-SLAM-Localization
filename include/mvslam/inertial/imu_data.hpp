// KITTI raw inertial data: OXTS accelerometer/gyro, timestamps, extrinsics.
//
// What is read, and what is deliberately not
// -------------------------------------------
// Each OXTS record has 30 fields. The KITTI odometry ground truth is built
// from the unit's fused GPS/RTK + INS solution -- lat/lon/alt, roll/pitch/yaw
// and the velocities -- so a scale estimator that read any of those would be
// grading itself against its own answer. Only the six raw inertial channels
// are parsed:
//
//     ax ay az   (fields 11-13)  specific force, m/s^2, IMU frame
//     wx wy wz   (fields 17-19)  angular rate,  rad/s, IMU frame
//
// The IMU frame is x forward, y left, z up. The accelerometer reports
// specific force, so a level IMU at rest reads az ~ +9.8. The other fields
// are counted (a record must have exactly 30) but never converted.
//
// Layout of a raw drive (KITTI raw download)
// ------------------------------------------
//     <root>/<date>/calib_imu_to_velo.txt
//     <root>/<date>/calib_velo_to_cam.txt
//     <root>/<date>/calib_cam_to_cam.txt
//     <root>/<date>/<date>_drive_<n>_sync/image_00/timestamps.txt
//     <root>/<date>/<date>_drive_<n>_extract/oxts/timestamps.txt
//     <root>/<date>/<date>_drive_<n>_extract/oxts/data/0000000000.txt ...
//
// The *extract* OXTS stream is the 100 Hz one (the sync stream is resampled
// to the 10 Hz images). Its timestamps are not clean: on drive 0027 there are
// ~1.6 s dropouts and isolated samples stamped 50-70 ms late, while the data
// values around them stay continuous. clean_imu_stream() handles both.
//
// Time alignment
// --------------
// odometry/times.txt is relative to the first frame only. The absolute time
// of odometry frame i is sync image_00 timestamp[start + i], where ``start``
// comes from the devkit's odometry -> raw mapping table. Timestamps are
// parsed to int64 nanoseconds so no precision is lost to doubles.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "mvslam/compat/pyjson.hpp"

namespace mvslam {

/// One raw inertial measurement in the IMU frame.
struct ImuSample {
    std::int64_t t_ns = 0;
    Eigen::Vector3d accel = Eigen::Vector3d::Zero();  ///< specific force (m/s^2)
    Eigen::Vector3d gyro = Eigen::Vector3d::Zero();   ///< angular rate (rad/s)
};

using ImuSamples = std::vector<ImuSample>;

/// Parse ``YYYY-MM-DD hh:mm:ss.fffffffff`` (KITTI raw timestamps) to
/// nanoseconds since the Unix epoch, treating the stamp as UTC. Fewer than 9
/// fractional digits are right-padded. Throws ValueError on malformed text.
std::int64_t parse_kitti_timestamp_ns(const std::string& text);

/// Read a KITTI raw ``timestamps.txt`` (one stamp per line).
std::vector<std::int64_t> load_kitti_timestamps(const std::filesystem::path& path);

/// Number of whitespace-separated fields in an OXTS record.
inline constexpr int kOxtsFieldCount = 30;
/// Column indices of the raw inertial channels within an OXTS record.
inline constexpr int kOxtsAx = 11;
inline constexpr int kOxtsWx = 17;

/// Parse one OXTS record. Only ax..az and wx..wz are converted; every other
/// field is skipped without being interpreted. Throws ValueError unless the
/// record has exactly 30 fields and the six inertial fields are finite.
ImuSample parse_oxts_record(const std::string& line, std::int64_t t_ns);

/// What clean_imu_stream() did, for logging and metrics.
struct ImuStreamReport {
    std::int64_t n_raw = 0;
    std::int64_t n_kept = 0;
    /// Samples dropped because a later sample has an earlier-or-equal stamp.
    std::int64_t n_out_of_order = 0;
    /// Inter-sample intervals longer than the gap threshold.
    std::int64_t n_gaps = 0;
    double max_gap_s = 0.0;
    double total_gap_s = 0.0;
    double median_dt_s = 0.0;

    Json to_dict() const;
};

/// Make a strictly increasing stream and report dropouts.
///
/// A sample is kept only if its stamp is earlier than every later stamp
/// (a suffix-minimum filter). On KITTI the glitches are runs of 1-4 samples
/// stamped 50-70 ms *late*, followed by correctly stamped data; this rule
/// drops exactly those runs. Gaps are only reported here -- they are bridged
/// during preintegration (see ImuDataset::segment and the VIO estimator).
ImuSamples clean_imu_stream(const ImuSamples& raw, double gap_threshold_s,
                            ImuStreamReport* report = nullptr);

/// Extrinsics of one KITTI raw recording day.
struct KittiRawCalibration {
    Eigen::Matrix4d T_velo_imu = Eigen::Matrix4d::Identity();  ///< calib_imu_to_velo
    Eigen::Matrix4d T_cam0_velo = Eigen::Matrix4d::Identity(); ///< calib_velo_to_cam
    Eigen::Matrix4d R_rect_00 = Eigen::Matrix4d::Identity();   ///< calib_cam_to_cam, padded to 4x4

    /// Maps IMU-frame points into the rectified camera-0 frame -- the frame
    /// the odometry poses live in: ``R_rect_00 * T_cam0_velo * T_velo_imu``.
    /// Equivalently, the pose of the IMU expressed in the camera frame.
    Eigen::Matrix4d T_cam_imu() const;

    /// Parse the three calib files in a ``<root>/<date>`` directory.
    static KittiRawCalibration from_directory(const std::filesystem::path& date_dir);
};

/// One row of the devkit's odometry -> raw mapping.
struct RawDriveMapping {
    std::string sequence;  ///< odometry id, "00"
    std::string date;      ///< "2011_10_03"
    std::string drive;     ///< "0027"
    std::int64_t start_frame = 0;
    std::int64_t end_frame = 0;  ///< inclusive

    std::int64_t n_frames() const { return end_frame - start_frame + 1; }
    /// "2011_10_03_drive_0027".
    std::string drive_name() const;
};

/// Sequences 00-10, from the KITTI odometry devkit (readme.txt).
const std::vector<RawDriveMapping>& kitti_odometry_raw_mapping();
std::optional<RawDriveMapping> raw_mapping_for(const std::string& sequence);

/// Every file the inertial path reads for one drive.
struct RawDrivePaths {
    std::filesystem::path date_dir;
    std::filesystem::path image_timestamps;
    std::filesystem::path oxts_timestamps;
    std::filesystem::path oxts_data_dir;
    std::filesystem::path calib_imu_to_velo;
    std::filesystem::path calib_velo_to_cam;
    std::filesystem::path calib_cam_to_cam;

    /// Paths that do not exist, in the order listed above.
    std::vector<std::filesystem::path> missing() const;
};

RawDrivePaths raw_drive_paths(const std::filesystem::path& raw_root, const RawDriveMapping& mapping);

/// ``imu.raw_root`` if set, else $MVSLAM_KITTI_RAW, else the default
/// /home/soham/datasets/kitti/raw.
std::filesystem::path resolve_raw_root(const std::string& configured);

/// Raw inertial data for one odometry sequence, aligned to its frames.
class ImuDataset {
public:
    /// Load the drive mapped to ``sequence``. ``frame_ids`` are the selected
    /// odometry frame indices (KittiOdometryDataset::frame_ids()); frame i of
    /// the selection is matched to sync image ``start + frame_ids[i]``.
    /// ``time_offset_s`` is added to the camera stamps (IMU minus camera
    /// clock). Throws DatasetError naming every missing file.
    static ImuDataset load(const std::filesystem::path& raw_root, const std::string& sequence,
                           const std::vector<std::int64_t>& frame_ids, double time_offset_s = 0.0,
                           double gap_threshold_s = 0.05);

    /// Assemble from parts (tests and synthetic data).
    ImuDataset(ImuSamples samples, std::vector<std::int64_t> frame_times_ns,
               const Eigen::Matrix4d& T_cam_imu, double gap_threshold_s = 0.05,
               ImuStreamReport report = {});

    const ImuSamples& samples() const { return samples_; }
    /// Absolute time (ns, IMU clock) of each selected frame.
    const std::vector<std::int64_t>& frame_times_ns() const { return frame_times_ns_; }
    const Eigen::Matrix4d& T_cam_imu() const { return T_cam_imu_; }
    const ImuStreamReport& report() const { return report_; }
    const std::optional<RawDriveMapping>& mapping() const { return mapping_; }

    /// Samples covering ``[t0, t1]``: linearly interpolated samples at both
    /// ends with every raw sample strictly inside in between. Empty if the
    /// stream does not cover the interval.
    ImuSamples segment(std::int64_t t0_ns, std::int64_t t1_ns) const;

    /// Online interval. Hold the last known sample at frame boundaries, never
    /// extrapolating through a dropout. Interior gaps are reported for noise inflation.
    ImuSamples causal_segment(std::int64_t t0_ns, std::int64_t t1_ns, double max_gap_s,
                              bool& bridged_gap) const;

    /// Longest interval between consecutive raw samples overlapping
    /// ``[t0, t1]`` (s); the stream's own edges count as gaps.
    double max_gap_s(std::int64_t t0_ns, std::int64_t t1_ns) const;

    Json describe() const;

private:
    ImuSamples samples_;
    std::vector<std::int64_t> frame_times_ns_;
    Eigen::Matrix4d T_cam_imu_;
    double gap_threshold_s_;
    ImuStreamReport report_;
    std::optional<RawDriveMapping> mapping_;
    std::filesystem::path root_;
};

/// Linear interpolation of a sample at ``t_ns`` between ``a`` and ``b``.
ImuSample interpolate_sample(const ImuSample& a, const ImuSample& b, std::int64_t t_ns);

}  // namespace mvslam
