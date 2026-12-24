// Tests for the KITTI raw inertial loader, time alignment, extrinsics and
// the gravity / gyro-vs-visual calibration checks (inertial/imu_data,
// inertial/alignment). No Python counterpart: the inertial path is C++ only.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>

#include "mvslam/compat/pyformat.hpp"
#include "mvslam/config.hpp"
#include "mvslam/errors.hpp"
#include "mvslam/geometry/transforms.hpp"
#include "mvslam/inertial/alignment.hpp"
#include "mvslam/inertial/imu_data.hpp"
#include "support/imu_synthetic.hpp"
#include "support/test_utils.hpp"

using namespace mvslam;
using testing_utils::TempDir;

namespace {

/// The first record of 2011_10_03_drive_0027_extract/oxts/data, verbatim.
const char* const kRealOxtsRecord =
    "48.982530923568 8.3903459539796 116.43446350098 0.028511 0.003627 1.0055713267949 4.7382641076497 "
    "3.0006111216185 5.608457438401 -0.0031584673549603 0.046845790242071 1.7114864219577 "
    "0.1717911743144 9.80533438749 1.7291037552246 -0.10986191440286 9.8032098994967 "
    "-0.0032006241515747 0.031231284764596 -0.0063569265706488 -0.0032070874333968 "
    "0.031399831578549 -0.0054482883656704 0.072138755187486 0.016970562748477 4 9 6 6 6";

std::vector<std::string> split(const std::string& s) {
    std::istringstream in(s);
    std::vector<std::string> out;
    std::string t;
    while (in >> t) {
        out.push_back(t);
    }
    return out;
}

std::string join(const std::vector<std::string>& v) {
    std::string out;
    for (std::size_t k = 0; k < v.size(); ++k) {
        out += (k ? " " : "") + v[k];
    }
    return out;
}

ImuSamples stamps_only(const std::vector<std::int64_t>& ns) {
    ImuSamples out;
    for (auto t : ns) {
        ImuSample s;
        s.t_ns = t;
        s.accel = Eigen::Vector3d(static_cast<double>(t), 0, 9.8);
        out.push_back(s);
    }
    return out;
}

constexpr std::int64_t kMs = 1'000'000;

}  // namespace

// --------------------------------------------------------------------------- //
// Timestamps
// --------------------------------------------------------------------------- //

TEST(KittiTimestamp, ParsesToIntegerNanoseconds) {
    EXPECT_EQ(parse_kitti_timestamp_ns("1970-01-01 00:00:00.000000001"), 1);
    EXPECT_EQ(parse_kitti_timestamp_ns("1970-01-02 00:00:00.000000000"), 86'400LL * 1'000'000'000LL);
    // Two consecutive image stamps of drive 0027: the difference is exact,
    // which a double of seconds-since-epoch (~1e9 s) could not guarantee.
    EXPECT_EQ(parse_kitti_timestamp_ns("2011-10-03 12:55:35.042774272") -
                  parse_kitti_timestamp_ns("2011-10-03 12:55:34.939038464"),
              103'735'808);
}

TEST(KittiTimestamp, HandlesDateRolloverAndShortFractions) {
    EXPECT_EQ(parse_kitti_timestamp_ns("2011-10-04 00:00:00") - parse_kitti_timestamp_ns("2011-10-03 23:59:59.5"),
              500 * kMs);
    EXPECT_EQ(parse_kitti_timestamp_ns("2011-03-01 00:00:00") - parse_kitti_timestamp_ns("2011-02-28 00:00:00"),
              86'400LL * 1'000'000'000LL);  // 2011 is not a leap year
    EXPECT_EQ(parse_kitti_timestamp_ns("  2011-10-03 12:00:00.25\r\n") -
                  parse_kitti_timestamp_ns("2011-10-03 12:00:00"),
              250 * kMs);
}

TEST(KittiTimestamp, RoundTripsThroughTheFixtureFormatter) {
    const std::int64_t t = parse_kitti_timestamp_ns("2011-09-30 12:40:17.123456789");
    EXPECT_EQ(imu_synthetic::format_kitti_timestamp(t), "2011-09-30 12:40:17.123456789");
}

TEST(KittiTimestamp, RejectsMalformedText) {
    for (const char* bad : {"", "2011-10-03", "2011/10/03 12:00:00", "2011-10-03 12:00:0x", "2011-13-03 12:00:00",
                            "2011-10-03 12:00:00.", "2011-10-03 12:00:00.1234567890"}) {
        EXPECT_THROW(parse_kitti_timestamp_ns(bad), ValueError) << bad;
    }
}

// --------------------------------------------------------------------------- //
// OXTS records: only the raw inertial channels are read
// --------------------------------------------------------------------------- //

TEST(OxtsRecord, ReadsAccelAndGyroColumns) {
    const ImuSample s = parse_oxts_record(kRealOxtsRecord, 42);
    EXPECT_EQ(s.t_ns, 42);
    EXPECT_DOUBLE_EQ(s.accel.x(), 1.7114864219577);
    EXPECT_DOUBLE_EQ(s.accel.y(), 0.1717911743144);
    EXPECT_DOUBLE_EQ(s.accel.z(), 9.80533438749);
    EXPECT_DOUBLE_EQ(s.gyro.x(), -0.0032006241515747);
    EXPECT_DOUBLE_EQ(s.gyro.y(), 0.031231284764596);
    EXPECT_DOUBLE_EQ(s.gyro.z(), -0.0063569265706488);
}

TEST(OxtsRecord, NeverReadsTheFusedSolutionFields) {
    // Replace every non-inertial field -- lat/lon/alt, roll/pitch/yaw,
    // velocities, the levelled f/l/u channels, accuracies and status -- with
    // text that cannot be parsed as a number. The result must be unchanged,
    // which proves those fields are not converted at all.
    std::vector<std::string> fields = split(kRealOxtsRecord);
    ASSERT_EQ(static_cast<int>(fields.size()), kOxtsFieldCount);
    for (int f = 0; f < kOxtsFieldCount; ++f) {
        const bool inertial = (f >= kOxtsAx && f < kOxtsAx + 3) || (f >= kOxtsWx && f < kOxtsWx + 3);
        if (!inertial) {
            fields[static_cast<std::size_t>(f)] = "NOT_READ";
        }
    }
    const ImuSample poisoned = parse_oxts_record(join(fields), 0);
    const ImuSample real = parse_oxts_record(kRealOxtsRecord, 0);
    EXPECT_EQ(poisoned.accel, real.accel);
    EXPECT_EQ(poisoned.gyro, real.gyro);
}

TEST(OxtsRecord, RejectsWrongFieldCountAndBadInertialValues) {
    EXPECT_THROW(parse_oxts_record("1 2 3", 0), ValueError);
    std::vector<std::string> fields = split(kRealOxtsRecord);
    fields.push_back("7");
    EXPECT_THROW(parse_oxts_record(join(fields), 0), ValueError);
    fields = split(kRealOxtsRecord);
    fields[static_cast<std::size_t>(kOxtsAx + 2)] = "nan";
    EXPECT_THROW(parse_oxts_record(join(fields), 0), ValueError);
    fields[static_cast<std::size_t>(kOxtsAx + 2)] = "abc";
    EXPECT_THROW(parse_oxts_record(join(fields), 0), ValueError);
}

// --------------------------------------------------------------------------- //
// Stream cleaning
// --------------------------------------------------------------------------- //

TEST(ImuStream, DropsLateStampedRunsLikeKitti) {
    // The drive-0027 pattern: four samples stamped 60 ms late, then the
    // stream continues on its true clock.
    const std::vector<std::int64_t> stamps = {0, 10, 20, 90, 100, 110, 120, 70, 80, 130, 140};
    ImuStreamReport report;
    const ImuSamples cleaned = clean_imu_stream(stamps_only(
                                                    [&] {
                                                        std::vector<std::int64_t> ns;
                                                        for (auto s : stamps) ns.push_back(s * kMs);
                                                        return ns;
                                                    }()),
                                                0.05, &report);
    std::vector<std::int64_t> kept;
    for (const auto& s : cleaned) {
        kept.push_back(s.t_ns / kMs);
    }
    EXPECT_EQ(kept, (std::vector<std::int64_t>{0, 10, 20, 70, 80, 130, 140}));
    EXPECT_EQ(report.n_raw, 11);
    EXPECT_EQ(report.n_out_of_order, 4);
    // Values travel with their (kept) stamps.
    EXPECT_EQ(cleaned[3].accel.x(), static_cast<double>(70 * kMs));
    // 20 -> 70 and 80 -> 130 exceed 50 ms.
    EXPECT_EQ(report.n_gaps, 0);  // strictly longer than the threshold only
    ImuStreamReport tight;
    clean_imu_stream(cleaned, 0.04, &tight);
    EXPECT_EQ(tight.n_gaps, 2);
    EXPECT_NEAR(tight.max_gap_s, 0.05, 1e-12);
    EXPECT_NEAR(tight.total_gap_s, 0.10, 1e-12);
}

TEST(ImuStream, CleanStreamIsUntouchedAndDuplicatesAreRemoved) {
    ImuStreamReport report;
    const auto out = clean_imu_stream(stamps_only({0, 10 * kMs, 20 * kMs, 30 * kMs}), 0.05, &report);
    EXPECT_EQ(out.size(), 4U);
    EXPECT_EQ(report.n_out_of_order, 0);
    EXPECT_NEAR(report.median_dt_s, 0.01, 1e-12);
    EXPECT_EQ(clean_imu_stream(stamps_only({0, 10, 10, 20}), 0.05).size(), 3U);
}

// --------------------------------------------------------------------------- //
// Extrinsics
// --------------------------------------------------------------------------- //

TEST(RawCalibration, ComposesRectifiedCameraFromImu) {
    TempDir tmp;
    imu_synthetic::write_raw_drive(tmp.path(), "2011_10_03", "0027", {0}, {});
    const KittiRawCalibration calib = KittiRawCalibration::from_directory(tmp / "2011_10_03");
    const Eigen::Matrix4d T = calib.T_cam_imu();
    EXPECT_TRUE(testing_utils::allclose(T, imu_synthetic::kitti_20111003_T_cam_imu(), 1e-12, 1e-12));
    EXPECT_TRUE(testing_utils::allclose(T, calib.R_rect_00 * calib.T_cam0_velo * calib.T_velo_imu, 0, 0));
    EXPECT_TRUE(is_valid_se3(T, 1e-5));
    // Axis semantics: IMU x (forward) is camera z, IMU y (left) is camera -x,
    // IMU z (up) is camera -y -- each to within a degree.
    const Eigen::Matrix3d R = T.topLeftCorner<3, 3>();
    EXPECT_GT((R * Eigen::Vector3d::UnitX()).dot(Eigen::Vector3d::UnitZ()), std::cos(M_PI / 180));
    EXPECT_GT((R * Eigen::Vector3d::UnitY()).dot(-Eigen::Vector3d::UnitX()), std::cos(M_PI / 180));
    EXPECT_GT((R * Eigen::Vector3d::UnitZ()).dot(-Eigen::Vector3d::UnitY()), std::cos(M_PI / 180));
    // The IMU sits ~1.1 m behind, ~0.75 m below and ~0.3 m left of camera 0.
    const Eigen::Vector3d imu_in_cam = T.topRightCorner<3, 1>();
    EXPECT_NEAR(imu_in_cam.z(), -1.09, 0.02);
    EXPECT_NEAR(imu_in_cam.y(), 0.75, 0.02);
    EXPECT_NEAR(imu_in_cam.x(), -0.33, 0.02);
}

TEST(RawCalibration, MissingKeysAreCalibrationErrors) {
    TempDir tmp;
    imu_synthetic::write_raw_drive(tmp.path(), "2011_10_03", "0027", {0}, {});
    testing_utils::write_text(tmp / "2011_10_03" / "calib_cam_to_cam.txt", "S_rect_00: 1 2\n");
    EXPECT_THROW(KittiRawCalibration::from_directory(tmp / "2011_10_03"), CalibrationError);
    testing_utils::write_text(tmp / "2011_10_03" / "calib_imu_to_velo.txt", "R: 1 0 0 0 1 0 0 0\nT: 0 0 0\n");
    EXPECT_THROW(KittiRawCalibration::from_directory(tmp / "2011_10_03"), CalibrationError);
}

// --------------------------------------------------------------------------- //
// Odometry -> raw mapping and time alignment
// --------------------------------------------------------------------------- //

TEST(RawMapping, MatchesTheOdometryFrameCounts) {
    const auto s00 = raw_mapping_for("00");
    const auto s01 = raw_mapping_for("01");
    const auto s05 = raw_mapping_for("05");
    ASSERT_TRUE(s00 && s01 && s05);
    EXPECT_EQ(s00->drive_name(), "2011_10_03_drive_0027");
    EXPECT_EQ(s01->drive_name(), "2011_10_03_drive_0042");
    EXPECT_EQ(s05->drive_name(), "2011_09_30_drive_0018");
    EXPECT_EQ(s00->n_frames(), 4541);
    EXPECT_EQ(s01->n_frames(), 1101);
    EXPECT_EQ(s05->n_frames(), 2761);
    EXPECT_EQ(raw_mapping_for("08")->start_frame, 1100);
    EXPECT_FALSE(raw_mapping_for("11"));
    EXPECT_EQ(kitti_odometry_raw_mapping().size(), 11U);
}

TEST(RawRoot, ConfigThenEnvironmentThenDefault) {
    const char* saved = std::getenv("MVSLAM_KITTI_RAW");
    const std::string saved_value = saved ? saved : "";
    setenv("MVSLAM_KITTI_RAW", "/env/raw", 1);
    EXPECT_EQ(resolve_raw_root("/cfg/raw"), std::filesystem::path("/cfg/raw"));
    EXPECT_EQ(resolve_raw_root(""), std::filesystem::path("/env/raw"));
    unsetenv("MVSLAM_KITTI_RAW");
    EXPECT_EQ(resolve_raw_root(""), std::filesystem::path("/home/soham/datasets/kitti/raw"));
    if (saved) {
        setenv("MVSLAM_KITTI_RAW", saved_value.c_str(), 1);
    }
}

TEST(ImuDatasetLoad, AlignsFramesToSyncImageStamps) {
    TempDir tmp;
    const std::int64_t t0 = parse_kitti_timestamp_ns("2011-10-03 12:55:34.939038464");
    std::vector<std::int64_t> images;
    for (int k = 0; k < 4541; ++k) {
        images.push_back(t0 + k * 103'600'000LL + (k % 7) * 1000);
    }
    const auto traj = imu_synthetic::SmoothTrajectory::stationary();
    const ImuSamples samples = imu_synthetic::generate_imu(traj, -0.5, 3.0, 100.0, 9.81, {}, t0);
    imu_synthetic::write_raw_drive(tmp.path(), "2011_10_03", "0027", images, samples, "NOT_READ");

    // Selected odometry frames 2, 5, 8 (start_frame=2, frame_step=3).
    const ImuDataset imu = ImuDataset::load(tmp.path(), "00", {2, 5, 8}, 0.062);
    ASSERT_EQ(imu.frame_times_ns().size(), 3U);
    EXPECT_EQ(imu.frame_times_ns()[0], images[2] + 62 * kMs);
    EXPECT_EQ(imu.frame_times_ns()[1], images[5] + 62 * kMs);
    EXPECT_EQ(imu.frame_times_ns()[2], images[8] + 62 * kMs);
    EXPECT_EQ(imu.samples().size(), samples.size());
    EXPECT_TRUE(testing_utils::allclose(imu.T_cam_imu(), imu_synthetic::kitti_20111003_T_cam_imu(), 1e-12, 1e-12));
    EXPECT_NEAR(imu.samples()[10].accel.z(), 9.81, 1e-12);
    EXPECT_EQ(imu.describe()["drive"], "2011_10_03_drive_0027");
    EXPECT_THROW(ImuDataset::load(tmp.path(), "00", {4541}), DatasetError);
}

TEST(ImuDatasetLoad, ReportsEveryMissingFile) {
    TempDir tmp;
    try {
        ImuDataset::load(tmp.path(), "05", {0});
        ADD_FAILURE() << "expected DatasetError";
    } catch (const DatasetError& e) {
        const std::string what = e.what();
        for (const char* part : {"2011_09_30_drive_0018_sync/image_00/timestamps.txt",
                                 "2011_09_30_drive_0018_extract/oxts/timestamps.txt",
                                 "2011_09_30_drive_0018_extract/oxts/data", "2011_09_30/calib_imu_to_velo.txt",
                                 "2011_09_30/calib_velo_to_cam.txt", "2011_09_30/calib_cam_to_cam.txt"}) {
            EXPECT_NE(what.find(part), std::string::npos) << part << "\n" << what;
        }
    }
    EXPECT_THROW(ImuDataset::load(tmp.path(), "13", {0}), DatasetError);
}

TEST(ImuDatasetSegment, InterpolatesEndpointsAndKeepsInteriorSamples) {
    ImuSamples s;
    for (int k = 0; k <= 10; ++k) {
        ImuSample x;
        x.t_ns = k * 10 * kMs;
        x.accel = Eigen::Vector3d(k, 2.0 * k, 0);
        x.gyro = Eigen::Vector3d(0, 0, -k);
        s.push_back(x);
    }
    const ImuDataset imu(s, {0, 100 * kMs}, Eigen::Matrix4d::Identity());
    const ImuSamples seg = imu.segment(15 * kMs, 42 * kMs);
    ASSERT_EQ(seg.size(), 5U);  // 15 (interp), 20, 30, 40, 42 (interp)
    EXPECT_EQ(seg.front().t_ns, 15 * kMs);
    EXPECT_NEAR(seg.front().accel.x(), 1.5, 1e-12);
    EXPECT_NEAR(seg.back().accel.y(), 8.4, 1e-12);
    EXPECT_NEAR(seg.back().gyro.z(), -4.2, 1e-12);
    EXPECT_EQ(seg[1].t_ns, 20 * kMs);
    // Exact sample stamps are not duplicated.
    EXPECT_EQ(imu.segment(20 * kMs, 40 * kMs).size(), 3U);
    // Outside the stream: nothing.
    EXPECT_TRUE(imu.segment(-1, 20 * kMs).empty());
    EXPECT_TRUE(imu.segment(90 * kMs, 101 * kMs).empty());
    EXPECT_NEAR(imu.max_gap_s(15 * kMs, 42 * kMs), 0.01, 1e-12);
    EXPECT_TRUE(std::isinf(imu.max_gap_s(-5, 20 * kMs)));
}

TEST(ImuDatasetSegment, RequiresIncreasingStamps) {
    EXPECT_THROW(ImuDataset(stamps_only({0, 5, 5}), {}, Eigen::Matrix4d::Identity()), ValueError);
}

// --------------------------------------------------------------------------- //
// Synthetic generator sanity: what a strapdown IMU must read
// --------------------------------------------------------------------------- //

TEST(SyntheticImu, LevelImuAtRestReadsPlusGOnZ) {
    const auto samples =
        imu_synthetic::generate_imu(imu_synthetic::SmoothTrajectory::stationary(), 0, 1, 100.0, 9.81);
    ASSERT_EQ(samples.size(), 101U);
    for (const auto& s : samples) {
        EXPECT_NEAR((s.accel - Eigen::Vector3d(0, 0, 9.81)).norm(), 0.0, 1e-12);
        EXPECT_NEAR(s.gyro.norm(), 0.0, 1e-12);
    }
}

TEST(SyntheticImu, BodyRatesIntegrateToTheTrueAttitude) {
    // Closed-form omega_body against the closed-form attitude: integrating
    // densely sampled rates must land on R(t0)^T R(t1).
    const auto traj = imu_synthetic::SmoothTrajectory::excited();
    const auto samples = imu_synthetic::generate_imu(traj, 1.0, 3.0, 2000.0);
    const Eigen::Matrix3d integrated = integrate_gyro(samples);
    const Eigen::Matrix3d expected = traj.rotation(1.0).transpose() * traj.rotation(3.0);
    EXPECT_LT(rotation_angle_rad(Eigen::Matrix3d(integrated.transpose() * expected)), 1e-6);
}

// --------------------------------------------------------------------------- //
// Gravity alignment
// --------------------------------------------------------------------------- //

TEST(GravityAlignmentTest, RecoversRollAndPitchWithZeroHeading) {
    const double roll = 0.05;
    const double pitch = -0.03;
    const auto traj = imu_synthetic::SmoothTrajectory::stationary(roll, pitch, 1.2);
    const auto samples = imu_synthetic::generate_imu(traj, 0, 2, 100.0, 9.81);
    const GravityAlignment g = estimate_gravity_alignment(samples, 0, 0.5, 9.81);
    EXPECT_EQ(g.n_samples, 51);
    EXPECT_NEAR(g.norm_residual, 0.0, 1e-9);
    // Gravity-aligned: up in the IMU frame maps to world +z.
    EXPECT_NEAR((g.R_world_imu * g.mean_specific_force.normalized() - Eigen::Vector3d::UnitZ()).norm(), 0, 1e-12);
    // Same roll/pitch as the truth; heading is a gauge, so compare the
    // world z axis seen from the IMU (independent of yaw).
    const Eigen::Vector3d true_up = traj.rotation(0).transpose() * Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d est_up = g.R_world_imu.transpose() * Eigen::Vector3d::UnitZ();
    EXPECT_NEAR((true_up - est_up).norm(), 0.0, 1e-12);
    // Zero heading: the IMU x axis projects onto world +x.
    const Eigen::Vector3d x_world = g.R_world_imu * Eigen::Vector3d::UnitX();
    EXPECT_NEAR(x_world.y(), 0.0, 1e-12);
    EXPECT_GT(x_world.x(), 0.0);
    EXPECT_NEAR(g.tilt_deg, std::acos(std::cos(roll) * std::cos(pitch)) * 180 / M_PI, 1e-9);
}

TEST(GravityAlignmentTest, WindowStartsAtFirstSampleAfterADropout) {
    // KITTI 00: the stream resumes 1.5 s after the first frame.
    auto samples = imu_synthetic::generate_imu(imu_synthetic::SmoothTrajectory::stationary(), 1.5, 4, 100.0);
    const GravityAlignment g = estimate_gravity_alignment(samples, 0, 0.5);
    EXPECT_EQ(g.window_start_ns, 1'500'000'000);
    EXPECT_EQ(g.n_samples, 51);
    EXPECT_THROW(estimate_gravity_alignment(samples, 10'000'000'000, 0.5), ValueError);
}

TEST(GravityAlignmentTest, AccelerationInTheWindowShowsAsNormExcess) {
    // A forward acceleration of 1 m/s^2 tilts the naive estimate by
    // atan(1/g) and raises |f| above g -- the signal the VIO uses to loosen
    // its attitude prior.
    imu_synthetic::SmoothTrajectory traj;
    traj.x.c2 = 0.5;
    const auto samples = imu_synthetic::generate_imu(traj, 0, 1, 100.0, 9.81);
    const GravityAlignment g = estimate_gravity_alignment(samples, 0, 0.5, 9.81);
    EXPECT_NEAR(g.tilt_deg, std::atan(1.0 / 9.81) * 180 / M_PI, 1e-9);
    EXPECT_NEAR(g.norm_residual, std::sqrt(1 + 9.81 * 9.81) - 9.81, 1e-9);
}

// --------------------------------------------------------------------------- //
// Gyro vs. visual rotation and time offset
// --------------------------------------------------------------------------- //

namespace {

struct RotationScenario {
    ImuDataset imu;
    std::vector<std::optional<Eigen::Matrix3d>> visual;
};

/// Camera at 10 Hz on the excited drive; IMU at 100 Hz whose clock runs
/// ``imu_lag_s`` behind the camera (IMU stamp = true time + lag).
RotationScenario rotation_scenario(double imu_lag_s, double gyro_noise = 0.0) {
    const auto traj = imu_synthetic::SmoothTrajectory::excited();
    const Eigen::Matrix4d T_cam_imu = imu_synthetic::kitti_like_T_cam_imu();
    imu_synthetic::ImuNoise noise;
    noise.gyro_density = gyro_noise;
    const auto lag_ns = static_cast<std::int64_t>(std::llround(imu_lag_s * 1e9));
    ImuSamples samples = imu_synthetic::generate_imu(traj, 0.0, 62.0, 100.0, 9.81, noise, lag_ns);
    std::vector<std::int64_t> frame_times;
    std::vector<std::optional<Eigen::Matrix3d>> visual;
    for (int k = 0; k <= 580; ++k) {
        frame_times.push_back(1'000'000'000LL + k * 100'000'000LL);
    }
    for (int k = 0; k < 580; ++k) {
        const double ta = 1.0 + 0.1 * k;
        const Eigen::Matrix4d Ta = imu_synthetic::camera_pose(traj, ta, T_cam_imu);
        const Eigen::Matrix4d Tb = imu_synthetic::camera_pose(traj, ta + 0.1, T_cam_imu);
        visual.emplace_back(relative_pose(Ta, Tb).topLeftCorner<3, 3>());
    }
    return {ImuDataset(std::move(samples), frame_times, T_cam_imu), visual};
}

}  // namespace

TEST(GyroVisual, RatesAgreeInTheCameraFrameWithCorrectExtrinsics) {
    const auto sc = rotation_scenario(0.0);
    const RotationRateComparison c = compare_gyro_with_visual(sc.imu, sc.visual, 0.0);
    EXPECT_EQ(c.n_pairs, 580);
    for (int a = 0; a < 3; ++a) {
        EXPECT_GT(c.correlation(a), 0.9999) << a;
        EXPECT_NEAR(c.mean_difference(a), 0.0, 1e-6);
    }
    EXPECT_LT(c.rms_difference, 1e-5);
}

TEST(GyroVisual, WrongAxesAreExposed) {
    // Swap the camera's x and z axes in the extrinsic: correlations collapse.
    auto sc = rotation_scenario(0.0);
    Eigen::Matrix4d bad = sc.imu.T_cam_imu();
    bad.row(0).swap(bad.row(2));
    bad.row(1) *= -1;  // keep it a proper rotation
    const ImuDataset wrong(sc.imu.samples(), sc.imu.frame_times_ns(), bad);
    const RotationRateComparison c = compare_gyro_with_visual(wrong, sc.visual, 0.0);
    EXPECT_LT(c.correlation(1), 0.0);  // yaw now has the wrong sign
    EXPECT_GT(c.rms_difference, 10 * compare_gyro_with_visual(sc.imu, sc.visual).rms_difference);
}

TEST(GyroVisual, ScanRecoversAnInjectedTimeOffset) {
    // The IMU clock lags by 62 ms (the value measured on KITTI 00): a frame
    // stamped t on the camera clock corresponds to IMU stamps t + 0.062.
    // Gyro white noise of 2e-4 rad/s/sqrt(Hz) keeps the per-frame noise
    // (~6e-4 rad/s) well below the lag-induced rate error (~6e-3 rad/s), so
    // the scan minimum is sharp.
    const auto sc = rotation_scenario(0.062, 2e-4);
    const TimeOffsetScan scan = scan_time_offset(sc.imu, sc.visual, 0.2, 0.005);
    EXPECT_NEAR(scan.best_offset_s, 0.062, 0.002);
    EXPECT_LT(scan.at_best.rms_difference, 0.5 * scan.at_zero.rms_difference);
    EXPECT_GT(scan.at_best.correlation.minCoeff(), 0.99);
    const TimeOffsetScan aligned = scan_time_offset(rotation_scenario(0.0, 2e-4).imu, sc.visual, 0.2, 0.005);
    EXPECT_NEAR(aligned.best_offset_s, 0.0, 0.002);
}

TEST(GyroVisual, MeanDifferenceEstimatesGyroBias) {
    auto sc = rotation_scenario(0.0);
    ImuSamples biased = sc.imu.samples();
    const Eigen::Vector3d bias_imu(0.002, -0.001, 0.003);
    for (auto& s : biased) {
        s.gyro += bias_imu;
    }
    const ImuDataset imu(biased, sc.imu.frame_times_ns(), sc.imu.T_cam_imu());
    const RotationRateComparison c = compare_gyro_with_visual(imu, sc.visual, 0.0);
    const Eigen::Vector3d bias_cam = sc.imu.T_cam_imu().topLeftCorner<3, 3>() * bias_imu;
    EXPECT_NEAR((c.mean_difference - bias_cam).norm(), 0.0, 2e-5);
}

// --------------------------------------------------------------------------- //
// Config: the typed imu section
// --------------------------------------------------------------------------- //

TEST(ImuConfigSection, AcceptsKnownKeysAndRejectsUnknownOnes) {
    Json data = Json::object();
    data["odometry"] = Json::object({{"scale_source", "vio"}});
    data["imu"] = Json::object({{"lag_s", 5}, {"raw_root", "/x"}});
    const Config config = Config::from_dict(data);
    EXPECT_EQ(config.imu.lag_s, 5.0);
    EXPECT_EQ(config.imu.raw_root, "/x");
    data["imu"]["lagg_s"] = 1;
    try {
        Config::from_dict(data);
        ADD_FAILURE() << "expected ConfigError";
    } catch (const ConfigError& e) {
        EXPECT_NE(std::string(e.what()).find("Unknown config key(s) at 'imu': ['lagg_s']"), std::string::npos);
    }
    EXPECT_THROW(Config().with_override("imu.nope", 1), ConfigError);
    EXPECT_THROW(Config().with_override("imu.lag_s", "abc"), ConfigError);
    Json typo = Json::object({{"imuu", Json::object()}});
    EXPECT_THROW(Config::from_dict(typo), ConfigError);
}

TEST(ImuConfigSection, SerialisedOnlyWhenInUse) {
    // Existing modes resolve to exactly the Python loader's dict...
    EXPECT_FALSE(Config().to_dict().contains("imu"));
    EXPECT_FALSE(Config().with_override("odometry.scale_source", "constant").to_dict().contains("imu"));
    // ...while an inertial run, or any non-default imu value, records it.
    const Config vio = Config().with_override("odometry.scale_source", "vio");
    ASSERT_TRUE(vio.to_dict().contains("imu"));
    EXPECT_EQ(vio.to_dict()["imu"]["lag_s"], Config().imu.lag_s);
    const Config tuned = Config().with_override("imu.lag_s", 7.5);
    EXPECT_EQ(tuned.imu.lag_s, 7.5);
    EXPECT_TRUE(tuned.to_dict().contains("imu"));
    // Round trip through YAML.
    TempDir tmp;
    vio.with_override("imu.time_offset_s", 0.05).to_yaml(tmp / "c.yaml");
    const Config back = Config::from_yaml(tmp / "c.yaml");
    EXPECT_EQ(back.imu.time_offset_s, 0.05);
    EXPECT_EQ(back.to_dict(), vio.with_override("imu.time_offset_s", 0.05).to_dict());
}

TEST(ImuDatasetSegment, CausalBoundariesAndDropouts) {
    const ImuDataset imu(stamps_only({0, 10 * kMs, 20 * kMs, 90 * kMs, 110 * kMs}),
                         {0, 100 * kMs}, Eigen::Matrix4d::Identity());
    bool gap = false;
    auto segment = imu.causal_segment(5 * kMs, 15 * kMs, 0.05, gap);
    ASSERT_EQ(segment.size(), 3U);
    EXPECT_FALSE(gap);
    EXPECT_EQ(segment.front().t_ns, 5 * kMs);
    EXPECT_EQ(segment.front().accel.x(), 0);
    EXPECT_EQ(segment.back().t_ns, 15 * kMs);
    EXPECT_EQ(segment.back().accel.x(), 10 * kMs);
    // No access to the sample at 90 ms while still inside the dropout.
    EXPECT_TRUE(imu.causal_segment(10 * kMs, 80 * kMs, 0.05, gap).empty());
    segment = imu.causal_segment(10 * kMs, 100 * kMs, 0.05, gap);
    ASSERT_FALSE(segment.empty());
    EXPECT_TRUE(gap);
    EXPECT_EQ(segment.back().accel.x(), 90 * kMs);
}
