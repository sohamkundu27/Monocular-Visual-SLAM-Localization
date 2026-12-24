// Typed configuration system.
//
// Configuration is expressed as nested structs so every tunable has a
// documented default and a static type. YAML files supply overrides, and the
// CLI can layer further overrides on top using dotted keys
// (``--set odometry.min_inliers=40``).
//
// Unknown keys are rejected rather than silently ignored: a typo in a YAML
// file that quietly reverts a threshold to its default is the kind of bug that
// is very hard to spot in an experiment log.
//
// Values are coerced exactly as the Python dataclass loader coerces them
// (``_coerce``): bools accept true/yes/1/on strings, ints accept numeric
// strings and truncate floats but reject bools, floats accept anything
// ``float()`` does, strs take ``str()`` of the value, tuples need a list.
// YAML scalars are typed by PyYAML's resolver first (see compat/pyyaml.hpp).
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "mvslam/compat/pyjson.hpp"
#include "mvslam/errors.hpp"

namespace mvslam {

/// KITTI Odometry dataset location and frame selection.
struct DatasetConfig {
    /// Root of the KITTI odometry download (the directory holding sequences/).
    std::string path = "data/kitti/dataset";
    /// Two-character sequence id, e.g. "00".
    std::string sequence = "00";
    /// image_0 is the left grayscale camera used for monocular SLAM.
    std::string camera = "image_0";
    /// Process at most this many frames (0 or null means the whole sequence).
    std::optional<std::int64_t> max_frames;
    /// Take every Nth frame; 1 uses every frame.
    std::int64_t frame_step = 1;
    /// Skip this many frames at the start of the sequence.
    std::int64_t start_frame = 0;
    /// Load images as grayscale (monocular front end never needs colour).
    bool grayscale = true;
};

/// Keypoint detector and descriptor settings.
struct FeatureConfig {
    /// "orb" (binary, default) or "sift" (float, requires OpenCV SIFT).
    std::string detector = "orb";
    /// Upper bound on retained keypoints per frame.
    std::int64_t max_features = 3000;
    /// ORB FAST corner threshold; lower detects more (weaker) corners.
    std::int64_t fast_threshold = 20;
    /// ORB pyramid scale factor between levels.
    double scale_factor = 1.2;
    /// Number of pyramid levels.
    std::int64_t n_levels = 8;
    /// ORB patch/edge border size in pixels.
    std::int64_t edge_threshold = 31;
    /// 0 selects the HARRIS_SCORE ranking, 1 selects FAST_SCORE.
    std::int64_t score_type = 0;
    /// Apply CLAHE contrast equalisation before detection.
    bool clahe = false;
};

/// Descriptor matching and correspondence filtering.
struct MatcherConfig {
    /// "bf" brute force (exact) -- the only backend needed at KITTI scale.
    std::string matcher = "bf";
    /// Use k-NN matching plus Lowe's ratio test (recommended).
    bool use_ratio_test = true;
    /// Lowe ratio threshold; lower is stricter.
    double ratio = 0.75;
    /// Require mutual best matches in both directions.
    bool cross_check = true;
    /// Drop matches whose descriptor distance exceeds this (null disables).
    /// Hamming units for ORB, L2 units for SIFT.
    std::optional<double> max_distance = 64.0;
    /// Frame pairs with fewer surviving matches are treated as failures.
    std::int64_t min_matches = 20;
};

/// Two-view relative pose estimation.
struct OdometryConfig {
    /// Robust estimator for the essential matrix: "magsac" (default),
    /// "usac_accurate", "ransac" or "lmeds". MAGSAC++ measurably outperforms
    /// plain RANSAC here; see geometry/epipolar.
    std::string ransac_method = "magsac";
    /// Inlier threshold in pixels. Tighter than the usual 1.0 because MAGSAC
    /// tolerates it and per-frame rotation error drops by roughly 3x.
    double ransac_threshold_px = 0.5;
    /// RANSAC target confidence.
    double ransac_confidence = 0.999;
    /// Maximum RANSAC iterations.
    std::int64_t ransac_max_iters = 2000;
    /// Maximum triangulated-point distance for the cheirality test, in units
    /// of the unit translation. OpenCV's default of 50 is too aggressive for
    /// road scenes.
    double cheirality_distance = 200.0;
    /// Reject a relative pose supported by fewer than this many inliers.
    std::int64_t min_inliers = 30;
    /// Reject a relative pose when this fraction of the epipolar inliers fails
    /// the cheirality test.
    double min_inlier_ratio = 0.3;
    /// Reject rotations larger than this between consecutive frames (degrees).
    double max_rotation_deg = 30.0;
    /// Reject transitions whose rotation-compensated parallax is below this
    /// (degrees). 0 disables. Note that parallax cannot detect pure rotation
    /// on its own -- see homography_ratio_threshold.
    double min_parallax_deg = 0.0;
    /// Treat a transition with less median optical flow than this as a
    /// stationary camera and hold the previous pose instead of integrating
    /// noise. KITTI vehicles stop at traffic lights in several sequences.
    double min_flow_px = 0.7;
    /// Homography-vs-essential model selection threshold. Above this, a
    /// homography explains the matches as well as the epipolar model, meaning
    /// the scene is planar or the motion is rotation-only.
    double homography_ratio_threshold = 0.45;
    /// Reject transitions flagged degenerate by model selection. Off by
    /// default: on KITTI the road plane can dominate legitimately, and the
    /// flag is more useful as a diagnostic than as a hard gate.
    bool reject_degenerate = false;
    /// Scale strategy: "ground_truth", "constant", "none" or "vio". See
    /// odometry/scale and the README section on monocular scale ambiguity.
    /// "vio" takes the magnitude from a causal visual-inertial smoother fed by
    /// the raw KITTI OXTS accelerometer and gyro (see the imu section and
    /// inertial/vio_estimator); it never reads ground truth.
    std::string scale_source = "ground_truth";
    std::string normalized_scale_source() const;
    /// Metres per frame for "constant", or the initial speed prior in
    /// metres per nominal 0.1 s camera interval for "vio".
    double constant_scale = 0.85;
    /// Discard scales outside this range (metres); guards against GT gaps.
    double min_scale = 1e-3;
    double max_scale = 10.0;
};

/// Keyframe selection for the loop-closure database and pose graph.
struct KeyframeConfig {
    /// Insert a keyframe at least every N frames.
    std::int64_t every_n_frames = 5;
    /// ...or sooner if the camera has translated this far since the last one (m).
    double min_translation_m = 2.0;
    /// ...or rotated this much since the last one (degrees).
    double min_rotation_deg = 10.0;
};

/// Appearance-based loop detection and geometric verification.
struct LoopClosureConfig {
    bool enabled = true;
    /// Size of the visual vocabulary clustered from ORB descriptors. Measured
    /// on KITTI 00, top-5 retrieval recall of true loops rises from 40% at 256
    /// words to 48% at 1024; 2048 adds only ~1 point for twice the clustering
    /// cost, so 1024 is the operating point.
    std::int64_t vocabulary_size = 1024;
    /// Descriptors sampled to train the vocabulary.
    std::int64_t vocabulary_train_descriptors = 80000;
    /// Candidate keyframes must be at least this many keyframes in the past.
    std::int64_t min_keyframe_separation = 30;
    /// ...and at least this many metres of travelled path away, which prevents
    /// a slow/stopped vehicle from matching against itself.
    double min_path_separation_m = 30.0;
    /// Number of top-scoring candidates retained per query.
    std::int64_t top_k = 5;
    /// Minimum BoW cosine similarity for a candidate to be verified.
    double min_similarity = 0.20;
    /// Reject candidates scoring below this fraction of the best neighbouring
    /// (temporally adjacent) score -- the standard DBoW normalisation.
    double similarity_ratio = 0.85;
    /// Geometric verification thresholds.
    std::int64_t min_matches = 60;
    std::int64_t min_inliers = 40;
    double min_inlier_ratio = 0.35;
    /// Suppress further detections for this many keyframes after acceptance.
    std::int64_t cooldown_keyframes = 10;
    /// Cap on accepted loops (0 = unlimited); a safety valve for pathological runs.
    std::int64_t max_loops = 0;

    // -- Loop translation scale recovery ---------------------------------- //
    // A loop's translation direction comes from the essential matrix; its
    // magnitude is recovered by triangulating structure shared with a
    // metrically-scaled odometry neighbour. See loop_closure/detector.
    /// Minimum tri-view features required to trust a scale estimate.
    std::int64_t min_scale_points = 15;
    /// Minimum odometry baseline (m) to the neighbour keyframe used for
    /// metric triangulation; too small and there is no usable parallax.
    double min_scale_baseline_m = 0.5;
    /// How many keyframes back to search for that baseline.
    std::int64_t scale_neighbour_search = 5;
    /// Reject recovered loop magnitudes outside this range (metres). This is a
    /// physical plausibility gate, not just numerical hygiene: measured across
    /// KITTI 00 and 05 every true loop recovered <= 8.6 m, while the
    /// sequence-01 highway false positives recovered 12.9-27.4 m.
    double min_loop_scale_m = 0.05;
    double max_loop_scale_m = 10.0;
    /// Reject loops whose magnitude could not be measured at all. A pair that
    /// cannot be confirmed co-located is exactly where a look-alike slips past
    /// appearance and geometry. Set false to keep them as orientation-only
    /// constraints instead.
    bool require_measured_scale = true;
};

/// SE(3) pose-graph construction and optimization.
struct PoseGraphConfig {
    /// Prior on the first pose (rotation rad, translation m). Small = strong anchor.
    double prior_sigma_rot = 1e-4;
    double prior_sigma_trans = 1e-4;
    /// Odometry edge noise (rotation rad, translation m).
    double odom_sigma_rot = 0.02;
    double odom_sigma_trans = 0.10;
    /// Loop closure edge noise (rotation rad, translation m). Looser than
    /// odometry because loop constraints come from wide-baseline matches.
    double loop_sigma_rot = 0.05;
    double loop_sigma_trans = 0.30;
    /// Wrap loop factors in a robust kernel so a single false positive cannot
    /// destroy the solution.
    bool robust_loop_kernel = true;
    /// Huber threshold used by that kernel.
    double huber_k = 1.345;
    /// "levenberg_marquardt" or "gauss_newton".
    std::string optimizer = "levenberg_marquardt";
    std::int64_t max_iterations = 100;
    double relative_error_tol = 1e-5;
    double absolute_error_tol = 1e-5;
    /// Print GTSAM's per-iteration error.
    bool verbose = false;
};

/// Trajectory error metrics.
struct EvaluationConfig {
    /// Umeyama alignment mode: "sim3" (similarity, monocular-appropriate),
    /// "se3" (rigid) or "none".
    std::string alignment = "sim3";
    /// Frame gaps (in frames) used for relative pose error.
    std::vector<std::int64_t> rpe_deltas = {1, 10, 100};
    /// Sub-trajectory lengths in metres for the KITTI-style drift metric.
    std::vector<double> drift_segment_lengths_m = {100.0, 200.0, 300.0, 400.0,
                                                   500.0, 600.0, 700.0, 800.0};
};

/// Where artefacts land and how they are rendered.
struct OutputConfig {
    std::string root = "outputs";
    /// Per-run directory name; {sequence} is substituted.
    std::string run_name = "sequence_{sequence}";
    bool save_plots = true;
    bool save_diagnostics = true;
    std::int64_t dpi = 150;
    std::string plot_format = "png";
    /// Also render a 3D trajectory plot (slower, mostly for presentation).
    bool plot_3d = true;
};

/// Inertial data and the visual-inertial scale smoother
/// (``odometry.scale_source: vio``).
///
/// Only the raw inertial channels of the KITTI raw OXTS stream are read --
/// ax, ay, az (specific force) and wx, wy, wz (body rates). The fused
/// GPS/INS solution in the same files (lat/lon/alt, roll/pitch/yaw,
/// velocities, accuracies) is what KITTI's ground truth is derived from, so
/// it is never parsed. The initial gravity direction comes from the
/// accelerometer.
///
/// Noise defaults: the OXTS RT3003 in KITTI is an RT3000-family unit. The
/// RT3000 datasheet gives gyro random walk 0.2 deg/sqrt(hr)
/// (5.8e-5 rad/s/sqrt(Hz)) and accelerometer random walk 0.005 m/s/sqrt(hr)
/// (8.3e-5 m/s^2/sqrt(Hz)); the RT3003 accelerometer bias is 10 mm/s^2 (1
/// sigma). Those are *sensor* figures. On a moving car, engine and road
/// vibration dominate: the measured spread of az over the quietest 1 s
/// windows of the raw stream is ~0.03 m/s^2 per 100 Hz sample (density
/// ~3e-3), so the white-noise densities below are inflated well above the
/// datasheet to cover vibration and the unmodelled lever-arm terms. The
/// inflation factors, the lag and the visual sigmas were tuned on KITTI 00
/// only; 01 and 05 are held out (see README).
struct ImuConfig {
    /// Root of the KITTI raw download (holding <date>/<date>_drive_<n>_...).
    /// Empty: the MVSLAM_KITTI_RAW environment variable, else
    /// /home/soham/datasets/kitti/raw.
    std::string raw_root = "";
    /// IMU clock minus camera clock (s): an image stamped t_cam is matched
    /// with inertial data at t_cam + time_offset_s.
    double time_offset_s = 0.0;
    /// Gravity magnitude (m/s^2). 9.81 is standard; Karlsruhe is ~9.809.
    double gravity = 9.81;
    /// Seconds of accelerometer data from the first frame on that are
    /// averaged for the initial gravity direction (roll and pitch).
    double init_window_s = 0.5;
    /// Continuous-time white-noise densities (m/s^2/sqrt(Hz), rad/s/sqrt(Hz)).
    double accel_noise_density = 0.02;
    double gyro_noise_density = 1e-3;
    /// Bias random-walk densities (m/s^3/sqrt(Hz), rad/s^2/sqrt(Hz)).
    double accel_bias_random_walk = 1e-3;
    double gyro_bias_random_walk = 1e-5;
    /// Preintegration position-integration uncertainty (m/s^2/sqrt(Hz)).
    double integration_sigma = 1e-4;
    /// Prior sigmas on the first state. The velocity prior is near-flat and
    /// centred on odometry.constant_scale per frame interval along the first
    /// visual direction: a zero-mean prior makes the scale collapse towards
    /// zero for as long as it is unobservable (measured on synthetic
    /// straight-line data), whereas this one leaves it at a ConstantScale-like
    /// value until the motion pins it down.
    double initial_velocity_sigma = 30.0;
    double initial_accel_bias_sigma = 0.01;
    double initial_gyro_bias_sigma = 1e-3;
    /// Roll/pitch uncertainty of the accelerometer-derived first attitude.
    double initial_tilt_sigma_deg = 2.0;
    /// Front-end relative pose as a 5-DoF factor: rotation sigma and
    /// translation-direction sigma (degrees), with a Huber kernel at
    /// visual_huber_k standard deviations.
    double visual_rotation_sigma_deg = 0.1;
    double visual_direction_sigma_deg = 1.0;
    double visual_huber_k = 1.345;
    /// Treat front-end "stationary" transitions (median flow below
    /// odometry.min_flow_px) as zero-velocity measurements.
    bool zero_velocity_updates = true;
    double zero_velocity_sigma = 0.01;
    /// Causal back end: "isam2" (full history, incremental) or "fixed_lag"
    /// (LM over a lag_s window with marginalization). Both give each frame's
    /// scale from data up to that frame only. See inertial/vio_graph for why
    /// the fixed-lag window becomes overconfident when scale is unobservable.
    std::string smoother = "isam2";
    /// Window length (s) for fixed-lag marginalization, or duration of
    /// the incremental LM startup before switching to iSAM2.
    double lag_s = 3.0;
    /// Levenberg-Marquardt iterations per frame over the window.
    std::int64_t max_iterations = 10;
    /// Maximum age of an endpoint sample (s). Interior gaps receive
    /// inflated preintegration noise. Stale endpoints trigger coasting.
    double max_gap_s = 0.05;
    double gap_noise_scale = 10.0;
    /// Maximum continuous loss of inertial coverage before a cold restart.
    double max_coast_s = 2.0;
    /// Excitation test for the diagnostics: over the trailing
    /// observability_window_s, solve the linear "IMU-propagated displacement
    /// is parallel to the visual direction" system (plus stops) for the
    /// velocity; a transition is flagged unobservable when the resulting
    /// relative speed sigma exceeds max_relative_scale_sigma. Its estimate is
    /// still used -- nothing falls back to ground truth.
    double observability_window_s = 5.0;
    double max_relative_scale_sigma = 0.2;
};

/// Process-level behaviour.
struct RuntimeConfig {
    std::int64_t seed = 0;
    std::string log_level = "INFO";
    /// Emit a progress line every N frames.
    std::int64_t progress_interval = 250;
};

/// Root configuration object.
struct Config {
    DatasetConfig dataset;
    FeatureConfig features;
    MatcherConfig matcher;
    OdometryConfig odometry;
    KeyframeConfig keyframes;
    LoopClosureConfig loop_closure;
    PoseGraphConfig pose_graph;
    EvaluationConfig evaluation;
    OutputConfig output;
    RuntimeConfig runtime;
    ImuConfig imu;

    // -- Construction ------------------------------------------------------ //
    /// Build a config from a nested mapping, validating every key. A null
    /// value yields the defaults.
    static Config from_dict(const Json& data);
    /// Load a config from a YAML file.
    static Config from_yaml(const std::filesystem::path& path);
    /// Load ``path`` (or defaults) and apply dotted-key ``overrides``.
    static Config load(const std::optional<std::filesystem::path>& path,
                       const Json& overrides = Json::object());

    // -- Mutation / serialisation ----------------------------------------- //
    /// A copy with dotted-key overrides applied (an ordered mapping
    /// ``{"odometry.min_inliers": 40}``). Null values are skipped.
    Config with_overrides(const Json& overrides) const;
    Config with_override(const std::string& dotted_key, const Json& value) const;
    /// Serialise to plain values (JSON/YAML friendly), in declaration order.
    Json to_dict() const;
    /// Write the resolved config to ``path`` for run reproducibility.
    std::filesystem::path to_yaml(const std::filesystem::path& path) const;

    /// Output directory for this configuration's sequence.
    std::filesystem::path run_dir() const;
};

/// ``str.format(sequence=...)`` for the run-name template: ``{sequence}`` is
/// substituted and ``{{``/``}}`` escape braces. Any other field raises KeyError.
std::string format_run_name(const std::string& pattern, const std::string& sequence);

}  // namespace mvslam
