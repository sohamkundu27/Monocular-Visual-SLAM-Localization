# Monocular Visual SLAM & Localization

A classical monocular visual SLAM system built from scratch in C++17, benchmarked on the
[KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) dataset. It is a
feature-for-feature port of the original Python implementation, which is kept in
[`legacy_python/`](legacy_python/) as the reference the port is checked against.

It estimates a camera trajectory from a **single** image stream, detects revisited places,
optimizes an SE(3) pose graph, and reports quantitative accuracy against ground truth.

Every algorithm that matters is implemented here — feature tracking, essential-matrix motion
estimation, degeneracy detection, bag-of-visual-words loop closure, geometric verification,
monocular scale recovery, pose-graph construction and trajectory evaluation. OpenCV supplies
primitives (ORB, RANSAC, triangulation) and GTSAM supplies the nonlinear solver; nothing is
delegated to an existing SLAM framework.

## C++ results on KITTI

### Ground-truth scale baseline

The **2.78 m** result on sequence 00 uses **ground-truth scale**. The default
`odometry.scale_source: ground_truth` supplies each step length from KITTI poses.
This baseline uses Sim(3) alignment to measure trajectory shape and loop-closure benefit.
See [Monocular scale ambiguity](#4-monocular-scale-ambiguity).

| Sequence | Distance | ATE RMSE (raw → optimized) | ATE reduction | Accepted loops | FPS | KITTI drift (raw) | KITTI drift (optimized) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 00 | 3.72 km | 8.42 m → 2.78 m | 67% | 30 | 44.4 | 1.59% | 1.27% |
| 05 | 2.21 km | 11.88 m → 3.64 m | 69.4% | 18 | 51.7 | 2.44% | 1.61% |
| 01 | 2.45 km | 16.21 m → 17.67 m | −9% (worse) | 1 | 54.5 | 3.30% | 3.37% |

KITTI drift is translational drift from the C++ baseline runs.

**Known failure case.** Sequence 01 has no true loops. The single false closure increased ATE.

![KITTI sequence 00, Python reference — ground truth, raw odometry and optimized trajectory](docs/results/sequence_00/trajectory_comparison.png)

*Sequence 00 from the Python reference (`legacy_python/`). The table reports the [C++ runs](docs/cpp_parity.json).*

### Metric scale comparison with SE(3) alignment

ATE RMSE is in metres. Lower is better. SE(3) alignment preserves scale errors.
VIO uses the raw KITTI accelerometer and gyroscope, zero time offset and an initial
speed guess of 8.5 m/s. The constant baseline assumes 0.85 m per step.

| Drive | Stage | none | constant | VIO | ground_truth |
|---|---|---:|---:|---:|---:|
| 00 | Raw | 80.73 | 58.40 | **14.36** | 8.48 |
| 00 | After loop closure | 52.34 | 29.21 | **9.22** | 2.78 |
| 05 | Raw | 44.16 | 37.85 | **36.37** | 11.95 |
| 05 | After loop closure | 37.07 | 21.62 | **16.77** | 3.75 |
| 07 | Raw | 30.78 | 18.54 | **7.77** | 5.81 |
| 07 | After loop closure | 44.68 | 27.97 | **7.77** | 2.81 |
| 09 | Raw | 35.15 | 58.91 | **5.27** | 2.74 |
| 09 | After loop closure | 36.21 | 58.92 | **4.96** | 4.31 |
| 10 | Raw | 42.13 | 28.32 | **7.01** | 3.52 |
| 10 | After loop closure | 42.13 | 28.32 | **7.01** | 3.52 |

**Only drives 09 and 10 were held out.** VIO beat constant on both, but neither
drive had a bridged IMU gap. On 05, raw VIO was only slightly better than constant
(36.37 vs 37.85 m). On 00, raw VIO ATE rose slightly from 13.77 to 14.36 m,
while ATE after loop closure improved from 11.93 to 9.22 m. VIO still trails
ground-truth scale on all five drives.

The VIO visual factor corrects a Jacobian error in GTSAM 4.2 by computing derivatives
in the same coordinate system as the measured direction error. See the
[VIO setup guide](docs/vio.md) and [diagnosis and full results](docs/results/vio/gaps.md).

---

## Table of contents

- [C++ results on KITTI](#c-results-on-kitti)
- [What this system does](#what-this-system-does)
- [Architecture](#architecture)
- [Pipeline walkthrough](#pipeline-walkthrough)
  - [1. Feature extraction](#1-feature-extraction)
  - [2. Feature matching](#2-feature-matching)
  - [3. Essential-matrix pose estimation](#3-essential-matrix-pose-estimation)
  - [4. Monocular scale ambiguity](#4-monocular-scale-ambiguity)
  - [5. Loop closure detection](#5-loop-closure-detection)
  - [6. Pose-graph optimization](#6-pose-graph-optimization)
- [Evaluation on KITTI](#evaluation-on-kitti)
- [Performance](#performance)
- [Results](#results)
- [Installation](#installation)
- [C++ build and usage](#c-build-and-usage)
- [Python reference implementation](#python-reference-implementation)
- [Dataset setup](#dataset-setup)
- [Usage](#usage)
- [Repository structure](#repository-structure)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)

---

## What this system does

Given a sequence of grayscale images from one calibrated camera, the system:

1. **Tracks** ORB features between consecutive frames.
2. **Estimates** the relative camera motion from the essential matrix, validating every
   estimate rather than trusting the solver.
3. **Accumulates** those motions into a global trajectory.
4. **Recognises** previously visited places using a bag-of-visual-words index built from the
   sequence's own descriptors.
5. **Verifies** each candidate geometrically before accepting it as a loop closure.
6. **Optimizes** the keyframe pose graph with GTSAM to redistribute accumulated drift.
7. **Evaluates** the result against KITTI ground truth with ATE, RPE and the KITTI drift
   metric, reporting raw-versus-optimized figures side by side.

---

## Architecture

```mermaid
flowchart TB
    subgraph INPUT[" "]
        DS["KITTI Odometry sequence<br/>images · calib.txt · times.txt"]
    end

    subgraph FRONTEND["Front end — per frame"]
        DET["ORB detection<br/>features/detector"]
        MATCH["Descriptor matching<br/>ratio test · cross-check · distance<br/>features/matcher"]
        EMAT["Essential matrix, MAGSAC++<br/>geometry/epipolar"]
        DEGEN["Degeneracy check<br/>homography vs essential<br/>+ stationary detection"]
        POSE["Pose recovery + validation<br/>cheirality · det(R)=+1 · rotation bound"]
        SCALE["Scale strategy<br/>odometry/scale"]
        TRAJ["Trajectory accumulation<br/>T_w_i+1 = T_w_i · T_i_i+1"]
    end

    subgraph BACKEND["Back end"]
        KF["Keyframe selection<br/>frames · distance · rotation"]
        VOCAB["Binary k-means vocabulary<br/>k-means++ seeding"]
        BOW["TF-IDF BoW retrieval<br/>+ temporal & path exclusion"]
        GEOVER["Geometric verification<br/>re-match + essential matrix"]
        LSCALE["Loop scale recovery<br/>tri-view depth ratio"]
        PG["SE(3) pose graph<br/>optimization/pose_graph"]
        OPT["GTSAM Levenberg-Marquardt<br/>Huber-robust loop factors"]
    end

    subgraph EVAL["Evaluation"]
        ALIGN["Umeyama sim3 / se3 alignment"]
        METRICS["ATE · RPE · KITTI drift"]
        OUT["metrics.json · plots<br/>diagnostics.csv · run.log"]
    end

    DS --> DET --> MATCH --> EMAT --> DEGEN --> POSE --> SCALE --> TRAJ
    TRAJ --> KF --> VOCAB --> BOW --> GEOVER --> LSCALE --> PG --> OPT
    TRAJ --> PG
    TRAJ --> ALIGN
    OPT --> ALIGN --> METRICS --> OUT

    classDef front fill:#e8f4f8,stroke:#2a6f8f,color:#123
    classDef back fill:#eef7ee,stroke:#3d7a3d,color:#123
    classDef eval fill:#fdf3e7,stroke:#a3701f,color:#123
    classDef data fill:#f3f3f5,stroke:#666,color:#123
    class DET,MATCH,EMAT,DEGEN,POSE,SCALE,TRAJ front
    class KF,VOCAB,BOW,GEOVER,LSCALE,PG,OPT back
    class ALIGN,METRICS,OUT eval
    class DS data
```

---

## Pipeline walkthrough

### 1. Feature extraction

ORB is the default detector: FAST corners with a Harris ranking, described by 256-bit BRIEF
descriptors that are rotation-aware. Binary descriptors matter here for two reasons — Hamming
matching is a POPCNT instruction rather than a floating-point dot product, and the
loop-closure database stores 32 bytes per feature instead of 512.

Configurable via `features.*`: keypoint budget, FAST threshold, pyramid levels and scale
factor, and optional CLAHE contrast equalisation for strongly backlit sequences. SIFT is
available as a drop-in alternative (`features.detector: sift`); the matcher selects the
Hamming or L2 norm automatically from the descriptor dtype, so nothing downstream changes.

*Implementation:* [`features/detector.cpp`](src/features/detector.cpp)
(Python: [`detector.py`](legacy_python/src/monocular_slam/features/detector.py))

### 2. Feature matching

Matching runs a four-stage filter cascade, because match quality is what determines whether
the essential-matrix estimate is usable at all:

| Stage | Purpose |
|---|---|
| k-NN search (k = 2), brute force | Exact nearest neighbours. At 3000 descriptors/frame the exhaustive search is not the bottleneck, and approximate search would add a second error source. |
| **Lowe's ratio test** (`d₁ < 0.75·d₂`) | The single most effective filter against repetitive structure — road markings, railings, building facades, all ubiquitous in KITTI. |
| **Mutual consistency** (cross-check) | Keeps only mutual nearest neighbours. Applied manually, since OpenCV forbids `crossCheck` together with `knnMatch`. |
| **Absolute distance ceiling** | Rejects matches that pass the relative tests but are simply poor. |

Measured on the full KITTI sequence 00 run: 2980 keypoints per frame on average survive into
1122 filtered correspondences per pair, of which 66.6% become epipolar inliers (751 per pair),
and 91.3% of those inliers then pass the cheirality test.

*Implementation:* [`features/matcher.cpp`](src/features/matcher.cpp)
(Python: [`matcher.py`](legacy_python/src/monocular_slam/features/matcher.py))

### 3. Essential-matrix pose estimation

With calibrated correspondences, the essential matrix `E` satisfies `x₂ᵀ E x₁ = 0`. It is
estimated with **MAGSAC++** and decomposed into four candidate poses, of which the cheirality
test (points in front of both cameras) selects one.

**Why MAGSAC++ rather than plain RANSAC.** MAGSAC++ marginalises over the inlier noise scale
instead of committing to one hard threshold. Measured on 250 frames of KITTI sequence 00, at
matched settings:

| Estimator | Mean rotation error | Mean translation-direction error |
|---|---:|---:|
| RANSAC, 1.0 px | 0.274° | 7.36° |
| RANSAC, 0.5 px | 0.167° | 4.58° |
| **MAGSAC++, 0.5 px** | **0.071°** | **2.19°** |

That is a ~4× reduction in per-frame rotation error, which compounds directly into trajectory
drift. The threshold was swept independently; 0.5 px is the point where accuracy plateaus
while the inlier ratio stays healthy.

**Nothing from OpenCV is taken on trust.** Every estimate must pass:

- enough surviving matches, and enough RANSAC inliers;
- all matrices finite (no `NaN`/`Inf`);
- `R` orthonormal with `det(R) = +1` — a reflection is the classic degenerate decomposition;
- enough cheirality inliers, both absolutely and as a fraction of the epipolar inliers;
- a plausible inter-frame rotation (at KITTI's 10 Hz, >30° is a solver failure, not motion).

**Degeneracy detection.** Two configurations break monocular essential-matrix estimation:
a **stationary or purely rotating** camera (with no translation, `E = [t]ₓR` collapses to zero
and RANSAC fits noise) and a **planar scene** (the road surface filling the frame leaves `E`
under-constrained). Both are detected by scoring a homography against the essential matrix on
the same correspondences and comparing via `R_H = S_H / (S_H + S_E)`:

| Motion | `R_H` | Flagged degenerate |
|---|---:|:---:|
| Forward 0.9 m | 0.39 | no |
| Forward 0.9 m + 2° yaw | 0.38 | no |
| Forward with 0.5 px noise | 0.37 | no |
| Pure rotation, 3° | 0.53 | **yes** |
| Pure rotation, 0.5° | 0.51 | **yes** |
| Stationary | 0.50 | **yes** |
| Planar scene | 0.50 | **yes** |

A parallax threshold cannot substitute for this: under pure rotation the *recovered* rotation
is itself wrong, so de-rotating by it leaves a large residual and parallax looks deceptively
healthy. Stationary frames are additionally caught by a median-optical-flow test and held at
the previous pose, which is the correct estimate rather than a fallback.

*Implementation:* [`geometry/epipolar.cpp`](src/geometry/epipolar.cpp)
(Python: [`epipolar.py`](legacy_python/src/monocular_slam/geometry/epipolar.py))

### 4. Monocular scale ambiguity

> **This is the fundamental limitation of monocular vision, and this project does not paper
> over it.**

A single moving camera observing a rigid scene **cannot recover absolute scale**. The
essential matrix is defined only up to scale, so decomposing it yields a translation
*direction* with unit norm and nothing more. A car driving 1 m past a 4 m wall produces pixel
motion identical to a model car driving 10 cm past a 40 cm wall. No amount of feature
matching or bundle adjustment resolves this — it requires information from outside the image
stream: a stereo baseline, an IMU, a wheel odometer, a known object size, or an assumption
such as constant camera height above the ground plane.

The system therefore keeps scale **strictly separate** from geometry. The pose estimator
produces unit-norm translation directions. A pluggable `ScaleEstimator` supplies the
magnitude for each step. The C++ pipeline supports four scale strategies.

| `odometry.scale_source` | What it does | Honest description |
|---|---|---|
| `ground_truth` *(default)* | Takes the per-transition translation magnitude from KITTI ground truth. | **Evaluation aid, not a SLAM capability.** Isolates rotational and directional drift — the parts monocular VO genuinely estimates — so trajectory shape and loop-closure benefit can be benchmarked. This is the standard protocol for reporting monocular VO on KITTI and must always be labelled as such. |
| `vio` | Estimates metric step lengths from visual motion and [KITTI raw IMU data](docs/vio.md). | Uses accelerometer and gyro measurements without ground truth, GPS or OXTS velocity. Withholds scale until convergence after startup or a restart. |
| `constant` | Assumes a fixed distance per frame. | Genuinely scale-free with respect to ground truth. Reasonable on constant-speed stretches, degrades badly through stops and turns. |
| `none` | Every step has unit length. | Pure monocular output. Trajectory shape is meaningful, units are arbitrary. Combined with Umeyama **sim3** alignment (which fits a global scale factor), this yields honest scale-free metrics. |

Every run records which strategy was used. `metrics.json` carries
`"scale_uses_ground_truth": true|false`, the CLI prints a warning banner, and the generated
summary attaches the caveat to any claim derived from a ground-truth-scaled run.

**Results labelled `ground_truth` are not absolute-scale monocular localization results.**

*Implementation:* [`odometry/scale.cpp`](src/odometry/scale.cpp)
(Python: [`scale.py`](legacy_python/src/monocular_slam/odometry/scale.py))

### 5. Loop closure detection

Naively comparing each keyframe against every past keyframe by brute-force descriptor
matching is O(N_kf · 3000 · 3000) Hamming comparisons per query — minutes per query by the end
of a sequence, growing quadratically. Instead each keyframe is reduced to one fixed-length
bag-of-visual-words vector, and retrieval becomes a single matrix–vector product.

**Vocabulary.** Clustered from the sequence's own ORB descriptors, using **binary k-means**:
Hamming distance with majority-vote centroids. Euclidean k-means on the raw descriptor bytes
would be meaningless, since byte `0xFF` and `0x00` differ by 8 bits but 255 units. Seeding uses
**k-means++**, which matters more than it might seem — with uniform random seeds, clustering
routinely split one true descriptor cluster across two words while merging others.

Vocabulary size was chosen by measuring true-loop retrieval on KITTI sequence 00
(1595 keyframes, 3745 ground-truth loop pairs):

| Words | Train time | Recall@5 | Candidate precision |
|---:|---:|---:|---:|
| 256 | 4.7 s | 41.2% | 6.8% |
| 512 | 9.0 s | 46.6% | 11.3% |
| **1024** | **17.4 s** | **48.5%** | **14.1%** |
| 2048 | 25.9 s | 49.0% | 15.8% |

1024 is the operating point: 2048 adds ~0.5 points of recall for 1.5× the clustering cost.

**Acceptance cascade.** A candidate must pass every stage:

1. **BoW cosine similarity**, with TF-IDF weighting so that words appearing in nearly every
   keyframe (sky, road texture, lane markings) carry no vote about *where* the camera is.
2. **Temporal and spatial exclusion** — candidates must be at least *N* keyframes older **and**
   a minimum travelled distance away. The path-distance test is what protects a stationary
   vehicle, which accumulates keyframe ids without moving.
3. **Normalised similarity** — the candidate must score a minimum fraction of the best score
   among the query's own temporal neighbours. This adapts to scene texture instead of trusting
   one absolute threshold everywhere.
4. **Descriptor re-matching** with the full front-end filter cascade.
5. **Geometric verification** — a robust essential matrix must fit those correspondences with
   enough inliers and a high enough inlier ratio. A false positive from perceptual aliasing
   will match descriptors but will not admit a single consistent camera motion.
6. **Metric plausibility** — the recovered translation magnitude (below) must be small enough
   for the two keyframes to genuinely be the same place.
7. **Cooldown** — after acceptance, detection pauses briefly so one revisit does not generate a
   burst of near-duplicate constraints.

**Recovering the loop translation magnitude.** The essential matrix gives the loop's rotation
and translation *direction*; the magnitude is unobservable, exactly as in the front end. The
obvious shortcut — take it from the odometry-estimated gap between the two keyframes — is
wrong in the most damaging possible way: **when the trajectory has drifted, that gap *is* the
drift.** Measured on sequence 00, the odometry gap across accepted loops averaged **10.9 m**
against a true separation of **2.6 m**. Feeding that in bakes the drift into the very
constraint meant to remove it, and made the optimized trajectory measurably *worse* than the
raw one.

The magnitude is instead recovered from **shared scene structure**:

1. Triangulate the loop pair's correspondences with the unit-norm relative pose — structure
   correct up to the unknown factor `s`.
2. Triangulate the query keyframe against an odometry neighbour, whose relative pose *is*
   metric — the same scene at true scale.
3. For features seen in all three views, `s = depth_metric / depth_unit`. A trimmed median
   over those ratios is the estimate.

**The recovered magnitude is also the strongest false-positive filter.** Geometric verification
cannot catch every look-alike: on a repetitive corridor — a highway with guardrails, lane
markings and uniform vegetation — two points 80 m apart look alike *and* admit a perfectly
consistent camera motion, because "straight road ahead" is a valid relative pose. Appearance
and geometry both say yes. On KITTI sequence 01 that produced nine confident detections whose
true separation was 73–108 m, and feeding them to the optimizer made ATE 29% *worse*.

The recovered magnitude breaks the tie, because a genuine revisit puts the camera within a few
metres of where it was:

| | True separation | Recovered magnitude |
|---|---|---|
| **True loops** (sequences 00, 05) | 0.3 – 14.3 m (median 1.2 m) | **0.12 – 8.58 m** |
| **False positives** (sequence 01) | 73.5 – 108.5 m | **12.9 – 27.4 m** |

The two populations do not overlap, so `max_loop_scale_m` (10 m) is a *physical plausibility*
gate rather than a numerical sanity bound. By the same reasoning, a loop whose magnitude
cannot be measured at all is one that cannot be confirmed as a revisit, so it is rejected by
default; setting `require_measured_scale: false` instead keeps it as an orientation-only
constraint with a heavily inflated translation sigma.

Note also how well the recovery itself works: on sequence 05 the estimates track ground truth
almost exactly (0.4 ↔ 0.3, 1.7 ↔ 1.7, 0.8 ↔ 0.7, 1.4 ↔ 1.4 m).

*Implementation:* [`loop_closure/database.cpp`](src/loop_closure/database.cpp),
[`loop_closure/detector.cpp`](src/loop_closure/detector.cpp)
(Python: [`database.py`](legacy_python/src/monocular_slam/loop_closure/database.py),
[`detector.py`](legacy_python/src/monocular_slam/loop_closure/detector.py))

### 6. Pose-graph optimization

The back end discards image measurements and keeps only the *relative pose constraints* they
implied:

- **Nodes** — keyframe poses `T_w_kf`, the variables being solved for.
- **Odometry edges** — the relative motion the front end integrated between consecutive
  keyframes.
- **Loop edges** — the relative pose that geometric verification recovered.

Without a loop edge the graph is a chain, and a chain has exactly one solution: the odometry
itself. Loop edges introduce **cycles** whose constraints are mutually inconsistent because of
accumulated drift, and the optimizer redistributes that inconsistency over the whole cycle
instead of leaving it concentrated at the seam.

GTSAM minimises

```
argmin_X  Σ_edges ‖ log( Z_ij⁻¹ (X_i⁻¹ X_j) ) ‖²_Σij
```

with Levenberg–Marquardt. Each residual is the SE(3) discrepancy between the measured relative
pose and the one the current estimates imply, expressed in the tangent space and weighted by
that edge's covariance.

**Noise model assumptions** (all configurable under `pose_graph.*`):

- A very tight **prior** anchors the first pose. The graph is determined only up to a global
  rigid transform, so the gauge freedom must be fixed somewhere or the linear system is rank
  deficient.
- **Odometry edges** get moderate, constant diagonal sigmas. This is a deliberate
  simplification — propagating a full covariance would need uncertainty estimates the
  essential-matrix decomposition does not provide.
- **Loop edges** get looser translation sigmas than odometry, because their magnitude comes
  from a triangulated ratio rather than direct measurement.
- **Loop factors are wrapped in a Huber kernel.** A single false positive asserts that two
  unrelated places are the same, and under pure least squares that one enormous residual can
  drag the whole trajectory with it. Huber bounds its influence — cheap insurance for a
  detector that cannot be perfect.

Sigma vectors are built **rotation-first** (`[rx, ry, rz, tx, ty, tz]`) to match GTSAM's
`Pose3` tangent-space ordering; getting that backwards silently swaps rotational and
translational confidence and produces a plausible-looking but wrong solution. Every pose is
re-projected onto SO(3) before conversion, since a VO pose that has been through thousands of
matrix products drifts far enough from orthonormal that `Rot3` rejects it.

**Propagating corrections to every frame.** The pose graph optimizes keyframes, but evaluation
compares against ground truth at every frame. Each frame receives the correction from its
*preceding* keyframe, which leaves the front end's inter-keyframe odometry exactly intact.
Blending between adjacent keyframes would distort the best local information available; the
cost is a small discontinuity at each keyframe boundary, bounded by how far the optimizer
moved that keyframe.

*Implementation:* [`optimization/pose_graph.cpp`](src/optimization/pose_graph.cpp),
[`optimization/gtsam_backend.cpp`](src/optimization/gtsam_backend.cpp)
(Python: [`pose_graph.py`](legacy_python/src/monocular_slam/optimization/pose_graph.py),
[`gtsam_backend.py`](legacy_python/src/monocular_slam/optimization/gtsam_backend.py))

---

## Evaluation on KITTI

Three complementary metric families, because each answers a different question and none is
sufficient alone.

### Trajectory alignment

An estimated trajectory lives in its own coordinate frame — it starts at the identity with an
arbitrary orientation and, for monocular VO, an arbitrary scale. Comparing raw coordinates
would measure the frame mismatch, not the quality of the estimate. **Umeyama alignment** finds
the closed-form least-squares similarity transform between the two point sets.

- **`sim3`** (7 DoF, default) also fits a global scale factor. Correct for a pure monocular
  trajectory whose scale is unobservable by construction; metrics afterwards measure trajectory
  *shape*.
- **`se3`** (6 DoF) fixes scale at 1. Appropriate when the trajectory is already metric, because
  it keeps residual scale drift visible in the error rather than absorbing it.
- **`none`** produces unaligned metrics.

Both aligned and unaligned ATE are always reported; the distinction is not cosmetic for a
monocular system.

### Metric definitions

| Metric | Definition | What it measures |
|---|---|---|
| **ATE RMSE** | RMS Euclidean distance between corresponding camera positions after alignment | Global consistency. Dominated by low-frequency drift — one early heading error inflates it for the rest of the sequence. This is the metric loop closure most visibly improves. |
| **ATE mean / median / std / min / max** | Same error distribution, other statistics | Distribution shape. `RMSE² = mean² + std²` holds exactly. |
| **RPE (translation)** | ‖translation of `(T_gt,i⁻¹T_gt,i+δ)⁻¹(T_est,i⁻¹T_est,i+δ)`‖, metres | Local accuracy, invariant to global drift — isolates front-end quality. |
| **RPE (rotation)** | Geodesic angle of the same error transform, degrees | Local rotational accuracy. |
| **Translational drift** | Translation error over 100–800 m sub-trajectories, ÷ sub-trajectory length | The KITTI leaderboard metric. Normalising by *distance* rather than frame count makes results comparable across sequences of different speed and length. |
| **Rotational drift** | Same protocol, rotation error in degrees per 100 m | Heading drift rate. |
| **Successful pose rate** | validated relative poses ÷ attempted transitions | Front-end robustness. A correctly detected stationary frame counts as a success, since holding position is the right answer there. |
| **ATE reduction** | `(ATE_raw − ATE_opt) / ATE_raw × 100` | The back end's measured contribution. |

Rotation angles use `atan2(sin θ, cos θ)` rather than `arccos` of the trace. The arccos form is
ill-conditioned near identity — its derivative is unbounded there, so ~1e-16 of rounding error
in the trace inflates to ~1e-8 rad, putting a spurious 1e-5° floor under the relative pose
error between two similar trajectories.

*Implementation:* [`evaluation/metrics.cpp`](src/evaluation/metrics.cpp),
[`evaluation/alignment.cpp`](src/evaluation/alignment.cpp)
(Python: [`metrics.py`](legacy_python/src/monocular_slam/evaluation/metrics.py),
[`alignment.py`](legacy_python/src/monocular_slam/evaluation/alignment.py))

---

## Performance

The Python reference (`legacy_python/`) times each stage with `time.perf_counter`; the totals land in
`metrics.json` under `timing.stages` and are printed to `run.log`. The overhead is two clock
reads per call, negligible against ~7 ms of ORB detection, so instrumentation is always on
rather than behind a flag.

These timings cover the full KITTI sequence 00 run (4541 frames,
single CPU core). The C++ port's throughput is in
[C++ build and usage](#c-build-and-usage).

| Stage | Total | Per call | Calls |
|---|---:|---:|---:|
| Pose estimation (MAGSAC++ E-matrix, decomposition, model selection) | 120.8 s | 26.6 ms | 4540 |
| Loop detection (re-match + verify candidates) | 86.2 s | — | 1 pass |
| Descriptor matching | 40.8 s | 9.0 ms | 4540 |
| ORB detection | 33.9 s | 7.5 ms | 4541 |
| Vocabulary training (binary k-means, 1024 words) | 17.5 s | — | 1 |
| BoW index construction | 9.0 s | — | 1 |
| **Pose-graph optimization (GTSAM LM, 1595 nodes)** | **0.08 s** | — | 1 |

Two things stand out. The back end is essentially free — 79 ms to optimize a 1595-node graph,
against roughly five minutes of front-end work; a pose graph is a far cheaper object than the
images that produced it. And pose estimation, not feature extraction, dominates: MAGSAC++
buys its 4× accuracy improvement at roughly 3× the cost of plain RANSAC, which is a trade
worth making when drift compounds over thousands of frames.

The obvious remaining bottleneck is loop-closure verification, which re-matches full
descriptor sets for every surviving candidate. A hierarchical vocabulary with a direct index
would prune most of those before matching.

---

## Results

The results table, front-end statistics and trajectory plots below come from the
[Python reference](legacy_python/). See [C++ build and usage](#c-build-and-usage) for
the comparison with the C++ port.

<!-- RESULTS:START -->
> Both implementations use `odometry.scale_source: ground_truth` for these runs. See [Monocular scale ambiguity](#4-monocular-scale-ambiguity).

### Python reference results

| Sequence | Frames | Distance | Pose rate | Loops | ATE RMSE (raw) | ATE RMSE (opt.) | ATE reduction | Drift (raw) | Drift (opt.) | Rot. drift | FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 4541 | 3.72 km | 99.8% | 30 | 8.42 m | 2.70 m | 68.0% | 1.59% | 1.25% | 0.837 | 14.0 |
| 01 | 1101 | 2.45 km | 99.9% | 1 | 16.21 m | 17.67 m | -9.0% | 3.30% | 3.37% | 0.987 | 15.8 |
| 05 | 2761 | 2.21 km | 99.6% | 18 | 11.88 m | 4.03 m | 66.1% | 2.44% | 1.71% | 1.180 | 15.1 |

### Front-end statistics (Python reference)

| Sequence | Keyframes | Avg. features/frame | Avg. matches/pair | Avg. RANSAC inlier ratio |
|---:|---:|---:|---:|---:|
| 00 | 1595 | 2980 | 1122 | 66.6% |
| 01 | 923 | 2698 | 931 | 71.7% |
| 05 | 972 | 2979 | 1168 | 66.3% |

### Highlights

- **C++ with ground-truth scale** reduced sequence 00 ATE RMSE by **67%**, from 8.42 m to **2.78 m**, after loop closure and pose-graph optimization.
- **C++** processed the full pipeline at **44–54 FPS** on CPU across the three sequences, including loop closure and optimization.
- **Python reference** runs reached 2.70 m optimized ATE RMSE (68.0% reduction) and 1.25% optimized translational drift on sequence 00.

### Where it does not help

- **Sequence 01**: optimization made ATE *worse* (16.21 m -> 17.67 m, -9.0%) from 1 accepted loop closure.

  KITTI sequence 01 is a fast highway drive that contains **no true loops**, so the
  correct number of closures is zero. Its repetitive corridor (guardrails, lane
  markings, uniform vegetation) defeats appearance matching *and* geometric
  verification, because forward motion along a straight road is a consistent camera
  motion between any two points on it. The metric-plausibility gate removes most such
  detections; the residual ones remain a known limitation, and switchable constraints
  or GNC would be the proper fix.

### Trajectories (Python reference)

**Sequence 00**

![Ground truth vs raw VO vs optimized SLAM — KITTI sequence 00](docs/results/sequence_00/trajectory_comparison.png)

*Ground truth vs raw VO vs optimized SLAM.*

![Accepted loop-closure edges — KITTI sequence 00](docs/results/sequence_00/loop_closures.png)

*Accepted loop-closure edges.*

![Position error against distance travelled — KITTI sequence 00](docs/results/sequence_00/error_over_time.png)

*Position error against distance travelled.*

**Sequence 01**

![Ground truth vs raw VO vs optimized SLAM — KITTI sequence 01](docs/results/sequence_01/trajectory_comparison.png)

*Ground truth vs raw VO vs optimized SLAM.*

![Accepted loop-closure edges — KITTI sequence 01](docs/results/sequence_01/loop_closures.png)

*Accepted loop-closure edges.*

![Position error against distance travelled — KITTI sequence 01](docs/results/sequence_01/error_over_time.png)

*Position error against distance travelled.*

**Sequence 05**

![Ground truth vs raw VO vs optimized SLAM — KITTI sequence 05](docs/results/sequence_05/trajectory_comparison.png)

*Ground truth vs raw VO vs optimized SLAM.*

![Accepted loop-closure edges — KITTI sequence 05](docs/results/sequence_05/loop_closures.png)

*Accepted loop-closure edges.*

![Position error against distance travelled — KITTI sequence 05](docs/results/sequence_05/error_over_time.png)

*Position error against distance travelled.*

_Regenerate with `python scripts/report.py --update-readme`._
<!-- RESULTS:END -->

---

## Installation

```bash
git clone https://github.com/sohamkundu27/Monocular-Visual-SLAM-Localization.git
cd Monocular-Visual-SLAM-Localization
```

The C++ build is the main implementation; see [C++ build and usage](#c-build-and-usage). The
Python reference has its own setup in
[Python reference implementation](#python-reference-implementation).

## C++ build and usage

The C++17 pipeline is the top-level CMake project (`include/mvslam/`, `src/`, `apps/`,
`tests/test_*.cpp`). It mirrors the Python module structure one-to-one and is checked for
numerical parity against the Python implementation using golden fixtures in `tests/golden/`.
Every number in this section was measured from the C++ build; anything not measured is
reported as n/a, never copied from the Python results.

**Dependency versions.** These match what the Python reference runs against, so the front end
calls the same OpenCV code with the same LAPACK and IPP back ends:

| Dependency | Version | Why this version |
|---|---|---|
| OpenCV | 4.13.0 | `cv2.__version__` of the `opencv-python` 4.13.0.92 wheel |
| OpenBLAS | 0.3.15 | the BLAS/LAPACK bundled in that wheel (OpenCV's LAPACK HAL) |
| GTSAM | 4.2.2 | the `gtsam` 4.2.2 wheel (Python pin `>=4.2,<4.3`) |
| Boost | 1.87.0 | the Boost bundled in that `gtsam` wheel |
| Eigen | 3.4.0 | GTSAM built with `GTSAM_USE_SYSTEM_EIGEN=ON` |
| yaml-cpp, nlohmann_json, CLI11, GoogleTest | 0.8.0, 3.11.3, 2.4.2, 1.14.0 | fetched by CMake if not installed |

OpenCV is configured like the wheel wherever that can change results: IPP ICV on, LAPACK via
OpenBLAS on, Eigen **off**, pthreads backend, SSE3 baseline with runtime dispatch, no fast-math.
`tools/build_deps.sh` builds all of this from source into a user-local prefix, no root needed:

```bash
tools/build_deps.sh                       # -> $HOME/opt/mvslam-deps/install
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=$HOME/opt/mvslam-deps/install \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -j 8 --output-on-failure
```

OpenBLAS needs a Fortran compiler for its LAPACK; pass `FC=/path/to/gfortran` if it is not on
`PATH`. `-DMVSLAM_NATIVE=ON` enables `-march=native`. It is off by default because it changes
floating-point results (FMA contraction) and must match how GTSAM was compiled. Other options:
`-DMVSLAM_WERROR=ON` turns warnings into errors (CI uses it), and
`-DMVSLAM_KITTI_DATASET=/path/to/KITTI/dataset` (or the `MVSLAM_KITTI_DATASET` environment
variable) enables the KITTI parity tests, which otherwise skip.

The suite has 588 CTest cases. All 522 Python tests have a C++ counterpart, mapped in
[`tests/TEST_PORTING.md`](tests/TEST_PORTING.md). Tests that assert bit-level parity with the
Python/cv2 4.13 reference skip themselves when built against a different OpenCV major.minor, as
in CI, which uses Ubuntu's OpenCV 4.6.

**Command line.** The four executables take the same flags, defaults and exit codes as the
Python scripts, including repeatable `--set section.key=value` overrides. Unknown config keys
are rejected. Run them from the repository root so the default `configs/kitti.yaml` and
`outputs/` paths resolve:

```bash
# Full SLAM: writes metrics.json, diagnostics.csv, KITTI-format trajectories,
# config.resolved.yaml, run.log and the figures to outputs/sequence_00/
build/run_slam -s 00 --dataset-path /path/to/KITTI/dataset --config configs/kitti.yaml

# Visual odometry only, or a 300-frame smoke run
build/run_vo -s 05 --dataset-path /path/to/KITTI/dataset
build/run_slam -s 00 --dataset-path /path/to/KITTI/dataset --max-frames 300

# Re-score saved trajectories, and regenerate the metrics summary
build/evaluate outputs/sequence_00/trajectory_raw.txt \
    --compare outputs/sequence_00/trajectory_optimized.txt -s 00 --dataset-path /path/to/KITTI/dataset
build/report --outputs outputs
```

The output files have the same names, formats and `metrics.json` schema as the Python ones. The
`environment` block reports the C++ compiler and the OpenCV, GTSAM and Eigen versions. Figures
are drawn with OpenCV into PNGs, and each one also gets a `<name>_data.csv` holding the plotted
series.

**Parity with Python on full KITTI sequences.** These are measured C++ runs with the default
config (`scale_source: ground_truth`), checked by
[`tools/compare_kitti.py`](tools/compare_kitti.py) against the Python reference runs committed
in `tests/golden/kitti/`. Raw results are in [`docs/cpp_parity.json`](docs/cpp_parity.json).

| Sequence | Frames | Raw position max abs diff | ATE raw, C++ / Python | ATE optimized, C++ / Python | Loops, C++ / Python |
|---:|---:|---:|---:|---:|---:|
| 00 | 4541 | 5.0e-08 m | 8.4175 / 8.4175 m | 2.7759 / 2.6978 m (+2.9%) | 30 / 30 |
| 01 | 1101 | 5.0e-07 m | 16.2054 / 16.2054 m | 17.6665 / 17.6665 m (0%) | 1 / 1 |
| 05 | 2761 | 5.0e-08 m | 11.8763 / 11.8763 m | 3.6362 / 4.0293 m (−9.8%) | 18 / 18 |

The raw visual odometry is the same up to the `%.9e` export rounding of the reference, and the
per-sequence odometry counts (pose rate, failures, statuses) are identical. The back end can
differ slightly for one reason: the loop-closure vocabulary is trained with binary k-means
seeded from `std::mt19937_64` rather than NumPy's generator. It is statistically equivalent by
design, not bit-identical. The bounds are 10% on ATE and 15% on loop count, and every sequence
is inside them.

**Throughput.** Measured on an Intel Core i9-12900K (24 hardware threads). FPS is
`runtime_fps` from `metrics.json`: frames divided by the pipeline's wall-clock runtime (VO,
loop closure and optimization, every frame processed). For each run, the whole process's wall
time from `/usr/bin/time` was within 0.5 s of that runtime.

| Sequence | C++ FPS | C++ runtime | C++ FPS, sequential front end | Python FPS (same machine) |
|---:|---:|---:|---:|---:|
| 00 | 44.4 | 102.2 s | 18.1 | 16.5 |
| 01 | 54.5 | 20.2 s | 22.1 | 17.8 |
| 05 | 51.7 | 53.4 s | 19.6 | 17.4 |

Detection, matching and two-view pose estimation depend only on the two images, so the front
end runs them for a batch of frames on worker threads. `MVSLAM_NUM_THREADS` sets the thread
count; it defaults to the hardware concurrency, and `1` gives a plain sequential loop. All
order-dependent work stays sequential: scale lookup, trajectory accumulation, keyframes, loop
closure and the pose graph. The output therefore does not depend on the thread count. Full runs
of 00, 01 and 05 are bit-identical to the sequential build (sequential-build results in
[`docs/cpp_parity_sequential.json`](docs/cpp_parity_sequential.json)), and a CTest case checks
this on every build. Because the per-stage `timing.stages` totals for detect, match and pose
are summed across threads, they can exceed the wall-clock runtime.

## Python reference implementation

The original Python implementation lives in [`legacy_python/`](legacy_python/) (package,
scripts, pytest suite, `pyproject.toml`, `requirements.txt`). It is kept as the oracle for the
C++ port: [`tools/export_golden.py`](tools/export_golden.py) runs it to regenerate
`tests/golden/`, and [`tools/test_porting_report.py`](tools/test_porting_report.py) checks that
every Python test has a C++ counterpart. It requires **Python 3.10+**:

```bash
python3 -m venv .venv
.venv/bin/pip install -r legacy_python/requirements.txt
.venv/bin/pip install -e legacy_python

(cd legacy_python && ../.venv/bin/python -m pytest -q)   # synthetic data, no download needed
.venv/bin/python legacy_python/scripts/run_slam.py --help
```

> **NumPy pin.** `gtsam` 4.2 wheels are compiled against the NumPy 1.x ABI, so the whole stack
> is held below NumPy 2.0. This is specified in `legacy_python/pyproject.toml` and
> `legacy_python/requirements.txt`.

Run the scripts from the repository root, so the shared `configs/kitti.yaml` and `outputs/`
resolve. They take the same flags as the C++ executables:
`legacy_python/scripts/{run_slam,run_vo,evaluate,report}.py`.

---

## Dataset setup

Download the **KITTI Odometry** grayscale images and ground-truth poses from the
[official page](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) (registration
required):

- `data_odometry_gray.zip` — left/right grayscale images (~22 GB)
- `data_odometry_poses.zip` — ground-truth poses for sequences 00–10
- `data_odometry_calib.zip` — calibration files

Unzip into a single root so the layout is:

```
<KITTI_ROOT>/
├── sequences/
│   ├── 00/
│   │   ├── calib.txt
│   │   ├── times.txt
│   │   ├── image_0/      # left grayscale — the monocular SLAM camera
│   │   │   ├── 000000.png
│   │   │   └── ...
│   │   └── image_1/
│   └── ...
└── poses/
    ├── 00.txt
    └── ...
```

Sequences 00–10 ship with ground truth; 11–21 are the held-out test split. The pipeline runs
on those too, and reports trajectory metrics as `null` rather than inventing them.

Point the tools at `<KITTI_ROOT>` with `--dataset-path`, or set `dataset.path` in
`configs/kitti.yaml`. **No dataset files are ever written into this repository.**

---

## Usage

The examples use the C++ executables from `build/`. The Python reference takes the same flags:
replace `build/<tool>` with `python legacy_python/scripts/<tool>.py`.

### Full SLAM

```bash
build/run_slam \
    --sequence 00 \
    --dataset-path /path/to/KITTI/dataset \
    --config configs/kitti.yaml
```

Writes to `outputs/sequence_00/`:

| File | Contents |
|---|---|
| `metrics.json` | Every measured metric, plus provenance and per-stage timings |
| `trajectory_raw.png` | Raw VO against ground truth (top-down x–z) |
| `trajectory_optimized.png` | Post-optimization trajectory against ground truth |
| `trajectory_comparison.png` | Ground truth, raw and optimized overlaid |
| `trajectory_3d.png` | 3D view, where vertical drift is visible |
| `loop_closures.png` | Accepted loop edges drawn on the trajectory |
| `error_over_time.png` | Per-frame position error against distance travelled |
| `diagnostics.png` | Matches, inlier ratio, rotation and cumulative failures |
| `diagnostics.csv` | Per-frame front-end record |
| `trajectory_raw.txt`, `trajectory_optimized.txt` | KITTI-format poses (readable by `evo`) |
| `config.resolved.yaml` | Fully resolved config, for reproducibility |
| `run.log` | Complete run log |

### Other entry points

```bash
# Visual odometry only (no loop closure, no optimization)
build/run_vo --sequence 05 --dataset-path /path/to/KITTI/dataset

# Quick smoke run on 300 frames
build/run_slam -s 00 --dataset-path /path/to/KITTI/dataset --max-frames 300

# Genuinely scale-free monocular, no ground-truth assistance
build/run_slam -s 00 --dataset-path /path/to/KITTI/dataset \
    --set odometry.scale_source=none

# Re-score saved trajectories without re-running the pipeline
build/evaluate outputs/sequence_00/trajectory_raw.txt \
    --compare outputs/sequence_00/trajectory_optimized.txt \
    --sequence 00 --dataset-path /path/to/KITTI/dataset

# Regenerate the metrics summary from completed runs
build/report --outputs outputs
```

### Configuration

Every tunable lives in [`configs/kitti.yaml`](configs/kitti.yaml), typed and validated by
[`config.hpp`](include/mvslam/config.hpp) (Python:
`legacy_python/src/monocular_slam/config.py`). Unknown keys are **rejected**, not ignored — a
typo that silently reverts a threshold to its default is very hard to spot in an experiment log.

Override anything from the command line:

```bash
build/run_slam -s 00 --dataset-path /path/to/kitti \
    --set features.max_features=4000 \
    --set odometry.ransac_threshold_px=0.75 \
    --set loop_closure.min_inliers=60
```

Runs are deterministic: the C++ build seeds its `std::mt19937_64` and OpenCV's RNG from
`runtime.seed`, and the output does not depend on `MVSLAM_NUM_THREADS`. The Python reference
seeds Python, NumPy and OpenCV the same way.

---

## Repository structure

```
.
├── CMakeLists.txt                    # top-level C++17 build
├── cmake/Dependencies.cmake          # OpenCV, GTSAM, Eigen + fetched libraries
├── configs/
│   └── kitti.yaml                    # all tunables, typed and validated (shared)
├── apps/                             # run_slam, run_vo, evaluate, report executables
├── include/mvslam/                   # public headers, one per Python module
│   ├── config.hpp  pipeline.hpp  reporting.hpp  errors.hpp
│   ├── cli/                          # argument parsing and entry points
│   ├── compat/                       # Python-identical float/JSON/YAML/CSV/NumPy behaviour
│   ├── datasets/                     # KITTI calib.txt, sequence loader, ground truth
│   ├── features/                     # ORB / SIFT detector, matcher filter cascade
│   ├── geometry/                     # SE(3)/SO(3), Trajectory, essential matrix + degeneracy
│   ├── odometry/                     # scale strategies, front end + trajectory accumulation
│   ├── loop_closure/                 # binary vocabulary, TF-IDF BoW, retrieval + verification
│   ├── optimization/                 # SE(3) pose graph, GTSAM factor graph and solver
│   ├── evaluation/                   # Umeyama sim3/se3, ATE/RPE/KITTI drift, OpenCV plots
│   └── utils/                        # logging, seeding, timing
├── src/                              # implementations, same layout as include/mvslam/
├── tests/
│   ├── test_*.cpp                    # GoogleTest suite, runs without the KITTI download
│   ├── TEST_PORTING.md               # every Python test -> its C++ counterpart
│   ├── support/                      # golden loader, synthetic scenes, test utilities
│   └── golden/                       # fixtures exported from the Python reference
├── tools/
│   ├── build_deps.sh                 # builds OpenCV/OpenBLAS/GTSAM/Boost/Eigen locally
│   ├── export_golden.py              # regenerates tests/golden/ from legacy_python/
│   ├── golden_recorder.py            # pytest plugin recording per-test random data
│   ├── test_porting_report.py        # regenerates tests/TEST_PORTING.md
│   └── compare_kitti.py              # full-sequence C++ vs Python parity check
├── legacy_python/                    # the original Python implementation (reference)
│   ├── pyproject.toml  requirements.txt
│   ├── scripts/                      # run_slam.py  run_vo.py  evaluate.py  report.py
│   ├── src/monocular_slam/           # the Python package
│   └── tests/                        # the 522-test pytest suite
├── docs/
│   ├── results/                      # published figures the README renders
│   └── cpp_parity*.json              # measured C++ vs Python full-sequence parity
└── outputs/                          # git-ignored, except the metrics summary
    └── sequence_XX/                  # one directory per benchmark run
```

---

## Design decisions

**Scale is separated from geometry.** The pose estimator only ever produces unit-norm
directions. Everything about magnitude lives behind a `ScaleEstimator` interface, so swapping
in a stereo, IMU or ground-plane estimator touches one object. It also makes it structurally
impossible to accidentally claim metric accuracy from a scale-free run.

**Failures are recorded, not hidden.** A 4541-frame sequence *will* contain transitions that
cannot be solved. Each resolves to `ok`, `stationary` (the correct estimate when the vehicle is
stopped) or `failed` (constant-velocity prediction, counted against the success rate). All
three land in `diagnostics.csv`.

**OpenCV output is validated.** `findEssentialMat` can return `None`, a stack of candidate
matrices, or `NaN`; `recoverPose` can return a reflection. Each is checked explicitly rather
than discovered as a corrupted trajectory 2000 frames later.

**Thresholds were measured, not guessed.** The MAGSAC++ switch, the 0.5 px threshold, the
1024-word vocabulary, the raised cheirality distance and the 10 m loop-plausibility gate each
came from a measurement on real KITTI frames; the numbers are in this README and in the code
comments.

**Loop translation scale.** Early loop edges used the distance between keyframes in the
odometry trajectory, which carried accumulated drift into the constraints and made the
optimized trajectory worse than raw odometry. The [detector](src/loop_closure/detector.cpp)
now triangulates the loop pair with unit translation and the query keyframe with a nearby
odometry keyframe at metric scale. For features visible in all three views, the trimmed
median of metric depth divided by unit-scale depth in the query frame gives the
[loop translation magnitude](#5-loop-closure-detection).

**The pose graph is framework-agnostic.** `PoseGraph` is plain Eigen (NumPy in the Python
reference) with its own validation and residual diagnostics. `optimization/gtsam_backend` is
the only module that uses GTSAM; `version.cpp` includes it only to report its version. In the
Python reference, `gtsam_backend.py` imports GTSAM lazily, so the front end and metrics work
without it.

**Structural problems are caught before the solver sees them.** Disconnected components, invalid
SE(3), self-loops and non-positive sigmas produce an actionable message instead of GTSAM's
`IndeterminantLinearSystemException` from deep inside the linear algebra.

**Unmeasured values are `null`.** No metric is ever defaulted or estimated. The summary
generator refuses to build a claim from a value that was not measured.

---

## Limitations

- **Metric scale needs additional information.** A monocular camera alone cannot
  recover [absolute scale](#4-monocular-scale-ambiguity). VIO uses an IMU, but
  straight, constant-speed motion can leave scale unobservable. IMU gaps can also
  cause large errors. The default benchmark takes step lengths from ground truth.
- **No bundle adjustment.** Poses are refined by pose-graph optimization only; landmarks are
  triangulated for scale recovery and degeneracy checks, but never jointly optimized. Full
  local BA would tighten the front end considerably.
- **Two-view front end.** Motion comes from consecutive image pairs, not a persistent local
  map. There is no feature-track lifetime longer than one frame pair, so no multi-view
  constraint stabilises the estimate.
- **Sequence-specific vocabulary.** Clustered from each sequence's own descriptors, which keeps
  the project self-contained but is not transferable. A deployment would train once offline on
  a large corpus.
- **Flat vocabulary.** A single-level 1024-word vocabulary, not a hierarchical DBoW2 tree.
  Recall@5 for true loops is ~48% on sequence 00; a hierarchical vocabulary with direct-index
  filtering would do better.
- **Repetitive scenes still stress loop closure.** On a highway, appearance retrieval *and*
  geometric verification both accept places 80 m apart. The metric-plausibility gate catches
  them here, but it is a last line of defence: a scene where a look-alike also sits within a
  few metres of the query would defeat it. Sequence 01 has no true loops, so the system's
  correct behaviour there is to find none.
- **Constant diagonal noise models.** Real per-edge covariances from the estimator would weight
  the graph better than hand-set sigmas.
- **No relocalization or map persistence.** The system runs one sequence start to finish; it
  cannot recover from total tracking loss, nor save and reload a map.
- **CPU only.** There is no GPU acceleration. The C++ front end runs detection, matching
  and two-view pose estimation across CPU threads. `MVSLAM_NUM_THREADS` sets the thread count.

---

## Future improvements

1. **Local bundle adjustment** over a sliding window of keyframes and landmarks — the largest
   single accuracy win available, and the main structural gap versus ORB-SLAM.
2. **Persistent feature tracks** across multiple frames, replacing pairwise matching with
   multi-view constraints.
3. **Sim(3) loop constraints** so scale drift is corrected by the optimizer rather than
   sidestepped, which is what monocular ORB-SLAM does.
4. **Ground-plane scale estimation** — assume a known camera height, fit the road plane, and
   recover genuine metric scale from images alone.
5. **Hierarchical vocabulary** (DBoW2-style tree with a direct index) for better recall and
   faster verification.
6. **Uncertainty-aware noise models**, propagating the essential-matrix covariance into edge
   weights.
7. **Switchable constraints or GNC** for loop edges, letting the optimizer disable false
   positives outright rather than merely down-weighting them.
8. **Improve VIO recovery** after IMU gaps and during weakly observable motion.
   The existing front end already preintegrates IMU measurements.

---

## References

- H. Longuet-Higgins, *A computer algorithm for reconstructing a scene from two projections*,
  Nature, 1981.
- D. Nistér, *An efficient solution to the five-point relative pose problem*, IEEE TPAMI, 2004.
- S. Umeyama, *Least-squares estimation of transformation parameters between two point
  patterns*, IEEE TPAMI, 1991.
- A. Geiger, P. Lenz, R. Urtasun, *Are we ready for Autonomous Driving? The KITTI Vision
  Benchmark Suite*, CVPR, 2012.
- J. Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS, 2012.
- D. Gálvez-López, J. D. Tardós, *Bags of Binary Words for Fast Place Recognition in Image
  Sequences*, IEEE T-RO, 2012.
- R. Mur-Artal, J. M. M. Montiel, J. D. Tardós, *ORB-SLAM: A Versatile and Accurate Monocular
  SLAM System*, IEEE T-RO, 2015.
- D. Barath et al., *MAGSAC++, a fast, reliable and accurate robust estimator*, CVPR, 2020.
- F. Dellaert, *Factor Graphs and GTSAM: A Hands-on Introduction*, 2012.

---

## License

MIT
