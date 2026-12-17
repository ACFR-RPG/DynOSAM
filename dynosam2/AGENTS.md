# AGENTS.md — dynosam2 (research core, Tier 1)

DynoSAM 2 is a real-time stereo/RGB-D (+ optional IMU) Dynamic SLAM pipeline.
It is **unfinished and under active development**, and is being deployed on
embedded (Jetson) platforms. Everything here is Tier 1 except visualisation
(`FrontendViz`, `DynamicSlamVisualizer`).

Read the repository `AGENTS.md` first for notation (`X_W_k`, `L_W_k`,
`H_W_km1_k`, `G_i_ij`, ...).

## Layout

```
include/dynosam2/
  DynamicSlam.hpp            top-level per-frame pipeline (spinOnce)
  common/                    interface/module base, parameters, shared types
  frontend/                  tracking, geometry, PnP/RANSAC, flow refinement, keyframing
  estimator/                 VIO sliding window, per-object graphs, full iSAM2 graph
src/ ...                     same structure
params/                      dynosam2.yaml (estimator/IMU), debug.flags (GFlags)
test/                        gmock tests (FeatureBlockContainer, flow benchmark, ...)
```

ROS2 entry point lives in `../dynosam2_ros` (`Dynosam2Node`), which builds the
sensor rig / data provider, then pushes `dyno::VIFrontendInput` into
`DynamicSlam` and pulls `PublicationData` out for visualisation/logging.

## Per-frame data flow (`DynamicSlam::spinOnce`)

Verified from `src/DynamicSlam.cc` and `src/frontend/Frontend.cc`.

1. **Input**: `VIFrontendInput` = `ImageContainer` (RGB/stereo/depth, optional
   detections) + IMU measurements between the previous and current frame.
2. **First frame**: detect/track, compute geometry, create a `ViFrame` (static)
   and a `DoFrame` per object; initialise the VIO state (gravity-aligned from
   the accelerometer if IMU is enabled and `attempt_initial_pose_alignment`,
   else identity). First frame is a keyframe.
3. **Motion prediction** (`Frontend::predictFromMotion`): IMU preintegration
   (`ImuError`) if IMU present, else constant velocity
   (`RelativePoseError`, hand-set covariance). Gives a predicted pose and
   `R_k_km1`, used to warp the previous keypoints before optical flow.
4. **Detect and track** (`FeatureTracker`): object detection/segmentation
   (`dynosam_nn` or provided masks), GFTT detection per object/background with
   ANMS, sparse LK optical flow (CPU or CUDA) with forward-backward check.
   Output: `FeatureBlockContainer` (SoA, one contiguous block per object).
5. **Geometry** (`GeometryUpdater::calcPoints`): per-object
   `FeatureBlockGeometry` with 3D points in the camera frame from depth (RGB-D)
   or stereo matching with a two-view geometry check.
6. **Parallel solves** (TBB task group):
   - **VO** (`Frontend::solveVisualOdometry`): 3D(k-1)-2D(k) PnP RANSAC
     (OpenGV) against the previous frame's points → `FlowRefinement` → pose
     `X_W_k = X_W_km1 * T_ij`. If RANSAC fails, the motion prediction is used.
     Zero-velocity detection (median flow < 1.5 px) skips map updates.
     Keyframe decision → triangulate new landmarks → outlier removal →
     windowed BA (`VioGraphEstimator::optimize`, full or states-only).
   - **Per object** (`Frontend::solveObjectOdometry`): PnP RANSAC on object
     points gives `G_i_ij`; then **waits for the VO pose** via `AyncVO`
     (condition variable). Converts to `H_W_ij = X_W_j * G_i_ij * X_W_i^-1`.
     On first state: anchor keyframe with pose at the point centroid (identity
     rotation) after statistical outlier removal. Keyframe decision → landmarks
     stored in the object frame (`m_L`) → `DoGraphEstimator::optimize`.
7. **Bookkeeping**: prune VIO keyframes (`num_static_keyframes`), optionally
   feed keyframe measurements to `FullGraph` (iSAM2 in its own thread,
   `--use_fullgraph`), sync results back, push `PublicationData` and viz data.

## Estimators (`estimator/`)

- `BaGraph` — observation graph (`StereoBaMap`, measurements accepted into BA)
  + frames; `States<STATE>` keyed by `FrameId`; `LandmarkMap`.
  `BaProblemInterface` holds the per-solve `NonlinearFactorGraph`/`Values`,
  optional time budget (`setOptimisationTimeLimit`, min iterations).
- `VioGraph(Estimator)` — static/ego sliding window: states
  `VioGraphState{pose_W, velocity_W, bias, is_keyframe}`, stereo factors to
  world landmarks. With an IMU the window also has velocity and bias
  variables at every window frame, linked by `CombinedImuFactor`s merged from
  the frames' preintegrations (`addImuFactors`); the oldest frame keeps yaw and
  position fixed (roll/pitch weak), a weak velocity prior, and a bias prior
  centred on the bias reference (estimate of the newest keyframe that left
  the window, sigma from the random walk since then). No marginalisation in
  the window (owner decision): the full smoother is meant to keep the
  long-term estimate. Without an IMU the BA has poses and landmarks only.
- `DoGraph(Estimator)` — one per object. States `DOGraphState{L_W_k,
  H_W_KF_k, keyframe_status}`; the frame-to-frame motion `H_W_km1_k` and the
  body velocity are computed from consecutive poses (`getMotion`,
  `getBodyVelocity`), never stored, so they follow BA refinements; at an
  anchor keyframe (object frame redefined) there is no motion into it. Optimisation (decoupled from the
  camera): camera poses `X_W_k` are **fixed** inputs from VIO; variables are
  motions `H_W_B_k` relative to a base frame `B` and landmarks `m_L`;
  factors are `StereoHybridMotionFactor2` (Huber) + a prior (identity) on the
  base motion + `HybridSmoothingFactor` over the last three motions.
  Rotation is re-normalised when re-expressing motions (see the long comment in
  `DoGraph.cc` on orthogonality drift).
  **Design decision (owner-confirmed):** camera and object estimation are
  intentionally decoupled on the real-time path so each object is solved in
  parallel within its own time budget. Treat "camera poses are fixed in object
  solves" as an invariant to protect, not a bug to fix.
- `FullGraph` — incremental full-history problem (iSAM2) run asynchronously;
  currently static/VO measurements only. **Coupling camera and objects here is
  the current research direction**; the owner has an existing plan for it.
  Don't design or implement this coupling on your own; ask first, and work from
  the owner's plan.
- `SlamBackend` — owns VIO, full graph and the `ObjectId → DoGraphEstimator`
  map; query API used by ROS/visualisation.

## Invariants and assumptions to preserve

- Frames are processed strictly in order and the reference frame is `k-1`
  (`CHECK_EQ(previous_frame_id, frame_id - 1)` in VO).
- Every frame gets a VIO state, even with no visual tracks (propagated from
  motion), so IMU measurements always span `k-1 → k`.
- Object solves must not read the current camera pose before
  `AyncVO::vo_ready`; VO must always notify (valid or invalid) or object threads
  deadlock.
- `FeatureBlockContainer` blocks are contiguous per object; `inlier` flags are
  written by several stages and the container is reduced to inliers at the end
  of `spinOnce`. Index mapping is `TrackletId → local index → fc index`.
- Object landmarks are stored in the object (anchor) frame, static landmarks in
  `W`.
- VIO window (owner-confirmed): the keyframe decision, triangulation and the
  windowed BA all use the **same active keyframe set** (`local_keyframes_` / `localKeyframes()`, at most
  `num_static_keyframes`); BA adds `k-1` and `k`. Pruning happens **after** BA,
  so a new keyframe's landmarks are refined with every keyframe they were
  triangulated against (the window can briefly hold `num_static_keyframes + 1`
  keyframes).
- Multithreading: VO and object solves run concurrently; only the VIO pose
  getters/setters are mutex-protected. Do not add cross-thread writes casually.

## Code guidelines (owner-stated)

- **Comments:** functions and classes get `/** */` blocks (owner: more
  readable): a one-line `@brief`, then a blank line and the details (math,
  frames, units, assumptions), then `@param` for every parameter (`[out]` for
  outputs) and `@return`. Member variables get `//!` line comments.
- **GFlags for finalised parameters go through `DebugParams`**
  (`common/Parameters.hpp`): the `DEFINE_*` lives in `Parameters.cc`, the
  `DebugParams` constructor copies it into a field, and the rest of the
  program reads the parameter struct, never `FLAGS_*`. During development a
  `FLAGS_*` may be used directly anywhere, for fast prototyping and testing;
  move it into `DebugParams` once the parameter is kept. For Tier 1 code the
  owner says when a parameter is kept: do not finalise one on your own.

## Known gaps (from TODOs in code)

Angular velocity not propagated; intermediate (non-window) frames get
finite-difference velocities; the window's velocity prior is hand-set; loop
closure missing; map matching (`matchToVioMap`, `--enable_vio_matching`) is
off by default; it matches against the support views (recent keyframes plus
spatial support views from `KeyframeSpatialIndex` (`common/SpatialIndex`), `--vio_matching_spatial_support_views`)
and has no loop closure (with the full graph and spatial support views it
reduced parking_lot APE by ~33%, Dec 2026 tests); object full-graph integration incomplete; `FlowRefinement` and
keyframe heuristics have hard-coded thresholds; `StateEstimate` is an empty
placeholder (outputs go through `PublicationData`). Full-graph sync cost on the
frontend thread grows with trajectory length (the snapshot in
`FullGraph::optimize` and the copy in `synchronise` touch every frame and
landmark: ~1.3 us/frame on the desktop, negligible now, unbounded on long runs;
TODO in `FullGraph.cc`).

## Tests

`ament_add_gmock(dynosam2_test ...)` — `colcon test --packages-select dynosam2`.
Test coverage of the estimators is thin; when changing Tier 1 behaviour, say
what was and was not verified (unit test, dataset run, none).
