# AGENTS.md — DynOSAM repository

Context for coding agents working in this repository. Read this first, then the
package-level `AGENTS.md` for the package you are changing (currently
`dynosam2/AGENTS.md`).

## What this project is

DynOSAM is a PhD research codebase (Jesse Morris, ACFR Robotic Perception Group)
for **Dynamic SLAM**: estimating camera (ego) poses, static background structure,
and the poses/motions and point maps of independently moving objects from
stereo / RGB-D (optionally + IMU) data. It is built on GTSAM and ROS2.

Papers implemented here (see `README.md`): DynoSAM (T-RO 2025), Online Dynamic
SLAM with Incremental Smoothing and Mapping (RA-L submission 2025), and the
coordinate-frames work (ICRA 2024).

## Two generations of the system

| Package | Status | Role |
|---|---|---|
| `dynosam/` | Mature, published (T-RO / RA-L results). | **DynoSAM 1**: modular frontend + many backend formulations (full-batch, sliding-window, incremental). Driven by `dynosam_ros`. |
| `dynosam2/` | **Active development, unfinished.** Main focus. | **DynoSAM 2**: a real-time Dynamic VIO/SLAM pipeline designed to run on embedded platforms (Jetson). Driven by `dynosam2_ros`. |

New work goes into `dynosam2` unless told otherwise; dynosam2 development is
the priority.

`dynosam/` (v1) is a **frozen reference** (owner-confirmed): read it to
understand the published method, but change it only when asked. The hard
requirement is that **every package still compiles**, including `dynosam` and
`dynosam_ros`, after a change to shared packages (`dynosam_common`,
`dynosam_opt`, `dynosam_sensors`, ...). Prefer backwards-compatible changes to
shared code; if a dynosam2 change would break v1 (API or behaviour), stop and
present the options (e.g. add alongside instead of modifying, adapt v1
minimally, or move the code into dynosam2) rather than choosing silently.

## Package map

Build order roughly follows this table (top = fewest dependencies).

| Package | Purpose |
|---|---|
| `dynosam_common` | Core types (`FrameId`, `ObjectId`, `TrackletId`, `TemporalObjectId`, `Motion3ReferenceFrame`, measurements), `ModuleBase`, transforms, trajectories, timing/diagnostics utils, ANMS. |
| `dynosam_cv` | OpenCV helpers. |
| `dynosam_sensors` | Camera models (mono/stereo/RGB-D), `SensorRig`, `ImageContainer`, IMU params/measurements/preintegration helpers, `VIFrontendInput`. |
| `dynosam_core` | Shared state types (`DynoState`, tracking states), ground-truth packets, `EstimationLogger`. |
| `dynosam_opt` | GTSAM extensions: custom factors (`factors/`, incl. the Hybrid motion factors used by dynosam2), `Map` (measurement graph), `NonlinearOptimizer` (time-budgeted LM), modified iSAM2. |
| `dynosam_processing` | Dataset readers/data providers (KITTI, VKITTI, OMD, Cluster, Aria, TartanAir, VIODE, DynoPets), pipeline base, thread-safe queues/buffers, image viewer. |
| `dynosam_nn` | Object detection/segmentation (YOLOv8 TensorRT + CUDA, Python fallback) and ByteTrack tracking. See its README. |
| `dynosam` | DynoSAM 1 algorithm. |
| `dynosam2` | DynoSAM 2 algorithm. |
| `dynosam_ros_common` | ROS2 glue shared by both systems: subscribers, camera system, conversions, diagnostics, launch helpers. |
| `dynosam_ros` | ROS2 node / displays for DynoSAM 1. |
| `dynosam2_ros` | ROS2 node (`dynosam2_node`) / visualiser for DynoSAM 2. |
| `dynosam_utils` | Python: experiment launchers (`eval_launch.py`, `run_*.py`), evaluation (`dynosam_utils/evaluation`), paper plots. |
| `docker/` | amd64 and Jetson (L4T JetPack 6 / 7) images; see `docker/README.md`. |

## Research-proximity tier map (working map)

Tiers follow the `research-code-collaboration` skill (Tier 1 = research core,
Tier 2 = research evidence/support, Tier 3 = infrastructure). The project owner
decides changes to this map; agents may propose changes with evidence.

| Component | Tier | Notes |
|---|---|---|
| `dynosam2/` (all of `frontend/`, `estimator/`, `DynamicSlam`) | **1** | Owner-stated: the whole package is research core. `FrontendViz`/`DynamicSlamVisualizer` are the exception (Tier 3). |
| `dynosam/` | **1** | Owner-stated. Published method; frozen reference — change only when asked, must keep compiling. |
| `dynosam_opt/factors/` | 1 | Measurement models of the method (e.g. `StereoHybridMotionFactor2`, `HybridSmoothingFactor`). |
| `dynosam_opt` (optimizer, iSAM2, `Map`) | 1–2 | Solver behaviour and time budgets affect results. |
| `dynosam_common` types / `Transforms` / `SensorModels` | 1–2 | Frame/motion conventions live here. |
| `dynosam_sensors` (camera models, IMU) | 2 | Calibration, stereo, IMU preintegration affect estimates. |
| `dynosam_nn` | 2 | Detection/tracking quality drives which points are dynamic. |
| `dynosam_processing` dataset providers | 2 | Ground truth alignment, timestamps, frame indexing affect evaluation. |
| `dynosam_utils/evaluation` | 2 | Metrics and alignment define reported numbers. |
| ROS packages, docker, viz, logging, diagnostics | 3 | Unless they change timing/data delivered to the algorithm (e.g. message sync, dropping frames), which is Tier 2. |

## Notation used throughout the code

Variable names encode frames and time. Preserve this; it is how the method is
reasoned about. (Verified from `dynosam2`; DynoSAM 1 uses the same scheme.)

- `X_W_k` — camera pose in world frame `W` at frame `k`.
- `L_W_k` — object pose in `W` at `k`.
- `H_W_km1_k` — object **motion** in `W` from `k-1` to `k`, applied on the left:
  `L_W_k = H_W_km1_k * L_W_km1`. `H_W_KF_k` / `H_W_A_k` — motion from an
  object's anchor keyframe to `k`.
- `G_i_ij` — relative object motion expressed in camera frame `i`, from `i` to
  `j` (before compensating for camera motion). `H_W_ij = X_W_j * G_i_ij * X_W_i^-1`.
- `T_ij` — relative camera pose from `i` to `j`, expressed in `i`.
- `m_W`, `m_L`, `m_C` / `lmks_C` — landmark point in world, object, camera frame.
- `j` usually indexes an **object**, `k` a **frame** (in `solveObjectOdometry`
  `i`/`j` are reused as previous/current frame — read carefully).
- Camera frame uses the **OpenCV convention** (z forward, x right, y down).
  Gravity in params is given in this camera-frame convention.
- **World frame `W` (estimation frame)** is a fixed frame in the OpenCV
  convention (y down). With IMU alignment enabled it is gravity-aligned (mean
  accelerometer direction aligned to `(0, -1, 0)`, i.e. "up" is `-y`). Without
  IMU (or with `attempt_initial_pose_alignment: false`) the first camera pose is
  the identity, so `W` is the first camera frame, which is still in the OpenCV
  convention. For datasets, ground truth is aligned so the first camera pose is
  the identity, which is why this is done. (Owner-confirmed.)
- All estimation and file logging (`OutputTrajectory`) happen in `W`. Only the
  **ROS output boundary** converts to robotics convention (z up, x forward).
  Never mix the two conventions inside the estimator.
- `background_label` (0) is the static background; `ObjectId > 0` are objects.
- `TrackletId` identifies a feature track = a landmark.

## Building and running

ROS2 (Kilted on amd64 / Jazzy on Jetson) workspace built with `colcon`;
development happens inside a docker container with the source mounted in (see
"Development workflow and Docker" below).

Workspace inside the container: `/home/user/dev_ws` (this repo is mounted at
`/home/user/dev_ws/src/core/`). The owner's build commands, run from the
workspace root:

```bash
# desktop (amd64)
export MAKEFLAGS="-j6" && clear && colcon build --packages-up-to dynosam2_ros
# Jetson (Orin)
export MAKEFLAGS="-j1" && clear && colcon build --packages-up-to dynosam2_ros
```

### Tests

Unit tests are run with the owner's script, not `colcon test`. Run it after
building and sourcing the workspace:

```bash
ros2 run dynosam_ros_common run_dynosam_gtest.py -p dynosam2 [gtest flags]
# e.g. --gtest_filter=FeatureBlockContainer*   (-p defaults to dynosam; "all" runs every dynosam* package)
```

The script finds `<install>/<package>/test/` and runs every executable there,
passing through any extra arguments (gtest flags or GFlags).

### Running the system / experiments

Agents: use the `run-dynosam2` skill (`.claude/skills/run-dynosam2/`). It runs
in the owner's `dyno_sam` container on an isolated ROS domain and records the
commit, params and logs for each run.

Owner's manual online workflow (two terminals in the container):

```bash
# bag player (extras/usyd4d_data_private/src)
python3 ros2bag_calibrated.py -p /root/data/usyd_4d/mtp_1p_long_tracking_1 -o 10
# dynosam2 as an online system
ros2 launch dynosam2_ros dynosam2_online_rgb_launch.py use_imu:=false
```

**Object ground truth is not always available** (owner-confirmed). Datasets
without it (e.g. VIODE) still log the object `gt_*` columns, filled with the
identity, so object metrics (RME, object pose APE) on them are meaningless:
use those datasets for camera evaluation only. The evaluation
(`dynosam_utils/evaluation/compute_metrics.py`) detects this per object (all
reference poses exactly identity) and reports `"ground_truth": false` with no
object metrics; `report.html` and the run skill's `summary.sh` show it as "no
object GT". Do not compare object metrics without checking this.

Programmatic: `dynosam_utils/src/run_dynosam2.py` →
`dynosam_utils/evaluation/runner.py` (output to `<output_path>/<name>`).

```bash
ros2 launch dynosam2_ros dynosam2_launch.py params_path:=... dataset_path:=... --data_provider_type=<n>
```

Experiment running is complex (datasets, params folders, GFlags, output
paths; see `dynosam_utils/src/run_dynosam2.py` and
`dynosam_utils/dynosam_utils/evaluation/runner.py`). The owner plans to
streamline it with an agent's help and will give instructions first.

**Agents do not build, test or run anything** (no `colcon`, no `docker exec`)
unless the owner asks. Instead, give the exact command for the owner to run,
and say what was and wasn't verified.

- Configuration: YAML via `config_utilities` + GFlags (`*.flags` in the params
  folder). dynosam2 params: `dynosam2/params/` (`dynosam2.yaml`, `debug.flags`).
- Tests are gtest/gmock under each package's `test/`.
- Formatting: `clang-format` (Google-based `.clang-format`) via pre-commit.
- Hash-map backend: `boost::unordered_flat_map` when available, otherwise
  `phmap` (JetPack 6 ships Boost 1.74). Keep code compiling with both.

## Development workflow and Docker (owner-described)

**The default build target is the desktop (amd64).** Code must always compile
there first; embedded builds come second.

The owner develops **inside a long-running container with the source mounted
in** (not the usual "bake the code into the image" approach). Keep this
workflow working:

1. Build the image on the local machine.
2. Start a container that stays alive (`sleep infinity` in
   `docker/docker-compose.yml`; previously `docker run` via the
   `docker/create_container_*.sh` scripts).
3. Bind-mount the repo into the container's colcon workspace
   (compose: `../` → `/home/user/dev_ws/src/core/`, plus `../../extras` for
   third-party code and `../../results` → `/root/results`), then edit, build
   (`colcon build`) and run from a shell inside the container.

Do not change the image entrypoint/command, the mount layout or the
keep-alive behaviour in a way that breaks this.

Images (`docker/`), and why there are several:

| Dockerfile | Platform | ROS | Notes |
|---|---|---|---|
| `Dockerfile.amd64` | x86_64 desktop (**default**) | Kilted | base `rwthika/ros2-torch` |
| `Dockerfile.l4t_jetpack6` | Jetson, JetPack 6 | Jazzy (moved from Humble) | older robot hardware; Boost 1.74 → `phmap` fallback |
| `Dockerfile.l4t_jp7` | Jetson, JetPack 7 | Jazzy | upgraded robot hardware; used by `docker-compose.yml` (arm64, `rmw_zenoh_cpp`) |

The robot hardware was recently upgraded, and the dependency tree changed a
lot between JetPack 6 and 7, hence separate Dockerfiles.

**Known debt, deliberately deferred.** The build setup is a mix of legacy bash
scripts (`build_docker_*.sh`, `create_container_*.sh`) and a newer
`docker-compose.yml` that so far only covers the JetPack 7 robot. The owner
wants to move to a single streamlined docker compose setup (all targets,
same dev-in-container workflow) **later**. Everything works now: do not
refactor the Docker/build setup unless asked. When asked, preserve the
workflow above and the per-platform differences (ROS distro, CUDA, Boost,
middleware).

## Embedded deployment constraints

dynosam2 is being deployed on the robot's Jetson. When changing code:

- It must still compile on amd64 (Kilted) **and** both Jetson images (Jazzy;
  JetPack 6 Boost 1.74 has no `boost::unordered_flat_map`).
- **ROS middleware:** every embedded deployment uses **Zenoh**
  (`RMW_IMPLEMENTATION=rmw_zenoh_cpp`, with the `rmw_zenohd` router started in
  the container; see `docker-compose.yml`). Desktop development normally uses
  the **default RMW**, so as not to need network configuration. Don't make
  code, launch files or QoS settings depend on a particular RMW; it must work
  with both.
- Keep the per-frame path allocation-light; real-time budgets
  (`realtime_time_limit`, default 30 ms) bound optimisation time.
- CUDA/TensorRT code paths must have CPU fallbacks or be compile-guarded.
- Watch memory growth: frames release images when pruned; RAM use is monitored.

## How to work here

- Use the `research-code-collaboration` skill for any Tier 1/2 change.
- Distinguish verified behaviour from inferred intent; ask when unsure about the
  method rather than guessing.
- Raise design questions one at a time.
- Do not commit or push unless asked. Feature branches are `jm/...`; the
  agent's working branch is `dynosam2-claude`.
