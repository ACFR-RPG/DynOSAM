---
name: run-dynosam2
description: Run DynoSAM2 inside the owner's dev container (dyno_sam), either online from a USYD-4D bag or offline on a dataset, collect logs/outputs, and stop it cleanly. Use when asked to run, test or reproduce dynosam2 behaviour, or before reading its outputs.
---

# Running dynosam2 (agent instructions)

Only run the pipeline when the owner has asked for a run or for this kind of
check. Experiments that produce reported results follow the owner's
instructions.

## Setup (verified 2026-12-11)

- Container `dyno_sam` (desktop, amd64, ROS Kilted) is long-running. Never stop,
  restart or rebuild the image.
- Mounts: repo → `/home/user/dev_ws/src/core`, `extras` →
  `/home/user/dev_ws/src/third_parties`, `results` (host
  `~/Code/src/dynosam/results`) → `/root/results`, datasets → `/root/data`.
- Workspace `/home/user/dev_ws` with a **copy** install (no `--symlink-install`).
  C++ and Python changes need a rebuild. Installed params under
  `install/dynosam2/share/dynosam2/params` are copies made at build time, so
  `run.sh` points `params_path` at the **source** params instead.
- Build only when allowed, with the owner's **exact** command (from
  `/home/user/dev_ws`; set `TERM=xterm` under docker exec so `clear` succeeds):
  `export MAKEFLAGS="-j6" && clear && colcon build --packages-up-to dynosam2_ros`
  (`-j1` on the Orin). **Never add packages to the list.** colcon builds
  independent packages in parallel, each with -j6: adding `dynosam_ros` once
  ran v1 and dynosam2 together and stalled the desktop for 40 min. Need
  another package checked? Ask, then build it separately afterwards.
- A build started by `docker exec` keeps running if the host command dies;
  check `ps` in the container and stop it there.

## The helper

`.claude/skills/run-dynosam2/run.sh` runs from the host:

```bash
H=.claude/skills/run-dynosam2/run.sh
# online mode from the USYD-4D bag (what the owner does in two terminals)
$H bag NAME /root/data/usyd_4d/mtp_1p_long_tracking_1 10 60 [-- --gflag=value ...]
# online mode from any ROS bag (plain `ros2 bag play`) with a dynosam2_ros launch file;
# records /dynosam/output/odometry to NAME/odometry_bag (online runs write no CSVs)
DYNO_ARGS="use_imu:=false" $H rosbag NAME /root/data/husarion/j04_downstairs_3_imu dynosam2_zed_launch.py 75
# offline dataset mode (VIODE=6; providers listed in dynosam_utils/src/run_dynosam2.py)
$H dataset NAME /root/data/VIODE/city_day/high 6 [DURATION_S] [-- --log_trajectories=true ...]
# shorter runs: limit the frame range with GFlags (all datasets; -1 = default)
$H dataset NAME /root/data/vdo_slam/omd/omd/swinging_4_unconstrained_stereo/ 3 -- --log_trajectories=true --ending_frame=150
# --starting_frame=N / --ending_frame=N (DataProviderFactory.cc). OMD paths need the trailing '/'.
# USYD-4D export (provider 8, Usyd4dLoader): RGB-D + IMU, camera GT; already trimmed
$H dataset NAME /root/data/usyd_4d/processed/mtp_1p_long_tracking_1 8 -- --log_trajectories=true
$H stop NAME
```

## Regression set

A small set of offline runs to check a change, not every sequence (owner
preference). Report `dynosam2_tracking` and `dynosam2_full`, and generate
`report.html` (`summary.sh NAME...`).

| Dataset | Path | Provider | Notes |
|---|---|---|---|
| KITTI | `/root/data/vdo_slam/kitti/kitti/0004` | 0 | |
| VIODE | `/root/data/VIODE/city_day/mid` | 6 | no object GT: camera only |
| OMD | `/root/data/vdo_slam/omd/omd/swinging_4_unconstrained_stereo/` | 3 | `--ending_frame=150` |
| USYD-4D | `/root/data/usyd_4d/processed/mtp_1p_long_tracking_1` | 8 | 1 person, ~47 s |
| USYD-4D | `/root/data/usyd_4d/processed/mpt_5p_5` | 8 | 5 people |

USYD-4D notes:
- Exports (`/root/data/usyd_4d/processed/<sequence>`) are produced by
  `usyd4d_data_private` (`src/ros2bag_calibrated.py --export`, see its
  README); the IMU-excitation segments are already trimmed, so no
  `--starting_frame` is needed. Exported: `mtp_1p_long_tracking_1/2`,
  `mtp_1p_short_tracking_3`, `mpt_2p_1`, `mpt_5p_2`, `mpt_5p_5`.
- No masks are exported yet: `Dynosam2Node` sets
  `prefer_provided_object_detection = false` for USYD-4D (provider 8) in
  dataset mode, so dynosam2's own detector runs; no params change needed.
- **Object metrics are not valid yet**: dynosam2's object ids come from its
  online detector and do not match the Vicon ids (association pending). Use
  camera metrics only.
- `--usyd4d_use_imu=false` runs without the IMU (testing).

What it does:
- **Isolation:** `ROS_DOMAIN_ID=42` keeps runs off the owner's ROS graph, and `DISPLAY` is unset so no OpenCV windows open.
- **Launching with GFlags:** it launches through `dyno_launch.py`. That script includes the launch file in a `LaunchService` whose argv carries the GFlags, because `ros2 launch` cannot pass them. Flags given after `--` override the `.flags` files.
- **Process groups:** each process starts in its own session, and stopping sends SIGINT to the whole group, as Ctrl-C does. Launch does not forward SIGINT to the node itself; it waits for the terminal to deliver it.
- **Output:** everything goes to `/root/results/claude_runs/NAME` (host `../results/claude_runs/NAME`):
  - `dynosam.log`, `bag.log`;
  - the exact `*.sh` scripts that were run;
  - `run_info.txt` (git commit, branch, status, params path, install build time);
  - `git_diff.patch`;
  - the CSVs written by dynosam.
- **Env overrides:** `DYNO_ARGS="use_imu:=true"`, `PARAMS_PATH`, `VERBOSITY`, `DOMAIN`.

Check `install_built` in `run_info.txt` against the source changes. A run uses
the last **build**, not the working tree.

## Outputs and logs

- `--output_path` (set by `run.sh`) is where `EstimationModuleLogger` writes
  `dynosam2_tracking_*` (per frame, real-time estimates) and `dynosam2_full_*`
  (whole trajectory at shutdown) CSVs: `timestamp,frame_id,tx..qw,gt_tx..gt_qw`.
  - Only with `--log_trajectories=true` **and** ground truth (dataset mode).
    Online mode forces it off in `Dynosam2Node.cc`.
  - Files are written on destruction, so a crash loses them.
- Timing statistics are printed to `dynosam.log` at shutdown, and (once built
  with the change of 2026-12-11) also written to `--output_path`:
  - `statistics_samples.csv`: long format, `label,module,unit,sample_index,value`.
    Only the **last 1000 samples per label** are kept (`kWindowSize`), so a long
    run starts at `sample_index = total - 1000`.
  - `statistics_summary.csv` plus per-module `*_statistics.csv` (v1 summary
    format, whole-run mean/stddev/min/max).
- Useful log lines: `Solved VO k=`, `3D2D RANSAC failed for VO`,
  `Done motion propogation with source`, `VO Initial error … #iterations`,
  `Made VIO keyframe`, `j= <id> solve success=`.

## Evaluating a run (metrics.json + report.html)

Same command for agents and the owner (inside the container, after sourcing):

```bash
python3 -m dynosam_utils.evaluation.report /root/results/claude_runs/NAME
```

- Writes `metrics.json` (read this, not the logs): `{prefix: {"vo": {...},
  "objects": {j: {"motions_L": RME, "poses": APE/RPE}}}}`, values are evo
  statistics (rmse, mean, median, std, min, max).
- Writes `report.html`: self-contained (plotly embedded) and works offline.
- Metric definitions live in `dynosam_utils/evaluation/compute_metrics.py` and
  are shared with the old PDF pipeline (`DatasetEvaluator`).
- From `run_dynosam2.py`: `run_analysis` + `ANALYSIS_FORMAT = "html"` (global at
  the top; `"pdf"` = original PDF output) produce the same files after a run.
  `runner.run(...)` takes `analysis_format` in `parsed_args` (default `"pdf"`, so
  v1 scripts are unchanged); `run_pipeline: False` evaluates an existing folder.
- `dynosam_utils` is **not** built by `--packages-up-to dynosam2_ros`. After
  changing it: `export MAKEFLAGS="-j6" && clear && colcon build --packages-select dynosam_utils`
  (Python only; owner-approved 2026-12-11).
- Look at a report: `google-chrome --headless=new --screenshot=... file://<host path>/report.html`
  on the host.

## Known issues affecting runs

- `MotionReferenceFrame::inferStyle` (dynosam_common `Types.hpp`) labels
  k-1→k motions as KF, so every non-anchor object motion fails the logger's
  F2F check. `OutputTrajectory` now catches this per entry (camera CSV and other
  entries are still written; a warning per object reports the count).
- Importing `dynosam_utils.evaluation` no longer pulls in evo plotting (fixed),
  but `evaluation_lib` still needs a plotting backend.
