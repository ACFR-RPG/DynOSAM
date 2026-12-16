#!/usr/bin/env bash
# Run dynosam2 inside the dev container (agent helper). Runs from the HOST.
#
#   run.sh dataset NAME DATASET_PATH PROVIDER [DURATION_S] [-- GFLAGS...]
#   run.sh bag     NAME BAG_PATH OFFSET_S DURATION_S       [-- GFLAGS...]
#   run.sh rosbag  NAME BAG_PATH LAUNCH_FILE DURATION_S    [-- GFLAGS...]
#       plain `ros2 bag play` + any dynosam2_ros online launch file (e.g.
#       dynosam2_zed_launch.py); dynosam's odometry is recorded to
#       NAME/odometry_bag (online runs write no trajectory CSVs)
#   run.sh stop    NAME
#
# Paths (DATASET_PATH, BAG_PATH) are CONTAINER paths (e.g. /root/data/...).
# Output, logs and the exact commands go to <results>/claude_runs/NAME
# (container: /root/results/claude_runs/NAME).
#
# Environment overrides:
#   CONTAINER (dyno_sam)  DOMAIN (42)  VERBOSITY (10)
#   PARAMS_PATH (source params: /home/user/dev_ws/src/core/dynosam2/params,
#                so param edits need no rebuild)
#   DYNO_ARGS   extra launch args for dynosam, e.g. "use_imu:=true"
#   BAG_SETTLE_S (10) seconds between starting dynosam and the bag player
set -euo pipefail

CONTAINER=${CONTAINER:-dyno_sam}
DOMAIN=${DOMAIN:-42}
VERBOSITY=${VERBOSITY:-10}
WS=/home/user/dev_ws
PARAMS_PATH=${PARAMS_PATH:-$WS/src/core/dynosam2/params}
DYNO_ARGS=${DYNO_ARGS:-}
BAG_SETTLE_S=${BAG_SETTLE_S:-10}
SKILL_DIR_IN=$WS/src/core/.claude/skills/run-dynosam2
BAG_PLAYER_DIR=$WS/src/third_parties/usyd4d_data_private/src
RUNS_IN=/root/results/claude_runs
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)

die() { echo "error: $*" >&2; exit 1; }
cexec() { docker exec "$CONTAINER" bash -c "$1"; }

# Write a script into the run dir (container side) and start it detached in
# its own session, so it can be stopped like Ctrl-C (SIGINT to the group).
start_bg() {  # run_dir tag script_body
  local run_dir=$1 tag=$2 body=$3
  docker exec -i "$CONTAINER" bash -c "cat > $run_dir/$tag.sh" <<EOF
#!/usr/bin/env bash
echo \$\$ > $run_dir/$tag.pgid
unset DISPLAY                       # headless: no windows on the desktop
export ROS_DOMAIN_ID=$DOMAIN        # isolated from the owner's own runs
${RUN_ENV:+export $RUN_ENV          # extra environment (RUN_ENV="A=1 B=2")}
source /opt/ros/\$ROS_DISTRO/setup.bash
source $WS/install/setup.bash
$body
EOF
  docker exec -d "$CONTAINER" bash -c \
    "exec setsid bash $run_dir/$tag.sh > $run_dir/$tag.log 2>&1"
  # docker exec -d returns before the script writes its pgid: wait for it, or
  # the first alive() check races and reports the process as finished
  for _ in $(seq 1 50); do
    cexec "test -s $run_dir/$tag.pgid" && return 0
    sleep 0.2
  done
  die "$tag did not start (no $run_dir/$tag.pgid)"
}

alive() {  # run_dir tag -> exit 0 if the process group still exists
  cexec "pgid=\$(cat $1/$2.pgid 2>/dev/null) && kill -0 -- -\$pgid 2>/dev/null"
}

stop_tag() {  # run_dir tag
  local run_dir=$1 tag=$2
  alive "$run_dir" "$tag" || { echo "$tag: not running"; return 0; }
  cexec "kill -INT -- -\$(cat $run_dir/$tag.pgid)"
  for i in $(seq 1 30); do
    sleep 1
    alive "$run_dir" "$tag" || { echo "$tag: stopped after ${i}s (SIGINT)"; return 0; }
  done
  echo "$tag: still running 30s after SIGINT, sending SIGTERM"
  cexec "kill -TERM -- -\$(cat $run_dir/$tag.pgid)" || true
}

record_run_info() {  # run_dir, rest = command line
  local run_dir=$1; shift
  {
    echo "date: $(date -Iseconds)"
    echo "command: ${RUN_ENV:+RUN_ENV=\"$RUN_ENV\" }run.sh $*"
    echo "git_commit: $(git -C "$REPO" rev-parse HEAD)"
    echo "git_branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
    echo "params_path: $PARAMS_PATH"
    echo "install_built: $(cexec "stat -c %y $WS/install/dynosam2/lib/libdynosam2.so")"
    echo "--- git status --short"
    git -C "$REPO" status --short
  } | docker exec -i "$CONTAINER" bash -c "cat > $run_dir/run_info.txt"
  git -C "$REPO" diff | docker exec -i "$CONTAINER" bash -c "cat > $run_dir/git_diff.patch"
}

split_gflags() {  # sets GFLAGS from args after "--"
  GFLAGS=""
  while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then shift; GFLAGS="$*"; return; fi
    shift
  done
}

mode=${1:-}; [ -n "$mode" ] || die "usage: see header of $0"
name=${2:-}; [ -n "$name" ] || die "missing NAME"
run_dir=$RUNS_IN/$name

case "$mode" in
  dataset)
    dataset=${3:?DATASET_PATH}; provider=${4:?PROVIDER}
    duration=${5:-}; [ "$duration" = "--" ] && duration=""
    split_gflags "$@"
    cexec "rm -rf $run_dir && mkdir -p $run_dir"
    record_run_info "$run_dir" "$@"
    start_bg "$run_dir" dynosam "exec python3 $SKILL_DIR_IN/dyno_launch.py dynosam2_ros dynosam2_launch.py \
      params_path:=$PARAMS_PATH dataset_path:=$dataset output_path:=$run_dir v:=$VERBOSITY $DYNO_ARGS \
      -- --data_provider_type=$provider --v=$VERBOSITY $GFLAGS"
    echo "started dataset run '$name' (logs: $run_dir/dynosam.log)"
    if [ -n "$duration" ]; then
      sleep "$duration"
      alive "$run_dir" dynosam || echo "WARNING: dynosam exited before ${duration}s; see $run_dir/dynosam.log"
      stop_tag "$run_dir" dynosam
    else
      # run to the end of the dataset (cap at 2 h)
      for _ in $(seq 1 720); do alive "$run_dir" dynosam || break; sleep 10; done
      echo "dynosam: finished"
    fi
    ;;
  bag)
    bag=${3:?BAG_PATH}; offset=${4:?OFFSET_S}; duration=${5:?DURATION_S}
    split_gflags "$@"
    cexec "rm -rf $run_dir && mkdir -p $run_dir"
    record_run_info "$run_dir" "$@"
    start_bg "$run_dir" dynosam "exec python3 $SKILL_DIR_IN/dyno_launch.py dynosam2_ros dynosam2_online_rgb_launch.py \
      params_path:=$PARAMS_PATH output_path:=$run_dir v:=$VERBOSITY use_imu:=false $DYNO_ARGS \
      -- --v=$VERBOSITY $GFLAGS"
    sleep "$BAG_SETTLE_S"
    alive "$run_dir" dynosam || die "dynosam exited during startup; see $run_dir/dynosam.log"
    start_bg "$run_dir" bag "cd $BAG_PLAYER_DIR && exec python3 ros2bag_calibrated.py -p $bag -o $offset"
    echo "started bag run '$name' (logs: $run_dir/{dynosam,bag}.log); running ${duration}s"
    sleep "$duration"
    alive "$run_dir" dynosam || echo "WARNING: dynosam exited before the end of the run; see $run_dir/dynosam.log"
    stop_tag "$run_dir" bag
    stop_tag "$run_dir" dynosam
    ;;
  rosbag)
    bag=${3:?BAG_PATH}; launch=${4:?LAUNCH_FILE}; duration=${5:?DURATION_S}
    split_gflags "$@"
    cexec "rm -rf $run_dir && mkdir -p $run_dir"
    record_run_info "$run_dir" "$@"
    start_bg "$run_dir" dynosam "exec python3 $SKILL_DIR_IN/dyno_launch.py dynosam2_ros $launch \
      params_path:=$PARAMS_PATH output_path:=$run_dir v:=$VERBOSITY $DYNO_ARGS \
      -- --v=$VERBOSITY $GFLAGS"
    start_bg "$run_dir" record "exec ros2 bag record -o $run_dir/odometry_bag -e '.*/odometry\$'"
    sleep "$BAG_SETTLE_S"
    alive "$run_dir" dynosam || die "dynosam exited during startup; see $run_dir/dynosam.log"
    start_bg "$run_dir" bag "exec ros2 bag play $bag"
    echo "started rosbag run '$name' (logs: $run_dir/{dynosam,bag,record}.log); running ${duration}s"
    for _ in $(seq 1 "$duration"); do alive "$run_dir" bag || break; sleep 1; done
    sleep 3
    alive "$run_dir" dynosam || echo "WARNING: dynosam exited before the end of the run; see $run_dir/dynosam.log"
    stop_tag "$run_dir" bag
    stop_tag "$run_dir" dynosam
    stop_tag "$run_dir" record
    ;;
  stop)
    stop_tag "$run_dir" record 2>/dev/null || true
    stop_tag "$run_dir" bag || true
    stop_tag "$run_dir" dynosam
    ;;
  *) die "unknown mode '$mode'" ;;
esac

echo "output (host): $REPO/../results/claude_runs/$name"
