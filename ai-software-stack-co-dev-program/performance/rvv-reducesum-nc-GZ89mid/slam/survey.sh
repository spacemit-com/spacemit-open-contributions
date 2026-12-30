#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# survey.sh FRONTEND WORKSPACE PREFIX [dataset:split:filter:a100 ...]
set -eo pipefail
rv=$(cd "$1" && pwd)
cd "$2"
prefix=$3
shift 3
[[ "$prefix" =~ ^[A-Za-z0-9_]+$ ]]
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
source "$rv/install/share/fastlio2rv/local_setup.bash"
export FASTRTPS_DEFAULT_PROFILES_FILE="$rv/tools/local_shm.xml"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-96} ROS_LOCALHOST_ONLY=0
export K3_RT_INPUT=1 K3_RT_MATCH=1 K3_RT_POSE=1 K3_RT_TREE=1 K3_TREE_LIMIT=256
export K3_SHARED_ROWS=1 K3_POSE_DELAY_MS=65 K3_MATCH_HYBRID=1 K3_MATCH_HOSTS=3
unset K3_RT_SEARCH
sha256sum "$rv/install/lib/fastlio2rv/odometry_node" "$rv/install/lib/libk3_pool.so"
failed=0
for config in "$@"; do
  IFS=: read -r dataset split filter a <<< "$config"
  case "$dataset" in
    mid) bag=mid360_03 ;;
    c01) bag=c01_new ;;
    *) exit 2 ;;
  esac
  [[ "$split" =~ ^(native|base|k3|check)$ && "$filter" =~ ^(off|host|pool|scalar)$ && "$a" =~ ^(0|8)$ ]]
  target="results/${prefix}_${dataset}_${split}_${filter}_${a}"
  test ! -e "$target"
  export K3_SPINE_FILTER="$filter" K3_SLAM_SUM="$split"
  echo "START $target $(date -Is)"
  taskset -c 6 python3 -B "$rv/tools/replay.py" "ws/src/fastlio/rosbag/$bag" "$target" \
    --frames "${FRAMES:-0}" --x 4 --a "$a" --continuous --stages match,deskew,jacobian,classify,gain || { echo "FAILED $target"; failed=1; continue; }
  python3 -B "$rv/tools/cadence.py" "$target" || { echo "CADENCE_FAILED $target"; failed=1; continue; }
  python3 -B "$rv/tools/verify.py" "$target" || { echo "VERIFY_FAILED $target"; failed=1; continue; }
  if [[ "$filter" != off ]]; then
    grep -E 'K3_SPINE .*compact=[1-9]' "$target/mapping.log" || { echo "FILTER_FAILED $target"; failed=1; }
  fi
  if [[ "$split" != native ]]; then
    grep -q 'K3_SPLIT .*calls=[1-9]' "$target/mapping.log" || { echo "SPLIT_FAILED $target"; failed=1; }
  fi
  echo "DONE $target $(date -Is)"
done
exit "$failed"
