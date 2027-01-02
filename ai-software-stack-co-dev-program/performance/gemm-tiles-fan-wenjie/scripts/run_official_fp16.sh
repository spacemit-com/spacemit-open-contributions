#!/usr/bin/env bash
# K3 board runner for the official SpineKernel fp16 benchmark integration.
# Usage: run_official_fp16.sh [sessions=3]
# Holds board.lock, requests AI-thread affinity via /proc/set_ai_thread, binds the
# benchmark driver to CPU9-15 (spert worker on CPU8), OMP_NUM_THREADS=1.
set -u
SESSIONS="${1:-3}"
EXP="${EXP:-/home/bianbu/gemm-bench/exp/official_fp16_biaspre_final2_20270102}"
FILTER='^(bench_mmt4d<|bench_mmt4d_self_)'
cd "$EXP" || exit 2
STAMP=$(date +%Y%m%d_%H%M%S)
LOGDIR="${LOGDIR:-$EXP/logs/run_${STAMP}}"
mkdir -p "$LOGDIR"
echo "$LOGDIR" > "$EXP/logs/latest_dir.txt"

exec 9>/home/bianbu/gemm-bench/board.lock
if ! flock -w 1800 9; then
  echo "LOCK_TIMEOUT" > "$LOGDIR/outer.log"
  exit 7
fi
printf '%s official_fp16 %s\n' "$$" "$(date +%FT%T)" > /home/bianbu/gemm-bench/board.lock.owner 2>/dev/null || true
trap 'rm -f /home/bianbu/gemm-bench/board.lock.owner 2>/dev/null || true' EXIT

ok=0
for i in $(seq 1 60); do
  echo $$ > /proc/set_ai_thread 2>/dev/null || true
  sleep 0.2
  mask=$(grep '^Cpus_allowed_list:' /proc/self/status 2>/dev/null | awk '{print $2}')
  case "$mask" in *8-15*) ok=1; break ;; esac
done
{
  echo "OFFICIAL_FP16_SET_AI mask=$(grep '^Cpus_allowed_list:' /proc/self/status | awk '{print $2}') ok=$ok start=$(date +%FT%T)"
  echo "CPU8_FREQ_KHZ=$(cat /sys/devices/system/cpu/cpu8/cpufreq/scaling_cur_freq 2>/dev/null || echo unknown)"
  echo "BIN_SHA256=$(sha256sum ./spine_bench | awk '{print $1}')"
  echo "LIB_SHA256=$(sha256sum ./libspert.so.1 | awk '{print $1}')"
} > "$LOGDIR/set_ai.log"
printf 'BIN_SHA256=%s LIB_SHA256=%s\n' "$(sha256sum ./spine_bench | awk '{print $1}')" "$(sha256sum ./libspert.so.1 | awk '{print $1}')" > "$LOGDIR/meta.log"
[ "$ok" = "1" ] || exit 8

export LD_LIBRARY_PATH="$EXP:$HOME/gemm-bench${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1
for s in $(seq 1 "$SESSIONS"); do
  log="$LOGDIR/session_${s}.log"
  json="$LOGDIR/session_${s}.json"
  echo "OFFICIAL_FP16_SESSION_START session=$s start=$(date +%FT%T) filter=$FILTER" > "$log"
  timeout 600 sh -c 'echo $$ > /proc/set_ai_thread || exit 9; exec taskset -c 9-15 ./spine_bench --benchmark_color=false --benchmark_filter="$1" --benchmark_out="$2" --benchmark_out_format=json' sh "$FILTER" "$json" >> "$log" 2>&1
  rc=$?
  echo "OFFICIAL_FP16_SESSION_DONE session=$s rc=$rc end=$(date +%FT%T)" >> "$log"
  echo "OFFICIAL_FP16_SESSION session=$s rc=$rc log=$log json=$json" >> "$LOGDIR/progress.log"
  if [ "$rc" != "0" ]; then
    echo "OFFICIAL_FP16_ALL_DONE rc=$rc end=$(date +%FT%T)" >> "$LOGDIR/progress.log"
    exit "$rc"
  fi
done
echo "OFFICIAL_FP16_ALL_DONE rc=0 end=$(date +%FT%T)" >> "$LOGDIR/progress.log"
echo "$LOGDIR"
