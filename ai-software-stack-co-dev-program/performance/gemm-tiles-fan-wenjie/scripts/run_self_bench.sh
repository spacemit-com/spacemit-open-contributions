#!/usr/bin/env bash
# K3 board runner for the independent self-written benchmark.
# Usage: run_self_bench.sh [sessions=3] [rounds=3] [filter=all]
# Holds board.lock, requests AI-thread affinity via /proc/set_ai_thread, binds the
# benchmark driver to CPU9-15 (spert worker on CPU8), OMP_NUM_THREADS=1.
set -u
SESSIONS="${1:-3}"
ROUNDS="${2:-3}"
FILTER="${3:-all}"
EXP="${EXP:-/home/bianbu/gemm-bench/exp/self_bench_20270101}"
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
printf '%s self_bench %s\n' "$$" "$(date +%FT%T)" > /home/bianbu/gemm-bench/board.lock.owner 2>/dev/null || true
trap 'rm -f /home/bianbu/gemm-bench/board.lock.owner 2>/dev/null || true' EXIT

ok=0
for i in $(seq 1 60); do
  echo $$ > /proc/set_ai_thread 2>/dev/null || true
  sleep 0.2
  mask=$(grep '^Cpus_allowed_list:' /proc/self/status 2>/dev/null | awk '{print $2}')
  case "$mask" in *8-15*) ok=1; break ;; esac
done
{
  echo "SELF_BENCH_SET_AI mask=$(grep '^Cpus_allowed_list:' /proc/self/status | awk '{print $2}') ok=$ok start=$(date +%FT%T)"
  echo "CPU8_FREQ_KHZ=$(cat /sys/devices/system/cpu/cpu8/cpufreq/scaling_cur_freq 2>/dev/null || echo unknown)"
  echo "BIN_SHA256=$(sha256sum ./self_bench | awk '{print $1}')"
  echo "LIB_SHA256=$(sha256sum ./libspert.so.1 | awk '{print $1}')"
} > "$LOGDIR/set_ai.log"
[ "$ok" = "1" ] || exit 8

export LD_LIBRARY_PATH="$EXP${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1
for s in $(seq 1 "$SESSIONS"); do
  log="$LOGDIR/session_${s}.log"
  echo "SESSION_START session=$s start=$(date +%FT%T) filter=$FILTER rounds=$ROUNDS" > "$log"
  timeout 1800 sh -c 'echo $$ > /proc/set_ai_thread || exit 9; exec taskset -c 9-15 ./self_bench --session "$1" --rounds "$2" --filter "$3"' sh "$s" "$ROUNDS" "$FILTER" >> "$log" 2>&1
  rc=$?
  echo "SESSION_DONE session=$s rc=$rc end=$(date +%FT%T)" >> "$log"
  echo "SESSION $s rc=$rc log=$log" >> "$LOGDIR/progress.log"
  if [ "$rc" != "0" ]; then
    echo "SELF_BENCH_ALL_DONE rc=$rc end=$(date +%FT%T)" >> "$LOGDIR/progress.log"
    exit "$rc"
  fi
done
echo "SELF_BENCH_ALL_DONE rc=0 end=$(date +%FT%T)" >> "$LOGDIR/progress.log"
echo "$LOGDIR"
