#!/bin/bash
# One A/B/A session (≤60 s) on the K3. Usage: K3_SSH=<alias> bash a100/toggle-run.sh > log
set -euo pipefail
cd "$(dirname "$0")"
h=${K3_SSH:?}
d=$(ssh "$h" 'mktemp -d "$HOME/.spert-ab.XXXXXXXX"')
[[ $d =~ ^/home/[a-zA-Z0-9_-]+/\.spert-ab\.[a-zA-Z0-9]+$ ]]
trap 'ssh "$h" "rm -rf -- $d"' EXIT
scp -q toggle ../build/deps/spine_runtime_riscv64/lib/libspert.so.1 "$h:$d/"
ssh "$h" "cd $d && bash -se" <<'SH'
ulimit -c 0
date -u
uname -r
cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq /sys/class/thermal/thermal_zone0/temp
sha256sum toggle libspert.so.1
for i in 1 2;do
 busy=$(ai-core-stat)
 echo "$busy"
 [[ $busy == '0/8 blk (0%)' ]]
 sleep 1
done
uptime
LD_LIBRARY_PATH=$PWD timeout -k 3 60 nice -n 15 taskset -c 7 ./toggle
rc=$?
cat /sys/class/thermal/thermal_zone0/temp
ai-core-stat
date -u
echo "exit $rc"
SH
