#!/bin/bash
# Run inside a private directory on the K3; one X100 thread (CPU7) only.
# Usage (on the board): bash -s -- <reference-binary> <candidate-binary>
set -euo pipefail
ref=$1; alt=$2
ulimit -c 0
sha256sum "$ref" "$alt"
sha256sum -c formal.sha256
grep Cpus_allowed_list /proc/self/status
grep -m1 isa /proc/cpuinfo
python3 - <<'PY'
import time
def sample():
    x=list(map(int,open('/proc/stat').readlines()[8].split()[1:9]))
    return sum(x),x[3]
t,i=sample();good=0
for _ in range(30):
    time.sleep(1)
    u,j=sample(); idle=(j-i)/(u-t); print('idle',idle)
    good=good+1 if idle>=.95 else 0
    if good==2:break
    t,i=u,j
else:raise SystemExit(4)
PY
for i in 1 2 3;do
 for v in "$ref" "$alt" "$alt" "$ref" "$alt" "$ref" "$ref" "$alt";do
    echo env "$(date -u +%FT%TZ)" "$(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq)" "$(cat /sys/class/thermal/thermal_zone0/temp)"
    echo arm "$v"
    nice -n 15 taskset -c 7 "./$v"
 done
done
echo done
