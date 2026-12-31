#!/bin/bash
# Run inside a private directory on the K3; one X100 thread only.
set -euo pipefail
ulimit -c 0
sha256sum formal-v0 formal-v72
sha256sum -c formal.sha256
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
 for v in v0 v72 v72 v0 v72 v0 v0 v72;do
    echo env "$(date -u +%FT%TZ)" "$(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq)" "$(cat /sys/class/thermal/thermal_zone0/temp)"
    echo arm formal-$v
    nice -n 15 taskset -c 7 ./formal-$v
 done
done
echo done
