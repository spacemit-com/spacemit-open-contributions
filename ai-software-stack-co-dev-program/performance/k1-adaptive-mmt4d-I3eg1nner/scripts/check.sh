#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "$1" in K1_R1|K1_R2) board=$1;; *) exit 2;; esac
mode=${2:-test}
bin=build/dequant-test
if [[ $mode == scan || $mode == diff ]]; then bin=build/$mode; elif [[ $mode != test && $mode != full ]]; then exit 2; fi
bin=$bin${3:-}
log=results/$board-$mode${3:-}-$(date -u +%Y%m%dT%H%M%SZ).txt
sha=$(shasum -a 256 "$bin" | cut -d' ' -f1)
dir=$(ssh -o BatchMode=yes "$board" 'mktemp -d /root/spine-k1.XXXXXXXX')
[[ $dir =~ ^/root/spine-k1\.[a-zA-Z0-9]+$ ]]
scp -q -o BatchMode=yes "$bin" "$board:$dir/test"
ssh -o BatchMode=yes "$board" "cd $dir && bash -se -- $sha $mode" <<'SH' | tee "$log"
exec 9>/root/k1-bench.lock
flock -w 60 9
pwd
uname -r
grep -m1 isa /proc/cpuinfo
echo "$1  test" | sha256sum -c -
echo "$1"
if [[ $2 == diff ]]; then exec taskset -c 0 ./test; fi
if [[ $2 == full ]]; then exec taskset -c 0 ./test --gtest_color=no; fi
if [[ $2 == scan ]]; then
    python3 - <<'PY'
import time
def sample():
    a=list(map(int,open('/proc/stat').readline().split()[1:9]))
    return sum(a),a[3]
t,i=sample()
for _ in range(2):
    time.sleep(1)
    u,j=sample(); idle=(j-i)/(u-t); print('idle',idle)
    if idle<.95: raise SystemExit(4)
    t,i=u,j
PY
    cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq || true
    exec taskset -c 0 ./test
fi
taskset -c 0 ./test --gtest_filter='Ime1Mmt4dDequantV2.*' --gtest_color=no
SH
if [[ $mode == full ]]; then grep -Fq '[  PASSED  ]' "$log"; elif [[ $mode != test ]]; then grep -qx complete "$log"; exit; fi
for test in Scalar Native; do grep -Fq "[       OK ] Ime1Mmt4dDequantV2.$test " "$log"; done
echo complete | tee -a "$log"
