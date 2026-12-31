#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
case $1 in K1_R1|K1_R2) board=$1;; *) exit 2;; esac
dir=$(ssh -o BatchMode=yes "$board" 'mktemp -d /root/spine-k1.XXXXXXXX')
[[ $dir =~ ^/root/spine-k1\.[a-zA-Z0-9]+$ ]]
v=${2:-v1}
ref=${3:-scan}
[[ $ref =~ ^(formal|fresh|rotate|hold|scan)(-[a-z]+)?(-v[0-9]+)?$ ]]
alt=${ref%-v*}-$v
[[ $v =~ ^v[0-9]+$ ]]
cd build
shasum -a 256 "$ref" "$alt" > "$board.sha256"
scp -q -o BatchMode=yes "$ref" "$alt" "$board.sha256" "$board:$dir/"
ssh -o BatchMode=yes "$board" "cd $dir && bash -se -- $alt $ref" <<'SH' | tee "../results/${SERIES:-}$board-pair-$v-$ref-$(date -u +%Y%m%dT%H%M%SZ).txt" | grep -E '^(complete|done|idle)'
exec 9>/root/k1-bench.lock
flock -w 60 9
cat *.sha256
sha256sum -c *.sha256
grep -m1 isa /proc/cpuinfo
python3 - <<'PY'
import time
def sample():
    a=list(map(int,open('/proc/stat').readline().split()[1:9]))
    return sum(a),a[3]
t,i=sample()
ok=0
for _ in range(30):
    time.sleep(1)
    u,j=sample(); idle=(j-i)/(u-t); print('idle',idle)
    ok=ok+1 if idle>=.95 else 0
    if ok==2: break
    t,i=u,j
else: raise SystemExit(4)
PY
repeat=${PAIR_REPEAT:-1}
if [[ $2 == formal-* ]]; then repeat=${PAIR_REPEAT:-3}; fi
for ((i=0;i<repeat;i++)); do
for f in "$2" "$1" "$1" "$2" "$1" "$2" "$2" "$1"; do
    echo env "$(date -u +%FT%TZ)" "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || echo NA)" "$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo NA)"
    echo arm "$f"
    taskset -c 0 ./"$f"
done
done
echo done
SH
