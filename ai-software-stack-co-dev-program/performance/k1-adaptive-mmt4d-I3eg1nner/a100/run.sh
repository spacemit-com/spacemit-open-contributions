#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
h=${K3_SSH:?}
d=$(ssh "$h" 'mktemp -d "$HOME/.spert-grid.XXXXXXXX"')
[[ $d =~ ^/home/[a-zA-Z0-9_-]+/\.spert-grid\.[a-zA-Z0-9]+$ ]]
trap 'ssh "$h" "rm -rf -- $d"' EXIT
[[ ${1:-base} =~ ^(base|c2|dma|reverse|pair|check)$ ]]
scp -q grid grid-c2 ../build/deps/spine_runtime_riscv64/lib/libspert.so.1 "$h:$d/"
if [[ ${1:-base} == check ]];then scp -q check-c2 "$h:$d/";fi
ssh "$h" "cd $d && bash -se -- ${1:-base}" <<'SH'
ulimit -c 0
date -u
uname -r
grep -m1 isa /proc/cpuinfo
cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq /sys/class/thermal/thermal_zone0/temp
sha256sum grid grid-c2 libspert.so.1
for i in 1 2;do
 busy=$(ai-core-stat)
 echo "$busy"
 [[ $busy == '0/8 blk (0%)' ]]
 sleep 1
done
export LD_LIBRARY_PATH=$PWD
run(){ echo arm "$@"; timeout -k 3 35 nice -n 15 taskset -c 7 "./$@"; }
case $1 in
  dma) run grid dma;;
  pair) run grid; run grid-c2;;
  reverse) run grid-c2; run grid;;
  check) sha256sum check-c2; run check-c2;;
  c2) run grid-c2;;
  *) run grid;;
esac
cat /sys/class/thermal/thermal_zone0/temp
date -u
SH
