#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
test -n "${K3_SSH:?Set K3_SSH to an SSH alias for the test board}"
work=$(ssh "$K3_SSH" 'mktemp -d "$HOME/.spine-k1-check.XXXXXXXX"')
[[ $work =~ ^/home/[a-zA-Z0-9_-]+/\.spine-k1-check\.[a-zA-Z0-9]+$ ]]
trap 'ssh "$K3_SSH" "cd $work && rm -f dequant-test-cmake-v0 dequant-test-cmake-v72 diff-multi0 diff-v72 formal-v0 formal-v72 formal.sha256 && rmdir $work"' EXIT
mkdir -p results
test ! -e results/K3-check.txt
scp -q build/dequant-test-cmake-v{0,72} build/diff-multi0 build/diff-v72 build/formal-v{0,72} "$K3_SSH:$work/"
ssh "$K3_SSH" "cd $work && bash -se" > results/K3-check.txt 2>&1 <<'SH'
ulimit -c 0
uname -r
grep PRETTY /etc/os-release
grep Cpus_allowed_list /proc/self/status
grep -E 'model name|processor' /proc/cpuinfo
for n in {8..15};do taskset -c $n true || echo unavailable=$n;done
sha256sum dequant* diff* formal*
for x in dequant-test-cmake-v0 dequant-test-cmake-v72;do echo "$x";nice -n 15 taskset -c 7 ./$x --gtest_color=no --gtest_filter='Ime1Mmt4dDequantV2.*';done
for x in diff-multi0 diff-v72;do echo "$x";nice -n 15 taskset -c 7 ./$x;done
SH
ssh "$K3_SSH" "cd $work && bash -se" > results/K3-full.txt 2>&1 <<'SH'
ulimit -c 0
for x in dequant-test-cmake-v0 dequant-test-cmake-v72;do echo "$x";nice -n 15 taskset -c 7 ./$x --gtest_color=no;done
SH
(cd build && shasum -a 256 formal-v0 formal-v72) | ssh "$K3_SSH" "cat > $work/formal.sha256"
for i in {1..5};do
    ssh "$K3_SSH" "cd $work && bash -se" < scripts/k3-run.sh > "results/K3_X100-pair-v72-formal-v0-$(date -u +%Y%m%dT%H%M%SZ).txt"
done
python3 scripts/k3-report.py
