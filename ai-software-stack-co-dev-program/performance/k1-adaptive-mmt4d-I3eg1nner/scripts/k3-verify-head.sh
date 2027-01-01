#!/bin/bash
# K3 check of the upstream PR head: X100 (IME1) full suite + differential, A100 (IME2) shared
# helper via the SpineRuntime adapter. Private temp dir, one X100 thread at nice 15, cleanup.
set -euo pipefail
cd "$(dirname "$0")/.."
host=${K3_SSH:?Set K3_SSH to an SSH alias for the K3}
tag=${1:?binary tag, e.g. prhead142b528}
work=$(ssh "$host" 'mktemp -d "$HOME/.spine-k1-check.XXXXXXXX"')
[[ $work =~ ^/home/[a-zA-Z0-9_-]+/\.spine-k1-check\.[a-zA-Z0-9]+$ ]]
trap 'ssh "$host" "rm -rf -- $work"' EXIT
mkdir -p results
scp -q "build/dequant-test-cmake-$tag" "build/diff-$tag" build/a100-check-prhead build/a100-check-v72 build/deps/spine_runtime_riscv64/lib/libspert.so.1 "$host:$work/"
ssh "$host" "cd $work && bash -se" > "results/K3_X100-head-$tag-$(date -u +%Y%m%dT%H%M%SZ).txt" 2>&1 <<'SH'
ulimit -c 0
uname -r
grep PRETTY /etc/os-release
grep Cpus_allowed_list /proc/self/status
sha256sum dequant* diff*
ai-core-stat
echo "== X100 CPU7: full IME1 suite"
nice -n 15 taskset -c 7 ./dequant-test-cmake-* --gtest_color=no
echo "== X100 CPU7: differential driver"
nice -n 15 taskset -c 7 ./diff-*
SH
ssh "$host" "cd $work && bash -se" > "results/K3_A100-head-$(date -u +%Y%m%dT%H%M%SZ).txt" 2>&1 <<'SH'
ulimit -c 0
uname -r
sha256sum a100-check-prhead a100-check-v72 libspert.so.1
ai-core-stat
ln -s libspert.so.1 libspert.so
export LD_LIBRARY_PATH=$PWD
for i in 1 2;do
  echo "== A100 run $i: PR head helper (11 shapes)"
  timeout 90 ./a100-check-prhead --gtest_color=no
  ai-core-stat
done
echo "== A100 control: 9-shape helper (archived check, same session)"
timeout 90 ./a100-check-v72 --gtest_color=no
ai-core-stat
SH
echo "logs written"
