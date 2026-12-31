#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
host=${K3_SSH:?set SSH alias}
dir=$(ssh "$host" 'mktemp -d "$HOME/.spine-spert.XXXXXXXX"')
[[ $dir =~ ^/home/[a-zA-Z0-9_-]+/\.spine-spert\.[a-zA-Z0-9]+$ ]]
trap 'ssh "$host" "rm -rf -- $dir"' EXIT
sdk=build/deps/spine_runtime_riscv64
scp -q -r "$sdk/include" "$sdk/lib/libspert.so.1" scripts/a100-probe.cc build/spine-runtime/examples/quickstart/demo.cpp "$host:$dir/"
if [[ ${1:-} == check ]];then scp -q build/a100-check "$host:$dir/";fi
ssh "$host" "cd $dir && bash -se -- ${1:-probe}" <<'SH'
ulimit -c 0
uname -r
date -u
grep Cpus_allowed_list /proc/self/status
sha256sum libspert.so.1 a100-probe.cc demo.cpp
ln -s libspert.so.1 libspert.so
export LD_LIBRARY_PATH=$PWD
for src in a100-probe.cc demo.cpp;do
 nice -n 15 g++ -std=c++17 -O2 -march=rv64gcv -Iinclude "$src" -L. -lspert -pthread -o "${src%.*}"
 timeout 30 ./"${src%.*}"
done
if [[ $1 == check ]];then sha256sum a100-check;timeout 90 ./a100-check --gtest_color=no;fi
SH
