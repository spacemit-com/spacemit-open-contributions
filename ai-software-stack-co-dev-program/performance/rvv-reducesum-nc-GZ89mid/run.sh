#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Usage: bash run.sh SPINE_TREE OUTPUT_DIR [TYPES_INCLUDE] [SDK_INCLUDE]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?SpineKernel tree required}" && pwd)
out=${2:?new output directory required}
types=${3:-"$root/types/include"}
sdk=${4:-"$root/sdk/include"}
mkdir "$out"
out=$(cd "$out" && pwd)
cd "$out"
sed 's/\r$//' "$root/src/rvv/spe_reduce_sum_nc.cc" > base.cc
echo '837b48193c16ba15754007d4a576887a95fbdb7ee03ff00f9b336c773c166210  base.cc' | sha256sum -c -
patch -s --fuzz=0 -o previous.cc base.cc < "$here/adaptive.patch"
patch -s --fuzz=0 -o candidate.cc base.cc < "$here/k3.patch"

flags=(-std=c++17 -O3 -march=rv64gcv_zfh_zvfh_zba_zbb -mabi=lp64d
       -I"$root/inc" -I"$root/src" -I"$root/src/rvv" -I"$root/src/rvv/inner-kernel"
       -I"$root/src/rvv/micro-kernel" -ffunction-sections -fdata-sections -DNDEBUG
       -I"$root/utils" -I"$types" -I"$sdk")
build() { g++ "${flags[@]}" "$@"; }
build -c "$root/src/rvv/spe_reduce.cc" -o reduce.o
build -c "$root/src/scalar/spe_reduce_sum_nc.cc" -o scalar.o
build -Dspe_reduce_sum_nc=base_nc -Dget_spe_reduce_sum_nc_function=get_base -c base.cc -o base.o
build -Dspe_reduce_sum_nc=previous_nc -Dget_spe_reduce_sum_nc_function=get_previous -c previous.cc -o previous.o
build -c candidate.cc -o candidate.o
build "$here/compare.cc" base.o previous.o candidate.o scalar.o reduce.o -Wl,--gc-sections -lspert -pthread -o compare

{
    grep PRETTY_NAME /etc/os-release
    uname -rm
    g++ --version | head -1
    ldd compare | grep spert | awk '{print $1,$3}'
    cat /sys/devices/system/cpu/cpu2/cpufreq/scaling_governor || true
    sha256sum base.cc previous.cc candidate.cc compare
    (cd "$here"; sha256sum run.sh compare.cc k3.patch adaptive.patch)
    (cd "$sdk"; sha256sum spert_arch_info.h)
    (cd "$root"; sha256sum src/rvv/spe_reduce.cc src/scalar/spe_reduce_sum_nc.cc src/rvv/inner-kernel/spe_reduce_inner_kernel.h)
} >environment.txt
record_state() {
    printf '%s %s ' "$(date --iso-8601=seconds)" "$1"
    cat /sys/devices/system/cpu/cpu2/cpufreq/scaling_cur_freq /sys/class/thermal/thermal_zone*/temp | xargs
}
for run in 1 2 3; do
    record_state "start-$run" >>environment.txt
    taskset -c 2 ./compare >"run$run.csv" 2>"check$run.log" || { cat "check$run.log"; exit 1; }
    record_state "end-$run" >>environment.txt
    cat "check$run.log"
done
