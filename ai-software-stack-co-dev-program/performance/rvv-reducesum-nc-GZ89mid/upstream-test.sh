#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build only the unmodified upstream ReduceSum NC GoogleTest suite on X100.
set -euo pipefail
root=$(cd "${1:?SpineKernel tree}" && pwd)
out=$(cd "${2:?directory produced by run.sh}" && pwd)
types=${3:-"$root/types/include"}
sdk=${4:-"$root/sdk/include"}
tests=${5:-"$root/tests"}
cd "$out"
flags=(-std=c++17 -O3 -march=rv64gcv_zfh_zvfh_zba_zbb -mabi=lp64d
       -I"$root/inc" -I"$root/src" -I"$root/src/rvv" -I"$root/src/rvv/inner-kernel"
       -I"$root/src/rvv/micro-kernel" -ffunction-sections -fdata-sections -DNDEBUG
       -I"$root/utils" -I"$types" -I"$sdk" -I"$tests/include" -DSPINE_KERNEL_ENABLE_RVV)
g++ "${flags[@]}" -c "$root/src/spe_kernel_cxx_helper.cc" -o dispatch.o
g++ "${flags[@]}" -c "$tests/unit-tests/rvv/test_reduce_sum_nc.cc" -o gtest_nc.o
for version in base previous candidate; do
    g++ "${flags[@]}" -c "$version.cc" -o tested.o
    g++ "${flags[@]}" gtest_nc.o dispatch.o tested.o reduce.o scalar.o -Wl,--gc-sections -lgtest_main -lgtest -pthread -o "test_$version"
    taskset -c 2 "./test_$version" --gtest_color=no --gtest_filter='*RvvReduceSumNcf32f32_clip*' >"gtest_$version.log" 2>&1 || {
        tail -30 "gtest_$version.log"; exit 1;
    }
    grep -F '[  PASSED  ] 90 tests.' "gtest_$version.log"
done
