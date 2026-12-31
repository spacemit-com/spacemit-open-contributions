#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
docker run --rm --network=none --platform linux/amd64 -e variant="${1:-base}" -v k1b-vol:/w:ro -v "$PWD:/t" -w /t ubuntu:22.04 bash -ec '
inc=; out=a100/grid
if [[ $variant == c2 ]];then inc=-Ia100; out=a100/grid-c2;fi
rt=build/deps/spine_runtime_riscv64
cxx=$(echo /w/tc/*/bin/riscv64-unknown-linux-gnu-g++)
$cxx --version
$cxx $inc -std=c++17 -march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii -O2 -fno-tree-vectorize \
 -Ibuild/src-v72/{inc,src,utils,src/ime2,src/ime2/inner-kernel,src/ime2/micro-kernel} -I$rt/include -Ibuild/deps/spine_tensor_types/include \
 -DSPINE_KERNEL_ENABLE_IME2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
 a100/grid.cc build/src-v72/src/spe_kernel_cxx_helper.cc build/src-v72/src/{ime2,scalar}/spe_mmt4d_{quantize_v2,quantize_x*}.cc \
 -L$rt/lib -lspert -pthread -latomic -o $out
sha256sum $out a100/grid.cc $rt/lib/libspert.so.1'
