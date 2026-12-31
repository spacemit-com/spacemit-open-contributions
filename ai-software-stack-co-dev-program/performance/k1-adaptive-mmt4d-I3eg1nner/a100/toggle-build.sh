#!/bin/bash
# Build the same-binary A/B/A driver. Round 1 files are left untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 a100/toggle-gen.py | tee a100/toggle-build.log
docker run --rm --network=none --platform linux/amd64 -v k1b-vol:/w:ro -v "$PWD:/t" -w /t ubuntu:22.04 bash -ec '
rt=build/deps/spine_runtime_riscv64
cxx=$(echo /w/tc/*/bin/riscv64-unknown-linux-gnu-g++)
$cxx --version | head -1
$cxx -Ia100 -std=c++17 -march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii -O2 -fno-tree-vectorize \
 -Ibuild/src-v72/{inc,src,utils,src/ime2,src/ime2/inner-kernel,src/ime2/micro-kernel} -I$rt/include -Ibuild/deps/spine_tensor_types/include \
 -DSPINE_KERNEL_ENABLE_IME2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
 a100/toggle.cc build/src-v72/src/spe_kernel_cxx_helper.cc build/src-v72/src/{ime2,scalar}/spe_mmt4d_{quantize_v2,quantize_x*}.cc \
 -L$rt/lib -lspert -pthread -latomic -o a100/toggle
sha256sum a100/toggle a100/toggle.cc a100/ime2c2_kernel.h a100/spe_mmt4d_quantize_x8x8_inner_kernel_c2.h $rt/lib/libspert.so.1' | tee -a a100/toggle-build.log
