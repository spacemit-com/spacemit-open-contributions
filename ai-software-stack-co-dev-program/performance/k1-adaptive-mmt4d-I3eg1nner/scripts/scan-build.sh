#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
docker run --rm --network=none --platform linux/amd64 -e MODE="${1:-scan}" -e SUFFIX="${2:-}" -v k1b-vol:/w:ro -v "$PWD:/t" -v "${SOURCE:-$PWD/spine-kernel}:/t/spine-kernel:ro" -w /t ubuntu:22.04 bash -ec '
tc=/w/tc/spacemit-toolchain-linux-glibc-x86_64-v1.2.4/bin/riscv64-unknown-linux-gnu
extra=()
output=scan
if [[ $MODE == test ]]; then
    output=dequant-test
    g=build/deps/googletest/googletest
    extra=(-I$g -I$g/include -Ispine-kernel/tests/include $g/src/{gtest-all,gtest_main}.cc spine-kernel/tests/unit-tests/ime1/test_mmt4d_dequant_v2.cc spine-kernel/src/{ime1,scalar}/spe_mmt4d_add_quantize_v2.cc)
elif [[ $MODE == diff ]]; then
    output=diff
    extra=(scripts/diff.cc)
    if [[ $SUFFIX == -v* || $SUFFIX == -multi* ]]; then extra+=(-DMULTI_ROW); fi
elif [[ $MODE == diffrq ]]; then
    # Requant (INT8->INT8) differential driver; see notes/v73-prereg.md.
    output=diff-rq
    extra=(scripts/diff-rq.cc)
elif [[ $MODE == formal ]]; then
    output=formal
    extra=(scripts/formal.cc)
elif [[ $MODE == formalrem ]]; then
    # Remainder-depth variant of the formal driver (non-empty K tails).
    output=formal-rem
    extra=(scripts/formal-rem.cc)
elif [[ $MODE == formaltiny ]]; then
    # Small-width variant of the formal driver (15 and 17 columns).
    output=formal-tiny
    extra=(scripts/formal-tiny.cc)
elif [[ $MODE == formalrq ]]; then
    # Requant counterpart of the formal driver; see notes/v73-prereg.md.
    output=formal-rq
    extra=(scripts/formal-rq.cc)
elif [[ $MODE == fresh ]]; then
    output=fresh
    extra=(-DFRESH scripts/scan.cc)
elif [[ $MODE == rotate ]]; then
    output=rotate
    extra=(-DROTATE scripts/scan.cc)
elif [[ $MODE == hold ]]; then
    output=hold
    extra=(build/hold.cc)
else
"$tc-g++" -std=c++17 -march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii -O3 -fno-tree-vectorize \
 -Ispine-kernel/{inc,src,utils} -Ibuild/deps/{spine_runtime_riscv64,spine_tensor_types}/include \
 -c scripts/scan.cc -o build/scan$SUFFIX.o
extra=(build/scan$SUFFIX.o)
fi
"$tc-g++" -std=c++17 -march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii -O3 -fno-tree-vectorize \
 -Ispine-kernel/{inc,src,utils,src/ime1,src/ime1/inner-kernel,src/ime1/micro-kernel} -Ibuild/deps/{spine_runtime_riscv64,spine_tensor_types}/include \
 -DSPINE_KERNEL_ENABLE_IME1 -ffunction-sections -fdata-sections -Wl,--gc-sections -static-libstdc++ -static-libgcc "${extra[@]}" \
 spine-kernel/src/{spe_kernel_cxx_helper,ime1/spe_mmt4d_quantize_v2,ime1/spe_mmt4d_quantize_x8x8_requant,scalar/spe_mmt4d_quantize_v2,scalar/spe_mmt4d_quantize_x*}.cc -pthread -latomic -o build/$output$SUFFIX'
