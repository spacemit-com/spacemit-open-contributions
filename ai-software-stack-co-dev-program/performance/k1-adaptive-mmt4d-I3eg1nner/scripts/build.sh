#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
unzip -jo 'build/ninja-*.whl' '*/scripts/ninja' -d build
chmod +x build/ninja
[[ ${1:-v7} =~ ^v[0-9]+[a-z]?$ ]]
docker run --rm --network=none --platform linux/amd64 -e V="${1:-v7}" -e TREE="${TREE:-}" -e OUT="${OUT:-}" -e EXTRA="${EXTRA:-}" -e TARGET="${TARGET:-spine_test_ime1}" -v k1b-vol:/w:ro -v "$PWD:/t" -w /t ubuntu:22.04 bash -ec '
tree=${TREE:-build/src-$V}
export RISCV_ROOT_PATH=/w/tc/spacemit-toolchain-linux-glibc-x86_64-v1.2.4
export PATH=/w/cmake-3.31.6-linux-x86_64/bin:/t/build:$PATH
cmake -S $tree -B /tmp/rv -G Ninja -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_TOOLCHAIN_FILE=/t/$tree/cmake/linux_riscv64.toolchain.cmake \
 -DSPINE_KERNEL_BUILD_TEST=ON -DSPINE_KERNEL_ENABLE_IME2=OFF -DSPINE_KERNEL_ENABLE_AME=OFF \
 -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/t/build/deps/googletest \
 -DFETCHCONTENT_SOURCE_DIR_SPINE-RUNTIME=/t/build/deps/spine_runtime_riscv64 \
 -DFETCHCONTENT_SOURCE_DIR_SPINE-TENSOR-TYPES=/t/build/deps/spine_tensor_types \
 -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" $EXTRA
ninja -C /tmp/rv -j4 "$TARGET"
cp /tmp/rv/tests/$TARGET build/${OUT:-dequant-test-cmake-$V}'
