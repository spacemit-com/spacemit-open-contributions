#!/usr/bin/env bash
# Build the independent self-written benchmark + self kernels against the
# unmodified official SpineKernel library (no official benchmark files used).
#
# Required env:
#   SPINE_KERNEL_ROOT  path to an unmodified official spacemit-com/spine-kernel clone
# Optional env:
#   RISCV_ROOT_PATH    RISC-V toolchain root (default: existing K3 toolchain path)
#   OFFICIAL_BUILD     prebuilt official CMake build dir with libspekernel.a/libspert;
#                      if omitted, configures/builds the official `spekernel` target
#   BUILD_ROOT         output build dir (default: <repo>/bench_build)
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
SPINE_KERNEL_ROOT="${SPINE_KERNEL_ROOT:?set SPINE_KERNEL_ROOT to an unmodified official spine-kernel clone}"
RISCV_ROOT_PATH="${RISCV_ROOT_PATH:-/home/user/Doubao/chats/38462875178598402/k3-toolchain/spacemit-toolchain-linux-glibc-x86_64-v1.1.2}"
BUILD_ROOT="${BUILD_ROOT:-$HERE/bench_build}"
JOBS="${JOBS:-8}"
OFFICIAL_BUILD="${OFFICIAL_BUILD:-}"

if [ -z "$OFFICIAL_BUILD" ]; then
  OFFICIAL_BUILD="$BUILD_ROOT/official"
  cmake -G Ninja -S "$SPINE_KERNEL_ROOT" -B "$OFFICIAL_BUILD" \
    -DCMAKE_TOOLCHAIN_FILE="$SPINE_KERNEL_ROOT/cmake/linux_riscv64.toolchain.cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSPINE_KERNEL_BUILD_BENCHMARKS=OFF \
    -DSPINE_KERNEL_BUILD_TEST=OFF \
    -DSPINE_KERNEL_BUILD_SHARED_LIB=OFF
  cmake --build "$OFFICIAL_BUILD" --target spekernel -j "$JOBS"
fi
if [ ! -f "$OFFICIAL_BUILD/src/libspekernel.a" ]; then
  echo "missing $OFFICIAL_BUILD/src/libspekernel.a" >&2
  exit 1
fi
if [ ! -f "$OFFICIAL_BUILD/_deps/spine-runtime-src/lib/libspert.so.0.7.6" ]; then
  echo "missing libspert.so.0.7.6 under $OFFICIAL_BUILD/_deps" >&2
  exit 1
fi

CXX="$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++"
CC="$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-gcc"
SYSROOT="$RISCV_ROOT_PATH/sysroot"
MARCH="rv64gcv_zfh_zvfh_zba_zicbop_zihintpause"
INCS=(
  "-I$SPINE_KERNEL_ROOT/inc"
  "-I$SPINE_KERNEL_ROOT/utils"
  "-I$SPINE_KERNEL_ROOT/src"
  "-I$OFFICIAL_BUILD/_deps/spine-runtime-src/include"
  "-I$OFFICIAL_BUILD/_deps/spine-tensor-types-src/include"
)
mkdir -p "$BUILD_ROOT/obj"
COMMON=(--sysroot="$SYSROOT" -march="$MARCH" -mabi=lp64d -O3 -DNDEBUG -fno-tree-vectorize -fno-tree-loop-vectorize)
DEFS=(-DSPINE_KERNEL_ENABLE_IME1 -DSPINE_KERNEL_ENABLE_IME2 -DSPINE_KERNEL_ENABLE_RVV)

"$CXX" "${COMMON[@]}" "${DEFS[@]}" "${INCS[@]}" -std=gnu++17 -fPIC -fomit-frame-pointer \
  -Wno-unused-function -Wno-unused-parameter -Wno-pointer-arith -Wno-narrowing \
  -c "$HERE/bench/self_bench.cc" -o "$BUILD_ROOT/obj/self_bench.o"

for src in "$HERE"/bench/asm/self_mmt4d_*.s; do
  obj="$BUILD_ROOT/obj/$(basename "${src%.s}").o"
  "$CC" --sysroot="$SYSROOT" -march="$MARCH" -mabi=lp64d -c "$src" -o "$obj"
done

"$CXX" "${COMMON[@]}" --sysroot="$SYSROOT" \
  "$BUILD_ROOT/obj/self_bench.o" "$BUILD_ROOT"/obj/self_mmt4d_*.o \
  "$OFFICIAL_BUILD/src/libspekernel.a" "$OFFICIAL_BUILD/_deps/spine-runtime-src/lib/libspert.so.0.7.6" \
  -Wl,-rpath,'$ORIGIN' -latomic -lrt -lpthread -o "$BUILD_ROOT/self_bench"
cp -f "$OFFICIAL_BUILD/_deps/spine-runtime-src/lib/libspert.so.0.7.6" "$BUILD_ROOT/libspert.so.1"
echo "built $BUILD_ROOT/self_bench"
sha256sum "$BUILD_ROOT/self_bench" "$BUILD_ROOT/libspert.so.1"
