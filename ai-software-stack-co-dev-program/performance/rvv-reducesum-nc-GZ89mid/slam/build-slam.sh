#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# build-slam.sh FASTLIO2RV_CLONE SPINE_UPSTREAM SOURCE_CC TYPES_INCLUDE SDK_INCLUDE FP64_ROOT
set -eo pipefail
d=$(cd "$(dirname "$0")" && pwd)
rv=$(cd "$1" && pwd)
export FASTLIO_SUM_ROOT=$(realpath "$2")
export FASTLIO_SUM_K3=$(realpath "$3")
export FASTLIO_SUM_TYPES=$(realpath "$4")
export FASTLIO_SUM_SDK=$(realpath "$5")
export FASTLIO_SPINE_ROOT=$(realpath "$6")
export FASTLIO_WITH_LIVOX=OFF FASTLIO_K3_FRONT=ON
base="$FASTLIO_SUM_ROOT/src/rvv/spe_reduce_sum_nc.cc"
[[ $(git -C "$rv" rev-parse HEAD) == c67b569cb45d785fb817cf1fe1650aa372d155b9 ]]
test -z "$(git -C "$rv" status --porcelain)"
test "$(sed 's/\r$//' "$base" | sha256sum | cut -d' ' -f1)" = 837b48193c16ba15754007d4a576887a95fbdb7ee03ff00f9b336c773c166210
git -C "$rv" apply --check "$d/fastlio2rv-reducesum.patch"
git -C "$rv" apply "$d/fastlio2rv-reducesum.patch"
git -C "$rv" diff --check
sha256sum "$d/fastlio2rv-reducesum.patch" "$base" "$FASTLIO_SUM_K3" "$FASTLIO_SPINE_ROOT/src/rvv/spe_reduce_absmax_nc_f64.cc"
bash "$rv/tools/build.sh"
