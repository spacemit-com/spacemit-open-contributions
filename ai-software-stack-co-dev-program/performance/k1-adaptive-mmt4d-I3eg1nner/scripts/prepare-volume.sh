#!/bin/bash
# Input: a directory containing extracted tc/ and cmake-3.31.6-linux-x86_64/.
set -euo pipefail
src=$(cd "$1" && pwd)
test -x "$src/tc/spacemit-toolchain-linux-glibc-x86_64-v1.2.4/bin/riscv64-unknown-linux-gnu-g++"
test -x "$src/cmake-3.31.6-linux-x86_64/bin/cmake"
if docker volume inspect k1b-vol >/dev/null 2>&1; then
    echo 'Existing k1b-vol left untouched.' >&2
    exit 1
fi
docker volume create k1b-vol
docker run --rm --network=none --platform linux/amd64 -v "$src:/input:ro" -v k1b-vol:/w ubuntu:22.04 bash -ec '
test -z "$(ls -A /w)"
mkdir /w/tc
cp -a /input/tc/spacemit-toolchain-linux-glibc-x86_64-v1.2.4 /w/tc/
cp -a /input/cmake-3.31.6-linux-x86_64 /w/
/w/tc/*/bin/riscv64-unknown-linux-gnu-g++ --version
/w/cmake-3.31.6-linux-x86_64/bin/cmake --version'
