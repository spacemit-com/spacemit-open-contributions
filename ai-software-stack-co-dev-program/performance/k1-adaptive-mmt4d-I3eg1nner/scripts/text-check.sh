#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
docker run --rm --network=none --platform linux/amd64 -v k1b-vol:/w:ro -v "$PWD:/t:ro" ubuntu:22.04 bash -ec '
for v in 7 72 72f 72g; do
    /w/tc/*/bin/riscv64-unknown-linux-gnu-objcopy -O binary -j .text /t/build/formal-v$v /tmp/$v
    sha256sum /tmp/$v
done
cmp /tmp/7 /tmp/72'
