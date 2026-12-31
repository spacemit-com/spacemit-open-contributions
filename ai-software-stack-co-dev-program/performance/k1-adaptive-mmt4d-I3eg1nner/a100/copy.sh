#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
h=${K3_SSH:?}
d=$(ssh "$h" 'mktemp -d "$HOME/.spert-copy.XXXXXXXX"')
[[ $d =~ ^/home/[a-zA-Z0-9_-]+/\.spert-copy\.[a-zA-Z0-9]+$ ]]
trap 'ssh "$h" "rm -rf -- $d"' EXIT
scp -q -r copy.cc ../build/deps/spine_runtime_riscv64/{include,lib/libspert.so.1} "$h:$d/"
ssh "$h" "cd $d && bash -se" <<'SH'
ulimit -c 0
date -u
g++ --version
nice -n 15 g++ -std=c++17 -march=rv64gcv -O2 -Iinclude copy.cc ./libspert.so.1 -o copy
sha256sum copy.cc copy libspert.so.1
[[ $(ai-core-stat) == '0/8 blk (0%)' ]]
LD_LIBRARY_PATH=$PWD timeout -k 3 20 nice -n 15 taskset -c 7 ./copy
SH
