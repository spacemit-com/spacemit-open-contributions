#!/bin/bash
# K3 X100 sweeps for the upstream PR head: remainder depths and small widths, five batches each.
# Usage: K3_SSH=<alias> bash scripts/k3-sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."
host=${K3_SSH:?set K3_SSH}
work=$(ssh "$host" 'mktemp -d "$HOME/.spine-k1-sweep.XXXXXXXX"')
[[ $work =~ ^/home/[a-zA-Z0-9_-]+/\.spine-k1-sweep\.[a-zA-Z0-9]+$ ]]
trap 'ssh "$host" "rm -rf -- $work"' EXIT
mkdir -p results
(cd build && shasum -a 256 formal-rem-v0 formal-rem-v72g formal-tiny-v0 formal-tiny-v72g) > build/k3-sweep.sha256
scp -q build/formal-rem-v0 build/formal-rem-v72g build/formal-tiny-v0 build/formal-tiny-v72g "$host:$work/"
scp -q build/k3-sweep.sha256 "$host:$work/formal.sha256"
ssh "$host" "cd $work && sha256sum -c formal.sha256 && ai-core-stat"
for i in 1 2 3 4 5;do
  for sweep in rem tiny;do
    ssh "$host" "cd $work && bash -se -- formal-$sweep-v0 formal-$sweep-v72g" < scripts/k3-run-sweep.sh > "results/K3_X100-$sweep-pair-v72g-formal-$sweep-v0-$(date -u +%Y%m%dT%H%M%SZ).txt"
    echo "batch $i $sweep done"
  done
done
ssh "$host" "cd $work && ai-core-stat"
