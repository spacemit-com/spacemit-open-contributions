#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for batch in {1..5}; do
    [[ ! -e STOP ]] || exit 1
    for attempt in {1..3}; do
        if bash scripts/pair.sh "$1" "$2" formal-v0 > /dev/null; then break; else rc=$?; fi
        if [[ $rc != 4 || $attempt == 3 ]]; then exit "$rc"; fi
    done
    echo "$1 $2 batch $batch complete"
done
