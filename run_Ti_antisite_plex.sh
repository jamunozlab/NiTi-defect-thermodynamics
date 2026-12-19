#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")"

echo "$(date): Starting Stage 1"

seq 2296 2344 | xargs -P 7 -I '{}' bash -c '
    set -e
    sim=$(printf "simulation%06d" "$1")
    echo "$(date): START $sim"
    cd "simulations/$sim"
    bash runc.sh
    grep -q "All done" output.txt
    echo "$(date): FINISH $sim"
' _ '{}'

echo "$(date): Stage 1 completed"

echo "$(date): Starting Stage 2"

seq 2345 2347 | xargs -P 3 -I '{}' bash -c '
    set -e
    sim=$(printf "simulation%06d" "$1")
    echo "$(date): START $sim"
    cd "simulations/$sim"
    bash runc.sh
    grep -q "All done" output.txt
    echo "$(date): FINISH $sim"
' _ '{}'

echo "$(date): Stage 2 completed"
echo "$(date): Ti antisite plex completed"

