#!/bin/bash

set -euo pipefail

cd "$HOME/Documents/GitHub/NiTi-defect-thermodynamics"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

seq 2192 2243 | xargs -P 7 -I '{}' bash -c '
    set -e

    sim=$(printf "simulation%06d" "$1")

    echo "$(date): START $sim"

    cd "simulations/$sim"
    bash runc.sh

    echo "$(date): FINISH $sim"
' _ '{}'

echo "$(date): Ti vacancy plex completed"
