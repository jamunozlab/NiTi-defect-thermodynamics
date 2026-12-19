#!/bin/bash

set -euo pipefail

cd "$HOME/Documents/GitHub/NiTi-defect-thermodynamics"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

run_simulation() {

    local sim

    sim=$(printf "simulation%06d" "$1")

    echo "$(date): START $sim"

    (
        cd "simulations/$sim"
        bash runc.sh
        grep -q "All done" output.txt
    ) || return 1

    echo "$(date): FINISH $sim"
}

export -f run_simulation

# Stage 1: 49 simulations, 14 MPI ranks

echo "$(date): Starting Stage 1"

seq 2244 2292 | xargs -P 7 -I '{}' \
    bash -c 'run_simulation "$1"' _ '{}'

echo "$(date): Stage 1 completed"

# Stage 2: 3 simulations, 12 MPI ranks

echo "$(date): Starting Stage 2"

seq 2293 2295 | xargs -P 3 -I '{}' \
    bash -c 'run_simulation "$1"' _ '{}'

echo "$(date): Stage 2 completed"

echo "$(date): Stoichiometric antisite plex completed"

