#!/bin/bash

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

xargs -P 7 -I '{}' /bin/bash -c '
    sid="$1"
    echo "$(date) START $sid"

    if bash "simulations/$sid/runc.sh"; then
        echo "$(date) DONE $sid"
    else
        echo "$(date) FAILED $sid"
        exit 1
    fi
' _ '{}' < ti_vacancies_05_simulations.txt

