#!/bin/bash

set -e
set -o pipefail

cd "$(dirname "$0")"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "$(date): Starting Ni51Ti49 plex"

grep -hEo 'simulation[0-9]{6}' \
    experiments/experiment000183 \
    experiments/experiment000184 \
    experiments/experiment000185 \
    experiments/experiment000186 |
sort -u |
xargs -P 6 -I "{}" /bin/bash -c '

    sim="$1"

    cd "simulations/$sim" || exit 1

    if [ -f output.txt ] &&
       grep -q "All done" output.txt; then
        echo "$(date): Skipping completed $sim"
        exit 0
    fi

    echo "$(date): Starting $sim"

    bash runc.sh
    rc=$?

    echo "$(date): Finished $sim, exit code $rc"

    exit "$rc"

' _ "{}"

echo "$(date): Ni51Ti49 plex completed"
