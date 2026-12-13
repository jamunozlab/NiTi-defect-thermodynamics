#!/bin/bash

run_experiment() {

    local experiment="$1"

    grep -Eo 'simulation[0-9]{6}' \
        "experiments/$experiment" |
    sort -u |
    xargs -P 3 -I "{}" /bin/bash -c '
        sim="$1"

        cd "simulations/$sim" || exit 1

        echo "$(date): Starting $sim"

        bash runc.sh
        rc=$?

        echo "$(date): Finished $sim, exit code $rc"

        exit "$rc"
    ' _ "{}"
}

run_experiment experiment000181 \
    > experiment000181_run.log 2>&1 &
pid500=$!

run_experiment experiment000182 \
    > experiment000182_run.log 2>&1 &
pid600=$!

wait "$pid500"
rc500=$?

wait "$pid600"
rc600=$?

echo "$(date): Experiment 181 exit code: $rc500"
echo "$(date): Experiment 182 exit code: $rc600"

if [ "$rc500" -ne 0 ] || [ "$rc600" -ne 0 ]; then
    exit 1
fi
