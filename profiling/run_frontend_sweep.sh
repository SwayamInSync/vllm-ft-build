#!/usr/bin/env bash
#
# Differential-GIL sweep for the frontend/dataplane hot paths.
#
# Runs frontend_gil_bench.py for each workload under BOTH PYTHON_GIL=1 (GIL on,
# control) and PYTHON_GIL=0 (free-threaded) on the SAME free-threaded binary,
# then prints the differential table. Any tokens/s uplift GIL-off vs GIL-on is
# attributable to free-threading.
#
# Usage:
#   ./run_frontend_sweep.sh                 # default sizes
#   FAST_ONLY=1 ./run_frontend_sweep.sh     # skip the slow pure-Python path
#
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
LOGDIR="$HERE/logs"
mkdir -p "$LOGDIR"

THREADS="${THREADS:-1,2,4,8}"
# detok-fast / output-build are cheap -> large sizes. detok-slow is pure Python
# and ~4000x slower per token, so it uses a much smaller size.
FAST_SEQS="${FAST_SEQS:-512}"
FAST_GEN="${FAST_GEN:-256}"
SLOW_SEQS="${SLOW_SEQS:-128}"
SLOW_GEN="${SLOW_GEN:-96}"

run_one() {
    local workload=$1 gil=$2 seqs=$3 gen=$4
    local expect="off"; [ "$gil" = "1" ] && expect="on"
    local log="$LOGDIR/${workload}_gil${gil}.log"
    echo "=== $workload  PYTHON_GIL=$gil  seqs=$seqs gen=$gen -> $log"
    # env -u VIRTUAL_ENV: the devbox inherits VIRTUAL_ENV=.venv (py3.12);
    # strip it so we use the 3.14t build.
    PYTHON_GIL=$gil env -u VIRTUAL_ENV "$VENV_PY" "$HERE/frontend_gil_bench.py" \
        --workload "$workload" --num-seqs "$seqs" --gen-len "$gen" \
        --threads "$THREADS" --expect-gil "$expect" 2>&1 | tee "$log" \
        | grep -E '^RESULT|^\[runtime\]' || true
}

WORKLOADS=(detok-fast output-build)
[ "${FAST_ONLY:-0}" = "1" ] || WORKLOADS+=(detok-slow)

for wl in "${WORKLOADS[@]}"; do
    if [ "$wl" = "detok-slow" ]; then
        seqs=$SLOW_SEQS; gen=$SLOW_GEN
    else
        seqs=$FAST_SEQS; gen=$FAST_GEN
    fi
    for gil in 1 0; do
        run_one "$wl" "$gil" "$seqs" "$gen"
    done
done

echo
echo "================= DIFFERENTIAL SUMMARY ================="
env -u VIRTUAL_ENV "$VENV_PY" "$HERE/analyze_frontend.py" "$LOGDIR"/*.log
