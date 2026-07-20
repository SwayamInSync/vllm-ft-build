#!/usr/bin/env bash
# 2x2 crossover-at-Tier-1: {mp2, inproc2shard} x {eager, graphs} at conc256 lp20.
# Answers: with CUDA graphs cutting the engine-step CPU, does the FT frontend
# advantage convert into a THROUGHPUT win at the heavy-logprob operating point,
# or is it still parity (GPU-compute-bound)? 2 interleaved reps for the noise band.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/logs/graph2x2"; mkdir -p "$OUT"
export LOGPROBS=20 NUM_PROMPTS=600 CONC=256

run_cell() {
    local mode=$1 cfg=$2 rep=$3 eager
    [ "$mode" = "eager" ] && eager=1 || eager=0
    local port=$((8040 + RANDOM % 200))
    echo ">>> rep$rep $cfg $mode (EAGER=$eager port=$port) $(date +%H:%M:%S)"
    EAGER=$eager CONFIGS="$cfg" PORT=$port bash "$HERE/run_official_bench.sh" \
        > "$OUT/${cfg}_${mode}_rep${rep}.out" 2>&1
    # brief settle so GPU mem is fully released before the next server
    sleep 5
}

for rep in 1 2; do
    run_cell eager  mp2          "$rep"
    run_cell eager  inproc2shard "$rep"
    run_cell graphs mp2          "$rep"
    run_cell graphs inproc2shard "$rep"
done
echo "=== ALL DONE $(date +%H:%M:%S) ==="
