#!/usr/bin/env bash
#
# DECISIVE multi-engine online differential: 2-GPU data parallel.
#
# Compares, at equal GPU count (both RTX 2060s), the stock multi-process DP
# serving stack against the free-threaded single-process design:
#
#   mp2        stock DP=2: 2 EngineCore subprocesses + frontend, ZMQ/msgpack.
#              (--data-parallel-size 2)
#   inproc2    VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2: 2 engines on 2 GPUs,
#              ONE process, engine step threads, no IPC. Single frontend thread.
#   inproc2+ft add VLLM_FT_THREADED_OUTPUT=1: the shared frontend's
#              process_outputs is itself threaded across cores.
#
# All use the same FT binary; they differ only in serving architecture. The
# question: with 2 engines funnelling into one frontend, does the free-threaded
# single-process stack match/beat multi-process, and does threading the frontend
# help once it carries the aggregate 2-engine load?
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
export PROF_ROOT="$HERE"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
LOGDIR="$HERE/logs"; mkdir -p "$LOGDIR"

MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
PORT="${PORT:-8013}"
CONCURRENCY="${CONCURRENCY:-16,64,128,256}"
NUM_REQUESTS="${NUM_REQUESTS:-400}"
MAX_TOKENS="${MAX_TOKENS:-96}"

wait_health() {
    for _ in $(seq 1 150); do
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        sleep 2
    done
    return 1
}

wait_gpu_free() {
    for _ in $(seq 1 40); do
        local m
        m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc 2>/dev/null || echo 9999)
        [ "${m:-9999}" -lt 400 ] 2>/dev/null && return 0
        sleep 2
    done
}

launch() {
    local cfg=$1; shift
    case "$cfg" in
        mp2)
            env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server \
                --model "$MODEL" --port "$PORT" --enforce-eager --max-model-len 2048 \
                --gpu-memory-utilization 0.5 --data-parallel-size 2 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/multi_${cfg}_server.log" 2>&1 & echo $! ;;
        inproc2)
            env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server \
                --model "$MODEL" --port "$PORT" --enforce-eager --max-model-len 2048 \
                --gpu-memory-utilization 0.5 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/multi_${cfg}_server.log" 2>&1 & echo $! ;;
        inproc2+ft)
            env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
                VLLM_FT_THREADED_OUTPUT=1 VLLM_FT_OUTPUT_THREADS=8 VLLM_FT_OUTPUT_MIN_BATCH=8 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server \
                --model "$MODEL" --port "$PORT" --enforce-eager --max-model-len 2048 \
                --gpu-memory-utilization 0.5 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/multi_${cfg//+/_}_server.log" 2>&1 & echo $! ;;
    esac
}

run_cfg() {
    local cfg=$1
    local client_log="$LOGDIR/multi_${cfg//+/_}_client.log"
    echo "==================================================================="
    echo "=== CONFIG=$cfg -> $client_log"
    local pid; pid=$(launch "$cfg")
    if ! wait_health; then
        echo "!! $cfg unhealthy; tail:"; tail -20 "$LOGDIR/multi_${cfg//+/_}_server.log"
        kill "$pid" 2>/dev/null || true; wait_gpu_free; return 1
    fi
    env -u VIRTUAL_ENV "$VENV_PY" "$HERE/online_load.py" \
        --base-url "http://127.0.0.1:$PORT" --model "$MODEL" \
        --num-requests "$NUM_REQUESTS" --concurrency "$CONCURRENCY" \
        --max-tokens "$MAX_TOKENS" --logprobs "${LOGPROBS:-0}" 2>&1 | tee "$client_log" | grep -E '^RESULT'
    kill "$pid" 2>/dev/null || true
    wait_gpu_free; sleep 2
}

CONFIGS="${CONFIGS:-mp2 inproc2 inproc2+ft}"
for cfg in $CONFIGS; do run_cfg "$cfg"; done

echo
echo "================= MULTI-ENGINE (2-GPU DP) DIFFERENTIAL ================="
echo "config      | $(printf '%s ' $(echo $CONCURRENCY | tr ',' ' ') | sed 's/ / req\/s | /g')"
for cfg in $CONFIGS; do
    log="$LOGDIR/multi_${cfg//+/_}_client.log"
    printf "%-11s |" "$cfg"
    grep -E '^RESULT' "$log" 2>/dev/null | sed -nE 's/.*req_per_s=([0-9.]+).*/ \1/p' | tr -d '\n'
    echo
done
