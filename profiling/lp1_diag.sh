#!/usr/bin/env bash
# DIAGNOSTIC: reproduce & characterize the FT in-proc + graphs degradation at
# lp1. Fresh standalone server, ramp concurrency, print req/s + server liveness
# after each cell, and dump server-log tail if throughput collapses.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/logs/lp1_diag"; mkdir -p "$OUT"
VENV_PY="$BUILD_REPO/.venv/bin/python"
export HF_HOME="$BUILD_REPO/cache"
MODEL="HuggingFaceTB/SmolLM2-360M-Instruct"
PORT=8622
SLOG="$OUT/server.log"

env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
    VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
    CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
    "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
    -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY --max-model-len 2048 \
    --gpu-memory-utilization 0.5 --no-enable-log-requests --disable-log-stats \
    > "$SLOG" 2>&1 &
PID=$!
echo "launched pid=$PID $(date +%H:%M:%S)"
for _ in $(seq 1 150); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 2; done
echo "health OK $(date +%H:%M:%S); settle 15s"; sleep 15

runbench() {  # conc np tag
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$PORT" --dataset-name random \
        --random-input-len 128 --random-output-len 96 --num-prompts "$2" --max-concurrency "$1" \
        --ignore-eos --percentile-metrics ttft,tpot,itl,e2el --logprobs 1 --disable-tqdm \
        > "$OUT/c$1_$3.out" 2>&1
    local rq=$(grep 'Request throughput' "$OUT/c$1_$3.out" | grep -oE '[0-9.]+' | head -1)
    local sc=$(grep 'Successful requests' "$OUT/c$1_$3.out" | grep -oE '[0-9]+' | head -1)
    local fl=$(grep 'Failed requests' "$OUT/c$1_$3.out" | grep -oE '[0-9]+' | head -1)
    printf "  conc=%-4s np=%-4s req/s=%-8s success=%-4s failed=%-4s %s\n" "$1" "$2" "${rq:-NA}" "${sc:-0}" "${fl:-0}" "$(date +%H:%M:%S)"
}

echo "== warmup (discard) =="; runbench 32 64 warm
for c in 1 8 16 32 64 128 256; do
    if ! curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "  !! DEAD before conc=$c"; break; fi
    case "$c" in 1) np=80;; 8) np=240;; 16) np=360;; 32) np=480;; *) np=600;; esac
    runbench "$c" "$np" rep1
done

echo "=== killing $PID ==="
kill "$PID" 2>/dev/null || true
sleep 8
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    [[ "$pid" =~ ^[0-9]+$ ]] && kill "$pid" 2>/dev/null || true
done
echo "=== DIAG DONE $(date +%H:%M:%S) ==="
