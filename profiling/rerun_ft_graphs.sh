#!/usr/bin/env bash
# Standalone clean launch of inproc2shard+graphs, settle, then sweep all concs
# against the ONE server, checking liveness between cells. Writes rep1 files.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/logs/concsweep"; mkdir -p "$OUT"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="HuggingFaceTB/SmolLM2-360M-Instruct"
PORT=8611
LOGPROBS=20
np_for() { case "$1" in 1) echo 80;; 8) echo 240;; 16) echo 360;; 32) echo 480;;
                        64) echo 600;; 128) echo 600;; 256) echo 600;; *) echo 300;; esac; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc; }

env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
    VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
    CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
    "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
    -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY --max-model-len 2048 \
    --gpu-memory-utilization 0.5 --no-enable-log-requests --disable-log-stats \
    > "$OUT/server_ftgraphs_standalone.log" 2>&1 &
PID=$!
echo "launched pid=$PID port=$PORT $(date +%H:%M:%S)"

for _ in $(seq 1 150); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 2; done
echo "health OK $(date +%H:%M:%S); settling 20s"
sleep 20
# liveness after settle
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && echo "alive after settle" || echo "DIED during settle"

# warmup (discard)
env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
    --backend openai --model "$MODEL" --port "$PORT" --dataset-name random \
    --random-input-len 128 --random-output-len 96 --num-prompts 64 --max-concurrency 32 \
    --ignore-eos --percentile-metrics ttft,tpot,itl,e2el --logprobs "$LOGPROBS" \
    > "$OUT/_warmup_standalone.out" 2>&1
echo "warmup done $(date +%H:%M:%S)"
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && echo "alive after warmup" || echo "DIED after warmup"

for conc in 1 8 16 32 64 128 256; do
    if ! curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "SERVER DEAD before conc=$conc"; break; fi
    np=$(np_for "$conc")
    echo "conc=$conc np=$np $(date +%H:%M:%S)"
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$PORT" --dataset-name random \
        --random-input-len 128 --random-output-len 96 --num-prompts "$np" --max-concurrency "$conc" \
        --ignore-eos --percentile-metrics ttft,tpot,itl,e2el --logprobs "$LOGPROBS" \
        > "$OUT/inproc2shard_graphs_c${conc}_rep1.out" 2>&1
done

echo "sweep done $(date +%H:%M:%S); killing $PID"
kill "$PID" 2>/dev/null || true
for _ in $(seq 1 40); do [ "$(gpu_used)" -lt 400 ] 2>/dev/null && break; sleep 2; done
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    [[ "$pid" =~ ^[0-9]+$ ]] && kill "$pid" 2>/dev/null || true
done
echo "=== STANDALONE DONE $(date +%H:%M:%S) ==="
