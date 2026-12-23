#!/usr/bin/env bash
#
# Corrected re-measurement using vLLM's official `vllm bench serve`.
# Stock MP is launched through `vllm serve` (so DP=2 really gets 2 API
# frontends), prefix caching is disabled, and warmup/measurement corpora use
# different deterministic seeds.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
LOGDIR="$HERE/logs"; mkdir -p "$LOGDIR"

MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
PORT="${PORT:-8021}"
NUM_PROMPTS="${NUM_PROMPTS:-600}"
CONC="${CONC:-256}"
IN_LEN="${IN_LEN:-128}"
OUT_LEN="${OUT_LEN:-96}"
LOGPROBS="${LOGPROBS:-0}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
BENCH_SEED="${BENCH_SEED:-1001}"
WARMUP_SEED="${WARMUP_SEED:-900001}"
# EAGER=1 (default) keeps --enforce-eager (no CUDA graphs) as in all prior runs.
# EAGER=0 -> CUDA graphs ON for the decode path WITHOUT torch.compile/inductor
# (mode=none is FT-safe; FULL_DECODE_ONLY captures the per-token decode step).
# This raises the GPU-step ceiling to test the frontend-crossover hypothesis.
EAGER="${EAGER:-1}"
if [ "$EAGER" = "1" ]; then
    EAGER_FLAG="--enforce-eager"
    MODE_TAG="eager"
else
    EAGER_FLAG="-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY"
    MODE_TAG="graphs"
fi
SERVER_ARGS=(
    --max-model-len 2048
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --no-enable-prefix-caching
    --no-enable-log-requests
    --disable-log-stats
)

wait_health() { for _ in $(seq 1 150); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
wait_gpu_free() { for _ in $(seq 1 40); do local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc 2>/dev/null || echo 9999); [ "${m:-9999}" -lt 400 ] 2>/dev/null && return 0; sleep 2; done; }

server_log() { printf '%s/bench_%s_%s_server.log\n' "$LOGDIR" "$1" "$MODE_TAG"; }

launch_inproc() {
    local cfg=$1
    shift
    env -u VIRTUAL_ENV PYTHON_GIL=0 \
        VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 VLLM_FT_PERDEVICE_CUDAGRAPH=1 \
        "$@" CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
        ${EAGER_FLAG} "${SERVER_ARGS[@]}" >"$(server_log "$cfg")" 2>&1 & echo $!
}

launch() {
    local cfg=$1
    case "$cfg" in
        # Historical DP=2 + one legacy API frontend. Reproduce old tables only.
        mp2|mp2legacy)
            env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} "${SERVER_ARGS[@]}" --data-parallel-size 2 \
                >"$(server_log "$cfg")" 2>&1 & echo $! ;;
        # Correct stock CLI path. vLLM defaults this to DP size; keep it explicit.
        mp2stock|mp2api2)
            env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} "${SERVER_ARGS[@]}" --data-parallel-size 2 --api-server-count 2 \
                >"$(server_log "$cfg")" 2>&1 & echo $! ;;
        mp2api4)
            env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} "${SERVER_ARGS[@]}" --data-parallel-size 2 --api-server-count 4 \
                >"$(server_log "$cfg")" 2>&1 & echo $! ;;
        inproc2) launch_inproc "$cfg" ;;
        inproc2ft)
            launch_inproc "$cfg" VLLM_FT_THREADED_OUTPUT=1 \
                VLLM_FT_OUTPUT_THREADS=8 VLLM_FT_OUTPUT_MIN_BATCH=8 ;;
        inproc2shard) launch_inproc "$cfg" VLLM_FT_FRONTEND_SHARDS=2 ;;
        inproc2shard_blk)
            launch_inproc "$cfg" VLLM_FT_FRONTEND_SHARDS=2 VLLM_FT_BLOCKING_CUDA_EVENT=1 ;;
        inproc2shard_ser)
            launch_inproc "$cfg" VLLM_FT_FRONTEND_SHARDS=2 VLLM_FT_SERIALIZE_SHARDS=4 ;;
        inproc2shard_all)
            launch_inproc "$cfg" VLLM_FT_FRONTEND_SHARDS=2 \
                VLLM_FT_BLOCKING_CUDA_EVENT=1 VLLM_FT_SERIALIZE_SHARDS=4 ;;
        *) echo "unknown config: $cfg" >&2; return 2 ;;
    esac
}

run_cfg() {
    local cfg=$1
    local out="$LOGDIR/bench_${cfg}_${MODE_TAG}_lp${LOGPROBS}.log"
    local slog; slog=$(server_log "$cfg")
    echo "=================================================================="
    echo "=== CONFIG=$cfg  logprobs=$LOGPROBS  -> $out"
    local pid; pid=$(launch "$cfg")
    if ! wait_health; then
        echo "!! $cfg unhealthy"; tail -15 "$slog"
        kill "$pid" 2>/dev/null || true; wait_gpu_free; return 1
    fi
    grep -q 'enable_prefix_caching=False' "$slog"
    case "$cfg" in
        mp2stock|mp2api2) grep -q 'Started 2 API server processes' "$slog" ;;
        mp2api4) grep -q 'Started 4 API server processes' "$slog" ;;
    esac
    if [ "$EAGER" = "0" ]; then grep -q 'Graph capturing finished' "$slog"; fi
    local lp_args=()
    [ "$LOGPROBS" -gt 0 ] && lp_args=(--logprobs "$LOGPROBS")
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$PORT" \
        --dataset-name random --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
        --num-prompts 64 --max-concurrency 32 --seed "$WARMUP_SEED" --temperature 0 --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el "${lp_args[@]}" \
        >"$LOGDIR/bench_${cfg}_${MODE_TAG}_warmup.log" 2>&1
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$PORT" \
        --dataset-name random --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
        --num-prompts "$NUM_PROMPTS" --max-concurrency "$CONC" --seed "$BENCH_SEED" --temperature 0 --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el "${lp_args[@]}" 2>&1 \
        | grep -viE 'RuntimeWarning|has been enabled to load|PYTHON_GIL|-Xgil' | tee "$out" \
        | grep -iE 'Successful|Request throughput|Output token throughput|Total Token|Mean TTFT|Median TTFT|P99 TTFT|Mean TPOT|Median TPOT|Mean ITL|Median ITL|P99 ITL|Median E2EL|P99 E2EL'
    local successful
    successful=$(grep -iE 'Successful requests' "$out" | grep -oE '[0-9]+' | tail -1)
    [ "${successful:-0}" -eq "$NUM_PROMPTS" ]
    kill "$pid" 2>/dev/null || true
    wait_gpu_free; sleep 2
}

echo "protocol: prefix_cache=OFF mem_util=$GPU_MEMORY_UTILIZATION seed=$BENCH_SEED"
for cfg in ${CONFIGS:-mp2stock inproc2shard}; do run_cfg "$cfg"; done
