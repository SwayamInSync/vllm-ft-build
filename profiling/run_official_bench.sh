#!/usr/bin/env bash
#
# TRUSTWORTHY re-measurement using vLLM's OFFICIAL benchmark (vllm bench serve),
# which is designed to avoid the client-side bottleneck that corrupted the
# ad-hoc online_load.py logprobs runs. Compares multi-process DP=2 vs
# in-process free-threaded DP=2, plain and with logprobs.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-/work/vllm-ft-build/.venv/bin/python}"
export HF_HOME="${HF_HOME:-/work/vllm-ft-build/cache}"
LOGDIR="$HERE/logs"; mkdir -p "$LOGDIR"

MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
PORT="${PORT:-8021}"
NUM_PROMPTS="${NUM_PROMPTS:-600}"
CONC="${CONC:-256}"
IN_LEN="${IN_LEN:-128}"
OUT_LEN="${OUT_LEN:-96}"
LOGPROBS="${LOGPROBS:-0}"
# EAGER=1 (default) keeps --enforce-eager (no CUDA graphs) as in all prior runs.
# EAGER=0 -> CUDA graphs ON for the decode path WITHOUT torch.compile/inductor
# (mode=none is FT-safe; FULL_DECODE_ONLY captures the per-token decode step).
# This raises the GPU-step ceiling to test the frontend-crossover hypothesis.
EAGER="${EAGER:-1}"
if [ "$EAGER" = "1" ]; then
    EAGER_FLAG="--enforce-eager"
else
    EAGER_FLAG="-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY"
fi

wait_health() { for _ in $(seq 1 150); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
wait_gpu_free() { for _ in $(seq 1 40); do local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc 2>/dev/null || echo 9999); [ "${m:-9999}" -lt 400 ] 2>/dev/null && return 0; sleep 2; done; }

launch() {
    local cfg=$1
    case "$cfg" in
        mp2)
            env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --data-parallel-size 2 --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/bench_${cfg}_server.log" 2>&1 & echo $! ;;
        mp2api4)
            env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --data-parallel-size 2 --api-server-count 4 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/bench_${cfg}_server.log" 2>&1 & echo $! ;;
        mp2api2)
            # Fair frontend match: multi-process DP=2 with TWO API-server (frontend)
            # processes, so MP also gets 2 frontends like inproc2shard's 2 threads.
            env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --data-parallel-size 2 --api-server-count 2 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/bench_${cfg}_server.log" 2>&1 & echo $! ;;
        inproc2)
            env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 VLLM_FT_PERDEVICE_CUDAGRAPH=1 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/bench_${cfg}_server.log" 2>&1 & echo $! ;;
        inproc2ft)
            env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 VLLM_FT_PERDEVICE_CUDAGRAPH=1 \
                VLLM_FT_THREADED_OUTPUT=1 VLLM_FT_OUTPUT_THREADS=8 VLLM_FT_OUTPUT_MIN_BATCH=8 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/bench_${cfg}_server.log" 2>&1 & echo $! ;;
        inproc2shard)
            # 2 in-process engines + 2 dedicated per-engine frontend handler
            # threads (sharded), NO thread-pool. Offloads detok/logprob-build
            # off the single event loop -> the config that should win when the
            # event loop saturates (logprobs).
            env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 VLLM_FT_PERDEVICE_CUDAGRAPH=1 \
                VLLM_FT_FRONTEND_SHARDS=2 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/bench_${cfg}_server.log" 2>&1 & echo $! ;;
        inproc2shard_blk)
            # inproc2shard + blocking CUDA sync event: engine step-threads sleep
            # (instead of spinning a core) while their GPU->CPU copy runs.
            env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 VLLM_FT_PERDEVICE_CUDAGRAPH=1 \
                VLLM_FT_FRONTEND_SHARDS=2 VLLM_FT_BLOCKING_CUDA_EVENT=1 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/bench_${cfg}_server.log" 2>&1 & echo $! ;;
        inproc2shard_ser)
            # inproc2shard + offload per-chunk SSE model_dump_json to a thread
            # pool (parallel serialization under FT, matters with logprobs).
            env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 VLLM_FT_PERDEVICE_CUDAGRAPH=1 \
                VLLM_FT_FRONTEND_SHARDS=2 VLLM_FT_SERIALIZE_SHARDS=4 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/bench_${cfg}_server.log" 2>&1 & echo $! ;;
        inproc2shard_all)
            # inproc2shard + both new levers together.
            env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 VLLM_FT_PERDEVICE_CUDAGRAPH=1 \
                VLLM_FT_FRONTEND_SHARDS=2 VLLM_FT_BLOCKING_CUDA_EVENT=1 VLLM_FT_SERIALIZE_SHARDS=4 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
                ${EAGER_FLAG} --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --no-enable-log-requests --disable-log-stats \
                >"$LOGDIR/bench_${cfg}_server.log" 2>&1 & echo $! ;;
    esac
}

run_cfg() {
    local cfg=$1
    local out="$LOGDIR/bench_${cfg}_lp${LOGPROBS}.log"
    echo "=================================================================="
    echo "=== CONFIG=$cfg  logprobs=$LOGPROBS  -> $out"
    local pid; pid=$(launch "$cfg")
    if ! wait_health; then echo "!! $cfg unhealthy"; tail -15 "$LOGDIR/bench_${cfg}_server.log"; kill "$pid" 2>/dev/null||true; wait_gpu_free; return 1; fi
    local lp_args=()
    [ "$LOGPROBS" -gt 0 ] && lp_args=(--logprobs "$LOGPROBS")
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$PORT" \
        --dataset-name random --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
        --num-prompts "$NUM_PROMPTS" --max-concurrency "$CONC" --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el "${lp_args[@]}" 2>&1 \
        | grep -viE 'RuntimeWarning|has been enabled to load|PYTHON_GIL|-Xgil' | tee "$out" \
        | grep -iE 'Successful|Request throughput|Output token throughput|Total Token|Mean TTFT|Median TTFT|P99 TTFT|Mean TPOT|Median TPOT|Mean ITL|Median ITL|P99 ITL|Median E2EL|P99 E2EL'
    kill "$pid" 2>/dev/null || true
    wait_gpu_free; sleep 2
}

for cfg in ${CONFIGS:-mp2 inproc2 inproc2ft}; do run_cfg "$cfg"; done
