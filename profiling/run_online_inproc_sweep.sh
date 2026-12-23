#!/usr/bin/env bash
#
# Online end-to-end differential: multi-process baseline vs in-process free-threaded.
#
# Launches the OpenAI server in three configurations, runs the same concurrency
# sweep against each, and reports req/s + TTFT/ITL/E2E percentiles. All three use
# the SAME free-threaded binary; they differ only in serving architecture:
#
#   mp        VLLM_FT_INPROC unset  -> stock multi-process EngineCore (ZMQ/msgpack)
#   inproc    VLLM_FT_INPROC=1      -> engine on an in-process step thread (no IPC)
#   inproc+ft VLLM_FT_INPROC=1 + VLLM_FT_THREADED_OUTPUT=1
#                                   -> in-process engine + threaded process_outputs
#
# Any uplift of inproc / inproc+ft over mp is the free-threading serving win.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
export PROF_ROOT="$HERE"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
LOGDIR="$HERE/logs"
mkdir -p "$LOGDIR"

MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
PORT="${PORT:-8011}"
CONCURRENCY="${CONCURRENCY:-1,8,32,64,128}"
NUM_REQUESTS="${NUM_REQUESTS:-300}"
MAX_TOKENS="${MAX_TOKENS:-128}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

wait_health() {
    for _ in $(seq 1 120); do
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        sleep 2
    done
    return 1
}

launch() {
    # $1=config name; sets env accordingly
    local cfg=$1
    local extra_env=()
    case "$cfg" in
        mp)        : ;;  # nothing (stock)
        inproc)    extra_env=(VLLM_FT_INPROC=1) ;;
        inproc+ft) extra_env=(VLLM_FT_INPROC=1 VLLM_FT_THREADED_OUTPUT=1 VLLM_FT_OUTPUT_THREADS=8 VLLM_FT_OUTPUT_MIN_BATCH=8) ;;
    esac
    env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES="$GPU" \
        HF_HOME="$HF_HOME" "${extra_env[@]}" \
        "$VENV_PY" -m vllm.entrypoints.openai.api_server \
        --model "$MODEL" --port "$PORT" --enforce-eager \
        --max-model-len 2048 --gpu-memory-utilization 0.6 \
        --no-enable-log-requests --disable-log-stats \
        >"$LOGDIR/online_${cfg//+/_}_server.log" 2>&1 &
    echo $!
}

run_cfg() {
    local cfg=$1
    local client_log="$LOGDIR/online_${cfg//+/_}_client.log"
    echo "==================================================================="
    echo "=== CONFIG=$cfg -> $client_log"
    local pid
    pid=$(launch "$cfg")
    if ! wait_health; then
        echo "!! $cfg server unhealthy; tail:"; tail -15 "$LOGDIR/online_${cfg//+/_}_server.log"
        kill "$pid" 2>/dev/null || true; sleep 3; return 1
    fi
    env -u VIRTUAL_ENV "$VENV_PY" "$HERE/online_load.py" \
        --base-url "http://127.0.0.1:$PORT" --model "$MODEL" \
        --num-requests "$NUM_REQUESTS" --concurrency "$CONCURRENCY" \
        --max-tokens "$MAX_TOKENS" 2>&1 | tee "$client_log" | grep -E '^RESULT'
    kill "$pid" 2>/dev/null || true
    # Wait for GPU memory to free before next config.
    for _ in $(seq 1 30); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -1)
        [ "${used:-1}" -lt 200 ] 2>/dev/null && break
        sleep 2
    done
    sleep 2
}

CONFIGS="${CONFIGS:-mp inproc inproc+ft}"
for cfg in $CONFIGS; do
    run_cfg "$cfg"
done

echo
echo "================= ONLINE SERVING DIFFERENTIAL ================="
env -u VIRTUAL_ENV "$VENV_PY" "$HERE/analyze_online.py" \
    "$LOGDIR/online_mp_client.log" "$LOGDIR/online_inproc_ft_client.log" 2>/dev/null || true
echo "(raw per-config logs in $LOGDIR/online_*_client.log)"
