#!/usr/bin/env bash
#
# Paired unprofiled A/B for the FT UniProc worker-owner thread.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
REPS="${REPS:-6}"
PROMPTS="${PROMPTS:-6000}"
CONCURRENCY="${CONCURRENCY:-256}"
INPUT_LEN="${INPUT_LEN:-8}"
OUTPUT_LEN="${OUTPUT_LEN:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
OUT="${OUT:-$HERE/traces/ft_admission_worker_thread_ab_$(date +%Y%m%d_%H%M%S)}"
CANDIDATE_PATCH="$HERE/traces/ft_admission_worker_thread_ab_20260804/rejected_worker_thread_candidate.patch"

if ! grep -q 'VLLM_FT_UNIPROC_WORKER_THREAD' \
    "$HERE/../third_party/vllm/vllm/v1/executor/uniproc_executor.py"; then
    echo "This archival harness requires the rejected candidate patch:" >&2
    echo "  $CANDIDATE_PATCH" >&2
    echo "The candidate regressed throughput and must not be used in production." >&2
    exit 2
fi

for value in "$REPS" "$PROMPTS" "$CONCURRENCY" "$INPUT_LEN" "$OUTPUT_LEN"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || {
        echo "Expected a positive integer, got: $value" >&2
        exit 1
    }
done

write_protocol() {
    printf 'experiment=ft_admission_worker_thread_ab\n'
    printf 'schema=1\n'
    printf 'model=%s\n' "$MODEL"
    printf 'configs=baseline worker_thread\n'
    printf 'reps=%s\n' "$REPS"
    printf 'prompts=%s\n' "$PROMPTS"
    printf 'concurrency=%s\n' "$CONCURRENCY"
    printf 'input_len=%s\n' "$INPUT_LEN"
    printf 'output_len=%s\n' "$OUTPUT_LEN"
    printf 'topology=ft_inproc2_api1_inline\n'
    printf 'warmup=one_matched_workload_per_server\n'
    printf 'order=baseline_worker_on_odd_reps_reversed_on_even_reps\n'
    printf 'graphs=full_decode_only\n'
    printf 'prefix_cache=off\n'
    printf 'logprobs=off\n'
    printf 'tokenizer_threadlocal=on\n'
    printf 'baseline_worker_thread=off\n'
    printf 'candidate_worker_thread=on\n'
}

mkdir -p "$OUT"
if [ -f "$OUT/protocol.env" ]; then
    diff -u "$OUT/protocol.env" <(write_protocol)
elif find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing non-empty directory without protocol.env: $OUT" >&2
    exit 1
else
    write_protocol >"$OUT/protocol.env"
fi

if ! nvidia-smi --query-gpu=index --format=csv,noheader | grep -qx '1'; then
    echo "Two CUDA GPUs are not currently available." >&2
    exit 1
fi

CURRENT_PID=""

process_group_alive() {
    ps -eo pgid=,stat= |
        awk -v pgid="$1" '$1 == pgid && $2 !~ /^Z/ {found = 1} END {exit !found}'
}

process_group_pids() {
    ps -eo pid=,pgid=,stat= |
        awk -v pgid="$1" '$2 == pgid && $3 !~ /^Z/ {print $1}'
}

stop_server() {
    local pgid="$1" pid
    [[ "$pgid" =~ ^[1-9][0-9]*$ ]] || return 0
    for pid in $(process_group_pids "$pgid"); do
        kill "$pid" 2>/dev/null || true
    done
    for _ in $(seq 1 60); do
        process_group_alive "$pgid" || break
        sleep 2
    done
    if process_group_alive "$pgid"; then
        for pid in $(process_group_pids "$pgid"); do
            kill -9 "$pid" 2>/dev/null || true
        done
        sleep 3
    fi
    process_group_alive "$pgid" && return 1
    wait "$pgid" 2>/dev/null || true
    CURRENT_PID=""
}

trap 'if [[ "$CURRENT_PID" =~ ^[1-9][0-9]*$ ]]; then stop_server "$CURRENT_PID" || true; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_health() {
    local port="$1"
    for _ in $(seq 1 180); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 &&
            return 0
        sleep 2
    done
    return 1
}

run_bench() {
    local port="$1" seed="$2" output="$3"
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" \
        -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$port" \
        --dataset-name random --random-input-len "$INPUT_LEN" \
        --random-output-len "$OUTPUT_LEN" --num-prompts "$PROMPTS" \
        --max-concurrency "$CONCURRENCY" --seed "$seed" --temperature 0 \
        --ignore-eos --percentile-metrics ttft,tpot,itl,e2el \
        --disable-tqdm >"$output" 2>&1
    grep -q "Successful requests:[[:space:]]*$PROMPTS" "$output"
    grep -q 'Failed requests:[[:space:]]*0' "$output"
    grep -q "Total input tokens:[[:space:]]*$((PROMPTS * INPUT_LEN))" "$output"
    grep -q "Total generated tokens:[[:space:]]*$((PROMPTS * OUTPUT_LEN))" "$output"
}

launch_server() {
    local config="$1" rep="$2" port="$3"
    local enabled=0
    [ "$config" = worker_thread ] && enabled=1
    local server_log="$OUT/server_${config}_rep${rep}.log"
    setsid env -u VIRTUAL_ENV \
        -u VLLM_FT_THREADED_OUTPUT -u VLLM_FT_OUTPUT_THREADS \
        -u VLLM_FT_OUTPUT_MIN_BATCH -u VLLM_FT_BLOCKING_CUDA_EVENT \
        -u VLLM_FT_FILLMASK_THRESHOLD -u VLLM_FT_SERIALIZE_SHARDS \
        -u VLLM_FT_POST_IDLE_LINGER_US \
        -u VLLM_FT_PROFILE_FRONTEND_ONLY -u VLLM_FT_PROFILE_PROCESS_WIDE \
        -u VLLM_FT_API_THREADS \
        PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
        VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=0 \
        VLLM_FT_TOKENIZER_THREADLOCAL=1 \
        VLLM_FT_UNIPROC_WORKER_THREAD="$enabled" \
        "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
        --port "$port" \
        -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
        --max-model-len 2048 \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --no-enable-prefix-caching --no-enable-log-requests \
        --disable-log-stats --disable-uvicorn-access-log \
        >"$server_log" 2>&1 &
    CURRENT_PID=$!
}

for rep in $(seq 1 "$REPS"); do
    configs="baseline worker_thread"
    if ((rep % 2 == 0)); then
        configs="worker_thread baseline"
    fi
    for config in $configs; do
        port=$("$VENV_PY" -c \
            'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
        echo ">>> rep=$rep config=$config port=$port"
        launch_server "$config" "$rep" "$port"
        if ! wait_health "$port"; then
            tail -80 "$OUT/server_${config}_rep${rep}.log"
            exit 1
        fi
        sleep 3
        server_log="$OUT/server_${config}_rep${rep}.log"
        [ "$(grep -c 'CUDA graph pool memory:' "$server_log")" -eq 2 ]
        if [ "$config" = worker_thread ]; then
            [ "$(grep -c 'FT UniProc worker-owner thread enabled' "$server_log")" -eq 2 ]
        else
            ! grep -q 'FT UniProc worker-owner thread enabled' "$server_log"
        fi

        run_bench "$port" "$((700000 + rep))" \
            "$OUT/warmup_${config}_rep${rep}.out"
        run_bench "$port" "$((100000 + rep))" \
            "$OUT/measure_${config}_rep${rep}.out"
        stop_server "$CURRENT_PID"
    done
done

"$VENV_PY" "$HERE/analyze_ft_admission_worker_thread.py" "$OUT"
(
    cd "$OUT"
    sha256sum protocol.env ./*.out ./server_*.log \
        summary.csv aggregate.csv REPORT.md >checksums.sha256
)
echo "=== FT admission worker-thread A/B complete: $OUT ==="
