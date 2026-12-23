#!/usr/bin/env bash
#
# Matched stock-multiprocess versus free-threaded in-process 8->1 trace.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
CONCURRENCY="${CONCURRENCY:-1024}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-6000}"
MEASURED_PROMPTS="${MEASURED_PROMPTS:-6000}"
WARMUP_SEED="${WARMUP_SEED:-700001}"
MEASUREMENT_SEED="${MEASUREMENT_SEED:-100001}"
STEADY_WINDOW_MS="${STEADY_WINDOW_MS:-2000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-900}"
TRACE_MODES="${TRACE_MODES:-stock ft}"
INPUT_LEN=8
OUTPUT_LEN=1
REQUEST_ID_PREFIX="short-${MEASUREMENT_SEED}-"
WARMUP_REQUEST_ID_PREFIX="short-warmup-${WARMUP_SEED}-"
OUT="${OUT:-$HERE/traces/short_coordination_c${CONCURRENCY}_$(date +%Y%m%d_%H%M%S)}"

for value in "$CONCURRENCY" "$WARMUP_PROMPTS" "$MEASURED_PROMPTS" \
    "$WARMUP_SEED" "$MEASUREMENT_SEED" "$BENCH_TIMEOUT"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]]
done
[[ "$STEADY_WINDOW_MS" =~ ^[0-9]+([.][0-9]+)?$ ]]
read -r LEFT_MODE RIGHT_MODE extra_mode <<<"$TRACE_MODES"
[ -n "$LEFT_MODE" ] && [ -n "$RIGHT_MODE" ] && [ -z "${extra_mode:-}" ]
if [ "$TRACE_MODES" != "stock ft" ] &&
    [ "$TRACE_MODES" != "ft_base ft_coord" ]; then
    echo "TRACE_MODES must be 'stock ft' or 'ft_base ft_coord'" >&2
    exit 2
fi

if [ -e "$OUT" ] &&
    find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing non-empty output directory: $OUT" >&2
    exit 1
fi
mkdir -p "$OUT/$LEFT_MODE" "$OUT/$RIGHT_MODE"

if ! timeout --kill-after=2s 10s \
    nvidia-smi --query-gpu=index --format=csv,noheader | grep -qx '1'; then
    echo "Two CUDA GPUs are not currently available." >&2
    exit 1
fi

gpu_used() {
    local values
    values=$(
        timeout --kill-after=2s 10s \
            nvidia-smi --query-gpu=memory.used \
            --format=csv,noheader,nounits
    ) || return 1
    paste -sd+ <<<"$values" | bc
}

if ! initial_gpu_used=$(gpu_used); then
    echo "The NVIDIA driver is not responding." >&2
    exit 1
fi
if [ "$initial_gpu_used" -ge 400 ]; then
    echo "GPUs are already in use; refusing a contaminated benchmark." >&2
    exit 1
fi

write_effective_config() {
    local engine_mode="$1"
    local api_frontends="${2:-1}"
    printf 'schema=1\n'
    printf 'engine_mode=%s\n' "$engine_mode"
    printf 'model=%s\n' "$MODEL"
    printf 'hardware_gpu_count=2\n'
    printf 'hardware_gpu_model=NVIDIA_GeForce_RTX_2060_6GB\n'
    printf 'cuda_visible_devices=0,1\n'
    printf 'parallel_engines=2\n'
    printf 'api_frontends=%s\n' "$api_frontends"
    printf 'input_len=%s\n' "$INPUT_LEN"
    printf 'output_len=%s\n' "$OUTPUT_LEN"
    printf 'concurrency=%s\n' "$CONCURRENCY"
    printf 'warmup_prompts=%s\n' "$WARMUP_PROMPTS"
    printf 'measured_prompts=%s\n' "$MEASURED_PROMPTS"
    printf 'warmup_seed=%s\n' "$WARMUP_SEED"
    printf 'measurement_seed=%s\n' "$MEASUREMENT_SEED"
    printf 'request_id_prefix=%s\n' "$REQUEST_ID_PREFIX"
    printf 'dataset=random\n'
    printf 'tokenizer=%s\n' "$MODEL"
    printf 'random_prefix_len=0\n'
    printf 'random_range_ratio=0\n'
    printf 'request_rate=inf\n'
    printf 'temperature=0\n'
    printf 'ignore_eos=on\n'
    printf 'prefix_cache=off\n'
    printf 'logprobs=off\n'
    printf 'tokenizer_threadlocal=on\n'
    printf 'graphs=full_decode_only\n'
    printf 'max_model_len=2048\n'
    printf 'gpu_memory_utilization=%s\n' "$GPU_MEMORY_UTILIZATION"
    printf 'steady_window_ms=%s\n' "$STEADY_WINDOW_MS"
    printf 'trace_instrumentation=existing_ipc_reference_scheduler_gpu\n'
}

if [ "$TRACE_MODES" = "stock ft" ]; then
    write_effective_config stock_multiprocess \
        >"$OUT/stock/effective_config.env"
    write_effective_config free_threaded_inprocess \
        >"$OUT/ft/effective_config.env"
else
    for mode in ft_base ft_coord; do
        write_effective_config free_threaded_inprocess_api2_shard2 2 \
            >"$OUT/$mode/effective_config.env"
        printf 'coord_routing=%s\n' \
            "$([ "$mode" = ft_coord ] && printf 1 || printf 0)" \
            >>"$OUT/$mode/effective_config.env"
        printf 'input_drain_max=0\n' >>"$OUT/$mode/effective_config.env"
        printf 'frontend_backlog_weight=0\n' \
            >>"$OUT/$mode/effective_config.env"
    done
fi
diff -u "$OUT/$LEFT_MODE/effective_config.env" \
    "$OUT/$RIGHT_MODE/effective_config.env" >"$OUT/effective_config.diff" || true

for manifest_mode in $TRACE_MODES; do
    PYTHON_GIL=0 HF_HOME="$HF_HOME" "$VENV_PY" \
        "$HERE/generate_short_request_stream.py" \
        --model "$MODEL" --seed "$MEASUREMENT_SEED" \
        --num-prompts "$MEASURED_PROMPTS" \
        --input-len "$INPUT_LEN" --output-len "$OUTPUT_LEN" \
        --request-id-prefix "$REQUEST_ID_PREFIX" \
        --output "$OUT/$manifest_mode/request_stream.tsv"
done
cmp "$OUT/$LEFT_MODE/request_stream.tsv" \
    "$OUT/$RIGHT_MODE/request_stream.tsv"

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
    for _ in $(seq 1 60); do
        if ! current_gpu_used=$(gpu_used); then
            echo "The NVIDIA driver stopped responding during cleanup." >&2
            return 1
        fi
        [ "$current_gpu_used" -lt 400 ] && return 0
        sleep 2
    done
    echo "GPU memory did not clear after stopping $pgid." >&2
    return 1
}

trap 'if [[ "$CURRENT_PID" =~ ^[1-9][0-9]*$ ]]; then stop_server "$CURRENT_PID" || true; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_health() {
    local port="$1"
    for _ in $(seq 1 90); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 &&
            return 0
        sleep 2
    done
    return 1
}

profile_control() {
    local port="$1" action="$2" output="$3" status
    status=$(curl -sS -o "$output" -w '%{http_code}' \
        -X POST "http://127.0.0.1:$port/${action}_profile")
    printf '%s\n' "$status" >"$output.status"
    [ "$status" = 200 ]
}

run_bench() {
    local port="$1" prompts="$2" seed="$3" prefix="$4" output="$5"
    shift 5
    timeout --signal=TERM --kill-after=30s "$BENCH_TIMEOUT" \
        env -u VIRTUAL_ENV PYTHON_GIL=0 HF_HOME="$HF_HOME" \
        "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$port" \
        --dataset-name random --random-input-len "$INPUT_LEN" \
        --random-output-len "$OUTPUT_LEN" --num-prompts "$prompts" \
        --max-concurrency "$CONCURRENCY" --seed "$seed" \
        --request-id-prefix "$prefix" --temperature 0 --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el \
        --metric-percentiles 50,95,99 --disable-tqdm "$@" \
        >"$output" 2>&1
    grep -q "Successful requests:[[:space:]]*$prompts" "$output"
    grep -q 'Failed requests:[[:space:]]*0' "$output"
    grep -q "Total input tokens:[[:space:]]*$((prompts * INPUT_LEN))" \
        "$output"
    grep -q "Total generated tokens:[[:space:]]*$((prompts * OUTPUT_LEN))" \
        "$output"
}

launch_server() {
    local mode="$1" port="$2" directory="$3"
    local manual_dir="$directory/manual"
    local torch_dir="$directory/torch"
    local control="$directory/ipc_trace.control"
    local profiler_json expected_processes
    local topology_env=()
    local topology_args=()
    mkdir -p "$manual_dir" "$torch_dir"
    printf '\0' >"$control"
    if [ "$mode" = stock ]; then
        expected_processes=5
        topology_args=(--data-parallel-size 2 --api-server-count 1)
        profiler_json="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$torch_dir\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":true,\"ignore_frontend\":true}"
    else
        expected_processes=1
        topology_env=(
            VLLM_FT_INPROC=1
            VLLM_FT_INPROC_ENGINES=2
            VLLM_FT_PERDEVICE_CUDAGRAPH=1
            VLLM_FT_PROFILE_PROCESS_WIDE=1
        )
        if [ "$mode" = ft_base ] || [ "$mode" = ft_coord ]; then
            topology_env+=(
                VLLM_FT_FRONTEND_SHARDS=2
                VLLM_FT_API_THREADS=2
                VLLM_FT_INPUT_DRAIN_MAX=0
                VLLM_FT_FRONTEND_BACKLOG_WEIGHT=0
            )
            if [ "$mode" = ft_coord ]; then
                topology_env+=(VLLM_FT_COORD_ROUTING=1)
            else
                topology_env+=(VLLM_FT_COORD_ROUTING=0)
            fi
        fi
        profiler_json="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$torch_dir\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":true,\"ignore_frontend\":false}"
    fi
    setsid env -u VIRTUAL_ENV \
        -u VLLM_FT_INPROC -u VLLM_FT_INPROC_ENGINES \
        -u VLLM_FT_FRONTEND_SHARDS -u VLLM_FT_THREADED_OUTPUT \
        -u VLLM_FT_OUTPUT_THREADS -u VLLM_FT_OUTPUT_MIN_BATCH \
        -u VLLM_FT_BLOCKING_CUDA_EVENT -u VLLM_FT_FILLMASK_THRESHOLD \
        -u VLLM_FT_SERIALIZE_SHARDS -u VLLM_FT_API_THREADS \
        -u VLLM_FT_POST_IDLE_LINGER_US \
        -u VLLM_FT_PERDEVICE_CUDAGRAPH \
        -u VLLM_FT_PROFILE_FRONTEND_ONLY \
        -u VLLM_FT_PROFILE_PROCESS_WIDE \
        -u VLLM_FT_COORD_ROUTING -u VLLM_FT_INPUT_DRAIN_MAX \
        -u VLLM_FT_FRONTEND_BACKLOG_WEIGHT \
        PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        VLLM_FT_TOKENIZER_THREADLOCAL=1 \
        VLLM_CUSTOM_SCOPES_FOR_PROFILING=1 \
        VLLM_IPC_TRACE_DIR="$manual_dir" \
        VLLM_IPC_TRACE_CONTROL="$control" \
        VLLM_IPC_TRACE_EXPECTED_PROCESSES="$expected_processes" \
        "${topology_env[@]}" \
        "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
        --port "$port" "${topology_args[@]}" \
        -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
        --max-model-len 2048 \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --no-enable-prefix-caching --no-enable-log-requests \
        --disable-log-stats --disable-uvicorn-access-log \
        --profiler-config "$profiler_json" \
        >"$directory/server.log" 2>&1 &
    CURRENT_PID=$!
}

run_mode() {
    local mode="$1"
    local directory="$OUT/$mode"
    local port
    port=$("$VENV_PY" -c \
        'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
    echo ">>> $mode: 8->1 c=$CONCURRENCY warmup=$WARMUP_PROMPTS measured=$MEASURED_PROMPTS"
    launch_server "$mode" "$port" "$directory"
    if ! wait_health "$port"; then
        tail -100 "$directory/server.log"
        return 1
    fi
    sleep 5
    [ "$(grep -c 'CUDA graph pool memory:' "$directory/server.log")" -eq 2 ]
    if [ "$mode" = ft ]; then
        grep -q 'process-wide CPU+CUDA traces' "$directory/server.log"
    elif [ "$mode" = ft_base ] || [ "$mode" = ft_coord ]; then
        grep -q 'main-thread process-wide CPU+CUDA profiler broker enabled' \
            "$directory/server.log"
    fi

    run_bench "$port" "$WARMUP_PROMPTS" "$WARMUP_SEED" \
        "$WARMUP_REQUEST_ID_PREFIX" "$directory/warmup.out"
    profile_control "$port" start "$directory/start_profile.out"
    if ! run_bench "$port" "$MEASURED_PROMPTS" "$MEASUREMENT_SEED" \
        "$REQUEST_ID_PREFIX" "$directory/profiled_bench.out" \
        --save-result --save-detailed \
        --result-filename "$directory/bench.json"; then
        profile_control "$port" stop "$directory/stop_profile.out" || true
        return 1
    fi
    profile_control "$port" stop "$directory/stop_profile.out"
    sleep 8
    stop_server "$CURRENT_PID"

    if grep -q 'External init callback must run in same thread' \
        "$directory/server.log"; then
        echo "$mode Kineto profiler thread affinity failed." >&2
        return 1
    fi

    local manual_count torch_count expected_manual expected_torch
    manual_count=$(find "$directory/manual" -maxdepth 1 -type f \
        -name 'ipc_trace.*.json*' | wc -l)
    torch_count=$(find "$directory/torch" -maxdepth 1 -type f \
        -name '*.pt.trace.json*' | wc -l)
    if [ "$mode" = stock ]; then
        expected_manual=5
        expected_torch=2
    else
        expected_manual=1
        expected_torch=1
    fi
    [ "$manual_count" -eq "$expected_manual" ]
    [ "$torch_count" -eq "$expected_torch" ]

    local full_trace="$directory/full.perfetto.json.gz"
    local topology_flag
    [ "$mode" = stock ] &&
        topology_flag=--require-dp2-topology ||
        topology_flag=--require-ft2-topology
    "$VENV_PY" "$HERE/merge_ipc_perfetto.py" \
        --manual-dir "$directory/manual" --torch-dir "$directory/torch" \
        --output "$full_trace" \
        --metadata "experiment=short_coordination" \
        --metadata "engine_mode=$mode" \
        --metadata "model=$MODEL" \
        --metadata "input_len=$INPUT_LEN" \
        --metadata "output_len=$OUTPUT_LEN" \
        --metadata "concurrency=$CONCURRENCY" \
        --metadata "prompts=$MEASURED_PROMPTS" \
        --metadata "seed=$MEASUREMENT_SEED" \
        --metadata "request_id_prefix=$REQUEST_ID_PREFIX" \
        --metadata "tokenizer_threadlocal=1"
    "$VENV_PY" "$HERE/analyze_ipc_perfetto.py" "$full_trace" \
        "$topology_flag" --steady-window-ms "$STEADY_WINDOW_MS" \
        --output "$directory/analysis.md" \
        --json-output "$directory/analysis.json"

    read -r window_start window_end < <(
        "$VENV_PY" - "$directory/analysis.json" <<'PY'
import json
import sys
from pathlib import Path

steady = json.loads(Path(sys.argv[1]).read_text())["steady_state"]
print(steady["window_start_us"], steady["window_end_us"])
PY
    )
    "$VENV_PY" "$HERE/crop_perfetto.py" "$full_trace" \
        --window-start-us "$window_start" --window-end-us "$window_end" \
        --output "$OUT/${mode}_short_c${CONCURRENCY}.perfetto"
    gzip -t "$OUT/${mode}_short_c${CONCURRENCY}.perfetto"
}

for mode in $TRACE_MODES; do
    run_mode "$mode"
done

if [ "$TRACE_MODES" = "stock ft" ]; then
    "$VENV_PY" "$HERE/analyze_short_coordination.py" "$OUT"
else
    "$VENV_PY" "$HERE/analyze_ft_coordination_trace.py" "$OUT"
fi
{
    echo "# Effective $LEFT_MODE config"
    cat "$OUT/$LEFT_MODE/effective_config.env"
    echo
    echo "# Effective $RIGHT_MODE config"
    cat "$OUT/$RIGHT_MODE/effective_config.env"
    echo
    echo "# Diff"
    cat "$OUT/effective_config.diff"
} >"$OUT/effective_configs.txt"

cat >"$OUT/README.md" <<EOF
# Matched 8-to-1 coordination benchmark

Open:

- \`${LEFT_MODE}_short_c${CONCURRENCY}.perfetto\`
- \`${RIGHT_MODE}_short_c${CONCURRENCY}.perfetto\`

Both are gzip-compressed Perfetto JSON despite the concise \`.perfetto\`
suffix. They contain the centered ${STEADY_WINDOW_MS} ms steady-state window.
See \`summary.md\` for throughput, scheduler-admit-to-final-output latency,
per-GPU and CUDA-stream activity, sustained concurrency, and regime checks.
EOF

(
    cd "$OUT"
    find . -type f ! -name checksums.sha256 -print0 |
        sort -z |
        xargs -0 sha256sum >checksums.sha256
)
echo "=== SHORT COORDINATION PAIR COMPLETE: $OUT ==="
