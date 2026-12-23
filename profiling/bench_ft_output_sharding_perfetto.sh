#!/usr/bin/env bash
#
# Trace a frontend-output-bound FT workload with output sharding off versus on.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
CONCURRENCY="${CONCURRENCY:-256}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-600}"
MEASURED_PROMPTS="${MEASURED_PROMPTS:-600}"
TRACE_PROMPTS="${TRACE_PROMPTS:-600}"
WARMUP_SEED="${WARMUP_SEED:-700100}"
MEASUREMENT_SEED="${MEASUREMENT_SEED:-100100}"
INPUT_LEN="${INPUT_LEN:-128}"
OUTPUT_LEN="${OUTPUT_LEN:-96}"
LOGPROBS="${LOGPROBS:-100}"
API_THREADS="${API_THREADS:-1}"
STEADY_WINDOW_MS="${STEADY_WINDOW_MS:-2000}"
STEADY_WINDOW_OFFSET_MS="${STEADY_WINDOW_OFFSET_MS:-10000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-900}"
REQUEST_ID_PREFIX="output-shard-${MEASUREMENT_SEED}-"
WARMUP_REQUEST_ID_PREFIX="output-shard-warmup-${WARMUP_SEED}-"
OUT="${OUT:-$HERE/traces/ft_output_sharding_lp${LOGPROBS}_c${CONCURRENCY}_$(date +%Y%m%d_%H%M%S)}"

for value in "$CONCURRENCY" "$WARMUP_PROMPTS" "$MEASURED_PROMPTS" \
    "$TRACE_PROMPTS" \
    "$WARMUP_SEED" "$MEASUREMENT_SEED" "$INPUT_LEN" "$OUTPUT_LEN" \
    "$LOGPROBS" "$API_THREADS" "$BENCH_TIMEOUT"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]]
done
for value in "$STEADY_WINDOW_MS" "$STEADY_WINDOW_OFFSET_MS"; do
    [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]]
done
if [ "$API_THREADS" -gt 2 ]; then
    echo "This trace harness supports one or two FT API threads." >&2
    exit 1
fi
if [ -e "$OUT" ] &&
    find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing non-empty output directory: $OUT" >&2
    exit 1
fi
mkdir -p "$OUT/inline" "$OUT/shard2"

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

initial_gpu_used=$(gpu_used)
if [ "$initial_gpu_used" -ge 400 ]; then
    echo "GPUs are already in use; refusing a contaminated benchmark." >&2
    exit 1
fi

write_effective_config() {
    local output_sharding="$1"
    printf 'schema=1\n'
    printf 'output_sharding=%s\n' "$output_sharding"
    printf 'model=%s\n' "$MODEL"
    printf 'hardware_gpu_count=2\n'
    printf 'parallel_engines=2\n'
    printf 'api_frontends=%s\n' "$API_THREADS"
    printf 'output_lane_policy=inline_when_off_two_per_frontend_when_on\n'
    printf 'input_len=%s\n' "$INPUT_LEN"
    printf 'output_len=%s\n' "$OUTPUT_LEN"
    printf 'logprobs=%s\n' "$LOGPROBS"
    printf 'max_logprobs=%s\n' "$LOGPROBS"
    printf 'concurrency=%s\n' "$CONCURRENCY"
    printf 'warmup_prompts=%s\n' "$WARMUP_PROMPTS"
    printf 'measured_prompts=%s\n' "$MEASURED_PROMPTS"
    printf 'trace_prompts=%s\n' "$TRACE_PROMPTS"
    printf 'warmup_seed=%s\n' "$WARMUP_SEED"
    printf 'measurement_seed=%s\n' "$MEASUREMENT_SEED"
    printf 'request_id_prefix=%s\n' "$REQUEST_ID_PREFIX"
    printf 'dataset=random\n'
    printf 'request_rate=inf\n'
    printf 'http_keep_alive_timeout_s=300\n'
    printf 'temperature=0\n'
    printf 'ignore_eos=on\n'
    printf 'prefix_cache=off\n'
    printf 'tokenizer_threadlocal=on\n'
    printf 'graphs=full_decode_only\n'
    printf 'max_model_len=2048\n'
    printf 'gpu_memory_utilization=%s\n' "$GPU_MEMORY_UTILIZATION"
    printf 'profiler_python_stacks=off\n'
    printf 'steady_window_ms=%s\n' "$STEADY_WINDOW_MS"
    printf 'steady_window_offset_ms=%s\n' "$STEADY_WINDOW_OFFSET_MS"
}

write_effective_config off >"$OUT/inline/effective_config.env"
write_effective_config on >"$OUT/shard2/effective_config.env"
diff -u "$OUT/inline/effective_config.env" \
    "$OUT/shard2/effective_config.env" >"$OUT/effective_config.diff" || true
cmp \
    <(grep -v '^output_sharding=' "$OUT/inline/effective_config.env") \
    <(grep -v '^output_sharding=' "$OUT/shard2/effective_config.env")

for mode in inline shard2; do
    PYTHON_GIL=0 HF_HOME="$HF_HOME" "$VENV_PY" \
        "$HERE/generate_short_request_stream.py" \
        --model "$MODEL" --seed "$MEASUREMENT_SEED" \
        --num-prompts "$MEASURED_PROMPTS" \
        --input-len "$INPUT_LEN" --output-len "$OUTPUT_LEN" \
        --request-id-prefix "$REQUEST_ID_PREFIX" \
        --output "$OUT/$mode/request_stream.tsv"
done
cmp "$OUT/inline/request_stream.tsv" "$OUT/shard2/request_stream.tsv"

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
        [ "$(gpu_used)" -lt 400 ] && return 0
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
    for _ in $(seq 1 180); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 &&
            return 0
        sleep 2
    done
    return 1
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
        --metric-percentiles 50,95,99 --logprobs "$LOGPROBS" \
        --disable-tqdm "$@" >"$output" 2>&1
    grep -q "Successful requests:[[:space:]]*$prompts" "$output"
    grep -q 'Failed requests:[[:space:]]*0' "$output"
    grep -q "Total input tokens:[[:space:]]*$((prompts * INPUT_LEN))" \
        "$output"
    grep -q "Total generated tokens:[[:space:]]*$((prompts * OUTPUT_LEN))" \
        "$output"
}

profile_control() {
    local port="$1" action="$2" output="$3" status
    status=$(curl -sS -o "$output" -w '%{http_code}' \
        -X POST "http://127.0.0.1:$port/${action}_profile")
    printf '%s\n' "$status" >"$output.status"
    [ "$status" = 200 ]
}

launch_server() {
    local mode="$1" port="$2" directory="$3" shards
    [ "$mode" = inline ] && shards=0 || shards=2
    mkdir -p "$directory/manual" "$directory/torch"
    printf '\0' >"$directory/ipc_trace.control"
    local profiler_json
    profiler_json="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$directory/torch\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":true,\"ignore_frontend\":false}"
    setsid env -u VIRTUAL_ENV \
        -u VLLM_FT_INPROC -u VLLM_FT_INPROC_ENGINES \
        -u VLLM_FT_FRONTEND_SHARDS -u VLLM_FT_THREADED_OUTPUT \
        -u VLLM_FT_OUTPUT_THREADS -u VLLM_FT_OUTPUT_MIN_BATCH \
        -u VLLM_FT_BLOCKING_CUDA_EVENT -u VLLM_FT_FILLMASK_THRESHOLD \
        -u VLLM_FT_SERIALIZE_SHARDS -u VLLM_FT_API_THREADS \
        -u VLLM_FT_POST_IDLE_LINGER_US \
        -u VLLM_FT_PROFILE_FRONTEND_ONLY \
        -u VLLM_FT_PROFILE_PROCESS_WIDE \
        PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
        VLLM_FT_PERDEVICE_CUDAGRAPH=1 \
        VLLM_FT_FRONTEND_SHARDS="$shards" \
        VLLM_FT_TOKENIZER_THREADLOCAL=1 \
        VLLM_FT_API_THREADS="$API_THREADS" \
        VLLM_FT_PROFILE_PROCESS_WIDE=1 \
        VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300 \
        VLLM_CUSTOM_SCOPES_FOR_PROFILING=1 \
        VLLM_IPC_TRACE_DIR="$directory/manual" \
        VLLM_IPC_TRACE_CONTROL="$directory/ipc_trace.control" \
        VLLM_IPC_TRACE_EXPECTED_PROCESSES=1 \
        "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
        --port "$port" \
        -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
        --max-model-len 2048 --max-logprobs "$LOGPROBS" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --no-enable-prefix-caching --no-enable-log-requests \
        --disable-log-stats --disable-uvicorn-access-log \
        --profiler-config "$profiler_json" \
        >"$directory/server.log" 2>&1 &
    CURRENT_PID=$!
}

run_mode() {
    local mode="$1"
    local directory="$OUT/$mode" port
    port=$("$VENV_PY" -c \
        'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
    echo ">>> $mode: $INPUT_LEN->$OUTPUT_LEN LP$LOGPROBS c$CONCURRENCY"
    launch_server "$mode" "$port" "$directory"
    if ! wait_health "$port"; then
        tail -100 "$directory/server.log"
        return 1
    fi
    if [ "$API_THREADS" -eq 1 ]; then
        if grep -q 'Started [0-9][0-9]* FT API frontend threads' \
            "$directory/server.log"; then
            echo "$mode unexpectedly entered the threaded API launcher." >&2
            return 1
        fi
    else
        grep -q "Started $API_THREADS FT API frontend threads" \
            "$directory/server.log"
        grep -q 'delegates process-wide profiling to the main-thread broker' \
            "$directory/server.log"
    fi
    [ "$(grep -c 'CUDA graph pool memory:' "$directory/server.log")" -eq 2 ]
    if [ "$API_THREADS" -eq 1 ]; then
        grep -q 'process-wide CPU+CUDA traces' "$directory/server.log"
    else
        grep -q 'main-thread process-wide CPU+CUDA profiler broker enabled' \
            "$directory/server.log"
    fi

    run_bench "$port" "$WARMUP_PROMPTS" "$WARMUP_SEED" \
        "$WARMUP_REQUEST_ID_PREFIX" "$directory/warmup.out"
    run_bench "$port" "$MEASURED_PROMPTS" "$MEASUREMENT_SEED" \
        "$REQUEST_ID_PREFIX" "$directory/measured_bench.out" \
        --save-result --save-detailed \
        --result-filename "$directory/bench.json"
    profile_control "$port" start "$directory/start_profile.out"
    if ! run_bench "$port" "$TRACE_PROMPTS" "$MEASUREMENT_SEED" \
        "$REQUEST_ID_PREFIX" "$directory/trace_bench.out" \
        --save-result --save-detailed \
        --result-filename "$directory/trace_bench.json"; then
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
    local manual_count torch_count
    manual_count=$(find "$directory/manual" -maxdepth 1 -type f \
        -name 'ipc_trace.*.json*' | wc -l)
    torch_count=$(find "$directory/torch" -maxdepth 1 -type f \
        -name '*.pt.trace.json*' | wc -l)
    [ "$manual_count" -eq 1 ]
    [ "$torch_count" -eq 1 ]

    "$VENV_PY" "$HERE/merge_ipc_perfetto.py" \
        --manual-dir "$directory/manual" \
        --torch-dir "$directory/torch" \
        --output "$directory/full.perfetto.json.gz" \
        --metadata "experiment=ft_output_sharding" \
        --metadata "output_mode=$mode" \
        --metadata "model=$MODEL" \
        --metadata "input_len=$INPUT_LEN" \
        --metadata "output_len=$OUTPUT_LEN" \
        --metadata "logprobs=$LOGPROBS" \
        --metadata "concurrency=$CONCURRENCY" \
        --metadata "prompts=$TRACE_PROMPTS" \
        --metadata "seed=$MEASUREMENT_SEED"
    "$VENV_PY" "$HERE/analyze_ipc_perfetto.py" \
        "$directory/full.perfetto.json.gz" \
        --require-ft2-topology \
        --allow-steady-boundary-overlap \
        --steady-window-ms "$STEADY_WINDOW_MS" \
        --steady-window-offset-ms "$STEADY_WINDOW_OFFSET_MS" \
        --output "$directory/analysis.md" \
        --json-output "$directory/analysis.json"

    local window_start window_end
    read -r window_start window_end < <(
        jq -r \
            '[.steady_state.window_start_us,.steady_state.window_end_us]|@tsv' \
            "$directory/analysis.json"
    )
    "$VENV_PY" "$HERE/crop_perfetto.py" \
        "$directory/full.perfetto.json.gz" \
        --window-start-us "$window_start" --window-end-us "$window_end" \
        --drop-partial-complete-events \
        --output "$OUT/ft_${mode}_lp${LOGPROBS}_c${CONCURRENCY}.perfetto"
    gzip -t "$OUT/ft_${mode}_lp${LOGPROBS}_c${CONCURRENCY}.perfetto"
}

run_mode inline
run_mode shard2

"$VENV_PY" "$HERE/analyze_output_sharding.py" "$OUT"
{
    echo "# Effective inline config"
    cat "$OUT/inline/effective_config.env"
    echo
    echo "# Effective shard2 config"
    cat "$OUT/shard2/effective_config.env"
    echo
    echo "# Diff"
    cat "$OUT/effective_config.diff"
} >"$OUT/effective_configs.txt"

cat >"$OUT/README.md" <<EOF
# FT output-sharding LP${LOGPROBS} traces

Open:

- \`ft_inline_lp${LOGPROBS}_c${CONCURRENCY}.perfetto\`
- \`ft_shard2_lp${LOGPROBS}_c${CONCURRENCY}.perfetto\`

Both are gzip-compressed Perfetto JSON containing clean ${STEADY_WINDOW_MS} ms
windows beginning ${STEADY_WINDOW_OFFSET_MS} ms after request-service start.
See \`summary.md\` for the output-stage
parallelism, GPU activity, throughput, latency, and verification results.
EOF

(
    cd "$OUT"
    find . -type f ! -name checksums.sha256 -print0 |
        sort -z |
        xargs -0 sha256sum >checksums.sha256
)
echo "=== FT OUTPUT-SHARDING TRACE COMPLETE: $OUT ==="
