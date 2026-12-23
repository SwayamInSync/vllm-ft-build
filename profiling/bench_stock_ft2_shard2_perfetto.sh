#!/usr/bin/env bash
#
# Presentation comparison: vanilla stock DP2/API2 versus optimized FT2-shard2.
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
STEADY_WINDOW_MS="${STEADY_WINDOW_MS:-2000}"
STEADY_WINDOW_OFFSET_MS="${STEADY_WINDOW_OFFSET_MS:-10000}"
AUTO_SELECT_PRESENTATION_WINDOW="${AUTO_SELECT_PRESENTATION_WINDOW:-1}"
STEADY_WINDOW_SCAN_STEP_MS="${STEADY_WINDOW_SCAN_STEP_MS:-250}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-900}"
REQUEST_ID_PREFIX="stock-ft2-shard2-${MEASUREMENT_SEED}-"
WARMUP_REQUEST_ID_PREFIX="stock-ft2-shard2-warmup-${WARMUP_SEED}-"
OUT="${OUT:-$HERE/traces/stock_ft2_shard2_lp${LOGPROBS}_c${CONCURRENCY}_$(date +%Y%m%d_%H%M%S)}"

for value in "$CONCURRENCY" "$WARMUP_PROMPTS" "$MEASURED_PROMPTS" \
    "$TRACE_PROMPTS" "$WARMUP_SEED" "$MEASUREMENT_SEED" "$INPUT_LEN" \
    "$OUTPUT_LEN" "$LOGPROBS" "$BENCH_TIMEOUT"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]]
done
for value in "$STEADY_WINDOW_MS" "$STEADY_WINDOW_OFFSET_MS" \
    "$STEADY_WINDOW_SCAN_STEP_MS"; do
    [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]]
done
[[ "$AUTO_SELECT_PRESENTATION_WINDOW" =~ ^[01]$ ]]
if [ -e "$OUT" ] &&
    find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing non-empty output directory: $OUT" >&2
    exit 1
fi
mkdir -p "$OUT/stock" "$OUT/ft2_shard2"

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

if [ "$(gpu_used)" -ge 400 ]; then
    echo "GPUs are already in use; refusing a contaminated benchmark." >&2
    exit 1
fi

write_effective_config() {
    local mode="$1"
    printf 'schema=1\n'
    if [ "$mode" = stock ]; then
        printf 'engine_mode=stock_multiprocess\n'
        printf 'output_sharding=stock_inline\n'
        printf 'output_lanes=2\n'
        printf 'tokenizer_threadlocal=off\n'
    else
        printf 'engine_mode=free_threaded_inprocess\n'
        printf 'output_sharding=two_per_frontend\n'
        printf 'output_lanes=4\n'
        printf 'tokenizer_threadlocal=on\n'
    fi
    printf 'model=%s\n' "$MODEL"
    printf 'hardware_gpu_count=2\n'
    printf 'parallel_engines=2\n'
    printf 'api_frontends=2\n'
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
    printf 'graphs=full_decode_only\n'
    printf 'max_model_len=2048\n'
    printf 'gpu_memory_utilization=%s\n' "$GPU_MEMORY_UTILIZATION"
    printf 'profiler_python_stacks=off\n'
    printf 'output_stage_trace=on\n'
    printf 'steady_window_ms=%s\n' "$STEADY_WINDOW_MS"
    printf 'steady_window_offset_ms=%s\n' "$STEADY_WINDOW_OFFSET_MS"
    if [ "$AUTO_SELECT_PRESENTATION_WINDOW" -eq 1 ]; then
        printf 'steady_window_policy=first_qualifying_forward_scan\n'
        printf 'steady_window_scan_step_ms=%s\n' \
            "$STEADY_WINDOW_SCAN_STEP_MS"
    else
        printf 'steady_window_policy=fixed_offset\n'
    fi
}

for mode in stock ft2_shard2; do
    PYTHON_GIL=0 HF_HOME="$HF_HOME" "$VENV_PY" \
        "$HERE/generate_short_request_stream.py" \
        --model "$MODEL" --seed "$MEASUREMENT_SEED" \
        --num-prompts "$MEASURED_PROMPTS" \
        --input-len "$INPUT_LEN" --output-len "$OUTPUT_LEN" \
        --request-id-prefix "$REQUEST_ID_PREFIX" \
        --output "$OUT/$mode/request_stream.tsv"
done
cmp "$OUT/stock/request_stream.tsv" \
    "$OUT/ft2_shard2/request_stream.tsv"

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
    local mode="$1" port="$2" directory="$3"
    local expected_processes profiler_json
    local topology_env=() topology_args=()
    mkdir -p "$directory/manual" "$directory/torch"
    printf '\0' >"$directory/ipc_trace.control"
    if [ "$mode" = stock ]; then
        expected_processes=6
        topology_args=(--data-parallel-size 2 --api-server-count 2)
        profiler_json="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$directory/torch\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":true,\"ignore_frontend\":true}"
    else
        expected_processes=1
        topology_env=(
            VLLM_FT_INPROC=1
            VLLM_FT_INPROC_ENGINES=2
            VLLM_FT_PERDEVICE_CUDAGRAPH=1
            VLLM_FT_FRONTEND_SHARDS=2
            VLLM_FT_TOKENIZER_THREADLOCAL=1
            VLLM_FT_API_THREADS=2
            VLLM_FT_PROFILE_PROCESS_WIDE=1
        )
        profiler_json="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$directory/torch\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":true,\"ignore_frontend\":false}"
    fi
    setsid env -u VIRTUAL_ENV \
        -u VLLM_FT_INPROC -u VLLM_FT_INPROC_ENGINES \
        -u VLLM_FT_FRONTEND_SHARDS -u VLLM_FT_THREADED_OUTPUT \
        -u VLLM_FT_OUTPUT_THREADS -u VLLM_FT_OUTPUT_MIN_BATCH \
        -u VLLM_FT_BLOCKING_CUDA_EVENT -u VLLM_FT_FILLMASK_THRESHOLD \
        -u VLLM_FT_SERIALIZE_SHARDS -u VLLM_FT_API_THREADS \
        -u VLLM_FT_TOKENIZER_THREADLOCAL \
        -u VLLM_FT_POST_IDLE_LINGER_US \
        -u VLLM_FT_PERDEVICE_CUDAGRAPH \
        -u VLLM_FT_PROFILE_FRONTEND_ONLY \
        -u VLLM_FT_PROFILE_PROCESS_WIDE \
        -u VLLM_TRACE_OUTPUT_STAGES \
        PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300 \
        VLLM_CUSTOM_SCOPES_FOR_PROFILING=1 \
        VLLM_IPC_TRACE_DIR="$directory/manual" \
        VLLM_IPC_TRACE_CONTROL="$directory/ipc_trace.control" \
        VLLM_IPC_TRACE_EXPECTED_PROCESSES="$expected_processes" \
        VLLM_TRACE_OUTPUT_STAGES=1 \
        "${topology_env[@]}" \
        "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
        --port "$port" "${topology_args[@]}" \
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
    sleep 3
    [ "$(grep -c 'CUDA graph pool memory:' "$directory/server.log")" -eq 2 ]
    if [ "$mode" = stock ]; then
        if grep -q 'Started [0-9][0-9]* FT API frontend threads' \
            "$directory/server.log"; then
            echo "Stock unexpectedly entered the FT threaded launcher." >&2
            return 1
        fi
    else
        grep -q 'Started 2 FT API frontend threads' "$directory/server.log"
        grep -q 'main-thread process-wide CPU+CUDA profiler broker enabled' \
            "$directory/server.log"
        [ "$(grep -c 'delegates process-wide profiling to the main-thread broker' "$directory/server.log")" -eq 2 ]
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

    if grep -Eq \
        'External init callback|Can.t disable Kineto|handler failed' \
        "$directory/server.log"; then
        echo "$mode profiler or output handler failed." >&2
        return 1
    fi

    local manual_count torch_count expected_manual expected_torch
    manual_count=$(find "$directory/manual" -maxdepth 1 -type f \
        -name 'ipc_trace.*.json*' | wc -l)
    torch_count=$(find "$directory/torch" -maxdepth 1 -type f \
        -name '*.pt.trace.json*' | wc -l)
    if [ "$mode" = stock ]; then
        expected_manual=6
        expected_torch=2
    else
        expected_manual=1
        expected_torch=1
    fi
    [ "$manual_count" -eq "$expected_manual" ]
    [ "$torch_count" -eq "$expected_torch" ]

    local output_name
    if [ "$mode" = stock ]; then
        output_name="stock_lp${LOGPROBS}_c${CONCURRENCY}_full.perfetto.json.gz"
    else
        output_name="ft2_shard2_lp${LOGPROBS}_c${CONCURRENCY}_full.perfetto.json.gz"
    fi
    "$VENV_PY" "$HERE/merge_ipc_perfetto.py" \
        --manual-dir "$directory/manual" \
        --torch-dir "$directory/torch" \
        --output "$directory/full.perfetto.json.gz" \
        --metadata "experiment=stock_ft2_shard2" \
        --metadata "mode=$mode" \
        --metadata "model=$MODEL" \
        --metadata "input_len=$INPUT_LEN" \
        --metadata "output_len=$OUTPUT_LEN" \
        --metadata "logprobs=$LOGPROBS" \
        --metadata "concurrency=$CONCURRENCY" \
        --metadata "prompts=$TRACE_PROMPTS" \
        --metadata "seed=$MEASUREMENT_SEED"
    cp --reflink=auto "$directory/full.perfetto.json.gz" "$OUT/$output_name"
    cmp "$directory/full.perfetto.json.gz" "$OUT/$output_name"
    gzip -t "$OUT/$output_name"
}

run_mode stock
run_mode ft2_shard2

selection_files=()
if [ "$AUTO_SELECT_PRESENTATION_WINDOW" -eq 1 ]; then
    "$VENV_PY" "$HERE/select_stock_ft2_bottleneck_window.py" "$OUT" \
        --window-ms "$STEADY_WINDOW_MS" \
        --step-ms "$STEADY_WINDOW_SCAN_STEP_MS" \
        --json-output "$OUT/window_selection.json" \
        --markdown-output "$OUT/WINDOW_SELECTION.md"
    STEADY_WINDOW_OFFSET_MS=$(
        "$VENV_PY" -c \
            'import json,sys; print(json.load(open(sys.argv[1]))["selected_offset_start_us"] / 1000)' \
            "$OUT/window_selection.json"
    )
    selection_files=(WINDOW_SELECTION.md window_selection.json)
fi

for mode in stock ft2_shard2; do
    if [ "$mode" = stock ]; then
        topology_flag=--require-dp2-topology
    else
        topology_flag=--require-ft2-topology
    fi
    "$VENV_PY" "$HERE/analyze_ipc_perfetto.py" \
        "$OUT/$mode/full.perfetto.json.gz" \
        "$topology_flag" \
        --allow-steady-boundary-overlap \
        --steady-window-ms "$STEADY_WINDOW_MS" \
        --steady-window-offset-ms "$STEADY_WINDOW_OFFSET_MS" \
        --output "$OUT/$mode/analysis.md" \
        --json-output "$OUT/$mode/analysis.json"
done

write_effective_config stock >"$OUT/stock/effective_config.env"
write_effective_config ft2_shard2 >"$OUT/ft2_shard2/effective_config.env"
diff -u "$OUT/stock/effective_config.env" \
    "$OUT/ft2_shard2/effective_config.env" \
    >"$OUT/effective_config.diff" || true

PYTHONPATH="$HERE" "$VENV_PY" \
    "$HERE/analyze_stock_ft2_shard2.py" "$OUT"
{
    echo "# Effective vanilla stock config"
    cat "$OUT/stock/effective_config.env"
    echo
    echo "# Effective optimized FT2-shard2 config"
    cat "$OUT/ft2_shard2/effective_config.env"
    echo
    echo "# Diff"
    cat "$OUT/effective_config.diff"
} >"$OUT/effective_configs.txt"

cat >"$OUT/README.md" <<EOF
# Vanilla stock versus optimized FT2-shard2 LP${LOGPROBS}

Open:

- \`stock_lp${LOGPROBS}_c${CONCURRENCY}_full.perfetto.json.gz\`
- \`ft2_shard2_lp${LOGPROBS}_c${CONCURRENCY}_full.perfetto.json.gz\`

These are byte-identical copies of each mode's full merged capture, not crops.
No event is clipped, extended, inserted, or removed for presentation. Select
the ${STEADY_WINDOW_MS} ms interval beginning ${STEADY_WINDOW_OFFSET_MS} ms
after request-service start in Perfetto. See \`summary.md\` for throughput,
latency, GPU, output-lane, request-integrity, and configuration evidence.
Follow \`SCREENSHOT_GUIDE.md\` for the exact tracks and viewport, and
\`CPU_STAGE_GUIDE.md\` for the meaning of each nested CPU label. If automatic
selection is enabled, \`WINDOW_SELECTION.md\` records the declared thresholds,
scan step, every selected metric, and first-match policy.

For download,
\`stock_ft2_shard2_lp${LOGPROBS}_c${CONCURRENCY}_raw_presentation.tar.gz\`
contains both full presentation traces, all original runtime/Kineto source
traces, the analyses, configs, request streams, and
\`raw_trace_checksums.sha256\`.
EOF

cat >"$OUT/RAW_TRACE_PROVENANCE.md" <<EOF
# Raw trace provenance

- \`stock_lp${LOGPROBS}_c${CONCURRENCY}_full.perfetto.json.gz\` is
  byte-identical to \`stock/full.perfetto.json.gz\`.
- \`ft2_shard2_lp${LOGPROBS}_c${CONCURRENCY}_full.perfetto.json.gz\` is
  byte-identical to \`ft2_shard2/full.perfetto.json.gz\`.

Neither contains crop metadata or \`cropped_to_steady_window\` event tags. No
timed slice, CUDA runtime event, or GPU event was clipped, extended, inserted,
or removed for presentation.

Names such as \`Frontend process outputs\`,
\`Core await decoded request\`, and \`FT await input reference\` are runtime
instrumentation recorded while those operations execute; they are not
post-hoc annotations. Original runtime-instrumentation streams are under each
mode's \`manual/\` directory, and original Kineto streams are under \`torch/\`.

\`merge_ipc_perfetto.py\` copies every runtime event unchanged, applies the
recorded clock offset to each Kineto source, namespaces Kineto GPU/flow IDs,
and adjusts track metadata. It does not add synthetic timed evidence.

Use the full files and select the ${STEADY_WINDOW_MS} ms viewport beginning
${STEADY_WINDOW_OFFSET_MS} ms after each mode's first traced submission.
Perfetto may visually cut an event at the viewport edge, but the underlying
event remains complete.
EOF

(
    cd "$OUT"
    {
        printf '%s\0' \
            "stock_lp${LOGPROBS}_c${CONCURRENCY}_full.perfetto.json.gz" \
            "ft2_shard2_lp${LOGPROBS}_c${CONCURRENCY}_full.perfetto.json.gz"
        find stock/manual stock/torch ft2_shard2/manual ft2_shard2/torch \
            -type f -print0 | sort -z
    } | xargs -0 sha256sum >raw_trace_checksums.sha256
    tar --sort=name --mtime='UTC 1970-01-01' \
        --owner=0 --group=0 --numeric-owner -czf \
        "stock_ft2_shard2_lp${LOGPROBS}_c${CONCURRENCY}_raw_presentation.tar.gz" \
        README.md RAW_TRACE_PROVENANCE.md SCREENSHOT_GUIDE.md \
        CPU_STAGE_GUIDE.md "${selection_files[@]}" \
        summary.md summary.json effective_config.diff effective_configs.txt \
        raw_trace_checksums.sha256 \
        "stock_lp${LOGPROBS}_c${CONCURRENCY}_full.perfetto.json.gz" \
        "ft2_shard2_lp${LOGPROBS}_c${CONCURRENCY}_full.perfetto.json.gz" \
        stock/manual stock/torch stock/analysis.md stock/analysis.json \
        stock/effective_config.env stock/request_stream.tsv stock/bench.json \
        stock/trace_bench.json stock/measured_bench.out stock/trace_bench.out \
        stock/warmup.out ft2_shard2/manual ft2_shard2/torch \
        ft2_shard2/analysis.md ft2_shard2/analysis.json \
        ft2_shard2/effective_config.env ft2_shard2/request_stream.tsv \
        ft2_shard2/bench.json ft2_shard2/trace_bench.json \
        ft2_shard2/measured_bench.out ft2_shard2/trace_bench.out \
        ft2_shard2/warmup.out
)

(
    cd "$OUT"
    find . -type f ! -name checksums.sha256 -print0 |
        sort -z |
        xargs -0 sha256sum >checksums.sha256
)
echo "=== STOCK VS FT2-SHARD2 TRACE COMPLETE: $OUT ==="
