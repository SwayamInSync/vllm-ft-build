#!/usr/bin/env bash
#
# Capture stock DP2 workloads that expose versus amortize IPC.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
WORKLOADS="${WORKLOADS:-critical hidden}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
ADMISSION_PROMPTS="${ADMISSION_PROMPTS:-6000}"
TOKENIZER_THREADLOCAL="${TOKENIZER_THREADLOCAL:-0}"
OUT="${OUT:-$HERE/traces/ipc_perfetto_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"

case "$TOKENIZER_THREADLOCAL" in
    0|1) ;;
    *)
        echo "TOKENIZER_THREADLOCAL must be 0 or 1." >&2
        exit 1
        ;;
esac

write_protocol() {
    printf 'experiment=ipc_perfetto\n'
    printf 'schema=2\n'
    printf 'model=%s\n' "$MODEL"
    printf 'workloads=%s\n' "$WORKLOADS"
    printf 'topology=stock_dp2\n'
    printf 'data_parallel_size=2\n'
    printf 'graphs=full_decode_only\n'
    printf 'prefix_cache=off\n'
    printf 'logprobs=off\n'
    printf 'tokenizer_threadlocal=%s\n' "$TOKENIZER_THREADLOCAL"
    printf 'admission=input8_output1_concurrency256_prompts%s_api1\n' \
        "$ADMISSION_PROMPTS"
    printf 'critical=input8_output8_concurrency2_prompts32\n'
    printf 'hidden=input8_output128_concurrency128_prompts128\n'
}

if [ -f "$OUT/protocol.env" ]; then
    diff -u "$OUT/protocol.env" <(write_protocol)
elif find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing non-empty output directory without protocol.env: $OUT" >&2
    exit 1
else
    write_protocol >"$OUT/protocol.env"
fi

if ! nvidia-smi --query-gpu=index --format=csv,noheader |
    grep -qx '1'; then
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
    local pgid="$1"
    [[ "$pgid" =~ ^[1-9][0-9]*$ ]] || return 0
    local pid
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
    local port="$1" input_len="$2" output_len="$3" prompts="$4"
    local concurrency="$5" seed="$6" output="$7"
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" \
        -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$port" \
        --dataset-name random --random-input-len "$input_len" \
        --random-output-len "$output_len" --num-prompts "$prompts" \
        --max-concurrency "$concurrency" --seed "$seed" --temperature 0 \
        --ignore-eos --percentile-metrics ttft,tpot,itl,e2el \
        --disable-tqdm >"$output" 2>&1
    grep -q "Successful requests:[[:space:]]*$prompts" "$output"
    grep -q 'Failed requests:[[:space:]]*0' "$output"
    grep -q "Total input tokens:[[:space:]]*$((prompts * input_len))" "$output"
    grep -q "Total generated tokens:[[:space:]]*$((prompts * output_len))" "$output"
}

profile_control() {
    local port="$1" action="$2" output="$3" status
    if ! status=$(curl -sS -o "$output" -w '%{http_code}' \
        -X POST "http://127.0.0.1:$port/${action}_profile"); then
        echo "$action profile request failed" >&2
        return 1
    fi
    printf '%s\n' "$status" >"$output.status"
    if [ "$status" != "200" ]; then
        echo "$action profile returned HTTP $status" >&2
        return 1
    fi
}

run_workload() {
    local workload="$1" input_len output_len prompts concurrency warmup_prompts
    local api_server_count topology expected_processes
    case "$workload" in
        admission)
            input_len=8
            output_len=1
            prompts="$ADMISSION_PROMPTS"
            concurrency=256
            warmup_prompts="$ADMISSION_PROMPTS"
            api_server_count=1
            ;;
        critical)
            input_len=8
            output_len=8
            prompts=32
            concurrency=2
            warmup_prompts=32
            api_server_count=2
            ;;
        hidden)
            input_len=8
            output_len=128
            prompts=128
            concurrency=128
            warmup_prompts=128
            api_server_count=2
            ;;
        *)
            echo "Unknown workload: $workload" >&2
            return 1
            ;;
    esac
    topology="stock_dp2_api${api_server_count}"
    expected_processes=$((api_server_count + 4))

    local dir="$OUT/$workload"
    local manual_dir="$dir/manual"
    local torch_dir="$dir/torch"
    local control="$dir/ipc_trace.control"
    local server_log="$dir/server.log"
    local port
    if [ -e "$dir" ] &&
        find "$dir" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
        echo "Refusing non-empty workload directory: $dir" >&2
        return 1
    fi
    port=$("$VENV_PY" -c \
        'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
    mkdir -p "$manual_dir" "$torch_dir"
    printf '\0' >"$control"

    local profiler_json
    profiler_json="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$torch_dir\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":true,\"ignore_frontend\":true}"

    echo ">>> $workload: $topology in=$input_len out=$output_len c=$concurrency n=$prompts"
    setsid env -u VIRTUAL_ENV \
        -u VLLM_FT_INPROC -u VLLM_FT_INPROC_ENGINES \
        -u VLLM_FT_FRONTEND_SHARDS -u VLLM_FT_THREADED_OUTPUT \
        -u VLLM_FT_OUTPUT_THREADS -u VLLM_FT_OUTPUT_MIN_BATCH \
        -u VLLM_FT_BLOCKING_CUDA_EVENT -u VLLM_FT_FILLMASK_THRESHOLD \
        -u VLLM_FT_API_THREADS \
        -u VLLM_FT_TOKENIZER_THREADLOCAL -u VLLM_FT_SERIALIZE_SHARDS \
        -u VLLM_FT_POST_IDLE_LINGER_US \
        -u VLLM_FT_PERDEVICE_CUDAGRAPH -u VLLM_FT_PROFILE_FRONTEND_ONLY \
        -u VLLM_FT_PROFILE_PROCESS_WIDE \
        PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        VLLM_FT_TOKENIZER_THREADLOCAL="$TOKENIZER_THREADLOCAL" \
        VLLM_CUSTOM_SCOPES_FOR_PROFILING=1 \
        VLLM_IPC_TRACE_DIR="$manual_dir" \
        VLLM_IPC_TRACE_CONTROL="$control" \
        VLLM_IPC_TRACE_EXPECTED_PROCESSES="$expected_processes" \
        "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
        --port "$port" --data-parallel-size 2 \
        --api-server-count "$api_server_count" \
        -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
        --max-model-len 2048 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --no-enable-prefix-caching --no-enable-log-requests \
        --disable-log-stats --disable-uvicorn-access-log \
        --profiler-config "$profiler_json" >"$server_log" 2>&1 &
    CURRENT_PID=$!

    if ! wait_health "$port"; then
        tail -50 "$server_log"
        return 1
    fi
    sleep 5
    if [ "$(grep -c 'CUDA graph pool memory:' "$server_log")" -ne 2 ]; then
        echo "Expected CUDA graph capture for both stock DP ranks." >&2
        return 1
    fi

    run_bench "$port" "$input_len" "$output_len" "$warmup_prompts" \
        "$concurrency" 700001 "$dir/warmup.out"
    profile_control "$port" start "$dir/start_profile.out"
    if ! run_bench "$port" "$input_len" "$output_len" "$prompts" \
        "$concurrency" 100001 "$dir/profiled_bench.out"; then
        profile_control "$port" stop "$dir/stop_profile.out" || true
        return 1
    fi
    profile_control "$port" stop "$dir/stop_profile.out"
    sleep 8
    stop_server "$CURRENT_PID"

    local api_count core_count worker_count torch_count manual_count
    manual_count=$(find "$manual_dir" -maxdepth 1 -type f \
        -name 'ipc_trace.*.json*' | wc -l)
    core_count=$(find "$manual_dir" -maxdepth 1 -type f \
        -name 'ipc_trace.EngineCore_DP*.json*' | wc -l)
    worker_count=$(find "$manual_dir" -maxdepth 1 -type f \
        -name 'ipc_trace.VllmWorker-*.json*' | wc -l)
    torch_count=$(find "$torch_dir" -maxdepth 1 -type f \
        -name '*.pt.trace.json*' | wc -l)
    api_count=$((manual_count - core_count - worker_count))
    if [ "$api_count" -ne "$api_server_count" ] || [ "$core_count" -ne 2 ] ||
        [ "$worker_count" -ne 2 ] || [ "$torch_count" -ne 2 ]; then
        echo "Incomplete capture: APIs=$api_count/$api_server_count Cores=$core_count/2 Workers=$worker_count/2 Torch=$torch_count/2" >&2
        return 1
    fi

    local merged="$dir/${workload}.perfetto.json.gz"
    "$VENV_PY" "$HERE/merge_ipc_perfetto.py" \
        --manual-dir "$manual_dir" --torch-dir "$torch_dir" \
        --output "$merged" \
        --metadata "workload=$workload" \
        --metadata "topology=$topology" \
        --metadata "input_len=$input_len" \
        --metadata "output_len=$output_len" \
        --metadata "concurrency=$concurrency" \
        --metadata "prompts=$prompts"
    "$VENV_PY" "$HERE/analyze_ipc_perfetto.py" "$merged" \
        --require-dp2-topology --output "$dir/analysis.md" \
        --json-output "$dir/analysis.json"
    "$VENV_PY" - "$dir/analysis.json" "$prompts" <<'PY'
import json
import sys
from pathlib import Path

analysis = json.loads(Path(sys.argv[1]).read_text())
expected = int(sys.argv[2])
rows = analysis["rows"]
for name in (
    "API encode request (msgpack)",
    "API enqueue request (ZMQ)",
    "Core receive request (ZMQ)",
    "Core decode request (msgpack)",
    "Core preprocess request",
    "Core enqueue decoded request",
    "Core admit request to scheduler",
):
    matching = [row for row in rows if row["name"] == name]
    count = sum(row["count"] for row in matching)
    truncated = sum(row["truncated_count"] for row in matching)
    assert count == expected, (name, count, expected)
    assert truncated == 0, name
assert analysis["admission_latency"]["total"]["count"] == expected
assert analysis["admission_latency"]["endpoint_kind"] == "scheduler-admission"
assert analysis["admission_latency"]["unmatched_count"] == 0
assert analysis["admission_latency"]["invalid_count"] == 0
assert len(analysis["gpu_tracks"]) == 2
assert analysis["selected_operation_us"] > 0
assert analysis["gpu_active_us"] > 0
PY
    (
        cd "$dir"
        sha256sum "$workload.perfetto.json.gz" analysis.json analysis.md \
            profiled_bench.out warmup.out server.log \
            start_profile.out start_profile.out.status \
            stop_profile.out stop_profile.out.status manual/*.json.gz \
            torch/*.pt.trace.json.gz >checksums.sha256
    )
}

for workload in $WORKLOADS; do
    run_workload "$workload"
done

echo "IPC Perfetto captures complete: $OUT"
