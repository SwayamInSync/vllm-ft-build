#!/usr/bin/env bash
#
# Capture a configurable FT in-process counterpart to a stock IPC trace.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
ADMISSION_PROMPTS="${ADMISSION_PROMPTS:-6000}"
CONCURRENCY="${CONCURRENCY:-256}"
INPUT_LEN="${INPUT_LEN:-8}"
OUTPUT_LEN="${OUTPUT_LEN:-1}"
TOKENIZER_THREADLOCAL="${TOKENIZER_THREADLOCAL:-1}"
FRONTEND_SHARDS="${FRONTEND_SHARDS:-0}"
WORKLOAD_LABEL="${WORKLOAD_LABEL:-admission}"
OUT="${OUT:-$HERE/traces/ft_admission_perfetto_$(date +%Y%m%d_%H%M%S)}"

case "$TOKENIZER_THREADLOCAL" in
    0|1) ;;
    *)
        echo "TOKENIZER_THREADLOCAL must be 0 or 1." >&2
        exit 1
        ;;
esac

case "$FRONTEND_SHARDS" in
    0)
        TOPOLOGY=ft_inproc2_api1_inline
        OUTPUT_PROCESSING=one_inline_output_processor
        ;;
    2)
        TOPOLOGY=ft_inproc2_api1_shard2
        OUTPUT_PROCESSING=two_per_engine_output_shards
        ;;
    *)
        echo "FRONTEND_SHARDS must be 0 or 2." >&2
        exit 1
        ;;
esac

if [[ ! "$WORKLOAD_LABEL" =~ ^[A-Za-z0-9_.-]+$ ]]; then
    echo "WORKLOAD_LABEL must contain only letters, digits, '.', '_', or '-'." >&2
    exit 1
fi

write_protocol() {
    printf 'experiment=ft_admission_perfetto\n'
    printf 'schema=2\n'
    printf 'workload=%s\n' "$WORKLOAD_LABEL"
    printf 'model=%s\n' "$MODEL"
    printf 'topology=%s\n' "$TOPOLOGY"
    printf 'inproc_engines=2\n'
    printf 'api_threads=1\n'
    printf 'frontend_shards=%s\n' "$FRONTEND_SHARDS"
    printf 'output_processing=%s\n' "$OUTPUT_PROCESSING"
    printf 'graphs=full_decode_only\n'
    printf 'prefix_cache=off\n'
    printf 'logprobs=off\n'
    printf 'tokenizer_threadlocal=%s\n' "$TOKENIZER_THREADLOCAL"
    printf 'input_len=%s\n' "$INPUT_LEN"
    printf 'output_len=%s\n' "$OUTPUT_LEN"
    printf 'concurrency=%s\n' "$CONCURRENCY"
    printf 'prompts=%s\n' "$ADMISSION_PROMPTS"
}

mkdir -p "$OUT"
if [ -f "$OUT/protocol.env" ]; then
    diff -u "$OUT/protocol.env" <(write_protocol)
elif find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing non-empty output directory without protocol.env: $OUT" >&2
    exit 1
else
    write_protocol >"$OUT/protocol.env"
fi

if ! nvidia-smi --query-gpu=index --format=csv,noheader | grep -qx '1'; then
    echo "Two CUDA GPUs are not currently available." >&2
    exit 1
fi

CURRENT_PID=""

server_alive() {
    local pid="$1" state
    state=$(ps -o stat= -p "$pid" 2>/dev/null || true)
    [ -n "$state" ] && [[ "$state" != Z* ]]
}

stop_server() {
    local pid="$1"
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 0
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 60); do
        server_alive "$pid" || break
        sleep 2
    done
    if server_alive "$pid"; then
        kill -9 "$pid" 2>/dev/null || true
        sleep 3
    fi
    server_alive "$pid" && return 1
    wait "$pid" 2>/dev/null || true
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
        --random-output-len "$OUTPUT_LEN" --num-prompts "$ADMISSION_PROMPTS" \
        --max-concurrency "$CONCURRENCY" --seed "$seed" --temperature 0 \
        --ignore-eos --percentile-metrics ttft,tpot,itl,e2el \
        --disable-tqdm >"$output" 2>&1
    grep -q "Successful requests:[[:space:]]*$ADMISSION_PROMPTS" "$output"
    grep -q 'Failed requests:[[:space:]]*0' "$output"
    grep -q \
        "Total input tokens:[[:space:]]*$((ADMISSION_PROMPTS * INPUT_LEN))" \
        "$output"
    grep -q \
        "Total generated tokens:[[:space:]]*$((ADMISSION_PROMPTS * OUTPUT_LEN))" \
        "$output"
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

manual_dir="$OUT/manual"
torch_dir="$OUT/torch"
control="$OUT/ipc_trace.control"
server_log="$OUT/server.log"
port=$("$VENV_PY" -c \
    'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
mkdir -p "$manual_dir" "$torch_dir"
printf '\0' >"$control"

profiler_json="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$torch_dir\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":true,\"ignore_frontend\":false}"

echo ">>> FT trace: $TOPOLOGY $INPUT_LEN->$OUTPUT_LEN c=$CONCURRENCY n=$ADMISSION_PROMPTS"
env -u VIRTUAL_ENV \
    -u VLLM_FT_THREADED_OUTPUT -u VLLM_FT_OUTPUT_THREADS \
    -u VLLM_FT_OUTPUT_MIN_BATCH -u VLLM_FT_BLOCKING_CUDA_EVENT \
    -u VLLM_FT_FILLMASK_THRESHOLD -u VLLM_FT_SERIALIZE_SHARDS \
    -u VLLM_FT_POST_IDLE_LINGER_US \
    -u VLLM_FT_PROFILE_FRONTEND_ONLY -u VLLM_FT_API_THREADS \
    PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
    VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
    VLLM_FT_PERDEVICE_CUDAGRAPH=1 \
    VLLM_FT_FRONTEND_SHARDS="$FRONTEND_SHARDS" \
    VLLM_FT_TOKENIZER_THREADLOCAL="$TOKENIZER_THREADLOCAL" \
    VLLM_FT_PROFILE_PROCESS_WIDE=1 \
    VLLM_CUSTOM_SCOPES_FOR_PROFILING=1 \
    VLLM_IPC_TRACE_DIR="$manual_dir" \
    VLLM_IPC_TRACE_CONTROL="$control" \
    VLLM_IPC_TRACE_EXPECTED_PROCESSES=1 \
    "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
    --port "$port" \
    -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
    --max-model-len 2048 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --no-enable-prefix-caching --no-enable-log-requests \
    --disable-log-stats --disable-uvicorn-access-log \
    --profiler-config "$profiler_json" >"$server_log" 2>&1 &
CURRENT_PID=$!

if ! wait_health "$port"; then
    tail -80 "$server_log"
    exit 1
fi
sleep 5

if [ "$(grep -c 'CUDA graph pool memory:' "$server_log")" -ne 2 ]; then
    echo "Expected CUDA graph capture for both in-process engines." >&2
    exit 1
fi
grep -q 'process-wide CPU+CUDA traces' "$server_log"

run_bench "$port" 700001 "$OUT/warmup.out"
profile_control "$port" start "$OUT/start_profile.out"
if ! run_bench "$port" 100001 "$OUT/profiled_bench.out"; then
    profile_control "$port" stop "$OUT/stop_profile.out" || true
    exit 1
fi
profile_control "$port" stop "$OUT/stop_profile.out"
sleep 8
stop_server "$CURRENT_PID"

if grep -q 'External init callback must run in same thread' "$server_log"; then
    echo "Process-wide Kineto profiler thread affinity failed." >&2
    exit 1
fi

manual_count=$(find "$manual_dir" -maxdepth 1 -type f \
    -name 'ipc_trace.*.json*' | wc -l)
torch_count=$(find "$torch_dir" -maxdepth 1 -type f \
    -name '*.pt.trace.json*' | wc -l)
if [ "$manual_count" -ne 1 ] || [ "$torch_count" -ne 1 ]; then
    echo "Incomplete FT capture: manual=$manual_count/1 Torch=$torch_count/1" >&2
    exit 1
fi

merged="$OUT/ft_admission.perfetto.json.gz"
"$VENV_PY" "$HERE/merge_ipc_perfetto.py" \
    --manual-dir "$manual_dir" --torch-dir "$torch_dir" \
    --output "$merged" \
    --metadata "workload=$WORKLOAD_LABEL" \
    --metadata "topology=$TOPOLOGY" \
    --metadata "input_len=$INPUT_LEN" \
    --metadata "output_len=$OUTPUT_LEN" \
    --metadata "concurrency=$CONCURRENCY" \
    --metadata "prompts=$ADMISSION_PROMPTS" \
    --metadata "tokenizer_threadlocal=$TOKENIZER_THREADLOCAL"
"$VENV_PY" "$HERE/analyze_ipc_perfetto.py" "$merged" \
    --require-ft2-topology --output "$OUT/analysis.md" \
    --json-output "$OUT/analysis.json"

"$VENV_PY" - "$OUT/analysis.json" "$ADMISSION_PROMPTS" <<'PY'
import json
import sys
from pathlib import Path

analysis = json.loads(Path(sys.argv[1]).read_text())
expected = int(sys.argv[2])
rows = {row["name"]: row for row in analysis["rows"]}
for name in (
    "FT API submit request (reference)",
    "FT route request reference",
    "FT enqueue request reference",
    "Core preprocess request",
    "Core admit request to scheduler",
):
    assert rows[name]["count"] == expected, (name, rows[name]["count"], expected)
    assert rows[name]["truncated_count"] == 0, name
assert analysis["admission_latency"]["total"]["count"] == expected
assert analysis["admission_latency"]["endpoint_kind"] == "scheduler-admission"
assert analysis["admission_latency"]["unmatched_count"] == 0
assert analysis["admission_latency"]["invalid_count"] == 0
assert len(analysis["gpu_tracks"]) == 2
assert analysis["selected_operation_us"] > 0
assert analysis["gpu_active_us"] > 0
PY

(
    cd "$OUT"
    sha256sum ft_admission.perfetto.json.gz analysis.json analysis.md \
        profiled_bench.out warmup.out server.log protocol.env \
        start_profile.out start_profile.out.status \
        stop_profile.out stop_profile.out.status manual/*.json.gz \
        torch/*.pt.trace.json.gz >checksums.sha256
)

echo "FT Perfetto capture complete: $OUT"
