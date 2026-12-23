#!/usr/bin/env bash
#
# Measure complete free-threaded API frontend bundles replicated as threads in
# one process. Every bundle owns its uvloop, AsyncLLM, OutputProcessors, OpenAI
# serving state, JSON/SSE rendering, and HTTP stack while sharing two engines.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
API_THREADS="${API_THREADS:-1 2 4}"
REPS="${REPS:-4}"
REP_START="${REP_START:-1}"
CONCURRENCY="${CONCURRENCY:-256}"
NUM_PROMPTS="${NUM_PROMPTS:-600}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-600}"
IN_LEN="${IN_LEN:-128}"
OUT_LEN="${OUT_LEN:-96}"
LOGPROBS="${LOGPROBS:-20}"
OUTPUT_SHARDS_PER_FRONTEND="${OUTPUT_SHARDS_PER_FRONTEND:-2}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
OUT="${OUT:-$HERE/logs/ft_api_thread_scaling_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"

case " $API_THREADS " in
    *" 1 "*) ;;
    *)
        echo "API_THREADS must include 1 for paired baseline ratios" >&2
        exit 1
        ;;
esac
if [[ ! "$OUTPUT_SHARDS_PER_FRONTEND" =~ ^[012]$ ]]; then
    echo "OUTPUT_SHARDS_PER_FRONTEND must be 0, 1, or 2" >&2
    exit 1
fi

write_protocol() {
    printf 'experiment=ft_api_thread_scaling\n'
    printf 'schema=1\n'
    printf 'api_threads=%s\n' "$API_THREADS"
    printf 'reps=%s\n' "$REPS"
    printf 'mode=graphs\n'
    printf 'concurrency=%s\n' "$CONCURRENCY"
    printf 'num_prompts=%s\n' "$NUM_PROMPTS"
    printf 'warmup_prompts=%s\n' "$WARMUP_PROMPTS"
    printf 'input_len=%s\n' "$IN_LEN"
    printf 'output_len=%s\n' "$OUT_LEN"
    printf 'logprobs=%s\n' "$LOGPROBS"
    printf 'model=%s\n' "$MODEL"
    printf 'gpu_memory_utilization=%s\n' "$GPU_MEMORY_UTILIZATION"
    printf 'prefix_cache=off\n'
    printf 'inproc_engines=2\n'
    printf 'output_shards_per_frontend=%s\n' "$OUTPUT_SHARDS_PER_FRONTEND"
    printf 'tokenizer_threadlocal=on\n'
    printf 'measurement_seed_formula=100000+rep*100\n'
    printf 'warmup_seed_formula=700000+rep*100\n'
}

if [ -f "$OUT/protocol.env" ]; then
    if ! diff -u "$OUT/protocol.env" <(write_protocol); then
        echo "Refusing to mix incompatible runs in $OUT" >&2
        exit 1
    fi
elif find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing to adopt a non-empty directory without protocol.env: $OUT" >&2
    exit 1
else
    write_protocol >"$OUT/protocol.env"
fi

reverse_words() {
    local word reversed=""
    for word in "$@"; do reversed="$word $reversed"; done
    printf '%s\n' "$reversed"
}

wait_health() {
    local port="$1"
    for _ in $(seq 1 180); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && return 0
        sleep 2
    done
    return 1
}

wait_log_line() {
    local pattern="$1" log="$2"
    for _ in $(seq 1 100); do
        grep -q "$pattern" "$log" && return 0
        sleep 0.1
    done
    return 1
}

gpu_used() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
        paste -sd+ | bc 2>/dev/null || echo 9999
}

process_group_alive() {
    ps -eo pgid=,stat= |
        awk -v pgid="$1" '$1 == pgid && $2 !~ /^Z/ {found = 1} END {exit !found}'
}

wait_process_group() {
    local pid="$1" pgid
    for _ in $(seq 1 100); do
        pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
        [ "$pgid" = "$pid" ] && return 0
        kill -0 "$pid" 2>/dev/null || return 1
        sleep 0.01
    done
    return 1
}

stop_server() {
    local pgid="$1"
    [[ "$pgid" =~ ^[1-9][0-9]*$ ]] || return 0
    kill -- "-$pgid" 2>/dev/null || true
    for _ in $(seq 1 60); do
        process_group_alive "$pgid" || break
        sleep 2
    done
    if process_group_alive "$pgid"; then
        kill -9 -- "-$pgid" 2>/dev/null || true
        sleep 3
    fi
    if process_group_alive "$pgid"; then
        echo "Process group $pgid did not terminate" >&2
        return 1
    fi
    wait "$pgid" 2>/dev/null || true
    if [ "$CURRENT_PID" = "$pgid" ]; then
        CURRENT_PID=""
    fi
    for _ in $(seq 1 60); do
        [ "$(gpu_used)" -lt 400 ] && return 0
        sleep 2
    done
    if [ "$(gpu_used)" -ge 400 ]; then
        echo "GPU memory did not clear after stopping process group $pgid" >&2
        return 1
    fi
}

CURRENT_PID=""
LAUNCHING=0
SIGNAL_STATUS=0
cleanup_current() {
    if [[ "$CURRENT_PID" =~ ^[1-9][0-9]*$ ]]; then
        stop_server "$CURRENT_PID" || true
        CURRENT_PID=""
    fi
}
terminate_for_signal() {
    local status="$1"
    trap - INT TERM
    cleanup_current
    exit "$status"
}
handle_signal() {
    local status="$1"
    if [ "$LAUNCHING" -eq 1 ]; then
        SIGNAL_STATUS="$status"
        return
    fi
    terminate_for_signal "$status"
}
trap cleanup_current EXIT
trap 'handle_signal 130' INT
trap 'handle_signal 143' TERM

launch() {
    local api_threads="$1" port="$2" rep="$3"
    local server_log="$OUT/server_ft_api_threads${api_threads}_rep${rep}.log"
    SIGNAL_STATUS=0
    LAUNCHING=1
    CURRENT_PID=""

    setsid env -u VIRTUAL_ENV \
        -u VLLM_FT_THREADED_OUTPUT -u VLLM_FT_OUTPUT_THREADS \
        -u VLLM_FT_OUTPUT_MIN_BATCH -u VLLM_FT_BLOCKING_CUDA_EVENT \
        -u VLLM_FT_FILLMASK_THRESHOLD -u VLLM_FT_SERIALIZE_SHARDS \
        -u VLLM_FT_POST_IDLE_LINGER_US \
        -u VLLM_FT_PROFILE_FRONTEND_ONLY \
        PYTHON_GIL=0 VLLM_FT_INPROC=1 \
        VLLM_FT_INPROC_ENGINES=2 VLLM_FT_PERDEVICE_CUDAGRAPH=1 \
        VLLM_FT_FRONTEND_SHARDS="$OUTPUT_SHARDS_PER_FRONTEND" \
        VLLM_FT_TOKENIZER_THREADLOCAL=1 \
        VLLM_FT_API_THREADS="$api_threads" \
        CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
        --port "$port" \
        -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
        --max-model-len 2048 \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --no-enable-prefix-caching --no-enable-log-requests \
        --disable-log-stats >"$server_log" 2>&1 &
    CURRENT_PID=$!
    if ! wait_process_group "$CURRENT_PID"; then
        LAUNCHING=0
        if [ "$SIGNAL_STATUS" -ne 0 ]; then
            terminate_for_signal "$SIGNAL_STATUS"
        fi
        echo "Server failed before creating process group $CURRENT_PID" >&2
        return 1
    fi
    LAUNCHING=0
    if [ "$SIGNAL_STATUS" -ne 0 ]; then
        terminate_for_signal "$SIGNAL_STATUS"
    fi
}

bench() {
    local port="$1" prompts="$2" seed="$3" output="$4"
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" \
        -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$port" \
        --dataset-name random --random-input-len "$IN_LEN" \
        --random-output-len "$OUT_LEN" --num-prompts "$prompts" \
        --max-concurrency "$CONCURRENCY" --seed "$seed" --temperature 0 \
        --ignore-eos --percentile-metrics ttft,tpot,itl,e2el \
        --logprobs "$LOGPROBS" --disable-tqdm >"$output" 2>&1

    local successful failed input_tokens output_tokens
    successful=$(grep -E 'Successful requests:' "$output" |
        grep -oE '[0-9]+' | tail -1)
    failed=$(grep -E 'Failed requests:' "$output" |
        grep -oE '[0-9]+' | tail -1)
    input_tokens=$(grep -E 'Total input tokens:' "$output" |
        grep -oE '[0-9]+' | tail -1)
    output_tokens=$(grep -E 'Total generated tokens:' "$output" |
        grep -oE '[0-9]+' | tail -1)
    [ "${successful:-0}" -eq "$prompts" ]
    [ "${failed:-1}" -eq 0 ]
    [ "${input_tokens:-0}" -eq $((prompts * IN_LEN)) ]
    [ "${output_tokens:-0}" -eq $((prompts * OUT_LEN)) ]
}

snapshot_resources() {
    local pgid="$1" output="$2"
    local process_count thread_count rss_kib cpu_percent
    process_count=$(ps -eo pgid= |
        awk -v pgid="$pgid" '$1 == pgid {n++} END {print n+0}')
    thread_count=$(ps -eLo pgid= |
        awk -v pgid="$pgid" '$1 == pgid {n++} END {print n+0}')
    rss_kib=$(ps -eo pgid=,rss= |
        awk -v pgid="$pgid" '$1 == pgid {sum += $2} END {print sum+0}')
    cpu_percent=$(ps -eo pgid=,pcpu= |
        awk -v pgid="$pgid" '$1 == pgid {sum += $2} END {printf "%.2f", sum+0}')
    {
        printf 'process_count=%s\n' "$process_count"
        printf 'thread_count=%s\n' "$thread_count"
        printf 'rss_kib=%s\n' "$rss_kib"
        printf 'lifetime_cpu_percent=%s\n' "$cpu_percent"
        echo '--- processes ---'
        ps -eo pid=,ppid=,pgid=,rss=,pcpu=,comm= |
            awk -v pgid="$pgid" '$3 == pgid'
        echo '--- gpus ---'
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
            --format=csv,noheader,nounits
    } >"$output"
}

echo "protocol: optimized FT, api_threads=[$API_THREADS], output_shards=$OUTPUT_SHARDS_PER_FRONTEND, graphs, cache=off"
if [ "$(gpu_used)" -ge 400 ]; then
    echo "GPUs are already in use; refusing to run a contaminated benchmark" >&2
    exit 1
fi
for rep in $(seq "$REP_START" "$REPS"); do
    counts="$API_THREADS"
    if (( rep % 2 == 0 )); then
        counts=$(reverse_words $API_THREADS)
    fi

    for api_threads in $counts; do
        [[ "$api_threads" =~ ^[1-9][0-9]*$ ]]
        port=$((8400 + RANDOM % 250))
        server_log="$OUT/server_ft_api_threads${api_threads}_rep${rep}.log"
        echo ">>> rep=$rep api_threads=$api_threads port=$port $(date +%H:%M:%S)"
        launch "$api_threads" "$port" "$rep"
        pid="$CURRENT_PID"

        if ! wait_health "$port"; then
            tail -60 "$server_log"
            stop_server "$pid"
            CURRENT_PID=""
            exit 1
        fi
        grep -q 'enable_prefix_caching=False' "$server_log"
        [ "$(grep -c 'Graph capturing finished' "$server_log")" -eq 2 ]
        if [ "$api_threads" -gt 1 ]; then
            wait_log_line \
                "Started $api_threads FT API frontend threads" "$server_log"
        elif grep -q 'Started [0-9][0-9]* FT API frontend threads' "$server_log"; then
            echo "api_threads=1 unexpectedly entered the threaded launcher" >&2
            stop_server "$pid"
            CURRENT_PID=""
            exit 1
        fi

        bench "$port" "$WARMUP_PROMPTS" \
            "$((700000 + rep * 100))" \
            "$OUT/_warmup_ft_api_threads${api_threads}_graphs_c${CONCURRENCY}_rep${rep}.out"
        snapshot_resources "$pid" \
            "$OUT/resources_ft_api_threads${api_threads}_rep${rep}.txt"
        bench "$port" "$NUM_PROMPTS" \
            "$((100000 + rep * 100))" \
            "$OUT/ft_api_threads${api_threads}_graphs_c${CONCURRENCY}_rep${rep}.out"

        stop_server "$pid"
        CURRENT_PID=""
    done
done

"$VENV_PY" "$HERE/summarize_conc_sweep.py" "$OUT" >"$OUT/summary.csv"
"$VENV_PY" "$HERE/analyze_ft_api_thread_scaling.py" "$OUT"
(
    cd "$OUT"
    sha256sum ./*.out ./server_*.log ./resources_*.txt \
        protocol.env summary.csv aggregate.csv \
        paired_to_api_threads1.csv >checksums.sha256
)
echo "=== FT API THREAD SCALING DONE: $OUT ==="
