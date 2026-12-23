#!/usr/bin/env bash
#
# Screen matched one-frontend stock and FT topologies for IPC-sensitive
# user workloads. Stock uses DP=2 plus one API process; FT uses two in-process
# engines plus one API loop. Both use one inline OutputProcessor.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
CONFIGS="${CONFIGS:-stock1 ft1}"
WORKLOADS="${WORKLOADS:-stream_short nonstream_short nonstream_long nonstream_decode nonstream_lp50 nonstream_promptlp20}"
REPS="${REPS:-2}"
SHORT_PROMPTS="${SHORT_PROMPTS:-1200}"
DEFAULT_PROMPTS="${DEFAULT_PROMPTS:-600}"
LONG_PROMPTS="${LONG_PROMPTS:-128}"
MSGPACK_THRESHOLD="${MSGPACK_THRESHOLD:-256}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
OUT="${OUT:-$HERE/logs/ipc_workload_screen_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"

write_protocol() {
    printf 'experiment=ipc_workload_screen\n'
    printf 'schema=2\n'
    printf 'configs=%s\n' "$CONFIGS"
    printf 'workloads=%s\n' "$WORKLOADS"
    printf 'reps=%s\n' "$REPS"
    printf 'model=%s\n' "$MODEL"
    printf 'gpu_memory_utilization=%s\n' "$GPU_MEMORY_UTILIZATION"
    printf 'prefix_cache=off\n'
    printf 'graphs=full_decode_only\n'
    printf 'stock_data_parallel_size=2\n'
    printf 'stock_api_server_count=1\n'
    printf 'ft_inproc_engines=2\n'
    printf 'ft_api_threads=1\n'
    printf 'output_processors=one_inline_per_config\n'
    printf 'stock_tokenizer_threadlocal=off\n'
    printf 'ft_tokenizer_threadlocal=on\n'
    printf 'comparison_scope=optimized_ft_stack_vs_vanilla_stock\n'
    printf 'msgpack_zero_copy_threshold=%s\n' "$MSGPACK_THRESHOLD"
    printf 'short_prompts=%s\n' "$SHORT_PROMPTS"
    printf 'default_prompts=%s\n' "$DEFAULT_PROMPTS"
    printf 'long_prompts=%s\n' "$LONG_PROMPTS"
    printf 'measurement_seed_formula=100000+rep*1000+workload_index*10\n'
    printf 'warmup_seed_formula=700000+rep*1000+workload_index*10\n'
}

if [ -f "$OUT/protocol.env" ]; then
    diff -u "$OUT/protocol.env" <(write_protocol)
elif find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing non-empty directory without protocol.env: $OUT" >&2
    exit 1
else
    write_protocol >"$OUT/protocol.env"
fi

reverse_words() {
    local word reversed=""
    for word in "$@"; do reversed="$word $reversed"; done
    printf '%s\n' "$reversed"
}

rotate_words() {
    local offset="$1"
    shift
    local words=("$@") count="${#@}" index
    for ((index = 0; index < count; index++)); do
        printf '%s ' "${words[(index + offset) % count]}"
    done
    printf '\n'
}

wait_health() {
    local port="$1"
    for _ in $(seq 1 180); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && return 0
        sleep 2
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
    if [ "$CURRENT_PID" = "$pgid" ]; then CURRENT_PID=""; fi
    for _ in $(seq 1 60); do
        [ "$(gpu_used)" -lt 400 ] && return 0
        sleep 2
    done
    echo "GPU memory did not clear after stopping $pgid" >&2
    return 1
}

CURRENT_PID=""
trap 'if [[ "$CURRENT_PID" =~ ^[1-9][0-9]*$ ]]; then stop_server "$CURRENT_PID" || true; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

launch() {
    local config="$1" port="$2" rep="$3"
    local server_log="$OUT/server_${config}_rep${rep}.log"
    local topology_env=()
    local topology_args=()
    case "$config" in
        stock1)
            topology_args=(--data-parallel-size 2 --api-server-count 1)
            ;;
        ft1)
            topology_env=(
                VLLM_FT_INPROC=1
                VLLM_FT_INPROC_ENGINES=2
                VLLM_FT_PERDEVICE_CUDAGRAPH=1
                VLLM_FT_FRONTEND_SHARDS=0
                VLLM_FT_TOKENIZER_THREADLOCAL=1
            )
            ;;
        *)
            echo "Unknown config: $config" >&2
            return 1
            ;;
    esac

    setsid env -u VIRTUAL_ENV \
        -u VLLM_FT_INPROC -u VLLM_FT_INPROC_ENGINES \
        -u VLLM_FT_FRONTEND_SHARDS -u VLLM_FT_THREADED_OUTPUT \
        -u VLLM_FT_OUTPUT_THREADS -u VLLM_FT_OUTPUT_MIN_BATCH \
        -u VLLM_FT_BLOCKING_CUDA_EVENT -u VLLM_FT_FILLMASK_THRESHOLD \
        -u VLLM_FT_SERIALIZE_SHARDS -u VLLM_FT_TOKENIZER_THREADLOCAL \
        -u VLLM_FT_POST_IDLE_LINGER_US \
        -u VLLM_FT_PERDEVICE_CUDAGRAPH \
        -u VLLM_FT_PROFILE_FRONTEND_ONLY -u VLLM_FT_API_THREADS \
        PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        VLLM_MSGPACK_ZERO_COPY_THRESHOLD="$MSGPACK_THRESHOLD" \
        "${topology_env[@]}" \
        "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
        --port "$port" "${topology_args[@]}" \
        -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
        --max-model-len 2048 --max-logprobs 100 \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --no-enable-prefix-caching --no-enable-log-requests \
        --disable-log-stats --disable-uvicorn-access-log \
        >"$server_log" 2>&1 &
    CURRENT_PID=$!
    wait_process_group "$CURRENT_PID"
}

stream_bench() {
    local port="$1" input_len="$2" output_len="$3" logprobs="$4"
    local prompts="$5" concurrency="$6" seed="$7" output="$8"
    local logprob_args=()
    if [ "$logprobs" != "none" ]; then
        logprob_args=(--logprobs "$logprobs")
    fi
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" \
        -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$port" \
        --dataset-name random --random-input-len "$input_len" \
        --random-output-len "$output_len" --num-prompts "$prompts" \
        --max-concurrency "$concurrency" --seed "$seed" --temperature 0 \
        --ignore-eos --percentile-metrics ttft,tpot,itl,e2el \
        "${logprob_args[@]}" --disable-tqdm >"$output" 2>&1
    grep -q "Successful requests:[[:space:]]*$prompts" "$output"
    grep -q 'Failed requests:[[:space:]]*0' "$output"
    grep -q "Total input tokens:[[:space:]]*$((prompts * input_len))" "$output"
    grep -q "Total generated tokens:[[:space:]]*$((prompts * output_len))" "$output"
}

nonstream_bench() {
    local port="$1" input_len="$2" output_len="$3" logprobs="$4"
    local prompt_logprobs="$5" n="$6" prompts="$7" concurrency="$8"
    local seed="$9" output="${10}"
    local args=()
    if [ "$logprobs" != "none" ]; then
        args+=(--logprobs "$logprobs")
    fi
    if [ "$prompt_logprobs" != "none" ]; then
        args+=(--prompt-logprobs "$prompt_logprobs")
    fi
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" \
        "$HERE/nonstream_completion_bench.py" \
        --model "$MODEL" --port "$port" \
        --input-len "$input_len" --output-len "$output_len" \
        --num-prompts "$prompts" --concurrency "$concurrency" \
        --seed "$seed" --n "$n" "${args[@]}" >"$output" 2>&1
    grep -q "successful=$prompts failed=0" "$output"
}

snapshot_resources() {
    local pgid="$1" output="$2"
    {
        ps -eo pgid= | awk -v pgid="$pgid" \
            '$1 == pgid {n++} END {printf "process_count=%d\n", n+0}'
        ps -eLo pgid= | awk -v pgid="$pgid" \
            '$1 == pgid {n++} END {printf "thread_count=%d\n", n+0}'
        ps -eo pgid=,rss= | awk -v pgid="$pgid" \
            '$1 == pgid {sum += $2} END {printf "rss_kib=%d\n", sum+0}'
        echo '--- gpus ---'
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
            --format=csv,noheader,nounits
    } >"$output"
}

run_workload() {
    local config="$1" port="$2" rep="$3" index="$4" workload="$5"
    local mode input_len output_len logprobs prompt_logprobs n
    local prompts concurrency warmup_seed measure_seed stem
    case "$workload" in
        stream_short)
            mode=stream input_len=32 output_len=1 logprobs=none
            prompt_logprobs=none n=1 prompts="$SHORT_PROMPTS" concurrency=256
            ;;
        stream_in8)
            mode=stream input_len=8 output_len=1 logprobs=none
            prompt_logprobs=none n=1 prompts="$SHORT_PROMPTS" concurrency=256
            ;;
        stream_in128)
            mode=stream input_len=128 output_len=1 logprobs=none
            prompt_logprobs=none n=1 prompts="$SHORT_PROMPTS" concurrency=256
            ;;
        stream_out4)
            mode=stream input_len=32 output_len=4 logprobs=none
            prompt_logprobs=none n=1 prompts="$DEFAULT_PROMPTS" concurrency=256
            ;;
        stream_out16)
            mode=stream input_len=32 output_len=16 logprobs=none
            prompt_logprobs=none n=1 prompts="$DEFAULT_PROMPTS" concurrency=256
            ;;
        nonstream_short)
            mode=nonstream input_len=32 output_len=1 logprobs=none
            prompt_logprobs=none n=1 prompts="$SHORT_PROMPTS" concurrency=256
            ;;
        nonstream_long)
            mode=nonstream input_len=1536 output_len=1 logprobs=none
            prompt_logprobs=none n=1 prompts="$LONG_PROMPTS" concurrency=64
            ;;
        nonstream_decode)
            mode=nonstream input_len=32 output_len=32 logprobs=none
            prompt_logprobs=none n=1 prompts="$DEFAULT_PROMPTS" concurrency=256
            ;;
        nonstream_lp50)
            mode=nonstream input_len=128 output_len=16 logprobs=50
            prompt_logprobs=none n=1 prompts="$DEFAULT_PROMPTS" concurrency=128
            ;;
        nonstream_promptlp20)
            mode=nonstream input_len=512 output_len=1 logprobs=none
            prompt_logprobs=20 n=1 prompts="$LONG_PROMPTS" concurrency=64
            ;;
        *)
            echo "Unknown workload: $workload" >&2
            return 1
            ;;
    esac

    warmup_seed=$((700000 + rep * 1000 + index * 10))
    measure_seed=$((100000 + rep * 1000 + index * 10))
    stem="${config}_${workload}_${mode}_c${concurrency}_rep${rep}"
    echo "    workload=$workload warmup $(date +%H:%M:%S)"
    if [ "$mode" = stream ]; then
        stream_bench "$port" "$input_len" "$output_len" "$logprobs" \
            "$prompts" "$concurrency" "$warmup_seed" "$OUT/_warmup_${stem}.out"
    else
        nonstream_bench "$port" "$input_len" "$output_len" "$logprobs" \
            "$prompt_logprobs" "$n" "$prompts" "$concurrency" \
            "$warmup_seed" "$OUT/_warmup_${stem}.out"
    fi
    snapshot_resources "$CURRENT_PID" "$OUT/resources_${stem}.txt"
    echo "    workload=$workload measured $(date +%H:%M:%S)"
    if [ "$mode" = stream ]; then
        stream_bench "$port" "$input_len" "$output_len" "$logprobs" \
            "$prompts" "$concurrency" "$measure_seed" "$OUT/${stem}.out"
    else
        nonstream_bench "$port" "$input_len" "$output_len" "$logprobs" \
            "$prompt_logprobs" "$n" "$prompts" "$concurrency" \
            "$measure_seed" "$OUT/${stem}.out"
    fi
}

echo "protocol: matched stock1 vs ft1 IPC workload screen"
if [ "$(gpu_used)" -ge 400 ]; then
    echo "GPUs already in use" >&2
    exit 1
fi

read -ra workload_array <<<"$WORKLOADS"
for rep in $(seq 1 "$REPS"); do
    configs="$CONFIGS"
    if ((rep % 2 == 0)); then configs=$(reverse_words $CONFIGS); fi
    ordered_workloads=$(rotate_words "$(((rep - 1) % ${#workload_array[@]}))" \
        "${workload_array[@]}")
    for config in $configs; do
        port=$((8400 + RANDOM % 250))
        server_log="$OUT/server_${config}_rep${rep}.log"
        echo ">>> rep=$rep config=$config port=$port $(date +%H:%M:%S)"
        launch "$config" "$port" "$rep"
        if ! wait_health "$port"; then
            tail -80 "$server_log"
            stop_server "$CURRENT_PID"
            CURRENT_PID=""
            exit 1
        fi
        grep -q 'enable_prefix_caching=False' "$server_log"
        if [ "$config" = stock1 ]; then
            grep -q 'Graph capturing finished' "$server_log"
        else
            [ "$(grep -c 'Graph capturing finished' "$server_log")" -eq 2 ]
        fi

        index=0
        for workload in $ordered_workloads; do
            index=$((index + 1))
            run_workload "$config" "$port" "$rep" "$index" "$workload"
        done
        stop_server "$CURRENT_PID"
        CURRENT_PID=""
    done
done

"$VENV_PY" "$HERE/analyze_ipc_workload_screen.py" "$OUT"
(
    cd "$OUT"
    sha256sum ./*.out ./server_*.log ./resources_*.txt \
        protocol.env summary.csv aggregate.csv paired_ft_to_stock.csv \
        >checksums.sha256
)
echo "=== IPC WORKLOAD SCREEN DONE: $OUT ==="
