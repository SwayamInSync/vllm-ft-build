#!/usr/bin/env bash
#
# Sweep long decode lengths across matched stock and free-threaded frontend
# topologies. The two-engine pool and GPU assignment stay fixed throughout.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
MODEL_REVISION="${MODEL_REVISION:-a10cc1512eabd3dde888204e902eca88bddb4951}"
if [ -z "${MODEL_PATH:-}" ]; then
    if [ -d "$MODEL" ]; then
        MODEL_PATH="$MODEL"
    else
        MODEL_PATH="$HF_HOME/hub/models--${MODEL//\//--}/snapshots/$MODEL_REVISION"
    fi
fi
CONFIGS="${CONFIGS:-stock_api1 stock_api2 ft1_inline ft2_inline ft1_shard2 ft2_shard2}"
INPUT_LENGTHS="${INPUT_LENGTHS:-8 32 128}"
OUTPUT_LENGTHS="${OUTPUT_LENGTHS:-128 256 512 1024}"
REPS="${REPS:-4}"
REP_START="${REP_START:-1}"
CONCURRENCY="${CONCURRENCY:-256}"
NUM_PROMPTS="${NUM_PROMPTS:-256}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-256}"
WARMUP_INPUT_LEN="${WARMUP_INPUT_LEN:-32}"
WARMUP_OUTPUT_LEN="${WARMUP_OUTPUT_LEN:-128}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
WARMUP_TIMEOUT_S="${WARMUP_TIMEOUT_S:-900}"
CELL_TIMEOUT_S="${CELL_TIMEOUT_S:-1800}"
OVERWRITE_EXISTING="${OVERWRITE_EXISTING:-0}"
OUT="${OUT:-$HERE/logs/decode_length_sweep_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"

for value in "$REPS" "$REP_START" "$CONCURRENCY" "$NUM_PROMPTS" \
    "$WARMUP_PROMPTS" "$WARMUP_INPUT_LEN" "$WARMUP_OUTPUT_LEN" \
    "$MAX_MODEL_LEN" "$WARMUP_TIMEOUT_S" "$CELL_TIMEOUT_S"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] ||
        { echo "Expected a positive integer, got: $value" >&2; exit 1; }
done
[[ "$OVERWRITE_EXISTING" =~ ^[01]$ ]] ||
    { echo "OVERWRITE_EXISTING must be 0 or 1" >&2; exit 1; }
if [ ! -d "$MODEL_PATH" ]; then
    echo "Pinned model snapshot is missing: $MODEL_PATH" >&2
    exit 1
fi
if [ "$REP_START" -gt "$REPS" ]; then
    echo "REP_START cannot exceed REPS" >&2
    exit 1
fi

read -ra config_array <<<"$CONFIGS"
read -ra input_array <<<"$INPUT_LENGTHS"
read -ra output_array <<<"$OUTPUT_LENGTHS"
if [ "${#config_array[@]}" -eq 0 ] || [ "${#input_array[@]}" -eq 0 ] ||
    [ "${#output_array[@]}" -eq 0 ]; then
    echo "CONFIGS, INPUT_LENGTHS, and OUTPUT_LENGTHS must be non-empty" >&2
    exit 1
fi

for config in "${config_array[@]}"; do
    case "$config" in
        stock_api1|stock_api2|ft1_inline|ft2_inline|ft1_shard2|ft2_shard2) ;;
        *)
            echo "Unknown config: $config" >&2
            exit 1
            ;;
    esac
done
for input_len in "${input_array[@]}"; do
    [[ "$input_len" =~ ^[1-9][0-9]*$ ]] ||
        { echo "Invalid input length: $input_len" >&2; exit 1; }
done
for output_len in "${output_array[@]}"; do
    [[ "$output_len" =~ ^[1-9][0-9]*$ ]] ||
        { echo "Invalid output length: $output_len" >&2; exit 1; }
    for input_len in "${input_array[@]}"; do
        if [ $((input_len + output_len)) -gt "$MAX_MODEL_LEN" ]; then
            echo "input_len=$input_len + output_len=$output_len exceeds MAX_MODEL_LEN" >&2
            exit 1
        fi
    done
done

compute_vllm_tree_sha256() {
    cd "$ROOT/third_party/vllm"
    find vllm -type f \
        ! -path '*/__pycache__/*' ! -name '*.pyc' -print0 |
        sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
}

compute_analyzer_bundle_sha256() {
    sha256sum \
        "$HERE/analyze_decode_length_sweep.py" \
        "$HERE/analyze_api_scaling.py" |
        sha256sum | awk '{print $1}'
}

assert_vllm_tree_unchanged() {
    local current
    current="$(compute_vllm_tree_sha256)"
    if [ "$current" != "$VLLM_TREE_SHA256" ]; then
        echo "The vLLM source/build tree changed during the benchmark" >&2
        return 1
    fi
}

VLLM_GIT_COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
VLLM_TREE_SHA256="$(compute_vllm_tree_sha256)"
HARNESS_SHA256="$(sha256sum "$0" | awk '{print $1}')"
ANALYZER_BUNDLE_SHA256="$(compute_analyzer_bundle_sha256)"
PYTHON_SHA256="$(sha256sum "$(readlink -f "$VENV_PY")" | awk '{print $1}')"
MODEL_TREE_SHA256="$(
    find -L "$MODEL_PATH" -maxdepth 1 -type f -print0 |
        sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
)"

write_protocol() {
    printf 'experiment=decode_length_sweep\n'
    printf 'schema=1\n'
    printf 'configs=%s\n' "$CONFIGS"
    printf 'input_lengths=%s\n' "$INPUT_LENGTHS"
    printf 'output_lengths=%s\n' "$OUTPUT_LENGTHS"
    printf 'reps=%s\n' "$REPS"
    printf 'mode=graphs\n'
    printf 'concurrency=%s\n' "$CONCURRENCY"
    printf 'num_prompts=%s\n' "$NUM_PROMPTS"
    printf 'warmup_prompts=%s\n' "$WARMUP_PROMPTS"
    printf 'warmup_input_len=%s\n' "$WARMUP_INPUT_LEN"
    printf 'warmup_output_len=%s\n' "$WARMUP_OUTPUT_LEN"
    printf 'model=%s\n' "$MODEL"
    printf 'model_revision=%s\n' "$MODEL_REVISION"
    printf 'model_path=%s\n' "$MODEL_PATH"
    printf 'model_tree_sha256=%s\n' "$MODEL_TREE_SHA256"
    printf 'max_model_len=%s\n' "$MAX_MODEL_LEN"
    printf 'gpu_memory_utilization=%s\n' "$GPU_MEMORY_UTILIZATION"
    printf 'hf_hub_offline=%s\n' "$HF_HUB_OFFLINE"
    printf 'prefix_cache=off\n'
    printf 'access_logs=off\n'
    printf 'logprobs=off\n'
    printf 'graphs=full_decode_only\n'
    printf 'stock_data_parallel_size=2\n'
    printf 'stock_tokenizer_threadlocal=off\n'
    printf 'ft_inproc_engines=2\n'
    printf 'ft_tokenizer_threadlocal=on\n'
    printf 'comparison_scope=optimized_ft_stack_vs_stock\n'
    printf 'inline_output=one_inline_processor_per_frontend\n'
    printf 'shard2_output=two_output_shards_per_frontend\n'
    printf 'server_reuse=one_per_config_and_rep\n'
    printf 'workload_order=forward_reverse_halfrotate_reversehalfrotate\n'
    printf 'config_order=forward_reverse_halfrotate_reversehalfrotate\n'
    printf 'measurement_seed_formula=1000000+rep*100000+input_len*1000+output_len\n'
    printf 'warmup_seed_formula=700000+rep*100\n'
    printf 'warmup_timeout_s=%s\n' "$WARMUP_TIMEOUT_S"
    printf 'cell_timeout_s=%s\n' "$CELL_TIMEOUT_S"
    printf 'repository_commit=%s\n' "$VLLM_GIT_COMMIT"
    printf 'vllm_tree_sha256=%s\n' "$VLLM_TREE_SHA256"
    printf 'harness_sha256=%s\n' "$HARNESS_SHA256"
    printf 'analyzer_bundle_sha256=%s\n' "$ANALYZER_BUNDLE_SHA256"
    printf 'python_sha256=%s\n' "$PYTHON_SHA256"
}

if [ -f "$OUT/protocol.env" ]; then
    if ! diff -u "$OUT/protocol.env" <(write_protocol); then
        echo "Refusing to mix incompatible runs in $OUT" >&2
        exit 1
    fi
elif find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing non-empty directory without protocol.env: $OUT" >&2
    exit 1
else
    write_protocol >"$OUT/protocol.env"
fi

balanced_order() {
    local rep="$1"
    shift
    local words=("$@") ordered=()
    local count="${#words[@]}" phase index offset
    phase=$(((rep - 1) % 4))
    offset=$((count / 2))
    case "$phase" in
        0) ordered=("${words[@]}") ;;
        1)
            for ((index = count - 1; index >= 0; index--)); do
                ordered+=("${words[index]}")
            done
            ;;
        2)
            for ((index = 0; index < count; index++)); do
                ordered+=("${words[(index + offset) % count]}")
            done
            ;;
        3)
            for ((index = count - 1; index >= 0; index--)); do
                ordered+=("${words[(index + offset) % count]}")
            done
            ;;
    esac
    printf '%s\n' "${ordered[*]}"
}

wait_health() {
    local port="$1"
    for _ in $(seq 1 180); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && return 0
        sleep 2
    done
    return 1
}

wait_log() {
    local file="$1" pattern="$2" pgid="$3"
    for _ in $(seq 1 180); do
        grep -q "$pattern" "$file" 2>/dev/null && return 0
        process_group_alive "$pgid" || return 1
        sleep 2
    done
    return 1
}

wait_log_count() {
    local file="$1" pattern="$2" expected="$3" pgid="$4"
    local actual
    for _ in $(seq 1 1800); do
        actual="$(grep -c "$pattern" "$file" 2>/dev/null || true)"
        [ "$actual" -ge "$expected" ] && return 0
        process_group_alive "$pgid" || return 1
        sleep 0.2
    done
    return 1
}

thread_name_count() {
    local pid="$1" name="$2"
    local file count=0
    for file in "/proc/$pid"/task/*/comm; do
        [ -r "$file" ] || continue
        [ "$(cat "$file")" = "$name" ] && count=$((count + 1))
    done
    printf '%d\n' "$count"
}

assert_output_threads() {
    local config="$1" pid="$2" expected=0 actual
    case "$config" in
        ft1_shard2) expected=2 ;;
        ft2_shard2) expected=4 ;;
    esac
    actual="$(thread_name_count "$pid" ft-frontend-sha)"
    if [ "$actual" -ne "$expected" ]; then
        echo "$config: expected $expected output-shard threads, found $actual" >&2
        return 1
    fi
}

assert_ft2_participation() {
    local server_log="$1"
    if ! grep -q 'FT frontend request distribution:.*0: [1-9][0-9]*' \
        "$server_log" ||
        ! grep -q 'FT frontend request distribution:.*1: [1-9][0-9]*' \
            "$server_log"; then
        echo "Both FT frontend loops did not serve requests: $server_log" >&2
        return 1
    fi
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
    local config="$1" port="$2" rep="$3"
    local server_log="$OUT/server_${config}_rep${rep}.log"
    local topology_env=() topology_args=()
    assert_vllm_tree_unchanged
    case "$config" in
        stock_api1)
            topology_args=(--data-parallel-size 2 --api-server-count 1)
            ;;
        stock_api2)
            topology_args=(--data-parallel-size 2 --api-server-count 2)
            ;;
        ft1_inline)
            topology_env=(
                VLLM_FT_INPROC=1
                VLLM_FT_INPROC_ENGINES=2
                VLLM_FT_PERDEVICE_CUDAGRAPH=1
                VLLM_FT_FRONTEND_SHARDS=0
                VLLM_FT_TOKENIZER_THREADLOCAL=1
                VLLM_FT_API_THREADS=1
            )
            ;;
        ft2_inline)
            topology_env=(
                VLLM_FT_INPROC=1
                VLLM_FT_INPROC_ENGINES=2
                VLLM_FT_PERDEVICE_CUDAGRAPH=1
                VLLM_FT_FRONTEND_SHARDS=0
                VLLM_FT_TOKENIZER_THREADLOCAL=1
                VLLM_FT_API_THREADS=2
            )
            ;;
        ft1_shard2)
            topology_env=(
                VLLM_FT_INPROC=1
                VLLM_FT_INPROC_ENGINES=2
                VLLM_FT_PERDEVICE_CUDAGRAPH=1
                VLLM_FT_FRONTEND_SHARDS=2
                VLLM_FT_TOKENIZER_THREADLOCAL=1
                VLLM_FT_API_THREADS=1
            )
            ;;
        ft2_shard2)
            topology_env=(
                VLLM_FT_INPROC=1
                VLLM_FT_INPROC_ENGINES=2
                VLLM_FT_PERDEVICE_CUDAGRAPH=1
                VLLM_FT_FRONTEND_SHARDS=2
                VLLM_FT_TOKENIZER_THREADLOCAL=1
                VLLM_FT_API_THREADS=2
            )
            ;;
    esac

    SIGNAL_STATUS=0
    LAUNCHING=1
    CURRENT_PID=""
    setsid env -u VIRTUAL_ENV \
        -u VLLM_FT_INPROC -u VLLM_FT_INPROC_ENGINES \
        -u VLLM_FT_FRONTEND_SHARDS -u VLLM_FT_THREADED_OUTPUT \
        -u VLLM_FT_OUTPUT_THREADS -u VLLM_FT_OUTPUT_MIN_BATCH \
        -u VLLM_FT_BLOCKING_CUDA_EVENT -u VLLM_FT_FILLMASK_THRESHOLD \
        -u VLLM_FT_SERIALIZE_SHARDS -u VLLM_FT_TOKENIZER_THREADLOCAL \
        -u VLLM_FT_POST_IDLE_LINGER_US \
        -u VLLM_FT_PERDEVICE_CUDAGRAPH -u VLLM_FT_PROFILE_FRONTEND_ONLY \
        -u VLLM_FT_API_THREADS \
        PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        "${topology_env[@]}" \
        "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
        --port "$port" "${topology_args[@]}" \
        --served-model-name "$MODEL" \
        -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
        --max-model-len "$MAX_MODEL_LEN" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --no-enable-prefix-caching --no-enable-log-requests \
        --disable-log-stats --disable-uvicorn-access-log \
        >"$server_log" 2>&1 &
    CURRENT_PID=$!
    if ! wait_process_group "$CURRENT_PID"; then
        LAUNCHING=0
        if [ "$SIGNAL_STATUS" -ne 0 ]; then
            terminate_for_signal "$SIGNAL_STATUS"
        fi
        echo "Server failed before process group $CURRENT_PID" >&2
        return 1
    fi
    LAUNCHING=0
    if [ "$SIGNAL_STATUS" -ne 0 ]; then
        terminate_for_signal "$SIGNAL_STATUS"
    fi
}

metric_value() {
    local label="$1" file="$2"
    awk -F: -v label="$label" '
        $1 == label {
            value = $2
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", value)
            print value
            found = 1
            exit
        }
        END {if (!found) exit 1}
    ' "$file"
}

validate_result_counts() {
    local output="$1" prompts="$2" input_len="$3" output_len="$4"
    local successful failed total_input total_output
    if ! successful="$(metric_value 'Successful requests' "$output")" ||
        ! failed="$(metric_value 'Failed requests' "$output")" ||
        ! total_input="$(metric_value 'Total input tokens' "$output")" ||
        ! total_output="$(metric_value 'Total generated tokens' "$output")"; then
        echo "Benchmark result is missing exact-count metrics: $output" >&2
        return 1
    fi
    if [ "$successful" -ne "$prompts" ] || [ "$failed" -ne 0 ] ||
        [ "$total_input" -ne $((prompts * input_len)) ] ||
        [ "$total_output" -ne $((prompts * output_len)) ]; then
        echo "Benchmark result failed exact-count validation: $output" >&2
        return 1
    fi
}

bench() {
    local port="$1" input_len="$2" output_len="$3" prompts="$4"
    local seed="$5" output="$6" timeout_s="$7"
    local temporary="${output}.tmp.$$" status
    if [ -e "$output" ] && [ "$OVERWRITE_EXISTING" != "1" ]; then
        echo "Refusing to overwrite existing result: $output" >&2
        return 1
    fi
    rm -f "$temporary"
    if timeout --signal=TERM --kill-after=30s "$timeout_s" \
        env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" \
        -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL_PATH" --port "$port" \
        --served-model-name "$MODEL" --tokenizer "$MODEL_PATH" \
        --dataset-name random --random-input-len "$input_len" \
        --random-output-len "$output_len" --num-prompts "$prompts" \
        --max-concurrency "$CONCURRENCY" --seed "$seed" --temperature 0 \
        --ignore-eos --percentile-metrics ttft,tpot,itl,e2el \
        --disable-tqdm >"$temporary" 2>&1; then
        status=0
    else
        status=$?
    fi
    if [ "$status" -ne 0 ]; then
        echo "Benchmark failed or timed out after ${timeout_s}s: $output" >&2
        rm -f "$temporary"
        return "$status"
    fi

    if ! validate_result_counts \
        "$temporary" "$prompts" "$input_len" "$output_len"; then
        rm -f "$temporary"
        return 1
    fi
    mv -f "$temporary" "$output"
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
        ps -eo pgid=,pcpu= | awk -v pgid="$pgid" \
            '$1 == pgid {sum += $2} END {printf "lifetime_cpu_percent=%.2f\n", sum+0}'
        echo '--- processes ---'
        ps -eo pid=,ppid=,pgid=,rss=,pcpu=,comm= |
            awk -v pgid="$pgid" '$3 == pgid'
        echo '--- gpus ---'
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
            --format=csv,noheader,nounits
    } >"$output"
}

workload_array=()
for input_len in "${input_array[@]}"; do
    for output_len in "${output_array[@]}"; do
        workload_array+=("${input_len}:${output_len}")
    done
done

validate_skipped_repetitions() {
    [ "$REP_START" -le 1 ] && return 0
    local rep config workload input_len output_len candidate
    for rep in $(seq 1 $((REP_START - 1))); do
        for config in "${config_array[@]}"; do
            for candidate in \
                "$OUT/server_${config}_rep${rep}.log" \
                "$OUT/resources_${config}_rep${rep}.txt"; do
                if [ ! -s "$candidate" ]; then
                    echo "Resume is missing a prior artifact: $candidate" >&2
                    return 1
                fi
            done
            case "$config" in
                ft2_inline|ft2_shard2)
                    if ! assert_ft2_participation \
                        "$OUT/server_${config}_rep${rep}.log"; then
                        echo "Resume has an invalid prior FT2 run: $config rep=$rep" >&2
                        return 1
                    fi
                    ;;
            esac
            candidate="$OUT/_warmup_${config}_in${WARMUP_INPUT_LEN}_out${WARMUP_OUTPUT_LEN}_graphs_c${CONCURRENCY}_rep${rep}.out"
            if [ ! -s "$candidate" ] ||
                ! validate_result_counts "$candidate" "$WARMUP_PROMPTS" \
                    "$WARMUP_INPUT_LEN" "$WARMUP_OUTPUT_LEN"; then
                echo "Resume has an invalid prior warmup: $candidate" >&2
                return 1
            fi
            for workload in "${workload_array[@]}"; do
                IFS=: read -r input_len output_len <<<"$workload"
                candidate="$OUT/${config}_in${input_len}_out${output_len}_graphs_c${CONCURRENCY}_rep${rep}.out"
                if [ ! -s "$candidate" ] ||
                    ! validate_result_counts "$candidate" "$NUM_PROMPTS" \
                        "$input_len" "$output_len"; then
                    echo "Resume has an invalid prior cell: $candidate" >&2
                    return 1
                fi
            done
        done
    done
}

preflight_outputs() {
    [ "$OVERWRITE_EXISTING" = "1" ] && return 0
    local rep config workload input_len output_len candidate
    for rep in $(seq "$REP_START" "$REPS"); do
        for config in "${config_array[@]}"; do
            for candidate in \
                "$OUT/server_${config}_rep${rep}.log" \
                "$OUT/resources_${config}_rep${rep}.txt" \
                "$OUT/_warmup_${config}_in${WARMUP_INPUT_LEN}_out${WARMUP_OUTPUT_LEN}_graphs_c${CONCURRENCY}_rep${rep}.out"; do
                if [ -e "$candidate" ]; then
                    echo "Refusing to overwrite existing artifact: $candidate" >&2
                    echo "Set OVERWRITE_EXISTING=1 to replace it." >&2
                    return 1
                fi
            done
            for workload in "${workload_array[@]}"; do
                IFS=: read -r input_len output_len <<<"$workload"
                candidate="$OUT/${config}_in${input_len}_out${output_len}_graphs_c${CONCURRENCY}_rep${rep}.out"
                if [ -e "$candidate" ]; then
                    echo "Refusing to overwrite existing artifact: $candidate" >&2
                    echo "Set OVERWRITE_EXISTING=1 to replace it." >&2
                    return 1
                fi
            done
        done
    done
}

validate_skipped_repetitions
preflight_outputs

echo "protocol: decode lengths=[$OUTPUT_LENGTHS], input lengths=[$INPUT_LENGTHS]"
if [ "$(gpu_used)" -ge 400 ]; then
    echo "GPUs already in use" >&2
    exit 1
fi

for rep in $(seq "$REP_START" "$REPS"); do
    read -ra ordered_configs <<<"$(balanced_order "$rep" "${config_array[@]}")"
    read -ra ordered_workloads <<<"$(balanced_order "$rep" "${workload_array[@]}")"
    for config in "${ordered_configs[@]}"; do
        port=$((8400 + RANDOM % 250))
        server_log="$OUT/server_${config}_rep${rep}.log"
        echo ">>> rep=$rep config=$config port=$port $(date +%H:%M:%S)"
        launch "$config" "$port" "$rep"
        pid="$CURRENT_PID"

        case "$config" in
            stock_api2)
                if ! wait_log "$server_log" \
                    'Started 2 API server processes' "$pid"; then
                    tail -80 "$server_log"
                    exit 1
                fi
                ;;
            ft2_inline|ft2_shard2)
                if ! wait_log "$server_log" \
                    'Started 2 FT API frontend threads' "$pid"; then
                    tail -80 "$server_log"
                    exit 1
                fi
                ;;
        esac
        if ! wait_health "$port"; then
            tail -80 "$server_log"
            exit 1
        fi
        expected_frontends=1
        case "$config" in
            stock_api2|ft2_inline|ft2_shard2) expected_frontends=2 ;;
        esac
        if ! wait_log_count "$server_log" 'Application startup complete' \
            "$expected_frontends" "$pid"; then
            echo "Not all frontends became ready: $config rep=$rep" >&2
            tail -80 "$server_log"
            exit 1
        fi
        assert_output_threads "$config" "$pid"
        grep -q 'enable_prefix_caching=False' "$server_log"
        if [[ "$config" == ft* ]]; then
            [ "$(grep -c 'Graph capturing finished' "$server_log")" -eq 2 ]
        else
            grep -q 'Graph capturing finished' "$server_log"
        fi

        echo "    warmup ${WARMUP_INPUT_LEN}->${WARMUP_OUTPUT_LEN} $(date +%H:%M:%S)"
        bench "$port" "$WARMUP_INPUT_LEN" "$WARMUP_OUTPUT_LEN" \
            "$WARMUP_PROMPTS" "$((700000 + rep * 100))" \
            "$OUT/_warmup_${config}_in${WARMUP_INPUT_LEN}_out${WARMUP_OUTPUT_LEN}_graphs_c${CONCURRENCY}_rep${rep}.out" \
            "$WARMUP_TIMEOUT_S"
        snapshot_resources "$pid" "$OUT/resources_${config}_rep${rep}.txt"

        for workload in "${ordered_workloads[@]}"; do
            IFS=: read -r input_len output_len <<<"$workload"
            echo "    measured ${input_len}->${output_len} $(date +%H:%M:%S)"
            seed=$((1000000 + rep * 100000 + input_len * 1000 + output_len))
            bench "$port" "$input_len" "$output_len" "$NUM_PROMPTS" "$seed" \
                "$OUT/${config}_in${input_len}_out${output_len}_graphs_c${CONCURRENCY}_rep${rep}.out" \
                "$CELL_TIMEOUT_S"
        done

        stop_server "$pid"
        CURRENT_PID=""
        case "$config" in
            ft2_inline|ft2_shard2) assert_ft2_participation "$server_log" ;;
        esac
    done
done

assert_vllm_tree_unchanged
if [ "$(compute_analyzer_bundle_sha256)" != "$ANALYZER_BUNDLE_SHA256" ]; then
    echo "Analyzer code changed during the benchmark; refusing mixed analysis" >&2
    exit 1
fi
"$VENV_PY" "$HERE/analyze_decode_length_sweep.py" "$OUT"
(
    cd "$OUT"
    sha256sum ./*.out ./server_*.log ./resources_*.txt \
        protocol.env summary.csv aggregate.csv paired_comparisons.csv \
        tables.md >checksums.sha256
    sha256sum --check checksums.sha256 --quiet
)
echo "=== DECODE LENGTH SWEEP DONE: $OUT ==="
