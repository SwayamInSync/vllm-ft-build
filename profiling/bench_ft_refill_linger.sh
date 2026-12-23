#!/usr/bin/env bash
#
# Measure a gated FT post-idle refill linger on vLLM bench's native random
# workload shape (1024 input tokens, 128 output tokens).
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
CONFIGS="${CONFIGS:-stock ft_base ft_linger500}"
LOGPROBS_VALUES="${LOGPROBS_VALUES:-20 50 100}"
REPS="${REPS:-1}"
REP_START="${REP_START:-1}"
CONCURRENCY="${CONCURRENCY:-native}"
NUM_PROMPTS="${NUM_PROMPTS:-1000}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-200}"
LINGER_US="${LINGER_US:-500}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-900}"
DEFAULT_INPUT_LEN=1024
DEFAULT_OUTPUT_LEN=128
OUT="${OUT:-$HERE/logs/ft_refill_linger_$(date +%Y%m%d_%H%M%S)}"
CANDIDATE_PATCH="$HERE/logs/ft_refill_linger_default_v1_20260804/rejected_candidate.patch"
mkdir -p "$OUT"

for value in "$REPS" "$REP_START" "$NUM_PROMPTS" \
    "$WARMUP_PROMPTS" "$LINGER_US" "$BENCH_TIMEOUT"; do
    [[ "$value" =~ ^[0-9]+$ ]]
done
[ "$REPS" -ge "$REP_START" ]
[ "$REP_START" -ge 1 ]
if [ "$CONCURRENCY" != native ]; then
    [[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]]
fi
[ "$NUM_PROMPTS" -ge 1 ]
[ "$WARMUP_PROMPTS" -ge 1 ]
[ "$LINGER_US" -le 10000 ]
if [ "$CONFIGS" != "stock ft_base ft_linger500" ]; then
    echo "CONFIGS must be: stock ft_base ft_linger500" >&2
    exit 1
fi
if [ "$LOGPROBS_VALUES" != "20 50 100" ]; then
    echo "LOGPROBS_VALUES must be: 20 50 100" >&2
    exit 1
fi
candidate_active() {
    "$VENV_PY" - <<'PY'
from vllm.v1.engine import async_inproc_client

raise SystemExit(
    0
    if hasattr(async_inproc_client, "_read_post_idle_linger_seconds")
    else 1
)
PY
}

if ! candidate_active
then
    echo "This archival harness requires the rejected candidate patch:" >&2
    echo "  $CANDIDATE_PATCH" >&2
    echo "The candidate did not improve the main workload and is not active." >&2
    exit 1
fi
CANDIDATE_SOURCE=$(
    "$VENV_PY" - <<'PY'
from pathlib import Path
from vllm.v1.engine import async_inproc_client

print(Path(async_inproc_client.__file__).resolve())
PY
)

source_digest() {
    sha256sum "$CANDIDATE_SOURCE" | awk '{print $1}'
}

write_protocol() {
    printf 'experiment=ft_post_idle_refill_linger\n'
    printf 'schema=1\n'
    printf 'configs=%s\n' "$CONFIGS"
    printf 'logprobs=%s\n' "$LOGPROBS_VALUES"
    printf 'reps=%s\n' "$REPS"
    printf 'rep_start=%s\n' "$REP_START"
    printf 'model=%s\n' "$MODEL"
    printf 'dataset=random\n'
    printf 'input_len=%s\n' "$DEFAULT_INPUT_LEN"
    printf 'output_len=%s\n' "$DEFAULT_OUTPUT_LEN"
    printf 'length_source=vllm_native_random_dataset_defaults\n'
    printf 'length_cli_overrides=none\n'
    printf 'max_concurrency=%s\n' "$CONCURRENCY"
    printf 'num_prompts=%s\n' "$NUM_PROMPTS"
    printf 'warmup_prompts_per_cell=%s\n' "$WARMUP_PROMPTS"
    printf 'request_rate=inf\n'
    printf 'temperature=0\n'
    printf 'ignore_eos=on\n'
    printf 'prefix_cache=off\n'
    printf 'graphs=full_decode_only\n'
    printf 'max_logprobs=100\n'
    printf 'stock_topology=dp2_api2_vanilla\n'
    printf 'stock_tokenizer_threadlocal=off\n'
    printf 'ft_topology=inproc2_api_threads2_shards2_per_frontend\n'
    printf 'ft_tokenizer_threadlocal=on\n'
    printf 'ft_linger_baseline_us=0\n'
    printf 'ft_linger_treatment_us=%s\n' "$LINGER_US"
    printf 'gpu_memory_utilization=%s\n' "$GPU_MEMORY_UTILIZATION"
    printf 'measurement_seed_formula=100000+rep*1000+logprobs\n'
    printf 'warmup_seed_formula=700000+rep*1000+logprobs\n'
    printf 'bench_timeout_seconds=%s\n' "$BENCH_TIMEOUT"
}

if [ -f "$OUT/protocol.env" ]; then
    diff -u "$OUT/protocol.env" <(write_protocol)
elif find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing non-empty directory without protocol.env: $OUT" >&2
    exit 1
else
    write_protocol >"$OUT/protocol.env"
fi
install -m 0644 "$CANDIDATE_PATCH" "$OUT/rejected_candidate.patch"
if [ ! -f "$OUT/rejected_candidate.patch" ]; then
    cp "$CANDIDATE_PATCH" "$OUT/rejected_candidate.patch"
elif ! cmp -s "$CANDIDATE_PATCH" "$OUT/rejected_candidate.patch"; then
    echo "Candidate patch mismatch in result directory: $OUT" >&2
    exit 1
fi

order_configs() {
    local rep="$1"
    case $(((rep - 1) % 6)) in
        0) printf 'stock ft_base ft_linger500\n' ;;
        1) printf 'ft_linger500 ft_base stock\n' ;;
        2) printf 'ft_base stock ft_linger500\n' ;;
        3) printf 'ft_linger500 stock ft_base\n' ;;
        4) printf 'stock ft_linger500 ft_base\n' ;;
        5) printf 'ft_base ft_linger500 stock\n' ;;
    esac
}

order_logprobs() {
    local rep="$1"
    case $(((rep - 1) % 6)) in
        0) printf '20 50 100\n' ;;
        1) printf '100 50 20\n' ;;
        2) printf '50 100 20\n' ;;
        3) printf '20 100 50\n' ;;
        4) printf '100 20 50\n' ;;
        5) printf '50 20 100\n' ;;
    esac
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
    if [ "$CURRENT_PID" = "$pgid" ]; then
        CURRENT_PID=""
    fi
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
    local linger=0
    case "$config" in
        stock)
            topology_args=(--data-parallel-size 2 --api-server-count 2)
            topology_env=(VLLM_FT_TOKENIZER_THREADLOCAL=0)
            ;;
        ft_base)
            topology_env=(
                VLLM_FT_INPROC=1
                VLLM_FT_INPROC_ENGINES=2
                VLLM_FT_PERDEVICE_CUDAGRAPH=1
                VLLM_FT_FRONTEND_SHARDS=2
                VLLM_FT_TOKENIZER_THREADLOCAL=1
                VLLM_FT_API_THREADS=2
                VLLM_FT_POST_IDLE_LINGER_US=0
            )
            ;;
        ft_linger500)
            linger="$LINGER_US"
            topology_env=(
                VLLM_FT_INPROC=1
                VLLM_FT_INPROC_ENGINES=2
                VLLM_FT_PERDEVICE_CUDAGRAPH=1
                VLLM_FT_FRONTEND_SHARDS=2
                VLLM_FT_TOKENIZER_THREADLOCAL=1
                VLLM_FT_API_THREADS=2
                VLLM_FT_POST_IDLE_LINGER_US="$LINGER_US"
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
        -u VLLM_FT_PERDEVICE_CUDAGRAPH -u VLLM_FT_API_THREADS \
        -u VLLM_FT_POST_IDLE_LINGER_US \
        -u VLLM_FT_PROFILE_FRONTEND_ONLY -u VLLM_FT_PROFILE_PROCESS_WIDE \
        PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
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
    printf 'config=%s linger_us=%s\n' "$config" "$linger"
}

bench() {
    local port="$1" prompts="$2" logprobs="$3" seed="$4" output="$5"
    local concurrency_args=()
    if [ "$CONCURRENCY" != native ]; then
        concurrency_args=(--max-concurrency "$CONCURRENCY")
    fi
    if ! timeout --signal=TERM --kill-after=30s "$BENCH_TIMEOUT" \
        env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" \
        -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$port" \
        --dataset-name random --num-prompts "$prompts" \
        "${concurrency_args[@]}" --seed "$seed" --temperature 0 \
        --ignore-eos --percentile-metrics ttft,tpot,itl,e2el \
        --logprobs "$logprobs" --disable-tqdm >"$output" 2>&1; then
        echo "Benchmark failed or timed out: $output" >&2
        return 1
    fi

    grep -q "Sampling input_len from \\[1024, 1024\\] and output_len from \\[128, 128\\]" \
        "$output"
    if [ "$CONCURRENCY" = native ]; then
        grep -q "Maximum request concurrency: None" "$output"
    else
        grep -q "Maximum request concurrency:[[:space:]]*$CONCURRENCY" "$output"
    fi
    grep -q "Successful requests:[[:space:]]*$prompts" "$output"
    grep -q 'Failed requests:[[:space:]]*0' "$output"
    grep -q "Total input tokens:[[:space:]]*$((prompts * DEFAULT_INPUT_LEN))" \
        "$output"
    grep -q "Total generated tokens:[[:space:]]*$((prompts * DEFAULT_OUTPUT_LEN))" \
        "$output"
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

validate_server_log() {
    local config="$1" rep="$2"
    local log="$OUT/server_${config}_rep${rep}.log"
    [ "$(grep -c 'CUDA graph pool memory:' "$log")" -eq 2 ]
    grep -q 'enable_prefix_caching=False' "$log"
    case "$config" in
        stock)
            grep -q 'Started 2 API server processes' "$log"
            ! grep -q 'FT post-idle input linger enabled' "$log"
            ;;
        ft_base)
            ! grep -q 'FT post-idle input linger enabled' "$log"
            validate_ft_owner_distribution "$log"
            ;;
        ft_linger500)
            grep -q "FT post-idle input linger enabled: $LINGER_US us" "$log"
            validate_ft_owner_distribution "$log"
            ;;
    esac
}

validate_ft_owner_distribution() {
    local log="$1"
    "$VENV_PY" - "$log" <<'PY'
import ast
import re
import sys
from pathlib import Path

matches = re.findall(
    r"FT frontend request distribution: (\{[^\n]+\})",
    Path(sys.argv[1]).read_text(),
)
assert matches
counts = ast.literal_eval(matches[-1])
assert set(counts) == {0, 1}
assert all(value > 0 for value in counts.values())
PY
}

config_complete() {
    local config="$1" rep="$2" logprobs
    [ -f "$OUT/server_${config}_rep${rep}.log" ] || return 1
    if [[ "$config" == ft_* ]]; then
        [ -f "$OUT/source_${config}_rep${rep}.sha256" ] || return 1
        [ "$(cat "$OUT/source_${config}_rep${rep}.sha256")" = \
            "$(source_digest)" ] || return 1
    fi
    for logprobs in $LOGPROBS_VALUES; do
        [ -f "$OUT/${config}_lp${logprobs}_rep${rep}.out" ] || return 1
        [ -f "$OUT/_warmup_${config}_lp${logprobs}_rep${rep}.out" ] || return 1
        [ -f "$OUT/resources_${config}_lp${logprobs}_rep${rep}.txt" ] || return 1
    done
    validate_server_log "$config" "$rep"
}

echo "protocol: default 1024->128, max_concurrency=$CONCURRENCY, lp=[$LOGPROBS_VALUES]"
if [ "$(gpu_used)" -ge 400 ]; then
    echo "GPUs are already in use; refusing a contaminated benchmark" >&2
    exit 1
fi

for rep in $(seq "$REP_START" "$REPS"); do
    configs=$(order_configs "$rep")
    ordered_logprobs=$(order_logprobs "$rep")
    for config in $configs; do
        if config_complete "$config" "$rep"; then
            echo ">>> rep=$rep config=$config already complete"
            continue
        fi
        ft_source_digest=""
        if [[ "$config" == ft_* ]]; then
            if ! candidate_active; then
                echo "Rejected candidate source disappeared before $config" >&2
                echo "Reapply: $CANDIDATE_PATCH" >&2
                exit 1
            fi
            ft_source_digest=$(source_digest)
        fi
        port=$((8400 + RANDOM % 250))
        echo ">>> rep=$rep config=$config port=$port $(date +%H:%M:%S)"
        launch "$config" "$port" "$rep"
        if ! wait_health "$port"; then
            tail -100 "$OUT/server_${config}_rep${rep}.log"
            stop_server "$CURRENT_PID"
            CURRENT_PID=""
            exit 1
        fi
        if [ "$config" = ft_linger500 ] &&
            ! grep -q "FT post-idle input linger enabled: $LINGER_US us" \
                "$OUT/server_${config}_rep${rep}.log"; then
            echo "FT linger was not loaded by the treatment server" >&2
            stop_server "$CURRENT_PID"
            CURRENT_PID=""
            exit 1
        fi
        if [[ "$config" == ft_* ]]; then
            if [ "$(source_digest)" != "$ft_source_digest" ]; then
                echo "Candidate source changed while $config started" >&2
                stop_server "$CURRENT_PID"
                CURRENT_PID=""
                exit 1
            fi
            printf '%s\n' "$ft_source_digest" \
                >"$OUT/source_${config}_rep${rep}.sha256"
        fi

        for logprobs in $ordered_logprobs; do
            stem="${config}_lp${logprobs}_rep${rep}"
            warmup_seed=$((700000 + rep * 1000 + logprobs))
            measure_seed=$((100000 + rep * 1000 + logprobs))
            echo "    lp=$logprobs warmup $(date +%H:%M:%S)"
            bench "$port" "$WARMUP_PROMPTS" "$logprobs" "$warmup_seed" \
                "$OUT/_warmup_${stem}.out"
            snapshot_resources "$CURRENT_PID" "$OUT/resources_${stem}.txt"
            echo "    lp=$logprobs measured $(date +%H:%M:%S)"
            bench "$port" "$NUM_PROMPTS" "$logprobs" "$measure_seed" \
                "$OUT/${stem}.out"
        done

        pid="$CURRENT_PID"
        stop_server "$pid"
        CURRENT_PID=""
        validate_server_log "$config" "$rep"
    done
done

"$VENV_PY" "$HERE/analyze_ft_refill_linger.py" "$OUT"
(
    cd "$OUT"
    extra_checksums=(rejected_candidate.patch)
    [ ! -f README.md ] || extra_checksums+=(README.md)
    sha256sum ./*.out ./server_*.log ./resources_*.txt \
        ./source_*.sha256 \
        protocol.env summary.csv aggregate.csv paired_comparisons.csv \
        tables.md "${extra_checksums[@]}" >checksums.sha256
)
echo "=== FT REFILL LINGER BENCHMARK DONE: $OUT ==="
