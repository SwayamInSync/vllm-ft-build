#!/usr/bin/env bash
#
# Paired FT baseline/candidate benchmark for coordination routing and bounded
# engine input draining. PHASE=short screens 8->1; PHASE=default runs the
# 1024->128 LP20/50/100 product workload.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VENV_PY="${VENV_PY:-$ROOT/.venv/bin/python}"
HF_HOME="${HF_HOME:-$ROOT/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
PHASE="${PHASE:-short}"
REP_START="${REP_START:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-1200}"
FRONTEND_BACKLOG_WEIGHT="${FRONTEND_BACKLOG_WEIGHT:-1}"
COORD_DRAIN_MAX="${COORD_DRAIN_MAX:-32}"

case "$PHASE" in
    short)
        CONFIGS="${CONFIGS:-ft_base ft_route ft_drain8 ft_drain32 ft_drain128}"
        LOGPROBS_VALUES="${LOGPROBS_VALUES:-0}"
        REPS="${REPS:-1}"
        INPUT_LEN="${INPUT_LEN:-8}"
        OUTPUT_LEN="${OUTPUT_LEN:-1}"
        CONCURRENCY="${CONCURRENCY:-1024}"
        NUM_PROMPTS="${NUM_PROMPTS:-6000}"
        WARMUP_PROMPTS="${WARMUP_PROMPTS:-3000}"
        ;;
    default)
        CONFIGS="${CONFIGS:-ft_base ft_coord}"
        LOGPROBS_VALUES="${LOGPROBS_VALUES:-20 50 100}"
        REPS="${REPS:-3}"
        INPUT_LEN="${INPUT_LEN:-1024}"
        OUTPUT_LEN="${OUTPUT_LEN:-128}"
        CONCURRENCY="${CONCURRENCY:-256}"
        NUM_PROMPTS="${NUM_PROMPTS:-1000}"
        WARMUP_PROMPTS="${WARMUP_PROMPTS:-200}"
        ;;
    *)
        echo "PHASE must be short or default" >&2
        exit 2
        ;;
esac

OUT="${OUT:-$HERE/logs/ft_coordination_${PHASE}_$(date +%Y%m%d_%H%M%S)}"
SOURCE_FILES=(
    "$ROOT/third_party/vllm/vllm/v1/engine/async_inproc_client.py"
    "$ROOT/third_party/vllm/vllm/v1/engine/ft_sharded_frontend.py"
)

for value in "$REP_START" "$REPS" "$INPUT_LEN" "$OUTPUT_LEN" \
    "$CONCURRENCY" "$NUM_PROMPTS" "$WARMUP_PROMPTS" "$COORD_DRAIN_MAX" \
    "$BENCH_TIMEOUT"; do
    [[ "$value" =~ ^[0-9]+$ ]]
done
[ "$REP_START" -ge 1 ]
[ "$REPS" -ge "$REP_START" ]
[ "$INPUT_LEN" -ge 1 ]
[ "$OUTPUT_LEN" -ge 1 ]
[ "$CONCURRENCY" -ge 1 ]
[ "$NUM_PROMPTS" -ge 1 ]
[ "$WARMUP_PROMPTS" -ge 1 ]

config_controls() {
    case "$1" in
        ft_base) printf '0 0\n' ;;
        ft_route) printf '1 0\n' ;;
        ft_coord) printf '1 %s\n' "$COORD_DRAIN_MAX" ;;
        ft_cap[0-9]*)
            local cap="${1#ft_cap}"
            [[ "$cap" =~ ^[0-9]+$ ]]
            printf '0 %s\n' "$cap"
            ;;
        ft_drain[0-9]*)
            local drain="${1#ft_drain}"
            [[ "$drain" =~ ^[0-9]+$ ]]
            printf '1 %s\n' "$drain"
            ;;
        *)
            echo "Unknown configuration: $1" >&2
            return 2
            ;;
    esac
}

for config in $CONFIGS; do
    config_controls "$config" >/dev/null
done
[[ " $CONFIGS " == *" ft_base "* ]]

source_digest() {
    sha256sum "${SOURCE_FILES[@]}" | sha256sum | awk '{print $1}'
}

write_protocol() {
    printf 'experiment=ft_coordination\n'
    printf 'schema=1\n'
    printf 'phase=%s\n' "$PHASE"
    printf 'configs=%s\n' "$CONFIGS"
    printf 'baseline=ft_base\n'
    printf 'logprobs=%s\n' "$LOGPROBS_VALUES"
    printf 'reps=%s\n' "$REPS"
    printf 'rep_start=%s\n' "$REP_START"
    printf 'model=%s\n' "$MODEL"
    printf 'dataset=random\n'
    printf 'input_len=%s\n' "$INPUT_LEN"
    printf 'output_len=%s\n' "$OUTPUT_LEN"
    printf 'concurrency=%s\n' "$CONCURRENCY"
    printf 'num_prompts=%s\n' "$NUM_PROMPTS"
    printf 'warmup_prompts_per_cell=%s\n' "$WARMUP_PROMPTS"
    printf 'request_rate=inf\n'
    printf 'temperature=0\n'
    printf 'ignore_eos=on\n'
    printf 'prefix_cache=off\n'
    printf 'graphs=full_decode_only\n'
    printf 'max_logprobs=100\n'
    printf 'topology=inproc2_api_threads2_shards2_per_frontend\n'
    printf 'tokenizer_threadlocal=on\n'
    printf 'frontend_backlog_weight=%s\n' "$FRONTEND_BACKLOG_WEIGHT"
    printf 'coord_drain_max=%s\n' "$COORD_DRAIN_MAX"
    printf 'gpu_memory_utilization=%s\n' "$GPU_MEMORY_UTILIZATION"
    printf 'measurement_seed_formula=100000+rep*1000+logprobs\n'
    printf 'warmup_seed_formula=700000+rep*1000+logprobs\n'
    printf 'bench_timeout_seconds=%s\n' "$BENCH_TIMEOUT"
}

if [ -f "$OUT/protocol.env" ]; then
    diff -u "$OUT/protocol.env" <(write_protocol)
elif [ -e "$OUT" ] &&
    find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "Refusing non-empty directory without protocol.env: $OUT" >&2
    exit 1
else
    mkdir -p "$OUT"
    write_protocol >"$OUT/protocol.env"
fi

initial_source_digest=$(source_digest)
if [ -f "$OUT/source.sha256" ]; then
    [ "$(cat "$OUT/source.sha256")" = "$initial_source_digest" ]
else
    printf '%s\n' "$initial_source_digest" >"$OUT/source.sha256"
fi

for config in $CONFIGS; do
    read -r routing drain < <(config_controls "$config")
    {
        printf 'config=%s\n' "$config"
        printf 'coord_routing=%s\n' "$routing"
        printf 'input_drain_max=%s\n' "$drain"
        printf 'frontend_backlog_weight=%s\n' "$FRONTEND_BACKLOG_WEIGHT"
    } >"$OUT/effective_${config}.env"
done

gpu_used() {
    local values
    values=$(timeout 10s nvidia-smi --query-gpu=memory.used \
        --format=csv,noheader,nounits) || return 1
    paste -sd+ <<<"$values" | bc
}

process_group_alive() {
    ps -eo pgid=,stat= |
        awk -v pgid="$1" \
            '$1 == pgid && $2 !~ /^Z/ {found = 1} END {exit !found}'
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
    process_group_alive "$pgid" && return 1
    wait "$pgid" 2>/dev/null || true
    CURRENT_PID=""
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

wait_health() {
    local port="$1"
    for _ in $(seq 1 180); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && return 0
        sleep 2
    done
    return 1
}

launch() {
    local config="$1" port="$2" rep="$3" routing drain
    read -r routing drain < <(config_controls "$config")
    setsid env -u VIRTUAL_ENV \
        -u VLLM_FT_COORD_ROUTING -u VLLM_FT_INPUT_DRAIN_MAX \
        -u VLLM_FT_FRONTEND_BACKLOG_WEIGHT \
        PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
        VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
        VLLM_FT_TOKENIZER_THREADLOCAL=1 VLLM_FT_API_THREADS=2 \
        VLLM_FT_COORD_ROUTING="$routing" \
        VLLM_FT_INPUT_DRAIN_MAX="$drain" \
        VLLM_FT_FRONTEND_BACKLOG_WEIGHT="$FRONTEND_BACKLOG_WEIGHT" \
        "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
        --port "$port" -cc.mode=none \
        -cc.cudagraph_mode=FULL_DECODE_ONLY \
        --max-model-len 2048 --max-logprobs 100 \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --no-enable-prefix-caching --no-enable-log-requests \
        --disable-log-stats --disable-uvicorn-access-log \
        >"$OUT/server_${config}_rep${rep}.log" 2>&1 &
    CURRENT_PID=$!
}

bench() {
    local port="$1" prompts="$2" logprobs="$3" seed="$4" output="$5"
    local logprobs_args=()
    [ "$logprobs" -gt 0 ] && logprobs_args=(--logprobs "$logprobs")
    timeout --signal=TERM --kill-after=30s "$BENCH_TIMEOUT" \
        env -u VIRTUAL_ENV PYTHON_GIL=0 HF_HOME="$HF_HOME" \
        "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$port" \
        --dataset-name random --random-input-len "$INPUT_LEN" \
        --random-output-len "$OUTPUT_LEN" --num-prompts "$prompts" \
        --max-concurrency "$CONCURRENCY" --seed "$seed" \
        --temperature 0 --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el \
        --metric-percentiles 50,95,99 --disable-tqdm \
        "${logprobs_args[@]}" >"$output" 2>&1
    grep -q "Maximum request concurrency:[[:space:]]*$CONCURRENCY" "$output"
    grep -q "Successful requests:[[:space:]]*$prompts" "$output"
    grep -q 'Failed requests:[[:space:]]*0' "$output"
    grep -q "Total input tokens:[[:space:]]*$((prompts * INPUT_LEN))" "$output"
    grep -q "Total generated tokens:[[:space:]]*$((prompts * OUTPUT_LEN))" \
        "$output"
}

snapshot_resources() {
    local output="$1"
    {
        ps -eo pgid=,rss= |
            awk -v pgid="$CURRENT_PID" \
                '$1 == pgid {sum += $2; n++} END {
                    printf "process_count=%d\nrss_kib=%d\n", n+0, sum+0
                }'
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu \
            --format=csv,noheader,nounits
    } >"$output"
}

validate_server_log() {
    local config="$1" rep="$2" routing drain
    local log="$OUT/server_${config}_rep${rep}.log"
    read -r routing drain < <(config_controls "$config")
    [ "$(grep -c 'CUDA graph pool memory:' "$log")" -eq 2 ]
    grep -q 'enable_prefix_caching=False' "$log"
    if [ "$routing" -eq 1 ]; then
        grep -q "FT coordination controls: routing=True input_drain_max=$drain " \
            "$log"
    else
        grep -q "FT coordination controls: routing=False input_drain_max=$drain " \
            "$log"
    fi
    "$VENV_PY" - "$log" <<'PY'
import ast
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()
owners = re.findall(r"FT frontend request distribution: (\{[^\n]+\})", text)
routes = re.findall(r"FT engine routing: (\{[^\n]+\})", text)
assert owners and routes
owner_counts = ast.literal_eval(owners[-1])
engine_stats = ast.literal_eval(routes[-1])
assert set(owner_counts) == {0, 1}
assert all(count > 0 for count in owner_counts.values())
assert set(engine_stats) == {0, 1}
assert all(stats["submitted"] > 0 for stats in engine_stats.values())
for stats in engine_stats.values():
    assert stats["final_inflight"] == 0
    assert stats["final_route_work"] == 0
    assert stats["final_frontend_backlog"] == 0
PY
}

config_complete() {
    local config="$1" rep="$2" logprobs
    [ -f "$OUT/server_${config}_rep${rep}.log" ] || return 1
    [ -f "$OUT/source_${config}_rep${rep}.sha256" ] || return 1
    [ "$(cat "$OUT/source_${config}_rep${rep}.sha256")" = \
        "$initial_source_digest" ] || return 1
    for logprobs in $LOGPROBS_VALUES; do
        [ -f "$OUT/${config}_lp${logprobs}_rep${rep}.out" ] || return 1
        [ -f "$OUT/_warmup_${config}_lp${logprobs}_rep${rep}.out" ] || return 1
        [ -f "$OUT/resources_${config}_lp${logprobs}_rep${rep}.txt" ] ||
            return 1
    done
    validate_server_log "$config" "$rep"
}

order_configs() {
    if [ $((($1 - 1) % 2)) -eq 0 ]; then
        printf '%s\n' "$CONFIGS"
    else
        tr ' ' '\n' <<<"$CONFIGS" | tac | paste -sd' '
    fi
}

if ! initial_gpu_used=$(gpu_used); then
    echo "The NVIDIA driver is not responding" >&2
    exit 1
fi
if [ "$initial_gpu_used" -ge 400 ]; then
    echo "GPUs are already in use; refusing a contaminated benchmark" >&2
    exit 1
fi

echo "protocol: phase=$PHASE ${INPUT_LEN}->${OUTPUT_LEN} c=$CONCURRENCY"
for rep in $(seq "$REP_START" "$REPS"); do
    for config in $(order_configs "$rep"); do
        if config_complete "$config" "$rep"; then
            echo ">>> rep=$rep config=$config already complete"
            continue
        fi
        [ "$(source_digest)" = "$initial_source_digest" ]
        port=$("$VENV_PY" -c \
            'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
        echo ">>> rep=$rep config=$config port=$port $(date +%H:%M:%S)"
        launch "$config" "$port" "$rep"
        if ! wait_health "$port"; then
            tail -100 "$OUT/server_${config}_rep${rep}.log"
            exit 1
        fi
        [ "$(source_digest)" = "$initial_source_digest" ]
        printf '%s\n' "$initial_source_digest" \
            >"$OUT/source_${config}_rep${rep}.sha256"
        for logprobs in $LOGPROBS_VALUES; do
            warmup_seed=$((700000 + rep * 1000 + logprobs))
            measure_seed=$((100000 + rep * 1000 + logprobs))
            stem="${config}_lp${logprobs}_rep${rep}"
            echo "    lp=$logprobs warmup $(date +%H:%M:%S)"
            bench "$port" "$WARMUP_PROMPTS" "$logprobs" "$warmup_seed" \
                "$OUT/_warmup_${stem}.out"
            snapshot_resources "$OUT/resources_${stem}.txt"
            echo "    lp=$logprobs measured $(date +%H:%M:%S)"
            bench "$port" "$NUM_PROMPTS" "$logprobs" "$measure_seed" \
                "$OUT/${stem}.out"
        done
        stop_server "$CURRENT_PID"
        validate_server_log "$config" "$rep"
    done
done

"$VENV_PY" "$HERE/analyze_ft_coordination.py" "$OUT"
(
    cd "$OUT"
    find . -type f ! -name checksums.sha256 -print0 |
        sort -z |
        xargs -0 sha256sum >checksums.sha256
)
echo "=== FT COORDINATION BENCHMARK DONE: $OUT ==="
