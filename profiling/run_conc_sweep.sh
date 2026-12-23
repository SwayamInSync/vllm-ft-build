#!/usr/bin/env bash
#
# Concurrency sweep with CUDA graphs (and optionally eager for contrast): for
# each (config, mode) launch ONE long-lived server and hit it with `vllm bench
# serve` across every concurrency, so a 2-rep sweep is cheap. Prefix caching is
# explicitly disabled and each cell gets a unique deterministic seed; otherwise
# vLLM's default prefix cache reuses the seed-0 warmup corpus in later cells.
# Payload size is parametrized via LOGPROBS (lp=20 = FT-favorable stress;
# lp=1 = realistic GRPO). Output dir is lp-tagged so runs don't clobber.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
IN_LEN=128; OUT_LEN=96
LOGPROBS="${LOGPROBS:-20}"
CONCS="${CONCS:-1 8 16 32 64 128 256}"
MODES="${MODES:-eager graphs}"
CFGS="${CFGS:-mp2stock inproc2shard}"
REPS="${REPS:-2}"
SETTLE="${SETTLE:-0}"                  # idle secs after health, before warmup (FT+graphs teardown-race mitigation)
SLEEP_BETWEEN="${SLEEP_BETWEEN:-3}"    # gap between sessions so GPU mem/NCCL fully release
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
WARMUP_EACH="${WARMUP_EACH:-0}"        # run one discarded workload at each measured concurrency
OUT="${OUT:-$HERE/logs/concsweep_lp${LOGPROBS}_$(date +%Y%m%d_%H%M%S)}"; mkdir -p "$OUT"
FT_ENV_UNSET=(
    -u VLLM_FT_INPROC -u VLLM_FT_INPROC_ENGINES
    -u VLLM_FT_FRONTEND_SHARDS -u VLLM_FT_THREADED_OUTPUT
    -u VLLM_FT_OUTPUT_THREADS -u VLLM_FT_OUTPUT_MIN_BATCH
    -u VLLM_FT_BLOCKING_CUDA_EVENT -u VLLM_FT_FILLMASK_THRESHOLD
    -u VLLM_FT_SERIALIZE_SHARDS -u VLLM_FT_TOKENIZER_THREADLOCAL
    -u VLLM_FT_POST_IDLE_LINGER_US
    -u VLLM_FT_PERDEVICE_CUDAGRAPH -u VLLM_FT_PROFILE_FRONTEND_ONLY
)

write_protocol() {
    printf 'experiment=concurrency_sweep\n'
    printf 'schema=1\n'
    printf 'configs=%s\n' "$CFGS"
    printf 'modes=%s\n' "$MODES"
    printf 'concurrencies=%s\n' "$CONCS"
    printf 'reps=%s\n' "$REPS"
    printf 'input_len=%s\n' "$IN_LEN"
    printf 'output_len=%s\n' "$OUT_LEN"
    printf 'logprobs=%s\n' "$LOGPROBS"
    printf 'model=%s\n' "$MODEL"
    printf 'gpu_memory_utilization=%s\n' "$GPU_MEMORY_UTILIZATION"
    printf 'warmup_each=%s\n' "$WARMUP_EACH"
    printf 'prefix_cache=off\n'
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

np_for() { case "$1" in 1) echo 80;; 8) echo 240;; 16) echo 360;; 32) echo 480;;
                        64) echo 600;; 128) echo 600;; 256) echo 600;; *) echo 300;; esac; }

wait_health() { for _ in $(seq 1 150); do curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc 2>/dev/null || echo 9999; }
reverse_words() {
    local word out=""
    for word in "$@"; do out="$word $out"; done
    printf '%s\n' "$out"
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
    for _ in $(seq 1 40); do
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
    for _ in $(seq 1 40); do
        [ "$(gpu_used)" -lt 400 ] 2>/dev/null && return 0
        sleep 2
    done
    echo "GPU memory did not clear after stopping process group $pgid; refusing to kill unrelated PIDs" >&2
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

launch() {  # $1=cfg $2=mode $3=port $4=rep
    local cfg=$1 mode=$2 port=$3 rep=$4 eflag
    SIGNAL_STATUS=0
    LAUNCHING=1
    CURRENT_PID=""
    if [ "$mode" = "eager" ]; then eflag="--enforce-eager"; else eflag="-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY"; fi
    local slog="$OUT/server_${cfg}_${mode}_rep${rep}.log"
    case "$cfg" in
        # Historical baseline: DP=2 but one legacy API frontend. Retained only
        # to reproduce old tables; use mp2stock for stock vLLM.
        mp2|mp2legacy)
            setsid env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
                PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$port" \
                $eflag --max-model-len 2048 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
                --data-parallel-size 2 --no-enable-prefix-caching \
                --no-enable-log-requests --disable-log-stats \
                >"$slog" 2>&1 &
            CURRENT_PID=$!
            ;;
        mp2legacy_tok)
            setsid env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
                PYTHON_GIL=0 VLLM_FT_TOKENIZER_THREADLOCAL=1 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$port" \
                $eflag --max-model-len 2048 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
                --data-parallel-size 2 --no-enable-prefix-caching \
                --no-enable-log-requests --disable-log-stats \
                >"$slog" 2>&1 &
            CURRENT_PID=$!
            ;;
        # Faithful stock CLI path: current vLLM defaults API-server count to
        # data-parallel size; keep 2 explicit so the log/config is unambiguous.
        mp2stock)
            setsid env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
                PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$port" \
                $eflag --max-model-len 2048 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
                --data-parallel-size 2 --api-server-count 2 --no-enable-prefix-caching \
                --no-enable-log-requests --disable-log-stats \
                >"$slog" 2>&1 &
            CURRENT_PID=$!
            ;;
        mp2stock_gil)
            setsid env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
                PYTHON_GIL=1 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$port" \
                $eflag --max-model-len 2048 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
                --data-parallel-size 2 --api-server-count 2 --no-enable-prefix-caching \
                --no-enable-log-requests --disable-log-stats \
                >"$slog" 2>&1 &
            CURRENT_PID=$!
            ;;
        mp2stock_tok)
            setsid env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
                PYTHON_GIL=0 VLLM_FT_TOKENIZER_THREADLOCAL=1 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$port" \
                $eflag --max-model-len 2048 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
                --data-parallel-size 2 --api-server-count 2 --no-enable-prefix-caching \
                --no-enable-log-requests --disable-log-stats \
                >"$slog" 2>&1 &
            CURRENT_PID=$!
            ;;
        inproc2shard)
            setsid env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
                PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
                VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$port" \
                $eflag --max-model-len 2048 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
                --no-enable-prefix-caching --no-enable-log-requests --disable-log-stats \
                >"$slog" 2>&1 &
            CURRENT_PID=$!
            ;;
        inproc2shard_tok)
            setsid env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
                PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
                VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
                VLLM_FT_TOKENIZER_THREADLOCAL=1 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$port" \
                $eflag --max-model-len 2048 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
                --no-enable-prefix-caching --no-enable-log-requests --disable-log-stats \
                >"$slog" 2>&1 &
            CURRENT_PID=$!
            ;;
        *)
            LAUNCHING=0
            echo "unknown config: $cfg" >&2
            return 2
            ;;
    esac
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

bench() {  # $1=port $2=conc $3=np $4=outfile $5=seed
    env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
        PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$1" \
        --dataset-name random --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
        --num-prompts "$3" --max-concurrency "$2" --seed "$5" --temperature 0 --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el --logprobs "$LOGPROBS" \
        > "$4" 2>&1
    local successful
    successful=$(grep -iE 'Successful requests' "$4" | grep -oE '[0-9]+' | tail -1)
    [ "${successful:-0}" -eq "$3" ]
}

echo "protocol: prefix_cache=OFF mem_util=$GPU_MEMORY_UTILIZATION cfgs=[$CFGS] modes=[$MODES] out=$OUT"
if [ "$(gpu_used)" -ge 400 ]; then
    echo "GPUs are already in use; refusing to run a contaminated sweep" >&2
    exit 1
fi
for rep in $(seq 1 "$REPS"); do
  rep_modes=$MODES; rep_cfgs=$CFGS; rep_concs=$CONCS
  if (( rep % 2 == 0 )); then
      rep_modes=$(reverse_words $MODES)
      rep_cfgs=$(reverse_words $CFGS)
      rep_concs=$(reverse_words $CONCS)
  fi
  for mode in $rep_modes; do
    for cfg in $rep_cfgs; do
      port=$((8300 + RANDOM % 300))
      echo ">>> rep$rep $cfg $mode : launching (port=$port) $(date +%H:%M:%S)"
      launch "$cfg" "$mode" "$port" "$rep"
      pid="$CURRENT_PID"
      slog="$OUT/server_${cfg}_${mode}_rep${rep}.log"
      if ! wait_health "$port"; then
          echo "!! $cfg $mode unhealthy"; tail -20 "$slog"
          stop_server "$pid"; CURRENT_PID=""; exit 1
      fi
      grep -q 'enable_prefix_caching=False' "$slog" || {
          echo "!! prefix caching was not disabled for $cfg $mode"; stop_server "$pid"; CURRENT_PID=""; exit 1;
      }
      if [[ "$cfg" = mp2stock* ]]; then
          grep -q 'Started 2 API server processes' "$slog" || {
              echo "!! stock MP did not start 2 API frontends"; stop_server "$pid"; CURRENT_PID=""; exit 1;
          }
      fi
      if [ "$mode" = "graphs" ]; then
          grep -q 'Graph capturing finished' "$slog" || {
              echo "!! CUDA graph capture not confirmed for $cfg"; stop_server "$pid"; CURRENT_PID=""; exit 1;
          }
      fi
      [ "$SETTLE" -gt 0 ] && { echo "    settling ${SETTLE}s"; sleep "$SETTLE"; }
      # discard a warmup bench (covers first-call Triton JIT etc.)
      bench "$port" 32 64 "$OUT/_warmup_${cfg}_${mode}_rep${rep}.out" "$((900000 + rep))"
      for conc in $rep_concs; do
          if ! curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
              echo "    !! server died before conc=$conc"; stop_server "$pid"; CURRENT_PID=""; exit 1
          fi
          np=$(np_for "$conc")
          seed=$((100000 + rep * 1000 + conc))
          if [ "$WARMUP_EACH" = "1" ]; then
              warm_seed=$((700000 + rep * 1000 + conc))
              echo "    rep$rep $cfg $mode conc=$conc warmup np=$np seed=$warm_seed $(date +%H:%M:%S)"
              bench "$port" "$conc" "$np" \
                  "$OUT/_warmup_${cfg}_${mode}_c${conc}_rep${rep}.out" "$warm_seed"
          fi
          echo "    rep$rep $cfg $mode conc=$conc np=$np seed=$seed $(date +%H:%M:%S)"
          bench "$port" "$conc" "$np" "$OUT/${cfg}_${mode}_c${conc}_rep${rep}.out" "$seed"
      done
      echo "    rep$rep $cfg $mode : tearing down"
      stop_server "$pid"
      CURRENT_PID=""
      sleep "$SLEEP_BETWEEN"
    done
  done
done
echo "=== SWEEP DONE $(date +%H:%M:%S) ==="
