#!/usr/bin/env bash
# Benchmark patches 0011 (serialize-render offload) + 0012 (tokenizer threadlocal)
# on the FT inproc2shard + CUDA-graphs path. Flags are launch-time, so we compare
# ACROSS 4 server launches (off / +ser / +tok / +both). Each server is warmed,
# then measured at conc256 for lp20 (heavy payload) and lp1 (realistic GRPO), 2
# reps each. Prefix caching is disabled and warmup/measurement use different
# deterministic corpora, so this measures uncached serving rather than replay.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY=$BUILD_REPO/.venv/bin/python
MODEL=HuggingFaceTB/SmolLM2-360M-Instruct
export HF_HOME=$BUILD_REPO/cache
PORT=8033
NUM_PROMPTS=600
CONC=256
IN_LEN=128
OUT_LEN=96
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
LOGDIR="$HERE/logs/bench_0011_0012"; mkdir -p "$LOGDIR"
CSV="$HERE/results/bench_0011_0012_summary.csv"; mkdir -p "$HERE/results"
echo "config,logprobs,rep,successful,req_per_s,out_tok_per_s,mean_tpot_ms,mean_itl_ms,p99_itl_ms,median_ttft_ms" > "$CSV"
FT_ENV_UNSET=(
  -u VLLM_FT_INPROC -u VLLM_FT_INPROC_ENGINES
  -u VLLM_FT_FRONTEND_SHARDS -u VLLM_FT_THREADED_OUTPUT
  -u VLLM_FT_OUTPUT_THREADS -u VLLM_FT_OUTPUT_MIN_BATCH
  -u VLLM_FT_BLOCKING_CUDA_EVENT -u VLLM_FT_FILLMASK_THRESHOLD
  -u VLLM_FT_SERIALIZE_SHARDS -u VLLM_FT_TOKENIZER_THREADLOCAL
  -u VLLM_FT_POST_IDLE_LINGER_US
  -u VLLM_FT_PERDEVICE_CUDAGRAPH -u VLLM_FT_PROFILE_FRONTEND_ONLY
)

wait_health() { for _ in $(seq 1 160); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc 2>/dev/null || echo 9999; }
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
  echo "GPU memory did not clear after stopping process group $pgid" >&2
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

launch() { # $1=label $2=extra env
  local label="$1" extra="$2"
  SIGNAL_STATUS=0
  LAUNCHING=1
  CURRENT_PID=""
  setsid env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
    PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
    VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
    CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" $extra \
    "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
    -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY --max-model-len 2048 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --no-enable-prefix-caching \
    --no-enable-log-requests --disable-log-stats \
    >"$LOGDIR/server_${label}.log" 2>&1 &
  CURRENT_PID=$!
  if ! wait_process_group "$CURRENT_PID"; then
    LAUNCHING=0
    if [ "$SIGNAL_STATUS" -ne 0 ]; then terminate_for_signal "$SIGNAL_STATUS"; fi
    echo "Server failed before creating process group $CURRENT_PID" >&2
    return 1
  fi
  LAUNCHING=0
  if [ "$SIGNAL_STATUS" -ne 0 ]; then terminate_for_signal "$SIGNAL_STATUS"; fi
}

run_bench() { # $1=label $2=logprobs $3=rep $4=outfile $5=seed
  local label="$1" lp="$2" rep="$3" out="$4" seed="$5"
  local lp_args=(); [ "$lp" -gt 0 ] && lp_args=(--logprobs "$lp")
  env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
    PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
    --backend openai --model "$MODEL" --port "$PORT" \
    --dataset-name random --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
    --num-prompts "$NUM_PROMPTS" --max-concurrency "$CONC" --seed "$seed" --temperature 0 --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el "${lp_args[@]}" 2>&1 \
    | grep -viE 'RuntimeWarning|has been enabled|PYTHON_GIL|-Xgil|Unknown vLLM env' > "$out"
  # parse
  g() { grep -iE "$1" "$out" | grep -oE '[0-9]+\.[0-9]+|[0-9]+' | tail -1; }
  local succ rps otps tpot itl p99itl ttft
  succ=$(grep -iE 'Successful requests' "$out" | grep -oE '[0-9]+' | tail -1)
  rps=$(g '^Request throughput')
  otps=$(g '^Output token throughput')
  tpot=$(g 'Mean TPOT')
  itl=$(g 'Mean ITL')
  p99itl=$(g 'P99 ITL')
  ttft=$(g 'Median TTFT')
  [ "${succ:-0}" -eq "$NUM_PROMPTS" ]
  echo "$label,$lp,$rep,$succ,$rps,$otps,$tpot,$itl,$p99itl,$ttft" | tee -a "$CSV"
}

run_config() { # $1=label $2=extra-env
  local label="$1" extra="$2"
  echo "############ CONFIG=$label  env='$extra' ############"
  local pid
  launch "$label" "$extra"
  pid="$CURRENT_PID"
  local slog="$LOGDIR/server_${label}.log"
  echo "  launched pid=$pid $(date +%H:%M:%S)"
  if ! wait_health; then echo "  !! UNHEALTHY"; tail -25 "$slog"; stop_server "$pid"; return 1; fi
  grep -q 'enable_prefix_caching=False' "$slog"
  grep -q 'Graph capturing finished' "$slog"
  echo "  health OK; settle 15s"; sleep 15
  # Warm a disjoint corpus to prime JIT/allocator/tokenizer copies.
  run_bench "${label}-warmup" 20 0 "$LOGDIR/${label}_warmup.log" 900000 >/dev/null 2>&1
  for lp in 20 1; do
    for rep in 1 2; do
      seed=$((100000 + lp * 100 + rep))
      run_bench "$label" "$lp" "$rep" "$LOGDIR/${label}_lp${lp}_r${rep}.log" "$seed"
    done
  done
  echo "  killing pid=$pid"
  stop_server "$pid"
  sleep 3
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}

if [ "$(gpu_used)" -ge 400 ]; then
  echo "GPUs are already in use; refusing to run a contaminated benchmark" >&2
  exit 1
fi
run_config off  ""
run_config ser  "VLLM_FT_SERIALIZE_SHARDS=2"
run_config tok  "VLLM_FT_TOKENIZER_THREADLOCAL=1"
run_config both "VLLM_FT_SERIALIZE_SHARDS=2 VLLM_FT_TOKENIZER_THREADLOCAL=1"

echo "==================== SUMMARY CSV ===================="
if command -v column >/dev/null 2>&1; then column -t -s, "$CSV"; else cat "$CSV"; fi
