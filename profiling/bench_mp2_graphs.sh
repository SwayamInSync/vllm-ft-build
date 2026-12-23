#!/usr/bin/env bash
# MP baseline (stock multi-process DP=2 + 2 API frontends + CUDA graphs) at the SAME operating
# point as bench_0011_0012.sh (conc256, lp20 + lp1, warmup + 2 reps), so the FT
# rows (off/tok/both) can be compared apples-to-apples against multi-process.
# Prefix caching is disabled and seeds match bench_0011_0012.sh.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY=$BUILD_REPO/.venv/bin/python
MODEL=HuggingFaceTB/SmolLM2-360M-Instruct
export HF_HOME=$BUILD_REPO/cache
PORT=8035
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
LOGDIR="$HERE/logs/bench_mp2_graphs"; mkdir -p "$LOGDIR"
CSV="$HERE/results/bench_mp2_graphs_summary.csv"; mkdir -p "$HERE/results"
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

launch() { # stock CLI: DP=2, 2 API frontends, same FT build, CUDA graphs
  SIGNAL_STATUS=0
  LAUNCHING=1
  CURRENT_PID=""
  setsid env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
    PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
    "$VENV_PY" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$PORT" \
    -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY --max-model-len 2048 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --data-parallel-size 2 \
    --api-server-count 2 --no-enable-prefix-caching \
    --no-enable-log-requests --disable-log-stats \
    >"$LOGDIR/server.log" 2>&1 &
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

run_bench() { # $1=label $2=lp $3=rep $4=out $5=seed
  local lp="$2" seed="$5"; local lp_args=(); [ "$lp" -gt 0 ] && lp_args=(--logprobs "$lp")
  env -u VIRTUAL_ENV "${FT_ENV_UNSET[@]}" \
    PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
    --backend openai --model "$MODEL" --port "$PORT" \
    --dataset-name random --random-input-len 128 --random-output-len 96 \
    --num-prompts 600 --max-concurrency 256 --seed "$seed" --temperature 0 --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el "${lp_args[@]}" 2>&1 \
    | grep -viE 'RuntimeWarning|has been enabled|PYTHON_GIL|-Xgil|Unknown vLLM env' > "$4"
  local out="$4"
  g() { grep -iE "$1" "$out" | grep -oE '[0-9]+\.[0-9]+|[0-9]+' | tail -1; }
  local succ; succ=$(grep -iE 'Successful requests' "$out" | grep -oE '[0-9]+' | tail -1)
  [ "${succ:-0}" -eq 600 ]
  echo "$1,$lp,$3,$succ,$(g '^Request throughput'),$(g '^Output token throughput'),$(g 'Mean TPOT'),$(g 'Mean ITL'),$(g 'P99 ITL'),$(g 'Median TTFT')" | tee -a "$CSV"
}

echo "==== mp2 + graphs ===="
if [ "$(gpu_used)" -ge 400 ]; then
  echo "GPUs are already in use; refusing to run a contaminated benchmark" >&2
  exit 1
fi
launch
pid="$CURRENT_PID"
echo "  pid=$pid $(date +%H:%M:%S)"
if ! wait_health; then echo "  UNHEALTHY"; tail -25 "$LOGDIR/server.log"; stop_server "$pid"; exit 1; fi
grep -q 'Started 2 API server processes' "$LOGDIR/server.log"
grep -q 'enable_prefix_caching=False' "$LOGDIR/server.log"
grep -q 'Graph capturing finished' "$LOGDIR/server.log"
echo "  health OK; settle 15s"; sleep 15
run_bench mp2stock-warmup 20 0 "$LOGDIR/warmup.log" 900000 >/dev/null 2>&1
for lp in 20 1; do
  for rep in 1 2; do
    seed=$((100000 + lp * 100 + rep))
    run_bench mp2stock "$lp" "$rep" "$LOGDIR/mp2stock_lp${lp}_r${rep}.log" "$seed"
  done
done
stop_server "$pid"
sleep 3
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
