#!/usr/bin/env bash
# MP baseline (stock multi-process DP=2 + CUDA graphs) at the SAME operating
# point as bench_0011_0012.sh (conc256, lp20 + lp1, warmup + 2 reps), so the FT
# rows (off/tok/both) can be compared apples-to-apples against multi-process.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY=/work/vllm-ft-build/.venv/bin/python
MODEL=HuggingFaceTB/SmolLM2-360M-Instruct
export HF_HOME=/work/vllm-ft-build/cache
PORT=8035
LOGDIR="$HERE/logs/bench_mp2_graphs"; mkdir -p "$LOGDIR"
CSV="$HERE/results/bench_mp2_graphs_summary.csv"; mkdir -p "$HERE/results"
echo "config,logprobs,rep,successful,req_per_s,out_tok_per_s,mean_tpot_ms,mean_itl_ms,p99_itl_ms,median_ttft_ms" > "$CSV"

wait_health() { for _ in $(seq 1 160); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
wait_gpu_free() { for _ in $(seq 1 40); do local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc 2>/dev/null || echo 9999); [ "${m:-9999}" -lt 400 ] 2>/dev/null && return 0; sleep 2; done; }

launch() { # stock multi-process DP=2, same FT build, CUDA graphs
  env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
    "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
    -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY --max-model-len 2048 \
    --gpu-memory-utilization 0.5 --data-parallel-size 2 \
    --no-enable-log-requests --disable-log-stats \
    >"$LOGDIR/server.log" 2>&1 & echo $!
}

run_bench() { # $1=label $2=lp $3=rep $4=out
  local lp="$2"; local lp_args=(); [ "$lp" -gt 0 ] && lp_args=(--logprobs "$lp")
  env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
    --backend openai --model "$MODEL" --port "$PORT" \
    --dataset-name random --random-input-len 128 --random-output-len 96 \
    --num-prompts 600 --max-concurrency 256 --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el "${lp_args[@]}" 2>&1 \
    | grep -viE 'RuntimeWarning|has been enabled|PYTHON_GIL|-Xgil|Unknown vLLM env' > "$4"
  local out="$4"
  g() { grep -iE "$1" "$out" | grep -oE '[0-9]+\.[0-9]+|[0-9]+' | tail -1; }
  local succ; succ=$(grep -iE 'Successful requests' "$out" | grep -oE '[0-9]+' | tail -1)
  echo "$1,$lp,$3,$succ,$(g '^Request throughput'),$(g '^Output token throughput'),$(g 'Mean TPOT'),$(g 'Mean ITL'),$(g 'P99 ITL'),$(g 'Median TTFT')" | tee -a "$CSV"
}

echo "==== mp2 + graphs ===="
pid=$(launch); echo "  pid=$pid $(date +%H:%M:%S)"
if ! wait_health; then echo "  UNHEALTHY"; tail -25 "$LOGDIR/server.log"; kill "$pid" 2>/dev/null; wait_gpu_free; exit 1; fi
echo "  health OK; settle 15s"; sleep 15
run_bench mp2-warmup 20 0 "$LOGDIR/warmup.log" >/dev/null 2>&1
for lp in 20 1; do for rep in 1 2; do run_bench mp2 "$lp" "$rep" "$LOGDIR/mp2_lp${lp}_r${rep}.log"; done; done
kill "$pid" 2>/dev/null || true
for _ in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
kill -9 "$pid" 2>/dev/null || true
wait_gpu_free; sleep 3
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
