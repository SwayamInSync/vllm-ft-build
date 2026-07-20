#!/usr/bin/env bash
# Benchmark patches 0011 (serialize-render offload) + 0012 (tokenizer threadlocal)
# on the FT inproc2shard + CUDA-graphs path. Flags are launch-time, so we compare
# ACROSS 4 server launches (off / +ser / +tok / +both). Each server is warmed,
# then measured at conc256 for lp20 (heavy payload) and lp1 (realistic GRPO), 2
# reps each. Honest relative A/B on the same operating point as Table 8d.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY=/work/vllm-ft-build/.venv/bin/python
MODEL=HuggingFaceTB/SmolLM2-360M-Instruct
export HF_HOME=/work/vllm-ft-build/cache
PORT=8033
NUM_PROMPTS=600
CONC=256
IN_LEN=128
OUT_LEN=96
LOGDIR="$HERE/logs/bench_0011_0012"; mkdir -p "$LOGDIR"
CSV="$HERE/results/bench_0011_0012_summary.csv"; mkdir -p "$HERE/results"
echo "config,logprobs,rep,successful,req_per_s,out_tok_per_s,mean_tpot_ms,mean_itl_ms,p99_itl_ms,median_ttft_ms" > "$CSV"

wait_health() { for _ in $(seq 1 160); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
wait_gpu_free() { for _ in $(seq 1 40); do local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc 2>/dev/null || echo 9999); [ "${m:-9999}" -lt 400 ] 2>/dev/null && return 0; sleep 2; done; }

launch() { # $1 = extra env
  local extra="$1"
  env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
    VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
    CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" $extra \
    "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
    -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY --max-model-len 2048 \
    --gpu-memory-utilization 0.5 --no-enable-log-requests --disable-log-stats \
    >"$LOGDIR/server.log" 2>&1 & echo $!
}

run_bench() { # $1=label $2=logprobs $3=rep $4=outfile  (prints nothing measured on warmup)
  local label="$1" lp="$2" rep="$3" out="$4"
  local lp_args=(); [ "$lp" -gt 0 ] && lp_args=(--logprobs "$lp")
  env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
    --backend openai --model "$MODEL" --port "$PORT" \
    --dataset-name random --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
    --num-prompts "$NUM_PROMPTS" --max-concurrency "$CONC" --ignore-eos \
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
  echo "$label,$lp,$rep,$succ,$rps,$otps,$tpot,$itl,$p99itl,$ttft" | tee -a "$CSV"
}

run_config() { # $1=label $2=extra-env
  local label="$1" extra="$2"
  echo "############ CONFIG=$label  env='$extra' ############"
  local pid; pid=$(launch "$extra")
  echo "  launched pid=$pid $(date +%H:%M:%S)"
  if ! wait_health; then echo "  !! UNHEALTHY"; tail -25 "$LOGDIR/server.log"; kill "$pid" 2>/dev/null; wait_gpu_free; return 1; fi
  echo "  health OK; settle 15s"; sleep 15
  # warmup (unmeasured) to prime graphs + allocator + tokenizer copies
  run_bench "${label}-warmup" 20 0 "$LOGDIR/${label}_warmup.log" >/dev/null 2>&1
  for lp in 20 1; do
    for rep in 1 2; do
      run_bench "$label" "$lp" "$rep" "$LOGDIR/${label}_lp${lp}_r${rep}.log"
    done
  done
  echo "  killing pid=$pid"
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -9 "$pid" 2>/dev/null || true
  wait_gpu_free; sleep 3
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}

run_config off  ""
run_config ser  "VLLM_FT_SERIALIZE_SHARDS=2"
run_config tok  "VLLM_FT_TOKENIZER_THREADLOCAL=1"
run_config both "VLLM_FT_SERIALIZE_SHARDS=2 VLLM_FT_TOKENIZER_THREADLOCAL=1"

echo "==================== SUMMARY CSV ===================="
column -t -s, "$CSV"
