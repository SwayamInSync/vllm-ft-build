#!/usr/bin/env bash
# Confirmation A/B: rule out run-ordering/thermal artifact behind the tok (0012)
# lp20 throughput win. Interleave off and tok launches across 2 rounds; if both
# off-rounds land ~baseline and both tok-rounds land high regardless of order,
# the win is real (not monotonic warm-up).
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY=$BUILD_REPO/.venv/bin/python
MODEL=HuggingFaceTB/SmolLM2-360M-Instruct
export HF_HOME=$BUILD_REPO/cache
PORT=8034
LOGDIR="$HERE/logs/confirm_tok"; mkdir -p "$LOGDIR"
CSV="$HERE/results/confirm_tok_lp20.csv"; mkdir -p "$HERE/results"
echo "round,config,rep,successful,req_per_s,mean_tpot_ms,mean_itl_ms" > "$CSV"

wait_health() { for _ in $(seq 1 160); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
wait_gpu_free() { for _ in $(seq 1 40); do local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc 2>/dev/null || echo 9999); [ "${m:-9999}" -lt 400 ] 2>/dev/null && return 0; sleep 2; done; }

launch() {
  env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
    VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
    CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" $1 \
    "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
    -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY --max-model-len 2048 \
    --gpu-memory-utilization 0.5 --no-enable-log-requests --disable-log-stats \
    >"$LOGDIR/server.log" 2>&1 & echo $!
}

bench() { # $1=round $2=label $3=rep $4=out
  env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
    --backend openai --model "$MODEL" --port "$PORT" \
    --dataset-name random --random-input-len 128 --random-output-len 96 \
    --num-prompts 600 --max-concurrency 256 --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el --logprobs 20 2>&1 \
    | grep -viE 'RuntimeWarning|has been enabled|PYTHON_GIL|-Xgil|Unknown vLLM env' > "$4"
  local succ rps tpot itl
  succ=$(grep -iE 'Successful requests' "$4" | grep -oE '[0-9]+' | tail -1)
  rps=$(grep -iE '^Request throughput' "$4" | grep -oE '[0-9]+\.[0-9]+' | tail -1)
  tpot=$(grep -iE 'Mean TPOT' "$4" | grep -oE '[0-9]+\.[0-9]+' | tail -1)
  itl=$(grep -iE 'Mean ITL' "$4" | grep -oE '[0-9]+\.[0-9]+' | tail -1)
  echo "$1,$2,$3,$succ,$rps,$tpot,$itl" | tee -a "$CSV"
}

phase() { # $1=round $2=label $3=env
  echo "==== round $1 : $2 (env='$3') ===="
  local pid; pid=$(launch "$3")
  echo "  pid=$pid $(date +%H:%M:%S)"
  if ! wait_health; then echo "  UNHEALTHY"; tail -20 "$LOGDIR/server.log"; kill "$pid" 2>/dev/null; wait_gpu_free; return 1; fi
  sleep 15
  bench "$1" "$2" 1 "$LOGDIR/r$1_${2}_1.log"
  bench "$1" "$2" 2 "$LOGDIR/r$1_${2}_2.log"
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -9 "$pid" 2>/dev/null || true
  wait_gpu_free; sleep 3
}

phase 1 off ""
phase 1 tok "VLLM_FT_TOKENIZER_THREADLOCAL=1"
phase 2 off ""
phase 2 tok "VLLM_FT_TOKENIZER_THREADLOCAL=1"
echo "==== RESULT ===="
cat "$CSV"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
