#!/usr/bin/env bash
# Correctness A/B: FT inproc2shard + graphs, logprobs. Launch with the new
# offload/threadlocal flags OFF (baseline) then ON, reconstruct completions +
# logprobs via the streaming client, and diff. Greedy => must be byte-identical.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -u
cd $BUILD_REPO
VENV_PY=$BUILD_REPO/.venv/bin/python
MODEL=HuggingFaceTB/SmolLM2-360M-Instruct
HF_HOME=$BUILD_REPO/cache
PORT=8412
OUT=/tmp/ft_equiv
mkdir -p "$OUT"

launch() { # $1 = extra env assignments (string)
  local extra="$1"
  env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
    VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
    CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" $extra \
    "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
    -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY --max-model-len 2048 \
    --gpu-memory-utilization 0.5 --no-enable-log-requests --disable-log-stats \
    >"$OUT/server.log" 2>&1 & echo $!
}

run_phase() { # $1=label  $2=extra-env
  local label="$1" extra="$2"
  echo "=== phase $label : env='$extra' ==="
  local PID
  PID=$(launch "$extra")
  echo "  launched pid=$PID"
  local ok=0
  for _ in $(seq 1 160); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    sleep 2
  done
  if [ "$ok" != 1 ]; then echo "  UNHEALTHY; tail:"; tail -25 "$OUT/server.log"; kill "$PID" 2>/dev/null; return 1; fi
  sleep 8
  "$VENV_PY" profiling/verify_offload_client.py "http://127.0.0.1:$PORT" "$OUT/$label.json" "$MODEL" \
    2>&1 | grep -viE 'RuntimeWarning|has been enabled|PYTHON_GIL|-Xgil|Unknown vLLM env'
  echo "  killing pid=$PID"
  kill "$PID" 2>/dev/null
  for _ in $(seq 1 40); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  kill -9 "$PID" 2>/dev/null || true
  sleep 3
}

run_phase baseline "" || exit 1
run_phase variant "VLLM_FT_SERIALIZE_SHARDS=2 VLLM_FT_TOKENIZER_THREADLOCAL=1" || exit 1

echo "=== DIFF baseline vs variant ==="
if diff -q "$OUT/baseline.json" "$OUT/variant.json" >/dev/null; then
  echo "IDENTICAL ✓  (offload+threadlocal produce byte-identical completions+logprobs)"
else
  echo "DIFFERENT ✗ — showing diff:"; diff "$OUT/baseline.json" "$OUT/variant.json" | head -60
fi
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
