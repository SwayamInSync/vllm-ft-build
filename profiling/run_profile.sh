#!/usr/bin/env bash
#
# Generate a torch/Perfetto trace of a vLLM serving run under CUDA graphs.
# vLLM's built-in torch profiler writes Chrome/Perfetto traces (.pt.trace.json[.gz])
# to --profiler-config.torch_profiler_dir. Under the FT in-proc path the frontend
# CPU profiler captures ALL threads in the process (event loop + shard handler
# threads + engine step threads), which is exactly the CPU bottleneck surface.
#
# The profiled window is deliberately BOUNDED (small NUM_PROMPTS) so the trace
# stays analyzable in Perfetto instead of ballooning to GBs.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"

CFG="${CFG:-inproc2shard}"        # inproc2shard | mp2
LOGPROBS="${LOGPROBS:-1}"
CONC="${CONC:-32}"
NUM_PROMPTS="${NUM_PROMPTS:-64}"  # keep small: this is the PROFILED window
IN_LEN="${IN_LEN:-128}"; OUT_LEN="${OUT_LEN:-96}"
WITH_STACK="${WITH_STACK:-true}"
PORT="${PORT:-$((8700 + RANDOM % 200))}"
TAG="${TAG:-${CFG}_graphs_lp${LOGPROBS}_c${CONC}}"
PROF_DIR="${PROF_DIR:-$HERE/traces/$TAG}"
mkdir -p "$PROF_DIR"
SLOG="$PROF_DIR/server.log"

PROFILER_JSON="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROF_DIR\",\"torch_profiler_with_stack\":$WITH_STACK,\"torch_profiler_use_gzip\":true}"

echo ">>> profiling $CFG graphs lp$LOGPROBS conc$CONC np$NUM_PROMPTS -> $PROF_DIR"
echo "    profiler-config: $PROFILER_JSON"

launch() {
  case "$CFG" in
    mp2)
      env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
        -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY --max-model-len 2048 \
        --gpu-memory-utilization 0.5 --data-parallel-size 2 \
        --no-enable-log-requests --disable-log-stats \
        --profiler-config "$PROFILER_JSON" >"$SLOG" 2>&1 & echo $! ;;
    inproc2shard)
      env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
        VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
        VLLM_FT_PROFILE_FRONTEND_ONLY="${FRONTEND_ONLY:-0}" \
        CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
        "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" \
        -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY --max-model-len 2048 \
        --gpu-memory-utilization 0.5 \
        --no-enable-log-requests --disable-log-stats \
        --profiler-config "$PROFILER_JSON" >"$SLOG" 2>&1 & echo $! ;;
  esac
}

PID=$(launch)
echo "    launched pid=$PID $(date +%H:%M:%S)"
for _ in $(seq 1 160); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 2; done
if ! curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "!! server unhealthy — tail:"; tail -30 "$SLOG"; kill "$PID" 2>/dev/null; exit 1
fi
echo "    health OK $(date +%H:%M:%S); settle 12s"; sleep 12

# warmup (NOT profiled) at the TARGET concurrency to warm JIT / graph / code paths
env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
  --backend openai --model "$MODEL" --port "$PORT" --dataset-name random \
  --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" --num-prompts 128 \
  --max-concurrency "$CONC" --ignore-eos --logprobs "$LOGPROBS" --disable-tqdm \
  > "$PROF_DIR/_warmup.out" 2>&1
echo "    warmup done $(date +%H:%M:%S)"

# PROFILED run: --profile makes bench hit /start_profile then /stop_profile
env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
  --backend openai --model "$MODEL" --port "$PORT" --dataset-name random \
  --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" --num-prompts "$NUM_PROMPTS" \
  --max-concurrency "$CONC" --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el --logprobs "$LOGPROBS" --profile --disable-tqdm \
  > "$PROF_DIR/profiled_bench.out" 2>&1
echo "    profiled bench done $(date +%H:%M:%S)"

# give the profiler a moment to serialize traces on stop
sleep 8
echo "    === trace files ==="; ls -lh "$PROF_DIR"/*.json* 2>/dev/null || echo "    (no trace files!)"
echo "    === server-log profiler lines ==="
grep -iE 'profiler|profile|trace|kineto|Traceback|Error' "$SLOG" | tail -25

echo "=== killing $PID ==="
kill "$PID" 2>/dev/null || true
sleep 6
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  [[ "$pid" =~ ^[0-9]+$ ]] && kill "$pid" 2>/dev/null || true
done
echo "=== PROFILE DONE $(date +%H:%M:%S) ==="
