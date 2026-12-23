#!/usr/bin/env bash
#
# Launch the vLLM OpenAI server from the free-threaded build, recording the
# runtime GIL certificate first so each server run's GIL state is provenanced.
#
# Usage:
#   PYTHON_GIL=0 ./serve_launch.sh [--model M] [--port 8000] [extra vllm args...]
#
# Runs in the foreground; Ctrl-C or kill to stop. Readiness can be polled on
# GET /health. Intended to be driven by run_online_sweep.sh.
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
export PYTHON_GIL="${PYTHON_GIL:-0}"
# EngineCore in-process so the frontend + engine share one process (the whole
# point: this is where free-threading can let the frontend fan across cores).
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"

MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
PORT="${PORT:-8000}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"

# Record the runtime certificate for this GIL setting.
env -u VIRTUAL_ENV "$VENV_PY" - <<'PY'
import sys, os
sys.path.insert(0, os.environ.get("PROF_ROOT", "$BUILD_REPO/profiling"))
from vllm_ft_profiling.certify import certify_runtime
print("SERVER_RUNTIME", certify_runtime().as_kv(), flush=True)
PY

echo "Launching vLLM server: model=$MODEL port=$PORT gpu=$GPU PYTHON_GIL=$PYTHON_GIL"
exec env -u VIRTUAL_ENV "$VENV_PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port "$PORT" \
    --enforce-eager \
    --max-model-len "${MAX_MODEL_LEN:-2048}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL:-0.6}" \
    --no-enable-log-requests \
    "$@"
