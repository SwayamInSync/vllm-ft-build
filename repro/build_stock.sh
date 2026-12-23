#!/bin/bash
# Stock vLLM 0.22.1 as "pip install vllm==0.22.1" gives it, on CPython 3.14.6 with the GIL. Nothing is patched, built or added.
# packages.txt pins what that command installed on 15 December 2026, so that a later install gets the same versions.
set -euo pipefail
. "$(dirname "$0")/common.sh"
if [ -e "$STOCK_DIR/.venv" ]; then echo "$STOCK_DIR/.venv exists, only checking it"; else
    mkdir -p "$STOCK_DIR"
    uv venv "$STOCK_DIR/.venv" --python "cpython-$PYTHON_VERSION-linux-x86_64-gnu"
    uv pip install --python "$STOCK_DIR/.venv/bin/python" -r "$REPO/repro/packages.txt"
    cp "$REPO/repro/packages.txt" "$STOCK_DIR/freeze.txt"
fi
STOCK_DIR=$STOCK_DIR "$STOCK_DIR/.venv/bin/python" -B "$REPO/profiling/scout/fairness.py" env
