#!/usr/bin/env bash
#
# End-to-end differential-GIL serving sweep.
#
# For gil in {1,0}: launch the FT vLLM server under PYTHON_GIL=$gil, wait for
# /health, run the concurrency sweep with online_load.py, then stop the server.
# Any end-to-end uplift (req/s, out_tok/s, or lower p99 latency) GIL-off vs
# GIL-on is attributable to free-threading at the serving layer.
#
# Usage:
#   ./run_online_sweep.sh
#   CONCURRENCY=1,16,64,128 NUM_REQUESTS=300 ./run_online_sweep.sh
BUILD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
export PROF_ROOT="$HERE"
VENV_PY="${VENV_PY:-$BUILD_REPO/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$BUILD_REPO/cache}"
LOGDIR="$HERE/logs"
mkdir -p "$LOGDIR"

MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
PORT="${PORT:-8000}"
CONCURRENCY="${CONCURRENCY:-1,8,32,64}"
NUM_REQUESTS="${NUM_REQUESTS:-200}"
MAX_TOKENS="${MAX_TOKENS:-128}"

wait_for_health() {
    local url="http://127.0.0.1:$PORT/health"
    for _ in $(seq 1 120); do
        if curl -sf "$url" >/dev/null 2>&1; then
            return 0
        fi
        sleep 2
    done
    return 1
}

for gil in 1 0; do
    server_log="$LOGDIR/online_server_gil${gil}.log"
    client_log="$LOGDIR/online_client_gil${gil}.log"
    echo "==================================================================="
    echo "=== Serving sweep  PYTHON_GIL=$gil  -> $client_log"

    PYTHON_GIL=$gil MODEL="$MODEL" PORT="$PORT" \
        "$HERE/serve_launch.sh" >"$server_log" 2>&1 &
    server_pid=$!
    # shellcheck disable=SC2064
    trap "kill $server_pid 2>/dev/null || true" EXIT

    if ! wait_for_health; then
        echo "!! server did not become healthy; tail of $server_log:"
        tail -20 "$server_log"
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        continue
    fi
    grep -m1 SERVER_RUNTIME "$server_log" || true

    env -u VIRTUAL_ENV "$VENV_PY" "$HERE/online_load.py" \
        --base-url "http://127.0.0.1:$PORT" --model "$MODEL" \
        --num-requests "$NUM_REQUESTS" --concurrency "$CONCURRENCY" \
        --max-tokens "$MAX_TOKENS" 2>&1 | tee "$client_log"

    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    trap - EXIT
    sleep 3
done

echo
echo "================= ONLINE DIFFERENTIAL SUMMARY ================="
env -u VIRTUAL_ENV "$VENV_PY" "$HERE/analyze_online.py" \
    "$LOGDIR/online_client_gil1.log" "$LOGDIR/online_client_gil0.log"
