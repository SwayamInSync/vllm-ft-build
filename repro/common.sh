# Shared by the scripts in this folder. Set any of these before calling them to change them.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export STOCK_DIR=${STOCK_DIR:-$REPO/env/stock} FT_DIR=${FT_DIR:-$REPO/env/ft}
PYTHON_VERSION=3.14.6
need() { command -v "$1" >/dev/null || { echo "$1 is missing: $2"; exit 1; }; }
need uv "see https://docs.astral.sh/uv/"
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME

# step NAME COMMAND...: runs it once, with its output in $LOGS/NAME.log
step() {
    local name=$1; shift
    if [ -e "$DONE/$name" ]; then echo "$name: already done"; return; fi
    local t0=$SECONDS; echo "$name: started, log in $LOGS/$name.log"
    # A subshell with its own "set -e": bash ignores -e inside functions called from "if".
    set +e; ( set -euo pipefail; "$@" ) > "$LOGS/$name.log" 2>&1; local rc=$?; set -e
    if [ $rc -ne 0 ]; then tail -25 "$LOGS/$name.log"; echo "$name: FAILED"; exit 1; fi
    touch "$DONE/$name"; echo "$name: done in $((SECONDS - t0)) s"
}
