# Shared by the scripts in this folder. Set any of these before calling them to change them.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export STOCK_DIR=${STOCK_DIR:-$REPO/env/stock} FT_DIR=${FT_DIR:-$REPO/env/ft}
PYTHON_VERSION=3.14.6
need() { command -v "$1" >/dev/null || { echo "$1 is missing: $2"; exit 1; }; }
need uv "see https://docs.astral.sh/uv/"
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME

# step NAME INPUTS COMMAND...: runs the command, with its output in $LOGS/NAME.log, unless it already ran with the same inputs.
# INPUTS is any text that names what the result depends on. A step that builds on another one puts "$(key OTHER)" in it.
step() {
    local name=$1 inputs=$2 want have; shift 2
    want=$(printf '%s\n' "$inputs" "$(declare -f "$1")" "$@" | sha256sum | cut -c1-16)
    have=$(cat "$DONE/$name" 2>/dev/null || true)
    if [ "$have" = "$want" ]; then echo "$name: up to date"; return; fi
    local t0=$SECONDS why=started; [ -e "$DONE/$name" ] && why="something it depends on changed, started again"
    echo "$name: $why, log in $LOGS/$name.log"; rm -f "$DONE/$name"
    # A subshell with its own "set -e": bash ignores -e inside functions called from "if".
    set +e; ( set -euo pipefail; "$@" ) > "$LOGS/$name.log" 2>&1; local rc=$?; set -e
    if [ $rc -ne 0 ]; then tail -25 "$LOGS/$name.log"; echo "$name: FAILED"; exit 1; fi
    echo "$want" > "$DONE/$name"; echo "$name: done in $((SECONDS - t0)) s"
}
key() { cat "$DONE/$1"; }
hash_of() { cat "$@" | sha256sum | cut -c1-16; }  # FILE...
