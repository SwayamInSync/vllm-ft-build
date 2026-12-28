#!/bin/bash
# vllm-ft on free-threaded CPython 3.14.6: the fork, with every package at stock's version (packages.txt).
#   build_ft.sh         installs the fork as a normal package, as stock is. Use this one for benchmarks.
#   build_ft.sh --dev   installs it from its source folder, so that Python changes take effect at once.
# Run it again after an update: it repeats the steps whose commit, patches or versions changed, and those that build on them.
# An interrupted build continues with the step that did not finish. Delete $FT_DIR/.done/NAME to repeat one.
set -euo pipefail
. "$(dirname "$0")/common.sh"
FORK_URL=${FORK_URL:-https://github.com/SwayamInSync/vllm.git}
FORK_BRANCH=vllm-ft-v0.22.1
FORK_COMMIT=${FORK_COMMIT:-5a83339235bf43c1da67636eaa6a1c72f6e3da09}
MODE=package; [ "${1:-}" = --dev ] && MODE=dev

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}; export CUDA_PATH=$CUDA_HOME PATH=$CUDA_HOME/bin:$PATH
need nvcc "install the CUDA 13 toolkit or set CUDA_HOME"
need cargo "see https://rustup.rs/"
for t in git curl patch gcc g++ pkg-config; do need $t "install it from your distribution"; done
need ninja "install ninja-build. FlashInfer calls it when a server starts"
for h in numa.h:libnuma-dev zlib.h:zlib1g-dev; do [ -e "/usr/include/${h%%:*}" ] || { echo "${h%%:*} is missing: install ${h##*:}"; exit 1; }; done

# FlashAttention and FlashMLA are compiled for these GPU types. Default: the GPUs in this machine.
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u | paste -sd';')}
[ -n "$TORCH_CUDA_ARCH_LIST" ] || { echo 'No GPU found. Set TORCH_CUDA_ARCH_LIST, for example "9.0" for an H200'; exit 1; }
CPUS=$(nproc); GB=$(awk '/MemTotal/{print int($2/1e6)}' /proc/meminfo)
JOBS=${JOBS:-$(( GB / 8 < CPUS ? (GB / 8 > 0 ? GB / 8 : 1) : CPUS ))}  # 8 GB per CUDA compiler
CPP_JOBS=$(( GB / 2 < CPUS ? GB / 2 : CPUS ))  # 2 GB per C++ compiler
if command -v ccache >/dev/null; then export CMAKE_C_COMPILER_LAUNCHER=ccache CMAKE_CXX_COMPILER_LAUNCHER=ccache CMAKE_CUDA_COMPILER_LAUNCHER=ccache; fi

PY=$FT_DIR/.venv/bin/python; SRC=$FT_DIR/src; WHEELS=$FT_DIR/wheels; LOGS=$FT_DIR/logs; DONE=$FT_DIR/.done
P=$REPO/patches
export UV_EXCLUDE_NEWER=${UV_EXCLUDE_NEWER:-2026-12-26T00:00:00Z}  # build tools (setuptools, pybind11, ...) as of this day
mkdir -p "$SRC" "$WHEELS" "$LOGS" "$DONE" "$FT_DIR/fi-workspace"
echo "GPU types $TORCH_CUDA_ARCH_LIST, $JOBS jobs, $(nvcc --version | grep -o 'release [0-9.]*'), into $FT_DIR"

python_env() {
    if [ -e "$FT_DIR/.venv" ] && [ ! -e "$FT_DIR/.venv/.made-by-build_ft" ]; then
        echo "$FT_DIR/.venv was not made by this script. Move it away or set FT_DIR to another folder."; return 1
    fi
    uv venv --clear "$FT_DIR/.venv" --python "cpython-$PYTHON_VERSION+freethreaded-linux-x86_64-gnu"
    touch "$FT_DIR/.venv/.made-by-build_ft"
    # Everything that has a wheel for free-threaded Python, at stock's exact version.
    grep -viE '^(vllm|tokenizers|triton|nvidia-cudnn-frontend|fastsafetensors|torch-c-dlpack-ext|opencv-python-headless|tilelang|grpcio|openai-harmony|transformers)==' \
        "$REPO/repro/packages.txt" > "$FT_DIR/prebuilt.txt"
    uv pip install --python "$PY" --no-deps -r "$FT_DIR/prebuilt.txt"
    # Only for building, never imported while serving.
    uv pip install --python "$PY" cmake==4.3.4 setuptools-scm==10.2.0 setuptools-rust==1.13.0 wheel==0.48.0
}

fetch() {  # NAME-VERSION: download, check, unpack
    local file sum url; read -r file sum url < <(grep "^$1.tar.gz " "$REPO/repro/sources.txt")
    curl -fsSL --retry 5 -o "$SRC/$file" "$url"
    echo "$sum  $SRC/$file" | sha256sum -c -
    rm -rf "${SRC:?}/$1"; tar -xzf "$SRC/$file" -C "$SRC"
}
checkout() {  # FOLDER URL COMMIT
    rm -rf "${SRC:?}/$1"; git init -q "$SRC/$1"; git -C "$SRC/$1" fetch -q --depth 1 "$2" "$3"; git -C "$SRC/$1" checkout -q FETCH_HEAD
}
apply() { for f in "$P/$2"/*.patch; do patch -p1 -d "$SRC/$1" < "$f"; done; }  # FOLDER PATCHES
wheel() { uv build --wheel --python "$PY" -o "$WHEELS" "$@"; }

small_wheel() {
    export CMAKE_BUILD_PARALLEL_LEVEL=$(( CPP_JOBS / 3 + 1 )); export MAKEFLAGS=-j$CMAKE_BUILD_PARALLEL_LEVEL GRPC_PYTHON_BUILD_EXT_COMPILER_JOBS=$CMAKE_BUILD_PARALLEL_LEVEL
    case $1 in
        cudnn-frontend)
            checkout cudnn-frontend https://github.com/NVIDIA/cudnn-frontend.git b8c0656e6f6c84fc194f4d57329b55d609eff596
            apply cudnn-frontend cudnn-frontend
            CUDNN_PATH=$("$PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cudnn wheel "$SRC/cudnn-frontend" ;;
        opencv_python_headless-*) fetch "$1"; apply "$1" opencv-python-headless; ENABLE_HEADLESS=1 wheel "$SRC/$1" ;;
        openai_harmony-*) fetch "$1"; apply "$1" openai-harmony; wheel "$SRC/$1" ;;
        transformers-*) fetch "$1"; apply "$1" transformers; wheel "$SRC/$1" ;;
        torch_c_dlpack_ext-*) fetch "$1"; wheel --no-build-isolation "$SRC/$1" ;;
        *) fetch "$1"; wheel "$SRC/$1" ;;
    esac
    rm -rf "${SRC:?}/$1" "$SRC/$1.tar.gz"
}
small_wheels() {  # all at once, each with its own log
    find "$WHEELS" -name '*.whl' ! -name 'triton-*' ! -name 'vllm-*' -delete  # of an earlier version
    local names=(cudnn-frontend tokenizers-0.23.1 tilelang-0.1.9 grpcio-1.86.1 fastsafetensors-0.5.0 openai_harmony-0.0.8 transformers-4.57.6 opencv_python_headless-5.1.0.95 torch_c_dlpack_ext-0.1.5) pids=() bad=0 i
    for n in "${names[@]}"; do ( small_wheel "$n" ) > "$LOGS/wheel-$n.log" 2>&1 & pids+=($!); done
    for i in "${!pids[@]}"; do if wait "${pids[$i]}"; then echo "${names[$i]} ok"; else echo "${names[$i]} FAILED:"; tail -15 "$LOGS/wheel-${names[$i]}.log"; bad=1; fi; done
    return $bad
}

triton_wheel() {  # release 3.6.0, stock's version, with 14 patches
    rm -f "$WHEELS"/triton-*.whl
    checkout triton https://github.com/triton-lang/triton.git 7c56a5e40f7fd928dfd5c72902d5def0097db73a
    apply triton triton-3.6.0
    # Its build downloads a 3 GB LLVM into TRITON_HOME. That and the 9 GB of build files are deleted afterwards.
    TRITON_HOME=$FT_DIR/triton-home TRITON_WHEEL_VERSION_SUFFIX=+ft14 MAX_JOBS=$CPP_JOBS CMAKE_BUILD_PARALLEL_LEVEL=$CPP_JOBS wheel "$SRC/triton"
    rm -rf "$FT_DIR/triton-home" "$SRC/triton"
}

dependencies() {
    local f w=(); for f in "$WHEELS"/*.whl; do case ${f##*/} in vllm-*) ;; *) w+=("$f") ;; esac; done
    uv pip install --python "$PY" --no-deps --reinstall "${w[@]}"
}

fork_source() {
    checkout flash-attention https://github.com/vllm-project/flash-attention.git bce29425653ec0fbc579d329883030e832d15ada
    git -C "$SRC/flash-attention" submodule update -q --init --depth 1 csrc/cutlass
    apply flash-attention flash-attention
    if [ -n "$(git -C "$FT_DIR/vllm" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
        echo "$FT_DIR/vllm has local changes. Commit them or move the folder away."; return 1
    fi
    [ -e "$FT_DIR/vllm/.git" ] || git init -q "$FT_DIR/vllm"
    git -C "$FT_DIR/vllm" remote set-url fork "$FORK_URL" 2>/dev/null || git -C "$FT_DIR/vllm" remote add fork "$FORK_URL"
    git -C "$FT_DIR/vllm" fetch -q --filter=blob:none fork "$FORK_BRANCH"
    if git -C "$FT_DIR/vllm" rev-parse -q --verify HEAD >/dev/null && ! git -C "$FT_DIR/vllm" merge-base --is-ancestor HEAD "fork/$FORK_BRANCH"; then
        echo "$FT_DIR/vllm has commits that are not on $FORK_BRANCH. Push them or move the folder away."; return 1
    fi
    git -C "$FT_DIR/vllm" checkout -q -B "$FORK_BRANCH" "$FORK_COMMIT"
    git -C "$FT_DIR/vllm" log -1 --format='%H %s'
}

fork_build() {
    export VIRTUAL_ENV=$FT_DIR/.venv PATH=$FT_DIR/.venv/bin:$PATH MAX_JOBS=$JOBS NVCC_THREADS=2 VLLM_VERSION_OVERRIDE=0.22.1+ft
    if [ "$MODE" = dev ]; then
        VLLM_FLASH_ATTN_SRC_DIR=$SRC/flash-attention uv pip install --python "$PY" -v --no-build-isolation --no-deps -e "$FT_DIR/vllm"
    else
        # Given this way, FlashAttention's Python files are packaged as in the official wheel, not linked to their source.
        CMAKE_ARGS="-DFETCHCONTENT_SOURCE_DIR_VLLM-FLASH-ATTN=$SRC/flash-attention" wheel -v --no-build-isolation "$FT_DIR/vllm"
        uv pip install --python "$PY" --no-deps --reinstall "$WHEELS"/vllm-*.whl
        rm -rf "$FT_DIR/vllm/build" "$FT_DIR/vllm/.deps"  # 7 GB
    fi
}

# What each step depends on. A changed commit rebuilds the fork, a changed patch only its package and what is installed after it.
patches_of() { for n in "$@"; do hash_of "$P/$n"/*.patch; done; }
step python_env "$PYTHON_VERSION $(hash_of "$REPO/repro/packages.txt")" python_env
step small_wheels "$(key python_env) $(hash_of "$REPO/repro/sources.txt") $(patches_of cudnn-frontend opencv-python-headless openai-harmony transformers) $(declare -f small_wheel)" small_wheels
step triton_wheel "$PYTHON_VERSION $(patches_of triton-3.6.0)" triton_wheel
step dependencies "$(key python_env) $(key small_wheels) $(key triton_wheel)" dependencies
step fork_source "$FORK_URL $FORK_COMMIT $(patches_of flash-attention)" fork_source
rm -f "$DONE"/fork_build_$([ $MODE = dev ] && echo package || echo dev)  # one install replaces the other
step fork_build_$MODE "$(key dependencies) $(key fork_source) $TORCH_CUDA_ARCH_LIST" fork_build
FORK_COMMIT=$FORK_COMMIT "$PY" -B "$REPO/repro/check_env.py"
echo "vllm-ft is ready in $FT_DIR"
