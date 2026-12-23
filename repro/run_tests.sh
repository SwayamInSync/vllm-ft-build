#!/bin/bash
# The fork's own tests for the in-process engines. They run on the CPU in about a minute.
# run_tests.sh [PYTEST ARGUMENTS]. The small model they use is fetched once, about 700 MB.
set -euo pipefail
. "$(dirname "$0")/common.sh"
PY=$FT_DIR/.venv/bin/python; T=$FT_DIR/pytest; export HF_HOME=${HF_HOME:-$REPO/cache}
[ -d "$T" ] || uv pip install --python "$PY" --target "$T" --no-deps pytest==9.2.0 pytest-asyncio==1.5.0 pluggy==1.7.0 iniconfig==2.3.1 pygments==2.21.0 packaging==26.4 tblib==3.2.2
[ -d "$HF_HOME/hub/models--HuggingFaceTB--SmolLM2-360M-Instruct" ] || PYTHON_GIL=0 "$FT_DIR/.venv/bin/hf" download HuggingFaceTB/SmolLM2-360M-Instruct --exclude 'onnx/*' 'runs/*'
# The tests are copied out of the source folder, so that they import the installed fork.
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; cp "$FT_DIR/vllm/tests/v1/engine/test_ft_inproc.py" "$W/"; cd "$W"
[ $# -gt 0 ] || set -- test_ft_inproc.py
PYTHON_GIL=0 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T "$PY" -m pytest --noconftest -q -p no:cacheprovider "$@"
