#!/bin/bash
# The fork's own tests, on the CPU and without a model. They take about two minutes.
# run_tests.sh [PYTEST ARGUMENTS]
set -euo pipefail
. "$(dirname "$0")/common.sh"
PY=$FT_DIR/.venv/bin/python; T=$FT_DIR/pytest
[ -d "$T" ] || uv pip install --python "$PY" --target "$T" --no-deps pytest==9.2.0 pytest-asyncio==1.5.0 pluggy==1.7.0 iniconfig==2.3.1 pygments==2.21.0 packaging==26.4 tblib==3.2.2
# The tests are copied out of the source folder, so that they import the installed fork.
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; cd "$FT_DIR/vllm"
cp --parents -r tests/__init__.py tests/v1/__init__.py tests/v1/threaded tests/utils_/__init__.py tests/utils_/test_async_utils.py "$W"; cd "$W"
[ $# -gt 0 ] || set -- tests
PYTHON_GIL=0 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T "$PY" -m pytest --noconftest -q -p no:cacheprovider "$@"
