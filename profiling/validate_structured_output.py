"""Validate the free-threaded structured-output parallel bitmask-fill gate.

Runs a batch of guided-JSON requests through an in-process vLLM engine and
asserts, without making any end-to-end performance claim:

  (a) correctness is preserved  -> every output is valid JSON with the
      required keys, and
  (b) the FT parallel-fill path actually engages under free-threading  ->
      StructuredOutputManager._async_submit_fill_bitmask is invoked when the
      batch exceeds VLLM_FT_FILLMASK_THRESHOLD.

Run in-process (so the monkeypatched call counter is visible) and GIL-off:

    PYTHON_GIL=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_FT_FILLMASK_THRESHOLD=8 \
        CUDA_VISIBLE_DEVICES=0 HF_HOME=cache \
        .venv/bin/python profiling/validate_structured_output.py

GIL-safety check (flag must be ignored -> serial path, 0 parallel submits):

    PYTHON_GIL=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_FT_FILLMASK_THRESHOLD=8 ... (same)

Exit code is 0 only when correctness holds AND the observed path matches the
GIL state (parallel under FT, serial under a GIL).
"""
import json
import os
import sys

os.environ.setdefault("VLLM_FT_FILLMASK_THRESHOLD", "8")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HOME", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "cache"))

MODEL = os.environ.get("MODEL", "HuggingFaceTB/SmolLM2-360M-Instruct")
N = int(os.environ.get("N", "12"))  # must exceed the threshold to force parallel

# Count parallel-fill submissions by wrapping the class method BEFORE the
# engine (and its StructuredOutputManager) is constructed. This only works
# with the engine in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0).
import vllm.v1.structured_output as so

_calls = {"parallel_submit": 0}
_orig = so.StructuredOutputManager._async_submit_fill_bitmask


def _counting_submit(self, batch):
    _calls["parallel_submit"] += 1
    return _orig(self, batch)


so.StructuredOutputManager._async_submit_fill_bitmask = _counting_submit

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

gil_on = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
print(f"gil_enabled={gil_on}  threshold={os.environ['VLLM_FT_FILLMASK_THRESHOLD']}  n={N}",
      flush=True)

schema = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
}

llm = LLM(model=MODEL, enforce_eager=True, max_model_len=2048,
          gpu_memory_utilization=0.5)

prompts = [f"Give a JSON object for person #{i} with a name and an age." for i in range(N)]
sp = SamplingParams(temperature=0.0, max_tokens=64,
                    structured_outputs=StructuredOutputsParams(json=schema))

valid = 0
for o in llm.generate(prompts, sp):
    txt = o.outputs[0].text
    try:
        obj = json.loads(txt)
        if "name" in obj and "age" in obj:
            valid += 1
    except Exception as e:
        print("INVALID:", repr(txt[:80]), e)

engaged = _calls["parallel_submit"] > 0
print(f"\nRESULT: valid_json={valid}/{N}  parallel_submit_calls={_calls['parallel_submit']}")

ok_json = valid == N
# Under FT the parallel path must engage; under a GIL the flag is ignored so it
# must stay serial (0 submits).
ok_path = (not engaged) if gil_on else engaged
print(f"CORRECTNESS_OK={ok_json}  PATH_MATCHES_GIL_STATE={ok_path} "
      f"(expected {'serial' if gil_on else 'parallel'})")
sys.exit(0 if (ok_json and ok_path) else 1)
