"""vLLM free-threaded profiling harness.

Reusable utilities for benchmarking vLLM's CPU-side (frontend/dataplane and
engine) components under free-threaded CPython 3.14t, with a focus on the
differential-GIL method: run the *same* interpreter under ``PYTHON_GIL=1`` and
``PYTHON_GIL=0`` and attribute any speedup to free-threading.
"""

from vllm_ft_profiling.certify import (
    RuntimeCertificate,
    certify_runtime,
    require_gil_state,
)

__all__ = [
    "RuntimeCertificate",
    "certify_runtime",
    "require_gil_state",
]
