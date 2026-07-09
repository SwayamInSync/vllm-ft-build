"""Runtime self-certification for free-threaded benchmarks.

The prior ``vllm_ft_bench`` throughput scripts never asserted the actual GIL
state of the interpreter, so a run that silently re-enabled the GIL (e.g. an
extension without free-threading support triggers an automatic re-enable) could
be reported as a "free-threaded" result. Every benchmark here begins by
emitting a ``RuntimeCertificate`` so each log self-identifies and a mismatch
between the requested and observed GIL state fails loudly.
"""

from __future__ import annotations

import dataclasses
import os
import sys
import sysconfig


@dataclasses.dataclass(frozen=True)
class RuntimeCertificate:
    """A snapshot of the interpreter's free-threading state."""

    python_version: str
    gil_disabled_build: bool
    """True if this is a free-threaded (``--disable-gil``) build."""
    gil_enabled_runtime: bool | None
    """``sys._is_gil_enabled()`` result, or None on interpreters lacking it."""
    python_gil_env: str | None
    """Raw value of the ``PYTHON_GIL`` environment variable, if set."""

    @property
    def is_free_threaded(self) -> bool:
        """True only if this is an FT build *and* the GIL is off right now."""
        return self.gil_disabled_build and self.gil_enabled_runtime is False

    def as_kv(self) -> str:
        """Render as a ``key=value`` block for grep-friendly logs."""
        return " ".join(
            f"{k}={v}" for k, v in dataclasses.asdict(self).items()
        )

    def __str__(self) -> str:
        state = "FREE-THREADED (GIL off)" if self.is_free_threaded else (
            "GIL ENABLED" if self.gil_enabled_runtime else "unknown"
        )
        return (
            f"[runtime] {state} | py={self.python_version} "
            f"ft_build={self.gil_disabled_build} "
            f"gil_runtime={self.gil_enabled_runtime} "
            f"PYTHON_GIL={self.python_gil_env}"
        )


def _is_gil_enabled() -> bool | None:
    fn = getattr(sys, "_is_gil_enabled", None)
    if fn is None:
        return None
    try:
        return bool(fn())
    except Exception:
        return None


def certify_runtime() -> RuntimeCertificate:
    """Capture the current interpreter free-threading state."""
    return RuntimeCertificate(
        python_version=sys.version.split()[0],
        gil_disabled_build=bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
        gil_enabled_runtime=_is_gil_enabled(),
        python_gil_env=os.environ.get("PYTHON_GIL"),
    )


def require_gil_state(expect_enabled: bool) -> RuntimeCertificate:
    """Return the certificate, or raise if the GIL state is not as expected.

    ``expect_enabled=False`` asserts a genuine free-threaded run (GIL off);
    ``expect_enabled=True`` asserts a GIL-on control run. This guards against
    the silent GIL re-enable that would invalidate an A/B comparison.
    """
    cert = certify_runtime()
    if cert.gil_enabled_runtime is None:
        raise RuntimeError(
            "sys._is_gil_enabled() unavailable: this interpreter cannot be "
            "certified for a free-threading benchmark (need CPython >= 3.13t)."
        )
    if cert.gil_enabled_runtime != expect_enabled:
        want = "enabled" if expect_enabled else "disabled"
        raise RuntimeError(
            f"GIL state mismatch: requested GIL {want} but "
            f"sys._is_gil_enabled()={cert.gil_enabled_runtime}. "
            f"Re-run with PYTHON_GIL={'1' if expect_enabled else '0'} on a "
            f"free-threaded build, and check that no imported extension "
            f"re-enabled the GIL. Certificate: {cert.as_kv()}"
        )
    return cert
