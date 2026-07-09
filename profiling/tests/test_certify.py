"""Hermetic tests for the runtime self-certification module."""

import sys

from vllm_ft_profiling.certify import (
    RuntimeCertificate,
    certify_runtime,
    require_gil_state,
)


def test_certify_runtime_matches_interpreter():
    cert = certify_runtime()
    assert isinstance(cert, RuntimeCertificate)
    assert cert.python_version == sys.version.split()[0]
    # gil_enabled_runtime must agree with sys._is_gil_enabled() when present.
    fn = getattr(sys, "_is_gil_enabled", None)
    if fn is not None:
        assert cert.gil_enabled_runtime == bool(fn())
    else:
        assert cert.gil_enabled_runtime is None


def test_is_free_threaded_property():
    cert = certify_runtime()
    expected = cert.gil_disabled_build and cert.gil_enabled_runtime is False
    assert cert.is_free_threaded == expected


def test_as_kv_roundtrip_keys():
    cert = certify_runtime()
    kv = cert.as_kv()
    for key in (
        "python_version",
        "gil_disabled_build",
        "gil_enabled_runtime",
        "python_gil_env",
    ):
        assert key + "=" in kv


def test_require_gil_state_matches_current():
    """require_gil_state must accept the actual current GIL state and reject
    the opposite, so an A/B run fails loudly on a mismatch."""
    fn = getattr(sys, "_is_gil_enabled", None)
    if fn is None:
        # Pre-3.13t interpreter: require_gil_state cannot certify at all.
        try:
            require_gil_state(expect_enabled=True)
        except RuntimeError:
            return
        raise AssertionError("expected RuntimeError on non-FT interpreter")

    current = bool(fn())
    # Correct expectation passes and returns a certificate.
    cert = require_gil_state(expect_enabled=current)
    assert cert.gil_enabled_runtime == current
    # Opposite expectation must raise.
    try:
        require_gil_state(expect_enabled=not current)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError on GIL-state mismatch")
