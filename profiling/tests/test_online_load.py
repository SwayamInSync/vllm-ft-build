"""Hermetic tests for the online load generator and its analysis.

These do not require a running server: they cover the metric math, result
formatting, and the differential parser.
"""

import importlib

online = importlib.import_module("online_load")
analyze = importlib.import_module("analyze_online")


def test_pct_basic():
    vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert online._pct(vals, 0.0) == 1
    assert online._pct(vals, 1.0) == 10
    # p50 lands on the middle-ish element (nearest-rank rounding).
    assert 5 <= online._pct(vals, 0.5) <= 6


def test_pct_empty_is_nan():
    import math

    assert math.isnan(online._pct([], 0.5))


def test_format_result_contains_key_metrics():
    r = {
        "concurrency": 8,
        "requested": 100,
        "completed": 100,
        "failed": 0,
        "wall_s": 2.0,
        "req_per_s": 50.0,
        "out_tok_per_s": 6400.0,
        "tok_per_req": 128.0,
        "ttft_p50": 0.012,
        "ttft_p99": 0.030,
        "itl_p50": 0.001,
        "itl_p99": 0.004,
        "e2e_p50": 0.25,
        "e2e_p99": 0.40,
    }
    s = online.format_result(r)
    assert s.startswith("RESULT ")
    for key in ("concurrency=8", "req_per_s=50.00", "ttft_p50=", "e2e_p99="):
        assert key in s


def test_reqresult_defaults():
    r = online.ReqResult()
    assert r.ttft is None
    assert r.itls == []
    assert r.out_tokens == 0
    assert r.ok is False


def test_analyze_num_parser_strips_units():
    assert analyze._num("12.5ms") == 12.5
    assert analyze._num("0.40s") == 0.40
    assert analyze._num("50.00") == 50.0
    assert analyze._num(None) is None


def test_analyze_parse_roundtrip(tmp_path):
    log = tmp_path / "c.log"
    log.write_text(
        "noise\n"
        "RESULT concurrency=8 requested=100 completed=100 failed=0 "
        "wall_s=2.000 req_per_s=50.00 out_tok_per_s=6400.0 "
        "ttft_p50=12.0ms ttft_p99=30.0ms itl_p50=1.00ms itl_p99=4.00ms "
        "e2e_p50=0.250s e2e_p99=0.400s\n"
    )
    rows = analyze.parse(str(log))
    assert set(rows) == {8}
    assert rows[8]["req_per_s"] == "50.00"
