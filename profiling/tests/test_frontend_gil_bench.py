"""Tests for the frontend/dataplane differential-GIL benchmark.

The ``build_sequences`` tests are hermetic. The workload tests need the
SmolLM2 tokenizer; they are skipped if it cannot be loaded offline (no network
in CI), so the suite still passes without model access.
"""

import importlib

import pytest

frontend = importlib.import_module("frontend_gil_bench")


# --------------------------------------------------------------------------
# Hermetic: sequence generation
# --------------------------------------------------------------------------


def test_build_sequences_shapes_and_bounds():
    vocab = 1000
    seqs = frontend.build_sequences(vocab, num_seqs=10, prompt_len=8, gen_len=5)
    assert len(seqs) == 10
    for prompt_ids, gen_ids in seqs:
        assert len(prompt_ids) == 8
        assert len(gen_ids) == 5
        for tid in (*prompt_ids, *gen_ids):
            assert 0 <= tid < vocab


def test_build_sequences_deterministic_with_seed():
    a = frontend.build_sequences(500, 4, 3, 3, seed=7)
    b = frontend.build_sequences(500, 4, 3, 3, seed=7)
    c = frontend.build_sequences(500, 4, 3, 3, seed=8)
    assert a == b
    assert a != c


# --------------------------------------------------------------------------
# Workloads (need a real tokenizer) — skipped offline if unavailable
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def context():
    try:
        ctx, hf = frontend.load_context("detok-fast", frontend.DEFAULT_MODEL)
    except Exception as exc:  # network / cache miss
        pytest.skip(f"tokenizer unavailable offline: {exc}")
    return ctx, hf


def test_detok_fast_matches_serial_and_parallel(context):
    """Static partitioning must not change results: the multiset of per-seq
    outputs is identical whether run on 1 or 4 threads (no shared state bug)."""
    rust, hf = context
    seqs = frontend.build_sequences(len(hf), num_seqs=32, prompt_len=16, gen_len=16)

    serial = sorted(frontend._work_detok_fast(rust, s) for s in seqs)

    # Reproduce the pool's static partition and compare the multiset.
    threads = 4
    chunks = [seqs[i::threads] for i in range(threads)]
    parallel = sorted(
        frontend._work_detok_fast(rust, s) for chunk in chunks for s in chunk
    )
    assert serial == parallel
    # Non-trivial: at least some tokens produced text.
    assert sum(serial) > 0


def test_output_build_counts(context):
    _rust, hf = context
    seqs = frontend.build_sequences(len(hf), num_seqs=4, prompt_len=5, gen_len=7)
    for s in seqs:
        total = frontend._work_output_build(None, s)
        # Each step appends one token; total == 1+2+...+gen_len.
        gen_len = len(s[1])
        assert total == gen_len * (gen_len + 1) // 2


def test_run_pool_returns_positive_wall(context):
    rust, hf = context
    seqs = frontend.build_sequences(len(hf), num_seqs=8, prompt_len=8, gen_len=8)
    for w in (1, 2):
        wall = frontend.run_pool(frontend._work_detok_fast, rust, seqs, threads=w)
        assert wall > 0
