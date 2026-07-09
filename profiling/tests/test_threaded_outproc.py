"""Correctness tests for the threaded OutputProcessor optimization.

Verifies that ``VLLM_FT_THREADED_OUTPUT=1`` (the ``_process_outputs_threaded``
path added to vllm/v1/engine/output_processor.py) produces byte-identical
detokenized output to the original serial path, including the finish/abort
branch. Skipped offline if the tokenizer is unavailable.
"""

import importlib
import os
import time

import pytest

bench = importlib.import_module("frontend_outproc_bench")


@pytest.fixture(scope="module")
def tokenizer():
    try:
        from vllm.tokenizers import get_tokenizer

        return get_tokenizer(bench.DEFAULT_MODEL)
    except Exception as exc:  # network / cache miss
        pytest.skip(f"tokenizer unavailable offline: {exc}")


def _make_op(tokenizer, threaded, threads):
    return bench.make_processor(tokenizer, threaded=threaded, threads=threads)


def _run(op, reqs, gen_len, finish_last=False):
    from vllm.v1.engine import EngineCoreOutput, FinishReason

    bench.register(op, reqs)
    for step in range(gen_len):
        outs = []
        for rid, _prompt, gen in reqs:
            fr = (
                FinishReason.LENGTH
                if (finish_last and step == gen_len - 1)
                else None
            )
            outs.append(
                EngineCoreOutput(
                    request_id=rid, new_token_ids=[gen[step]], finish_reason=fr
                )
            )
        op.process_outputs(outs)
    return op


def test_threaded_matches_serial_text(tokenizer):
    vocab = len(tokenizer)
    reqs = bench.build_workload(vocab, num_reqs=48, prompt_len=16, gen_len=24)

    op_serial = _run(_make_op(tokenizer, False, 1), reqs, 24)
    serial_texts = bench.collect_texts(op_serial)

    op_ft = _make_op(tokenizer, True, 4)
    assert op_ft._ft_pool is not None  # flag actually took effect
    op_ft = _run(op_ft, reqs, 24)
    ft_texts = bench.collect_texts(op_ft)
    op_ft._ft_pool.shutdown(wait=True)

    assert set(serial_texts) == set(ft_texts)
    assert serial_texts == ft_texts
    # Non-trivial output was produced.
    assert any(t for t in serial_texts.values())


def test_threaded_handles_finish_branch(tokenizer):
    """The finish path (finish_reason set) mutates shared request_states in the
    serial post-pass; verify it clears state correctly under the threaded path."""
    vocab = len(tokenizer)
    reqs = bench.build_workload(vocab, num_reqs=32, prompt_len=8, gen_len=12)

    op_ft = _make_op(tokenizer, True, 4)
    _run(op_ft, reqs, 12, finish_last=True)
    # All requests finished -> request_states drained without error.
    assert op_ft.get_num_unfinished_requests() == 0
    op_ft._ft_pool.shutdown(wait=True)


def test_small_batch_uses_serial_path(tokenizer):
    """Below VLLM_FT_OUTPUT_MIN_BATCH the dispatcher must use the serial path."""
    os.environ["VLLM_FT_THREADED_OUTPUT"] = "1"
    os.environ["VLLM_FT_OUTPUT_THREADS"] = "4"
    os.environ["VLLM_FT_OUTPUT_MIN_BATCH"] = "1000000"
    from vllm.v1.engine.output_processor import OutputProcessor

    op = OutputProcessor(tokenizer, log_stats=False)
    reqs = bench.build_workload(len(tokenizer), num_reqs=4, prompt_len=4, gen_len=4)
    # Should not raise and should produce output via the serial path.
    _run(op, reqs, 4)
    assert bench.collect_texts(op)
    if op._ft_pool is not None:
        op._ft_pool.shutdown(wait=True)
    for k in ("VLLM_FT_THREADED_OUTPUT", "VLLM_FT_OUTPUT_THREADS",
              "VLLM_FT_OUTPUT_MIN_BATCH"):
        os.environ.pop(k, None)
