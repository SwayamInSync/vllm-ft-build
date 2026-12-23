"""Tests for the free-threaded per-thread tokenizer option in tokenizers/hf.py.

The stock ``maybe_make_thread_pool`` routes every public tokenizer call through a
shared ``queue.Queue``. Its unbounded ``put`` cannot block on capacity, but it
still takes the queue mutex and notifies a waiter on every call. Profiling the
FT frontend showed that ``put`` as the single hottest raw line on the shard
threads. ``VLLM_FT_TOKENIZER_THREADLOCAL=1`` gives each calling thread its own
private tokenizer copy, eliminating the shared-queue traffic.

These tests assert (a) the option is off by default and the shared pool is used,
(b) with the option on decode is correct and never touches the shared queue, and
(c) it is correct under concurrent multi-threaded use.
"""
import os
import queue
import threading

import pytest

os.environ.setdefault("HF_HOME", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

_TEXT = "Hello world, this is a test of detokenization under threads."


def _load_fast():
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    try:
        tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
    except Exception as exc:  # noqa: BLE001 - environment without the cache
        pytest.skip(f"tokenizer unavailable offline: {exc}")
    if not isinstance(tok, PreTrainedTokenizerFast):
        pytest.skip("SmolLM2 tokenizer is not a fast tokenizer here")
    return tok


def _count_pool_puts(monkeypatch):
    counter = {"n": 0}
    orig_put = queue.Queue.put

    def counting_put(self, item, *a, **k):
        counter["n"] += 1
        return orig_put(self, item, *a, **k)

    monkeypatch.setattr(queue.Queue, "put", counting_put)
    return counter


def test_default_uses_shared_pool(monkeypatch):
    """Unset flag: one pool put per decode (the tokenizer is returned)."""
    from vllm.tokenizers import hf

    monkeypatch.delenv("VLLM_FT_TOKENIZER_THREADLOCAL", raising=False)
    ids = _load_fast().encode(_TEXT)
    expected = _load_fast().decode(ids)

    tok = _load_fast()
    hf.maybe_make_thread_pool(tok, copies=2)
    counter = _count_pool_puts(monkeypatch)  # start counting after construction
    counter["n"] = 0
    for _ in range(50):
        assert tok.decode(ids) == expected
    assert counter["n"] == 50  # every borrow returns to the shared queue


def test_threadlocal_skips_shared_pool(monkeypatch):
    """Flag on: decode is correct and never puts back to the shared queue."""
    from vllm.tokenizers import hf

    ids = _load_fast().encode(_TEXT)
    expected = _load_fast().decode(ids)

    monkeypatch.setenv("VLLM_FT_TOKENIZER_THREADLOCAL", "1")
    tok = _load_fast()
    hf.maybe_make_thread_pool(tok, copies=2)
    counter = _count_pool_puts(monkeypatch)  # start counting after construction
    counter["n"] = 0
    for _ in range(50):
        assert tok.decode(ids) == expected
    assert counter["n"] == 0  # per-thread copy: no shared-queue traffic


def test_threadlocal_multithreaded_correct(monkeypatch):
    """Flag on: concurrent decode from several threads stays correct."""
    from vllm.tokenizers import hf

    ids = _load_fast().encode(_TEXT)
    expected = _load_fast().decode(ids)

    monkeypatch.setenv("VLLM_FT_TOKENIZER_THREADLOCAL", "1")
    tok = _load_fast()
    hf.maybe_make_thread_pool(tok, copies=1)

    errors: list[str] = []
    barrier = threading.Barrier(4)

    def work():
        barrier.wait()
        for _ in range(100):
            if tok.decode(ids) != expected:
                errors.append("mismatch")

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
