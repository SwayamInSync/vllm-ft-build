#!/usr/bin/env python
"""Differential-GIL benchmark for vLLM's frontend / dataplane CPU hot paths.

Cost-center B in the free-threading investigation: the per-token, per-request
Python/Rust work that vLLM's frontend runs *outside* the GPU step, which today
is confined to a single frontend process. This work scales with token/request
*rate*, not GPU speed, so it is the most GPU-independent place a free-threaded
runtime could pay off on modest hardware.

Three workloads, each a faithful slice of the real code path:

  detok-fast    ``tokenizers.decoders.DecodeStream.step(tok, id)`` per generated
                token -- exactly what ``FastIncrementalDetokenizer`` calls
                (vllm/v1/engine/detokenizer.py). Rust/PyO3: this benchmark
                answers whether that step releases the GIL.
  detok-slow    ``vllm.tokenizers.detokenizer_utils.detokenize_incrementally``
                per generated token -- the pure-Python ``SlowIncrementalDetokenizer``
                fallback. Pure Python: expected to be GIL-bound.
  output-build  construct ``CompletionOutput`` + ``RequestOutput`` per step --
                the pure-Python object churn in ``OutputProcessor.process_outputs``.

Method: build S independent sequences (prompt + G generated token ids), then
detokenize / build outputs for all of them across a ``ThreadPoolExecutor`` of
width W. A single process is either GIL-on or GIL-off, so the free-threading
*differential* comes from running this script twice (see run_frontend_sweep.sh)
under ``PYTHON_GIL=1`` vs ``PYTHON_GIL=0``. Within one run we report scaling
vs. W=1 so a GIL-on run visibly fails to scale while a GIL-off run scales.

Every run self-certifies its GIL state (fixes the prior repo's rigor gap).
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# Ensure the local package is importable when run as a script.
sys.path.insert(0, __file__.rsplit("/", 1)[0])

from vllm_ft_profiling.certify import certify_runtime, require_gil_state

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"


# ---------------------------------------------------------------------------
# Workload data
# ---------------------------------------------------------------------------


def build_sequences(vocab_size, num_seqs, prompt_len, gen_len, seed=1234):
    """Return a list of (prompt_ids, gen_ids) with random in-vocab token ids.

    Random ids exercise the detokenizer across the whole vocab (including
    multi-byte / byte-fallback pieces), which is the realistic stress on the
    UTF-8 buffering logic. Each sequence is independent so worker threads share
    no mutable state.
    """
    rng = random.Random(seed)
    # Keep ids clear of the very top of the vocab where many tokenizers place
    # special/added tokens, so the bulk of work is ordinary piece decoding.
    hi = max(1, vocab_size - 1)
    seqs = []
    for _ in range(num_seqs):
        prompt_ids = [rng.randrange(0, hi) for _ in range(prompt_len)]
        gen_ids = [rng.randrange(0, hi) for _ in range(gen_len)]
        seqs.append((prompt_ids, gen_ids))
    return seqs


# ---------------------------------------------------------------------------
# Per-sequence work functions (one call = fully process one sequence)
# ---------------------------------------------------------------------------


def _work_detok_fast(rust_tokenizer, seq):
    """Prime a DecodeStream with the prompt, then step every generated token.

    Mirrors FastIncrementalDetokenizer: one DecodeStream per request, primed
    via native prefill, then ``stream.step(tok, id)`` per decode token.
    """
    import tokenizers.decoders as _dec

    prompt_ids, gen_ids = seq
    stream = _dec.DecodeStream(ids=prompt_ids, skip_special_tokens=False)
    out_len = 0
    for tid in gen_ids:
        piece = stream.step(rust_tokenizer, tid)
        if piece:
            out_len += len(piece)
    return out_len


def _work_detok_slow(hf_tokenizer, seq):
    """Pure-Python incremental detok via vLLM's detokenize_incrementally.

    Mirrors SlowIncrementalDetokenizer: maintain prev_tokens / offsets and call
    detokenize_incrementally once per decode token.
    """
    from vllm.tokenizers.detokenizer_utils import detokenize_incrementally

    prompt_ids, gen_ids = seq
    all_ids = list(prompt_ids)
    prev_tokens = None
    prefix_offset = 0
    read_offset = 0
    out_len = 0
    for tid in gen_ids:
        all_ids.append(tid)
        prev_tokens, new_text, prefix_offset, read_offset = detokenize_incrementally(
            hf_tokenizer,
            all_ids,
            prev_tokens,
            prefix_offset,
            read_offset,
            skip_special_tokens=False,
        )
        out_len += len(new_text)
    return out_len


def _work_output_build(_unused, seq):
    """Build a RequestOutput/CompletionOutput per decode step.

    Mirrors the pure-Python object construction in OutputProcessor: on each
    step a CompletionOutput (with the running token_ids) is wrapped in a
    RequestOutput. This is object-allocation / refcount churn, the classic
    GIL-bound frontend cost.
    """
    from vllm.outputs import CompletionOutput, RequestOutput

    prompt_ids, gen_ids = seq
    running = []
    total = 0
    for i, tid in enumerate(gen_ids):
        running.append(tid)
        comp = CompletionOutput(
            index=0,
            text="",  # detok text handled by the detok workloads
            token_ids=list(running),
            cumulative_logprob=None,
            logprobs=None,
            finish_reason="stop" if i == len(gen_ids) - 1 else None,
        )
        ro = RequestOutput(
            request_id="r",
            prompt=None,
            prompt_token_ids=prompt_ids,
            prompt_logprobs=None,
            outputs=[comp],
            finished=comp.finish_reason is not None,
        )
        total += len(ro.outputs[0].token_ids)
    return total


WORKLOADS = {
    "detok-fast": _work_detok_fast,
    "detok-slow": _work_detok_slow,
    "output-build": _work_output_build,
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_pool(work_fn, ctx, seqs, threads):
    """Process every sequence across ``threads`` workers; return wall seconds.

    Sequences are statically partitioned so there is no shared queue/lock on
    the hot path -- any failure to scale is due to the GIL, not coordination.
    """
    if threads == 1:
        t0 = time.perf_counter()
        for s in seqs:
            work_fn(ctx, s)
        return time.perf_counter() - t0

    chunks = [seqs[i::threads] for i in range(threads)]

    def run_chunk(chunk):
        for s in chunk:
            work_fn(ctx, s)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(run_chunk, chunks))
    return time.perf_counter() - t0


def load_context(workload, model):
    """Load the object each work_fn needs (tokenizer, or None)."""
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(model)
    if workload == "detok-fast":
        # FastIncrementalDetokenizer uses the backing Rust Tokenizer.
        rust = getattr(hf, "_tokenizer", None) or hf.backend_tokenizer
        return rust, hf
    if workload == "detok-slow":
        return hf, hf
    return None, hf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workload", choices=sorted(WORKLOADS), default="detok-fast")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--num-seqs", type=int, default=512)
    p.add_argument("--prompt-len", type=int, default=64)
    p.add_argument("--gen-len", type=int, default=128)
    p.add_argument(
        "--threads",
        type=str,
        default="1,2,4,8,16",
        help="Comma-separated thread-pool widths to sweep.",
    )
    p.add_argument("--warmup-seqs", type=int, default=16)
    p.add_argument(
        "--expect-gil",
        choices=["on", "off", "any"],
        default="any",
        help="Assert the runtime GIL state (fails loudly on mismatch).",
    )
    args = p.parse_args()

    # 1. Self-certify the runtime.
    if args.expect_gil == "any":
        cert = certify_runtime()
    else:
        cert = require_gil_state(expect_enabled=(args.expect_gil == "on"))
    print(cert, flush=True)
    print(f"RUNTIME {cert.as_kv()}", flush=True)

    work_fn = WORKLOADS[args.workload]
    ctx, hf = load_context(args.workload, args.model)
    vocab_size = len(hf)
    threads_list = [int(x) for x in args.threads.split(",") if x]

    seqs = build_sequences(
        vocab_size, args.num_seqs, args.prompt_len, args.gen_len
    )
    total_gen_tokens = args.num_seqs * args.gen_len

    print(
        f"[bench] workload={args.workload} model={args.model} "
        f"vocab={vocab_size} seqs={args.num_seqs} prompt_len={args.prompt_len} "
        f"gen_len={args.gen_len} total_gen_tokens={total_gen_tokens}",
        flush=True,
    )

    # 2. Warm up (import cost, tokenizer caches, JIT) off the clock.
    warm = build_sequences(vocab_size, args.warmup_seqs, args.prompt_len, args.gen_len)
    run_pool(work_fn, ctx, warm, threads=1)

    # 3. Sweep thread widths; report scaling vs. W=1.
    base = None
    for w in threads_list:
        wall = run_pool(work_fn, ctx, seqs, threads=w)
        tps = total_gen_tokens / wall if wall > 0 else float("inf")
        if base is None:
            base = tps
        scaling = tps / base if base else float("nan")
        print(
            f"RESULT workload={args.workload} "
            f"gil_runtime={cert.gil_enabled_runtime} threads={w} "
            f"seqs={args.num_seqs} gen_len={args.gen_len} "
            f"tokens={total_gen_tokens} wall_s={wall:.4f} "
            f"tokens_per_s={tps:.1f} scaling_vs_w1={scaling:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
