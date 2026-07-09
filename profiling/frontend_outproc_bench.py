#!/usr/bin/env python
"""Aggressive benchmark of the threaded OutputProcessor optimization.

Drives the REAL ``vllm.v1.engine.output_processor.OutputProcessor.process_outputs``
with realistic decode batches and compares three frontend execution models:

  serial   VLLM_FT_THREADED_OUTPUT unset -> original single-thread loop.
  ft       VLLM_FT_THREADED_OUTPUT=1     -> per-request CPU fanned across threads
                                            (the optimization), passed by reference.
  mp       serial loop PLUS the msgpack encode+decode that vLLM's multi-process
           frontend pays per step (MsgpackEncoder/Decoder), i.e. what the current
           multi-process architecture actually costs.

Workload: N registered requests, each emitting one new token per step for G
steps -- a saturated decode batch of size N. Reports processed tokens/s and
per-step latency for each model at each thread width, plus a correctness gate
(threaded detok text must byte-match the serial detok text).

Run under PYTHON_GIL=0 so the threaded model can actually parallelize.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from vllm_ft_profiling.certify import certify_runtime

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"


def make_engine_core_request(request_id, prompt_ids, max_tokens):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine import EngineCoreRequest

    sp = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        detokenize=True,
        output_kind=RequestOutputKind.DELTA,
    )
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=list(prompt_ids),
        mm_features=None,
        sampling_params=sp,
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        external_req_id=request_id,
    )


def build_workload(vocab, num_reqs, prompt_len, gen_len, seed=7):
    rng = random.Random(seed)
    hi = max(1, vocab - 1)
    reqs = []
    for r in range(num_reqs):
        prompt = [rng.randrange(0, hi) for _ in range(prompt_len)]
        gen = [rng.randrange(0, hi) for _ in range(gen_len)]
        reqs.append((f"req-{r:06d}", prompt, gen))
    return reqs


def make_processor(tokenizer, threaded, threads):
    """Construct an OutputProcessor with the FT flag set per this instance."""
    if threaded:
        os.environ["VLLM_FT_THREADED_OUTPUT"] = "1"
        os.environ["VLLM_FT_OUTPUT_THREADS"] = str(threads)
        os.environ["VLLM_FT_OUTPUT_MIN_BATCH"] = "1"
    else:
        os.environ.pop("VLLM_FT_THREADED_OUTPUT", None)
    from vllm.v1.engine.output_processor import OutputProcessor

    return OutputProcessor(tokenizer, log_stats=False)


def register(op, reqs):
    for rid, prompt, _gen in reqs:
        op.add_request(make_engine_core_request(rid, prompt, 100000), prompt=None)


def build_step_batches(reqs, gen_len):
    """Precompute the EngineCoreOutputs batch for each decode step."""
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs

    batches = []
    for step in range(gen_len):
        outs = [
            EngineCoreOutput(request_id=rid, new_token_ids=[gen[step]])
            for rid, _prompt, gen in reqs
        ]
        batches.append(EngineCoreOutputs(engine_index=0, outputs=outs, timestamp=0.0))
    return batches


def collect_texts(op):
    return {
        rid: rs.detokenizer.get_next_output_text(finished=True, delta=False)
        for rid, rs in op.request_states.items()
        if rs.detokenizer is not None
    }


def run_model(model, tokenizer, reqs, gen_len, threads):
    op = make_processor(tokenizer, threaded=(model == "ft"), threads=threads)
    register(op, reqs)
    batches = build_step_batches(reqs, gen_len)

    enc = dec = None
    if model == "mp":
        from vllm.v1.engine import EngineCoreOutputs
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

        enc = MsgpackEncoder()
        dec = MsgpackDecoder(EngineCoreOutputs)

    # Warm up (imports, first-batch effects) off the clock.
    warm = batches[0]
    if model == "mp":
        warm = dec.decode(enc.encode(warm))
    op.process_outputs(warm.outputs)

    t0 = time.perf_counter()
    for b in batches[1:]:
        if model == "mp":
            b = dec.decode(enc.encode(b))
        op.process_outputs(b.outputs)
    elapsed = time.perf_counter() - t0

    texts = collect_texts(op)
    if getattr(op, "_ft_pool", None) is not None:
        op._ft_pool.shutdown(wait=True)
    steps = gen_len - 1
    tokens = steps * len(reqs)
    return elapsed, tokens, texts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--batch-size", type=int, default=256,
                   help="Concurrent requests per decode step (batch size).")
    p.add_argument("--prompt-len", type=int, default=64)
    p.add_argument("--gen-len", type=int, default=64,
                   help="Decode steps to simulate.")
    p.add_argument("--threads", default="2,4,8")
    args = p.parse_args()

    cert = certify_runtime()
    print(cert, flush=True)
    print(f"RUNTIME {cert.as_kv()}", flush=True)

    from vllm.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(args.model)
    vocab = len(tokenizer)
    reqs = build_workload(vocab, args.batch_size, args.prompt_len, args.gen_len)
    print(
        f"[bench] batch_size={args.batch_size} prompt_len={args.prompt_len} "
        f"gen_len={args.gen_len} vocab={vocab}",
        flush=True,
    )

    # Correctness gate: serial vs ft must produce identical detok text.
    ser_el, ser_tok, ser_texts = run_model("serial", tokenizer, reqs, args.gen_len, 1)
    ft_el, ft_tok, ft_texts = run_model("ft", tokenizer, reqs, args.gen_len,
                                        int(args.threads.split(",")[-1]))
    mismatches = sum(1 for k in ser_texts if ser_texts.get(k) != ft_texts.get(k))
    print(
        f"CORRECTNESS serial_vs_ft mismatches={mismatches}/{len(ser_texts)} "
        f"{'OK' if mismatches == 0 else 'FAIL'}",
        flush=True,
    )

    ser_tps = ser_tok / ser_el
    print(
        f"RESULT model=serial threads=1 gil={cert.gil_enabled_runtime} "
        f"wall_s={ser_el:.4f} tokens_per_s={ser_tps:.1f} speedup_vs_serial=1.000",
        flush=True,
    )

    mp_el, mp_tok, _ = run_model("mp", tokenizer, reqs, args.gen_len, 1)
    mp_tps = mp_tok / mp_el
    print(
        f"RESULT model=mp threads=1 gil={cert.gil_enabled_runtime} "
        f"wall_s={mp_el:.4f} tokens_per_s={mp_tps:.1f} "
        f"speedup_vs_serial={mp_tps / ser_tps:.3f}",
        flush=True,
    )

    for w in [int(x) for x in args.threads.split(",") if x]:
        el, tok, _ = run_model("ft", tokenizer, reqs, args.gen_len, w)
        tps = tok / el
        print(
            f"RESULT model=ft threads={w} gil={cert.gil_enabled_runtime} "
            f"wall_s={el:.4f} tokens_per_s={tps:.1f} "
            f"speedup_vs_serial={tps / ser_tps:.3f} vs_mp={tps / mp_tps:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
