#!/usr/bin/env python
"""Direct threads-vs-processes comparison for a CPU-bound frontend workload.

Answers the specific question: on the frontend/dataplane CPU work, does
free-threaded multi-*threading* actually beat multi-*processing*?

Runs the same total ``output-build`` work (pure-Python RequestOutput /
CompletionOutput construction -- the universal per-request frontend cost) under
three execution models at each width W:

  single   one thread, no pool (baseline)
  threads  ThreadPoolExecutor(W) in ONE process  -> needs GIL off to parallelize
  procs    ProcessPoolExecutor(W), spawn          -> separate interpreters

For each we report steady-state throughput (pool warmed up, one-time startup
excluded) AND the process-pool startup tax separately, because that startup
cost -- re-importing the world in every worker -- plus per-worker memory
duplication is exactly the price multi-processing pays that in-process
free-threading avoids.

Run under PYTHON_GIL=0 to give threads a fair chance; the script self-certifies.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from vllm_ft_profiling.certify import certify_runtime


# Module-level so ProcessPoolExecutor (spawn) can pickle it.
def build_outputs_for_chunk(chunk):
    """Construct a RequestOutput/CompletionOutput per decode step for each seq.

    Imported inside so each spawned worker pays the realistic import cost.
    Returns only a small integer, so cross-process IPC of results is negligible
    -- this is the *best case* for multi-processing (coarse-grained, tiny
    return payload).
    """
    from vllm.outputs import CompletionOutput, RequestOutput

    total = 0
    for prompt_ids, gen_ids in chunk:
        running = []
        for i, tid in enumerate(gen_ids):
            running.append(tid)
            comp = CompletionOutput(
                index=0,
                text="",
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


def make_sequences(num_seqs, prompt_len, gen_len, seed=99):
    import random

    rng = random.Random(seed)
    return [
        (
            [rng.randrange(0, 40000) for _ in range(prompt_len)],
            [rng.randrange(0, 40000) for _ in range(gen_len)],
        )
        for _ in range(num_seqs)
    ]


def chunkify(seqs, w):
    return [seqs[i::w] for i in range(w)]


def time_single(seqs):
    t0 = time.perf_counter()
    build_outputs_for_chunk(seqs)
    return time.perf_counter() - t0


def time_threads(seqs, w):
    chunks = chunkify(seqs, w)
    with ThreadPoolExecutor(max_workers=w) as ex:
        # Warm up the pool (thread spawn) off the clock.
        list(ex.map(build_outputs_for_chunk, [[] for _ in range(w)]))
        t0 = time.perf_counter()
        list(ex.map(build_outputs_for_chunk, chunks))
        return time.perf_counter() - t0


def time_procs(seqs, w):
    chunks = chunkify(seqs, w)
    startup0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=w) as ex:
        # Warm up: force every worker to spawn + import vllm.outputs (the tax).
        list(ex.map(build_outputs_for_chunk, [[] for _ in range(w)]))
        startup = time.perf_counter() - startup0
        t0 = time.perf_counter()
        list(ex.map(build_outputs_for_chunk, chunks))
        steady = time.perf_counter() - t0
    return steady, startup


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-seqs", type=int, default=1024)
    p.add_argument("--prompt-len", type=int, default=64)
    p.add_argument("--gen-len", type=int, default=256)
    p.add_argument("--widths", default="4,8")
    args = p.parse_args()

    cert = certify_runtime()
    print(cert, flush=True)
    print(f"RUNTIME {cert.as_kv()}", flush=True)

    seqs = make_sequences(args.num_seqs, args.prompt_len, args.gen_len)
    total_tokens = args.num_seqs * args.gen_len
    widths = [int(x) for x in args.widths.split(",") if x]

    # Warm up one-time costs (import vllm.outputs -> torch, dataclass machinery,
    # allocator) BEFORE any timing, so the single-thread baseline is not
    # penalized for first-call import cost that the pooled runs amortize.
    build_outputs_for_chunk(make_sequences(8, args.prompt_len, args.gen_len))

    # Baseline: single thread.
    base_wall = time_single(seqs)
    base_tps = total_tokens / base_wall
    print(
        f"RESULT model=single width=1 gil={cert.gil_enabled_runtime} "
        f"wall_s={base_wall:.4f} tokens_per_s={base_tps:.1f} "
        f"speedup_vs_single=1.000 startup_s=0.000",
        flush=True,
    )

    for w in widths:
        th_wall = time_threads(seqs, w)
        th_tps = total_tokens / th_wall
        print(
            f"RESULT model=threads width={w} gil={cert.gil_enabled_runtime} "
            f"wall_s={th_wall:.4f} tokens_per_s={th_tps:.1f} "
            f"speedup_vs_single={th_tps / base_tps:.3f} startup_s=0.000",
            flush=True,
        )

        pr_wall, pr_startup = time_procs(seqs, w)
        pr_tps = total_tokens / pr_wall
        print(
            f"RESULT model=procs width={w} gil={cert.gil_enabled_runtime} "
            f"wall_s={pr_wall:.4f} tokens_per_s={pr_tps:.1f} "
            f"speedup_vs_single={pr_tps / base_tps:.3f} startup_s={pr_startup:.3f}",
            flush=True,
        )

        ratio = th_tps / pr_tps if pr_tps else float("nan")
        print(
            f"COMPARE width={w} threads_vs_procs_throughput={ratio:.3f} "
            f"proc_startup_tax_s={pr_startup:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
