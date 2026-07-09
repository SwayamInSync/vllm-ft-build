#!/usr/bin/env python
"""Async streaming load generator for the vLLM OpenAI server.

Phase 3 of the free-threading investigation: measure whether the frontend /
dataplane free-threading wins seen in ``frontend_gil_bench.py`` (cost-center B)
convert to *end-to-end serving* wins. Drives the server's ``/v1/completions``
endpoint with ``stream=True`` at a configurable concurrency and reports the
metrics that expose frontend cost:

  - throughput: completed req/s and output tokens/s
  - TTFT  (time to first token) p50/p99
  - ITL   (inter-token latency)  p50/p99
  - E2E   (end-to-end latency)   p50/p99

This script measures the *client* side only; the server's GIL state is recorded
by ``serve_launch.sh`` at start-up. Run the whole thing twice (PYTHON_GIL=1 vs
0) via ``run_online_sweep.sh`` to get the differential.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import aiohttp


def _pct(values, q):
    if not values:
        return float("nan")
    values = sorted(values)
    k = max(0, min(len(values) - 1, int(round(q * (len(values) - 1)))))
    return values[k]


class ReqResult:
    __slots__ = ("ttft", "e2e", "itls", "out_tokens", "ok", "error")

    def __init__(self):
        self.ttft = None
        self.e2e = None
        self.itls = []
        self.out_tokens = 0
        self.ok = False
        self.error = None


async def one_request(session, url, model, prompt, max_tokens, logprobs=0) -> ReqResult:
    """Issue one streaming completion; time first token and inter-token gaps."""
    res = ReqResult()
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
    }
    if logprobs:
        # Request top-N logprobs per token: heavy per-token frontend work
        # (LogprobsProcessor) and a large serialization payload for the
        # multi-process path.
        payload["logprobs"] = logprobs
    start = time.perf_counter()
    last = start
    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                res.error = f"HTTP {resp.status}: {(await resp.text())[:200]}"
                return res
            async for raw in resp.content:
                line = raw.decode("utf-8", "ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                text = choices[0].get("text", "")
                if text == "":
                    continue
                now = time.perf_counter()
                if res.ttft is None:
                    res.ttft = now - start
                else:
                    res.itls.append(now - last)
                last = now
                res.out_tokens += 1
        res.e2e = time.perf_counter() - start
        res.ok = res.ttft is not None
    except Exception as exc:  # noqa: BLE001 - report, don't crash the sweep
        res.error = repr(exc)
    return res


async def run_concurrency(session, url, model, prompt, max_tokens, num_requests,
                          concurrency, logprobs=0) -> list:
    """Run ``num_requests`` with at most ``concurrency`` in flight; return raw
    ReqResult list (aggregation happens in the caller so results from multiple
    client threads can be merged)."""
    sem = asyncio.Semaphore(concurrency)
    results: list[ReqResult] = []

    async def worker():
        async with sem:
            results.append(
                await one_request(session, url, model, prompt, max_tokens, logprobs)
            )

    await asyncio.gather(*(worker() for _ in range(num_requests)))
    return results


def _client_thread(url, model, prompt, max_tokens, num_requests, concurrency,
                   logprobs, timeout, out_list, idx):
    """One client OS thread: own event loop + own aiohttp session.

    Free-threading lets N of these parse their SSE streams on separate cores in
    parallel, so the benchmark client does not become the bottleneck at high
    concurrency / heavy payloads (which corrupted the single-loop measurements).
    """
    async def _run():
        to = aiohttp.ClientTimeout(total=timeout)
        conn = aiohttp.TCPConnector(limit=0)
        async with aiohttp.ClientSession(timeout=to, connector=conn) as sess:
            return await run_concurrency(
                sess, url, model, prompt, max_tokens, num_requests,
                concurrency, logprobs,
            )

    out_list[idx] = asyncio.run(_run())


def measure(url, model, prompt, max_tokens, num_requests, concurrency, logprobs,
            timeout, client_threads):
    """Drive the workload across ``client_threads`` threads and aggregate.

    concurrency and num_requests are split evenly across threads so total
    in-flight ~= concurrency and total requests ~= num_requests.
    """
    import threading

    ct = max(1, client_threads)
    per_conc = max(1, concurrency // ct)
    per_reqs = max(1, num_requests // ct)
    out: list = [None] * ct
    threads = [
        threading.Thread(
            target=_client_thread,
            args=(url, model, prompt, max_tokens, per_reqs, per_conc, logprobs,
                  timeout, out, i),
            name=f"loadgen-{i}",
        )
        for i in range(ct)
    ]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    results: list[ReqResult] = []
    for part in out:
        if part:
            results.extend(part)

    ok = [r for r in results if r.ok]
    ttfts = [r.ttft for r in ok if r.ttft is not None]
    e2es = [r.e2e for r in ok if r.e2e is not None]
    itls = [x for r in ok for x in r.itls]
    out_tokens = sum(r.out_tokens for r in ok)
    total_conc = per_conc * ct
    completed = len(ok)
    # Sanity: tokens/request should be near max_tokens (ignore_eos). Flag if not.
    tok_per_req = (out_tokens / completed) if completed else 0.0
    return {
        "concurrency": total_conc,
        "requested": per_reqs * ct,
        "completed": completed,
        "failed": len(results) - completed,
        "wall_s": wall,
        "req_per_s": completed / wall if wall else 0.0,
        "out_tok_per_s": out_tokens / wall if wall else 0.0,
        "tok_per_req": tok_per_req,
        "ttft_p50": _pct(ttfts, 0.50),
        "ttft_p99": _pct(ttfts, 0.99),
        "itl_p50": _pct(itls, 0.50),
        "itl_p99": _pct(itls, 0.99),
        "e2e_p50": _pct(e2es, 0.50),
        "e2e_p99": _pct(e2es, 0.99),
        "first_error": next((r.error for r in results if r.error), None),
    }


def format_result(r) -> str:
    warn = ""
    # tok_per_req far below the requested max_tokens signals a client-side
    # measurement problem (the load generator can't keep up with the streams).
    if r.get("tok_per_req") is not None and r.get("_max_tokens"):
        if r["tok_per_req"] < 0.6 * r["_max_tokens"]:
            warn = (
                f"  !! WARNING: tok_per_req={r['tok_per_req']:.1f} << max_tokens="
                f"{r['_max_tokens']} — client likely bottlenecked; add --client-threads."
            )
    return (
        "RESULT "
        f"concurrency={r['concurrency']} requested={r['requested']} "
        f"completed={r['completed']} failed={r['failed']} "
        f"wall_s={r['wall_s']:.3f} req_per_s={r['req_per_s']:.2f} "
        f"out_tok_per_s={r['out_tok_per_s']:.1f} tok_per_req={r.get('tok_per_req', 0):.1f} "
        f"ttft_p50={r['ttft_p50']*1000:.1f}ms ttft_p99={r['ttft_p99']*1000:.1f}ms "
        f"itl_p50={r['itl_p50']*1000:.2f}ms itl_p99={r['itl_p99']*1000:.2f}ms "
        f"e2e_p50={r['e2e_p50']:.3f}s e2e_p99={r['e2e_p99']:.3f}s" + warn
    )


def run_all(args):
    url = args.base_url.rstrip("/") + "/v1/completions"
    prompt = "Tell me a long detailed story about a robot who learns to paint."
    concs = [int(x) for x in args.concurrency.split(",") if x]
    # Warm up (triggers any lazy server-side compile / first-batch effects).
    measure(
        url, args.model, prompt, args.max_tokens,
        num_requests=max(2, concs[0]), concurrency=concs[0], logprobs=args.logprobs,
        timeout=args.timeout, client_threads=args.client_threads,
    )
    for c in concs:
        r = measure(
            url, args.model, prompt, args.max_tokens,
            num_requests=args.num_requests, concurrency=c, logprobs=args.logprobs,
            timeout=args.timeout, client_threads=args.client_threads,
        )
        r["_max_tokens"] = args.max_tokens
        print(format_result(r), flush=True)
        if r["failed"]:
            print(f"  (first_error: {r['first_error']})", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    p.add_argument("--num-requests", type=int, default=200)
    p.add_argument("--concurrency", default="1,8,32,64")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--logprobs", type=int, default=0,
                   help="Request top-N logprobs per token (0=off; heavy frontend work).")
    p.add_argument("--client-threads", type=int, default=1,
                   help="Spread load across N client OS threads (own event loop "
                        "each) so the load generator is not the bottleneck at high "
                        "concurrency / with logprobs. Use >=4 for conc>=128.")
    args = p.parse_args()
    run_all(args)


if __name__ == "__main__":
    main()
