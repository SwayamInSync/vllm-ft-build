#!/usr/bin/env python
"""Benchmark non-streaming OpenAI completions with exact token counts."""

from __future__ import annotations

import argparse
import asyncio
import random
import re
import statistics
import time

import aiohttp


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percent)
    return ordered[index]


async def run(args: argparse.Namespace) -> None:
    from vllm.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(args.model)
    vocab_size = len(tokenizer)
    rng = random.Random(args.seed)
    prompts = [
        [rng.randrange(0, vocab_size) for _ in range(args.input_len)]
        for _ in range(args.num_prompts)
    ]
    payloads = [
        {
            "model": args.model,
            "prompt": prompt,
            "max_tokens": args.output_len,
            "temperature": 0,
            "ignore_eos": True,
            "add_special_tokens": False,
            "stream": False,
            "logprobs": args.logprobs,
            "prompt_logprobs": args.prompt_logprobs,
            "n": args.n,
            "seed": args.seed + index,
        }
        for index, prompt in enumerate(prompts)
    ]

    expected_completion_tokens = args.output_len * args.n
    completion_pattern = re.compile(
        rb'"completion_tokens"\s*:\s*'
        + str(expected_completion_tokens).encode()
        + rb"(?:[,}])"
    )
    prompt_pattern = re.compile(
        rb'"prompt_tokens"\s*:\s*'
        + str(args.input_len).encode()
        + rb"(?:[,}])"
    )

    semaphore = asyncio.Semaphore(args.concurrency)
    latencies: list[float] = []
    response_bytes = 0
    errors: list[str] = []
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(
        limit=args.concurrency,
        force_close=args.force_close,
    )

    async with aiohttp.ClientSession(
        timeout=timeout,
        connector=connector,
    ) as session:

        async def issue(index: int, payload: dict) -> int:
            async with semaphore:
                start = time.perf_counter()
                try:
                    async with session.post(
                        f"http://127.0.0.1:{args.port}/v1/completions",
                        json=payload,
                    ) as response:
                        body = await response.read()
                        latency = time.perf_counter() - start
                        if response.status != 200:
                            errors.append(
                                f"request {index}: HTTP {response.status}: "
                                f"{body[:300]!r}"
                            )
                            return 0
                        if completion_pattern.search(body) is None:
                            errors.append(
                                f"request {index}: wrong completion token count"
                            )
                            return 0
                        if prompt_pattern.search(body) is None:
                            errors.append(
                                f"request {index}: wrong prompt token count"
                            )
                            return 0
                        latencies.append(latency)
                        return len(body)
                except Exception as error:
                    errors.append(f"request {index}: {error!r}")
                    return 0

        start = time.perf_counter()
        sizes = await asyncio.gather(
            *(issue(index, payload) for index, payload in enumerate(payloads))
        )
        duration = time.perf_counter() - start
        response_bytes = sum(sizes)

    successful = len(latencies)
    failed = len(errors)
    if failed:
        for error in errors[:10]:
            print(f"ERROR {error}")
    if not latencies:
        raise SystemExit("No successful requests")

    print(
        "RESULT "
        f"successful={successful} failed={failed} "
        f"duration_s={duration:.6f} "
        f"request_throughput={successful / duration:.6f} "
        f"output_token_throughput="
        f"{successful * expected_completion_tokens / duration:.6f} "
        f"mean_latency_ms={statistics.mean(latencies) * 1e3:.6f} "
        f"p50_latency_ms={percentile(latencies, 0.50) * 1e3:.6f} "
        f"p95_latency_ms={percentile(latencies, 0.95) * 1e3:.6f} "
        f"p99_latency_ms={percentile(latencies, 0.99) * 1e3:.6f} "
        f"response_bytes={response_bytes} "
        f"mean_response_bytes={response_bytes / successful:.2f}",
        flush=True,
    )
    if failed or successful != args.num_prompts:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=96)
    parser.add_argument("--num-prompts", type=int, default=600)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--logprobs", type=int, default=None)
    parser.add_argument("--prompt-logprobs", type=int, default=None)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--force-close", action="store_true")
    args = parser.parse_args()
    if args.num_prompts <= 0 or args.concurrency <= 0:
        parser.error("num-prompts and concurrency must be positive")
    if args.input_len <= 0 or args.output_len <= 0 or args.n <= 0:
        parser.error("input-len, output-len, and n must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
