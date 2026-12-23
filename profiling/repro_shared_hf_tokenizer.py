#!/usr/bin/env python
"""Reproduce shared Hugging Face fast-tokenizer concurrency behavior.

The script separates two questions:

1. Is concurrent read-only ``decode`` on one tokenizer correct?
2. Is a high-level Transformers encode call atomic when concurrent calls use
   different truncation settings?

The deterministic check inserts a barrier after each thread configures the
shared Rust backend and before either thread calls ``encode_batch``. It tests
the multi-call Transformers transaction, not the safety of an individual Rust
method.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import MethodType

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"


@dataclass
class Result:
    name: str
    operations: int
    mismatches: int
    exceptions: int
    seconds: float
    examples: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--short-length", type=int, default=32)
    parser.add_argument("--long-length", type=int, default=128)
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def runtime_info(tokenizer) -> None:
    import tokenizers
    import transformers

    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: None)()
    backend = tokenizer.backend_tokenizer
    print(f"python={sys.version.split()[0]} gil_enabled={gil_enabled}")
    print(f"transformers={transformers.__version__} tokenizers={tokenizers.__version__}")
    print(
        "wrapper="
        f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__} "
        f"backend={type(backend).__module__}.{type(backend).__qualname__} "
        f"model={type(backend.model).__name__}"
    )


def make_input(tokenizer, minimum_tokens: int) -> str:
    unit = "The quick brown fox jumps over the lazy dog. "
    text = unit
    while len(tokenizer(text, add_special_tokens=False)["input_ids"]) < minimum_tokens:
        text += text
    return text


def sequential_references(tokenizer, text: str, lengths: tuple[int, int]):
    references = {}
    for length in lengths:
        local = copy.deepcopy(tokenizer)
        references[length] = tuple(
            local(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=length,
            )["input_ids"]
        )
    return references


def run_decode_only(tokenizer, token_ids: list[int], threads: int, iterations: int) -> Result:
    expected = tokenizer.decode(token_ids)
    start = threading.Barrier(threads)

    def worker(_index: int):
        mismatches = 0
        exceptions = 0
        examples: list[str] = []
        start.wait()
        for _ in range(iterations):
            try:
                actual = tokenizer.decode(token_ids)
                if actual != expected:
                    mismatches += 1
                    if len(examples) < 3:
                        examples.append(f"decode mismatch: {actual!r}")
            except Exception as exc:  # noqa: BLE001
                exceptions += 1
                if len(examples) < 3:
                    examples.append(f"{type(exc).__name__}: {exc}")
        return mismatches, exceptions, examples

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as executor:
        values = list(executor.map(worker, range(threads)))
    elapsed = time.perf_counter() - started
    return Result(
        "shared decode-only",
        threads * iterations,
        sum(value[0] for value in values),
        sum(value[1] for value in values),
        elapsed,
        [example for value in values for example in value[2]][:6],
    )


def run_mixed_encode(
    tokenizer,
    text: str,
    references: dict[int, tuple[int, ...]],
    threads: int,
    iterations: int,
    strategy: str,
) -> Result:
    lengths = tuple(references)
    start = threading.Barrier(threads)
    shared_lock = threading.Lock()
    local_state = threading.local()

    def choose_tokenizer():
        if strategy != "thread-local":
            return tokenizer
        local = getattr(local_state, "tokenizer", None)
        if local is None:
            local = copy.deepcopy(tokenizer)
            local_state.tokenizer = local
        return local

    def encode(local_tokenizer, length: int):
        return tuple(
            local_tokenizer(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=length,
            )["input_ids"]
        )

    def worker(index: int):
        mismatches = 0
        exceptions = 0
        examples: list[str] = []
        local_tokenizer = choose_tokenizer()
        start.wait()
        for iteration in range(iterations):
            length = lengths[(index + iteration) % len(lengths)]
            try:
                if strategy == "locked":
                    with shared_lock:
                        actual = encode(local_tokenizer, length)
                else:
                    actual = encode(local_tokenizer, length)
                if actual != references[length]:
                    mismatches += 1
                    if len(examples) < 3:
                        examples.append(
                            f"requested={length} actual_tokens={len(actual)} "
                            f"expected_tokens={len(references[length])}"
                        )
            except Exception as exc:  # noqa: BLE001
                exceptions += 1
                if len(examples) < 3:
                    examples.append(f"{type(exc).__name__}: {exc}")
        return mismatches, exceptions, examples

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as executor:
        values = list(executor.map(worker, range(threads)))
    elapsed = time.perf_counter() - started
    return Result(
        f"mixed encode ({strategy})",
        threads * iterations,
        sum(value[0] for value in values),
        sum(value[1] for value in values),
        elapsed,
        [example for value in values for example in value[2]][:6],
    )


def run_deterministic_interleaving(
    tokenizer,
    text: str,
    references: dict[int, tuple[int, ...]],
) -> Result:
    lengths = tuple(references)
    if len(lengths) != 2:
        raise ValueError("deterministic check requires exactly two lengths")

    barrier = threading.Barrier(2)
    original = tokenizer.set_truncation_and_padding

    def synchronized_configuration(self, *args, **kwargs):
        original(*args, **kwargs)
        barrier.wait(timeout=10)

    tokenizer.set_truncation_and_padding = MethodType(
        synchronized_configuration, tokenizer
    )

    def worker(length: int):
        try:
            actual = tuple(
                tokenizer(
                    text,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=length,
                )["input_ids"]
            )
            return actual != references[length], None, len(actual)
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}", -1

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(worker, length) for length in lengths]
        values = [future.result() for future in futures]
    elapsed = time.perf_counter() - started

    examples = [
        (
            f"requested={length} actual_tokens={value[2]} "
            f"expected_tokens={len(references[length])}"
            if value[1] is None
            else value[1]
        )
        for length, value in zip(lengths, values)
        if value[0] or value[1]
    ]
    return Result(
        "deterministic configure/encode interleaving",
        2,
        sum(bool(value[0]) for value in values),
        sum(value[1] is not None for value in values),
        elapsed,
        examples,
    )


def print_result(result: Result) -> None:
    rate = result.operations / result.seconds if result.seconds else float("inf")
    print(
        f"{result.name}: operations={result.operations} "
        f"mismatches={result.mismatches} exceptions={result.exceptions} "
        f"seconds={result.seconds:.3f} ops/s={rate:.1f}"
    )
    for example in result.examples:
        print(f"  {example}")


def main() -> int:
    args = parse_args()
    if args.threads < 2 or args.iterations < 1:
        raise ValueError("--threads must be >=2 and --iterations must be positive")
    if args.short_length >= args.long_length:
        raise ValueError("--short-length must be smaller than --long-length")
    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    runtime_info(tokenizer)
    text = make_input(tokenizer, args.long_length * 2)
    lengths = (args.short_length, args.long_length)
    references = sequential_references(tokenizer, text, lengths)
    token_ids = list(references[args.long_length][:16])

    results = [
        run_decode_only(tokenizer, token_ids, args.threads, args.iterations),
        run_mixed_encode(
            copy.deepcopy(tokenizer),
            text,
            references,
            args.threads,
            args.iterations,
            "shared",
        ),
        run_mixed_encode(
            copy.deepcopy(tokenizer),
            text,
            references,
            args.threads,
            args.iterations,
            "locked",
        ),
        run_mixed_encode(
            copy.deepcopy(tokenizer),
            text,
            references,
            args.threads,
            args.iterations,
            "thread-local",
        ),
        run_deterministic_interleaving(
            copy.deepcopy(tokenizer), text, references
        ),
    ]
    for result in results:
        print_result(result)

    direct_problem = any(
        result.mismatches or result.exceptions
        for result in results
        if result.name in {
            "mixed encode (shared)",
            "deterministic configure/encode interleaving",
        }
    )
    print(f"shared_high_level_encode_problem_reproduced={direct_problem}")
    return 1 if direct_problem else 0


if __name__ == "__main__":
    raise SystemExit(main())