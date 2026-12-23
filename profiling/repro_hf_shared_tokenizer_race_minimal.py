#!/usr/bin/env python
"""Minimal shared fast-tokenizer race reproducer for free-threaded Python."""

import copy
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from transformers import AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
THREADS = 8
ITERATIONS = 2000
LENGTHS = (32, 128)

tokenizer = AutoTokenizer.from_pretrained(MODEL)
text = "The quick brown fox jumps over the lazy dog. " * 128
references = {
    length: tuple(
        copy.deepcopy(tokenizer)(
            text,
            truncation=True,
            max_length=length,
            add_special_tokens=False,
        )["input_ids"]
    )
    for length in LENGTHS
}
start = threading.Barrier(THREADS)


def worker(index: int):
    mismatches = []
    errors = []
    start.wait()
    for iteration in range(ITERATIONS):
        requested = LENGTHS[(index + iteration) % 2]
        try:
            actual = tuple(
                tokenizer(
                    text,
                    truncation=True,
                    max_length=requested,
                    add_special_tokens=False,
                )["input_ids"]
            )
            if actual != references[requested]:
                mismatches.append((requested, len(actual)))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")
    return mismatches, errors


with ThreadPoolExecutor(max_workers=THREADS) as executor:
    results = list(executor.map(worker, range(THREADS)))

mismatches = [item for result in results for item in result[0]]
errors = [item for result in results for item in result[1]]
print(
    f"python={sys.version.split()[0]} "
    f"gil={getattr(sys, '_is_gil_enabled', lambda: None)()} "
    f"wrapper={type(tokenizer).__name__}"
)
print(
    f"operations={THREADS * ITERATIONS} "
    f"mismatches={len(mismatches)} exceptions={len(errors)}"
)
print(f"mismatch examples (requested, actual length): {mismatches[:10]}")
print(f"exception examples: {errors[:10]}")
raise SystemExit(1 if mismatches or errors else 0)