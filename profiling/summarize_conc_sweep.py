#!/usr/bin/env python3

import argparse
import csv
import re
from pathlib import Path


FILENAME_RE = re.compile(
    r"(?P<config>.+)_(?P<mode>eager|graphs)_c(?P<concurrency>\d+)"
    r"_rep(?P<rep>\d+)\.out$"
)

METRICS = {
    "successful": r"Successful requests:\s+(\d+)",
    "failed": r"Failed requests:\s+(\d+)",
    "total_input_tokens": r"Total input tokens:\s+(\d+)",
    "total_output_tokens": r"Total generated tokens:\s+(\d+)",
    "request_throughput": r"Request throughput \(req/s\):\s+([\d.]+)",
    "output_token_throughput": r"Output token throughput \(tok/s\):\s+([\d.]+)",
    "mean_ttft_ms": r"Mean TTFT \(ms\):\s+([\d.]+)",
    "median_ttft_ms": r"Median TTFT \(ms\):\s+([\d.]+)",
    "p99_ttft_ms": r"P99 TTFT \(ms\):\s+([\d.]+)",
    "mean_tpot_ms": r"Mean TPOT \(ms\):\s+([\d.]+)",
    "mean_itl_ms": r"Mean ITL \(ms\):\s+([\d.]+)",
    "median_itl_ms": r"Median ITL \(ms\):\s+([\d.]+)",
    "p99_itl_ms": r"P99 ITL \(ms\):\s+([\d.]+)",
    "mean_e2el_ms": r"Mean E2EL \(ms\):\s+([\d.]+)",
    "p99_e2el_ms": r"P99 E2EL \(ms\):\s+([\d.]+)",
    "duration_s": r"Benchmark duration \(s\):\s+([\d.]+)",
}

FIELDS = [
    "config",
    "mode",
    "concurrency",
    "rep",
    *METRICS,
]


def parse_log(path: Path) -> dict[str, str]:
    match = FILENAME_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"unexpected result filename: {path.name}")

    text = path.read_text()
    row = match.groupdict()
    for name, pattern in METRICS.items():
        value = re.search(pattern, text)
        if value is None:
            raise ValueError(f"{path}: missing {name}")
        row[name] = value.group(1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()

    paths = sorted(
        path
        for path in args.result_dir.glob("*.out")
        if not path.name.startswith("_warmup")
    )
    rows = [parse_log(path) for path in paths]
    rows.sort(
        key=lambda row: (
            row["config"],
            row["mode"],
            int(row["concurrency"]),
            int(row["rep"]),
        )
    )

    writer = csv.DictWriter(__import__("sys").stdout, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
