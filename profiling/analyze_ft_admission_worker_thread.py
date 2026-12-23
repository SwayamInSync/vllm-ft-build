#!/usr/bin/env python3

import argparse
import csv
import math
import re
import statistics
from pathlib import Path

FILE_RE = re.compile(r"measure_(baseline|worker_thread)_rep(\d+)\.out$")
PATTERNS = {
    "successful": r"Successful requests:\s+(\d+)",
    "failed": r"Failed requests:\s+(\d+)",
    "input_tokens": r"Total input tokens:\s+(\d+)",
    "output_tokens": r"Total generated tokens:\s+(\d+)",
    "request_throughput": r"Request throughput \(req/s\):\s+([\d.]+)",
    "mean_ttft_ms": r"Mean TTFT \(ms\):\s+([\d.]+)",
    "median_ttft_ms": r"Median TTFT \(ms\):\s+([\d.]+)",
    "p99_ttft_ms": r"P99 TTFT \(ms\):\s+([\d.]+)",
    "mean_e2el_ms": r"Mean E2EL \(ms\):\s+([\d.]+)",
    "median_e2el_ms": r"Median E2EL \(ms\):\s+([\d.]+)",
    "p99_e2el_ms": r"P99 E2EL \(ms\):\s+([\d.]+)",
}
METRICS = (
    "request_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
)
T_CRITICAL_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
}


def _protocol(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key] = value
    if values.get("experiment") != "ft_admission_worker_thread_ab":
        raise ValueError("unexpected experiment in protocol.env")
    return values


def _parse_output(path: Path) -> dict[str, float | int]:
    text = path.read_text()
    values: dict[str, float | int] = {}
    for name, pattern in PATTERNS.items():
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f"{path}: missing {name}")
        values[name] = (
            int(match.group(1))
            if name in {"successful", "failed", "input_tokens", "output_tokens"}
            else float(match.group(1))
        )
    return values


def _mean_ci95(values: list[float]) -> tuple[float, float, float]:
    mean = statistics.mean(values)
    if len(values) == 1:
        return mean, mean, mean
    half_width = (
        T_CRITICAL_95.get(len(values) - 1, 1.96)
        * statistics.stdev(values)
        / math.sqrt(len(values))
    )
    return mean, mean - half_width, mean + half_width


def analyze(result_dir: Path) -> str:
    protocol = _protocol(result_dir / "protocol.env")
    reps = int(protocol["reps"])
    prompts = int(protocol["prompts"])
    input_len = int(protocol["input_len"])
    output_len = int(protocol["output_len"])
    rows = []
    indexed = {}
    for path in sorted(result_dir.glob("measure_*.out")):
        match = FILE_RE.fullmatch(path.name)
        if match is None:
            continue
        config, rep_text = match.groups()
        rep = int(rep_text)
        values = _parse_output(path)
        if (
            values["successful"] != prompts
            or values["failed"] != 0
            or values["input_tokens"] != prompts * input_len
            or values["output_tokens"] != prompts * output_len
        ):
            raise ValueError(f"{path}: request/token validation failed")
        row = {"config": config, "rep": rep, **values}
        rows.append(row)
        indexed[(config, rep)] = row

    expected = {
        (config, rep)
        for config in ("baseline", "worker_thread")
        for rep in range(1, reps + 1)
    }
    if set(indexed) != expected:
        raise ValueError(
            f"incomplete matrix: missing={sorted(expected - set(indexed))}, "
            f"extra={sorted(set(indexed) - expected)}"
        )

    with (result_dir / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    aggregate_rows = []
    for metric in METRICS:
        baseline = [
            float(indexed[("baseline", rep)][metric])
            for rep in range(1, reps + 1)
        ]
        worker = [
            float(indexed[("worker_thread", rep)][metric])
            for rep in range(1, reps + 1)
        ]
        changes = [
            100.0 * (worker_value / baseline_value - 1.0)
            for baseline_value, worker_value in zip(baseline, worker)
        ]
        change_mean, change_low, change_high = _mean_ci95(changes)
        aggregate_rows.append(
            {
                "metric": metric,
                "n": reps,
                "baseline_mean": statistics.mean(baseline),
                "worker_thread_mean": statistics.mean(worker),
                "paired_change_pct": change_mean,
                "paired_change_ci95_low_pct": change_low,
                "paired_change_ci95_high_pct": change_high,
            }
        )
    with (result_dir / "aggregate.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    lines = [
        "# FT UniProc worker-thread A/B",
        "",
        (
            f"Matched {input_len}->{output_len}, concurrency "
            f"{protocol['concurrency']}, {prompts} requests, {reps} paired "
            "alternating repetitions."
        ),
        "",
        "| Metric | Baseline mean | Worker-thread mean | Paired change (95% CI) |",
        "|---|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            f"| {row['metric']} | {row['baseline_mean']:.3f} | "
            f"{row['worker_thread_mean']:.3f} | "
            f"{row['paired_change_pct']:+.2f}% "
            f"[{row['paired_change_ci95_low_pct']:+.2f}%, "
            f"{row['paired_change_ci95_high_pct']:+.2f}%] |"
        )
    lines.extend(
        [
            "",
            "Positive change means the worker-thread value is larger. "
            "That is favorable for throughput and unfavorable for latency.",
            "",
            "| Rep | Baseline req/s | Worker req/s | Baseline median TTFT ms | Worker median TTFT ms |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for rep in range(1, reps + 1):
        baseline = indexed[("baseline", rep)]
        worker = indexed[("worker_thread", rep)]
        lines.append(
            f"| {rep} | {baseline['request_throughput']:.2f} | "
            f"{worker['request_throughput']:.2f} | "
            f"{baseline['median_ttft_ms']:.2f} | "
            f"{worker['median_ttft_ms']:.2f} |"
        )
    report = "\n".join(lines) + "\n"
    (result_dir / "REPORT.md").write_text(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    print(analyze(args.result_dir), end="")


if __name__ == "__main__":
    main()
