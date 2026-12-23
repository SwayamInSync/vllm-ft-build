#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path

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
    10: 2.228,
}
METRIC_PATTERNS = {
    "successful": r"Successful requests:\s+(\d+)",
    "failed": r"Failed requests:\s+(\d+)",
    "duration_s": r"Benchmark duration \(s\):\s+([\d.]+)",
    "input_tokens": r"Total input tokens:\s+(\d+)",
    "output_tokens": r"Total generated tokens:\s+(\d+)",
    "request_throughput": r"Request throughput \(req/s\):\s+([\d.]+)",
    "output_token_throughput": (r"Output token throughput \(tok/s\):\s+([\d.]+)"),
    "mean_ttft_ms": r"Mean TTFT \(ms\):\s+([\d.]+)",
    "median_ttft_ms": r"Median TTFT \(ms\):\s+([\d.]+)",
    "p99_ttft_ms": r"P99 TTFT \(ms\):\s+([\d.]+)",
    "mean_tpot_ms": r"Mean TPOT \(ms\):\s+([\d.]+)",
    "median_tpot_ms": r"Median TPOT \(ms\):\s+([\d.]+)",
    "p99_tpot_ms": r"P99 TPOT \(ms\):\s+([\d.]+)",
    "mean_itl_ms": r"Mean ITL \(ms\):\s+([\d.]+)",
    "median_itl_ms": r"Median ITL \(ms\):\s+([\d.]+)",
    "p99_itl_ms": r"P99 ITL \(ms\):\s+([\d.]+)",
    "mean_e2el_ms": r"Mean E2EL \(ms\):\s+([\d.]+)",
    "median_e2el_ms": r"Median E2EL \(ms\):\s+([\d.]+)",
    "p99_e2el_ms": r"P99 E2EL \(ms\):\s+([\d.]+)",
}
COMPARISON_METRICS = [
    "request_throughput",
    "output_token_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "p99_tpot_ms",
    "mean_itl_ms",
    "median_itl_ms",
    "p99_itl_ms",
    "mean_e2el_ms",
    "median_e2el_ms",
    "p99_e2el_ms",
]


def read_protocol(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.partition("=")
        if not separator or not key or key in result:
            raise ValueError(f"{path}: invalid protocol line {line!r}")
        result[key] = value
    return result


def parse_result(
    path: Path,
    config: str,
    logprobs: int,
    rep: int,
) -> dict[str, str]:
    text = path.read_text()
    row = {
        "config": config,
        "logprobs": str(logprobs),
        "rep": str(rep),
    }
    for metric, pattern in METRIC_PATTERNS.items():
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f"{path}: missing {metric}")
        row[metric] = match.group(1)
    return row


def mean_ci95(values: list[float]) -> tuple[float, float, float, float]:
    mean = statistics.mean(values)
    if len(values) == 1:
        return mean, 0.0, mean, mean
    standard_deviation = statistics.stdev(values)
    critical = T_CRITICAL_95.get(len(values) - 1, 1.96)
    half_width = critical * standard_deviation / math.sqrt(len(values))
    return (
        mean,
        standard_deviation,
        mean - half_width,
        mean + half_width,
    )


def load_rows(
    result_dir: Path,
    protocol: dict[str, str],
) -> list[dict[str, str]]:
    configs = protocol["configs"].split()
    logprobs_values = [int(value) for value in protocol["logprobs"].split()]
    reps = range(int(protocol["rep_start"]), int(protocol["reps"]) + 1)
    rows = []
    for rep in reps:
        for config in configs:
            for logprobs in logprobs_values:
                path = result_dir / f"{config}_lp{logprobs}_rep{rep}.out"
                rows.append(parse_result(path, config, logprobs, rep))
    return rows


def validate(
    rows: list[dict[str, str]],
    protocol: dict[str, str],
) -> None:
    prompts = int(protocol["num_prompts"])
    expected_input_tokens = prompts * int(protocol["input_len"])
    expected_output_tokens = prompts * int(protocol["output_len"])
    for row in rows:
        key = (row["config"], row["logprobs"], row["rep"])
        if int(row["successful"]) != prompts or int(row["failed"]) != 0:
            raise ValueError(f"{key}: request count mismatch")
        if int(row["input_tokens"]) != expected_input_tokens:
            raise ValueError(f"{key}: input token mismatch")
        if int(row["output_tokens"]) != expected_output_tokens:
            raise ValueError(f"{key}: output token mismatch")


def write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["config", "logprobs", "rep", *METRIC_PATTERNS]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(
    rows: list[dict[str, str]],
) -> list[dict[str, str | int | float]]:
    groups: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["config"], int(row["logprobs"]))
        groups.setdefault(key, []).append(row)
    output = []
    for (config, logprobs), group in sorted(groups.items()):
        for metric in COMPARISON_METRICS:
            mean, standard_deviation, low, high = mean_ci95(
                [float(row[metric]) for row in group]
            )
            output.append(
                {
                    "config": config,
                    "logprobs": logprobs,
                    "metric": metric,
                    "n": len(group),
                    "mean": mean,
                    "sd": standard_deviation,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    return output


def comparison_rows(
    rows: list[dict[str, str]],
    protocol: dict[str, str],
) -> list[dict[str, str | int | float]]:
    baseline = protocol["baseline"]
    configs = protocol["configs"].split()
    indexed = {
        (row["config"], int(row["logprobs"]), int(row["rep"])): row for row in rows
    }
    logprobs_values = [int(value) for value in protocol["logprobs"].split()]
    reps = list(range(int(protocol["rep_start"]), int(protocol["reps"]) + 1))
    output = []
    for config in configs:
        if config == baseline:
            continue
        for logprobs in logprobs_values:
            for metric in COMPARISON_METRICS:
                ratios = []
                deltas = []
                for rep in reps:
                    numerator = float(indexed[(config, logprobs, rep)][metric])
                    denominator = float(indexed[(baseline, logprobs, rep)][metric])
                    if denominator == 0:
                        if numerator != 0:
                            raise ValueError(
                                f"{config} has nonzero {metric} against "
                                f"a zero {baseline} value"
                            )
                        ratios.append(1.0)
                    else:
                        ratios.append(numerator / denominator)
                    deltas.append(numerator - denominator)
                ratio = mean_ci95(ratios)
                delta = mean_ci95(deltas)
                output.append(
                    {
                        "config": config,
                        "baseline": baseline,
                        "logprobs": logprobs,
                        "metric": metric,
                        "n": len(reps),
                        "ratio_mean": ratio[0],
                        "ratio_sd": ratio[1],
                        "ratio_ci95_low": ratio[2],
                        "ratio_ci95_high": ratio[3],
                        "change_pct": (ratio[0] - 1) * 100,
                        "change_ci95_low_pct": (ratio[2] - 1) * 100,
                        "change_ci95_high_pct": (ratio[3] - 1) * 100,
                        "delta_mean": delta[0],
                        "delta_ci95_low": delta[2],
                        "delta_ci95_high": delta[3],
                    }
                )
    return output


def write_dict_rows(
    path: Path,
    rows: list[dict[str, str | int | float]],
) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_change(row: dict[str, str | int | float]) -> str:
    if int(row["n"]) == 1:
        return f"{float(row['change_pct']):+.2f}%"
    return (
        f"{float(row['change_pct']):+.2f}% "
        f"[{float(row['change_ci95_low_pct']):+.2f}%, "
        f"{float(row['change_ci95_high_pct']):+.2f}%]"
    )


def write_tables(
    path: Path,
    protocol: dict[str, str],
    aggregate: list[dict[str, str | int | float]],
    comparisons: list[dict[str, str | int | float]],
) -> None:
    aggregate_index = {
        (str(row["config"]), int(row["logprobs"]), str(row["metric"])): row
        for row in aggregate
    }
    comparison_index = {
        (str(row["config"]), int(row["logprobs"]), str(row["metric"])): row
        for row in comparisons
    }
    baseline = protocol["baseline"]
    configs = protocol["configs"].split()
    lines = [
        f"# FT coordination {protocol['phase']} benchmark",
        "",
        f"Workload: {protocol['input_len']} input -> "
        f"{protocol['output_len']} output tokens, concurrency "
        f"{protocol['concurrency']}, {protocol['num_prompts']} measured "
        f"requests per cell.",
        "",
    ]
    for logprobs in protocol["logprobs"].split():
        lp = int(logprobs)
        lines.extend(
            [
                f"## Logprobs {lp}",
                "",
                "| Config | req/s | throughput vs base | median TTFT vs base | "
                "P99 E2E vs base |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for config in configs:
            throughput = float(
                aggregate_index[(config, lp, "request_throughput")]["mean"]
            )
            if config == baseline:
                throughput_change = "baseline"
                median_change = "baseline"
                p99_change = "baseline"
            else:
                throughput_change = format_change(
                    comparison_index[(config, lp, "request_throughput")]
                )
                median_change = format_change(
                    comparison_index[(config, lp, "median_ttft_ms")]
                )
                p99_change = format_change(
                    comparison_index[(config, lp, "p99_e2el_ms")]
                )
            lines.append(
                f"| {config} | {throughput:.2f} | {throughput_change} | "
                f"{median_change} | {p99_change} |"
            )
        lines.append("")
    lines.append("All ratios are seed-matched within each repetition.")
    if int(protocol["reps"]) == int(protocol["rep_start"]):
        lines.append(
            "A single-run screen ranks candidates but does not establish "
            "statistical resolution."
        )
    else:
        lines.append("Bracketed ranges are paired 95% t-intervals across repetitions.")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()

    protocol = read_protocol(args.result_dir / "protocol.env")
    rows = load_rows(args.result_dir, protocol)
    validate(rows, protocol)
    aggregate = aggregate_rows(rows)
    comparisons = comparison_rows(rows, protocol)
    write_summary(args.result_dir / "summary.csv", rows)
    write_dict_rows(args.result_dir / "aggregate.csv", aggregate)
    write_dict_rows(args.result_dir / "paired_comparisons.csv", comparisons)
    write_tables(
        args.result_dir / "tables.md",
        protocol,
        aggregate,
        comparisons,
    )


if __name__ == "__main__":
    main()
