#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path

FILENAME_RE = re.compile(
    r"(?P<config>stock|ft_base|ft_linger500)_lp"
    r"(?P<logprobs>\d+)_rep(?P<rep>\d+)\.out"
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
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
}
METRIC_PATTERNS = {
    "successful": r"Successful requests:\s+(\d+)",
    "failed": r"Failed requests:\s+(\d+)",
    "duration_s": r"Benchmark duration \(s\):\s+([\d.]+)",
    "input_tokens": r"Total input tokens:\s+(\d+)",
    "output_tokens": r"Total generated tokens:\s+(\d+)",
    "request_throughput": r"Request throughput \(req/s\):\s+([\d.]+)",
    "output_token_throughput": (
        r"Output token throughput \(tok/s\):\s+([\d.]+)"
    ),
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
SUMMARY_FIELDS = [
    "config",
    "logprobs",
    "rep",
    *METRIC_PATTERNS,
]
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
COMPARISONS = [
    ("linger_vs_base", "ft_linger500", "ft_base"),
    ("base_vs_stock", "ft_base", "stock"),
    ("linger_vs_stock", "ft_linger500", "stock"),
]


def read_protocol(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.partition("=")
        if not separator or key in result:
            raise ValueError(f"invalid protocol line: {line}")
        result[key] = value
    return result


def parse_result(path: Path) -> dict[str, str]:
    match = FILENAME_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"unexpected result filename: {path.name}")
    text = path.read_text()
    row = match.groupdict()
    for metric, pattern in METRIC_PATTERNS.items():
        value = re.search(pattern, text)
        if value is None:
            raise ValueError(f"{path}: missing {metric}")
        row[metric] = value.group(1)
    return row


def mean_ci95(values: list[float]) -> tuple[float, float, float, float]:
    mean = statistics.mean(values)
    if len(values) == 1:
        return mean, 0.0, mean, mean
    sd = statistics.stdev(values)
    critical = T_CRITICAL_95.get(len(values) - 1, 1.96)
    half_width = critical * sd / math.sqrt(len(values))
    return mean, sd, mean - half_width, mean + half_width


def validate(
    rows: list[dict[str, str]],
    protocol: dict[str, str],
) -> None:
    configs = protocol["configs"].split()
    logprobs_values = [int(value) for value in protocol["logprobs"].split()]
    reps = range(
        int(protocol["rep_start"]),
        int(protocol["reps"]) + 1,
    )
    expected = {
        (config, logprobs, rep)
        for config in configs
        for logprobs in logprobs_values
        for rep in reps
    }
    actual = {
        (row["config"], int(row["logprobs"]), int(row["rep"]))
        for row in rows
    }
    if actual != expected:
        raise ValueError(
            f"result matrix mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )

    prompts = int(protocol["num_prompts"])
    expected_input = prompts * int(protocol["input_len"])
    expected_output = prompts * int(protocol["output_len"])
    for row in rows:
        key = (row["config"], row["logprobs"], row["rep"])
        if int(row["successful"]) != prompts or int(row["failed"]) != 0:
            raise ValueError(f"{key}: request count mismatch")
        if int(row["input_tokens"]) != expected_input:
            raise ValueError(f"{key}: input token mismatch")
        if int(row["output_tokens"]) != expected_output:
            raise ValueError(f"{key}: output token mismatch")


def write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_aggregate(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "config",
        "logprobs",
        "metric",
        "n",
        "mean",
        "sd",
        "ci95_low",
        "ci95_high",
    ]
    groups: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["config"], int(row["logprobs"]))
        groups.setdefault(key, []).append(row)

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for (config, logprobs), group in sorted(groups.items()):
            for metric in COMPARISON_METRICS:
                stats = mean_ci95([float(row[metric]) for row in group])
                writer.writerow(
                    {
                        "config": config,
                        "logprobs": logprobs,
                        "metric": metric,
                        "n": len(group),
                        "mean": stats[0],
                        "sd": stats[1],
                        "ci95_low": stats[2],
                        "ci95_high": stats[3],
                    }
                )


def build_comparisons(
    rows: list[dict[str, str]],
) -> list[dict[str, float | int | str]]:
    indexed = {
        (row["config"], int(row["logprobs"]), int(row["rep"])): row
        for row in rows
    }
    logprobs_values = sorted({int(row["logprobs"]) for row in rows})
    reps = sorted({int(row["rep"]) for row in rows})
    output = []
    for comparison, numerator, denominator in COMPARISONS:
        for logprobs in logprobs_values:
            for metric in COMPARISON_METRICS:
                ratios = []
                deltas = []
                for rep in reps:
                    num = float(indexed[(numerator, logprobs, rep)][metric])
                    den = float(indexed[(denominator, logprobs, rep)][metric])
                    ratios.append(num / den)
                    deltas.append(num - den)
                ratio_stats = mean_ci95(ratios)
                delta_stats = mean_ci95(deltas)
                output.append(
                    {
                        "comparison": comparison,
                        "numerator": numerator,
                        "denominator": denominator,
                        "logprobs": logprobs,
                        "metric": metric,
                        "n": len(reps),
                        "ratio_mean": ratio_stats[0],
                        "ratio_sd": ratio_stats[1],
                        "ratio_ci95_low": ratio_stats[2],
                        "ratio_ci95_high": ratio_stats[3],
                        "change_pct": (ratio_stats[0] - 1) * 100,
                        "change_ci95_low_pct": (ratio_stats[2] - 1) * 100,
                        "change_ci95_high_pct": (ratio_stats[3] - 1) * 100,
                        "delta_mean": delta_stats[0],
                        "delta_ci95_low": delta_stats[2],
                        "delta_ci95_high": delta_stats[3],
                    }
                )
    return output


def write_comparisons(
    path: Path,
    rows: list[dict[str, float | int | str]],
) -> None:
    fields = list(rows[0])
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def index_aggregate(
    rows: list[dict[str, str]],
) -> dict[tuple[str, int, str], float]:
    groups: dict[tuple[str, int, str], list[float]] = {}
    for row in rows:
        for metric in COMPARISON_METRICS:
            key = (row["config"], int(row["logprobs"]), metric)
            groups.setdefault(key, []).append(float(row[metric]))
    return {key: statistics.mean(values) for key, values in groups.items()}


def index_comparisons(
    rows: list[dict[str, float | int | str]],
) -> dict[tuple[str, int, str], dict[str, float | int | str]]:
    return {
        (
            str(row["comparison"]),
            int(row["logprobs"]),
            str(row["metric"]),
        ): row
        for row in rows
    }


def fmt_change(row: dict[str, float | int | str]) -> str:
    if int(row["n"]) == 1:
        return f"{float(row['change_pct']):+.2f}% (single run)"
    return (
        f"{float(row['change_pct']):+.2f}% "
        f"[{float(row['change_ci95_low_pct']):+.2f}%, "
        f"{float(row['change_ci95_high_pct']):+.2f}%]"
    )


def write_tables(
    path: Path,
    protocol: dict[str, str],
    rows: list[dict[str, str]],
    comparisons: list[dict[str, float | int | str]],
) -> None:
    aggregate = index_aggregate(rows)
    paired = index_comparisons(comparisons)
    logprobs_values = [int(value) for value in protocol["logprobs"].split()]
    max_concurrency = protocol.get(
        "max_concurrency",
        protocol.get("concurrency", "native"),
    )
    repetitions = int(protocol["reps"]) - int(protocol["rep_start"]) + 1
    change_label = "change (single run)" if repetitions == 1 else (
        "change (95% CI)"
    )
    lines = [
        "# FT post-idle refill linger benchmark",
        "",
        "Main workload: vLLM random-dataset native defaults "
        f"({protocol['input_len']} input -> {protocol['output_len']} output), "
        f"max concurrency {max_concurrency}, "
        f"{protocol['num_prompts']} measured "
        "requests per cell.",
        "",
        "## Causal linger comparison",
        "",
        "| LP | stock req/s | FT base req/s | FT linger req/s | "
        f"linger throughput {change_label} | median TTFT change | "
        "P99 TTFT change | decision |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for logprobs in logprobs_values:
        throughput = paired[
            ("linger_vs_base", logprobs, "request_throughput")
        ]
        median = paired[("linger_vs_base", logprobs, "median_ttft_ms")]
        p99 = paired[("linger_vs_base", logprobs, "p99_ttft_ms")]
        resolved = (
            int(throughput["n"]) > 1
            and float(throughput["ratio_ci95_low"]) > 1
        )
        target = float(throughput["ratio_mean"]) > 1.015
        median_ok = float(median["ratio_mean"]) <= 1.02
        p99_ok = float(p99["ratio_mean"]) <= 1.02
        accepted = resolved and target and median_ok and p99_ok
        decision = "accept" if accepted else "reject"
        lines.append(
            f"| {logprobs} | "
            f"{aggregate[('stock', logprobs, 'request_throughput')]:.2f} | "
            f"{aggregate[('ft_base', logprobs, 'request_throughput')]:.2f} | "
            f"{aggregate[('ft_linger500', logprobs, 'request_throughput')]:.2f} | "
            f"{fmt_change(throughput)} | "
            f"{fmt_change(median)} | "
            f"{fmt_change(p99)} | {decision} |"
        )

    acceptance = (
        "A single run cannot establish a confidence interval or satisfy the "
        "resolved-gain acceptance criterion."
        if repetitions == 1
        else (
            "Acceptance requires a resolved throughput gain with a point "
            "estimate above 1.5%, and median/P99 TTFT no more than 2% worse."
        )
    )
    lines.extend(
        [
            "",
            acceptance,
            "",
            "## Product comparison: baseline optimized FT versus vanilla stock",
            "",
            f"| LP | throughput {change_label} | mean TTFT change | "
            "mean TPOT change | P99 E2E change |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for logprobs in logprobs_values:
        lines.append(
            f"| {logprobs} | "
            f"{fmt_change(paired[('base_vs_stock', logprobs, 'request_throughput')])} | "
            f"{fmt_change(paired[('base_vs_stock', logprobs, 'mean_ttft_ms')])} | "
            f"{fmt_change(paired[('base_vs_stock', logprobs, 'mean_tpot_ms')])} | "
            f"{fmt_change(paired[('base_vs_stock', logprobs, 'p99_e2el_ms')])} |"
        )
    lines.extend(
        [
            "",
            "Ratios are paired by repetition and seed. This benchmark isolates "
            "the linger only in `linger_vs_base`; `base_vs_stock` compares the "
            "complete optimized FT stack without the rejected linger.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def write_readme(path: Path, protocol: dict[str, str]) -> None:
    max_concurrency = protocol.get(
        "max_concurrency",
        protocol.get("concurrency", "native"),
    )
    repetitions = int(protocol["reps"]) - int(protocol["rep_start"]) + 1
    repetition_label = (
        "one seed-matched run"
        if repetitions == 1
        else f"{repetitions} seed-matched repetitions"
    )
    lines = [
        "# FT post-idle refill linger benchmark",
        "",
        "This artifact compares vanilla stock, optimized FT, and the identical "
        "FT stack with the temporary 500 us post-idle linger enabled.",
        "",
        "## Protocol",
        "",
        f"- vLLM random workload: {protocol['input_len']} input and "
        f"{protocol['output_len']} output tokens;",
        f"- {protocol['num_prompts']} measured requests after "
        f"{protocol['warmup_prompts_per_cell']} warmup requests per cell;",
        f"- max concurrency `{max_concurrency}`, request rate infinity, "
        "temperature zero, and ignore EOS;",
        f"- logprobs {protocol['logprobs'].replace(' ', ', ')}; "
        f"{repetition_label}.",
        "",
        "## Results",
        "",
        "See `tables.md` for the causal candidate comparison and the separate "
        "optimized-FT versus vanilla-stock product comparison. A one-run "
        "artifact is descriptive and does not provide a confidence interval.",
        "",
        "`rejected_candidate.patch` records the exact default-off treatment. "
        "The candidate is archival and is not part of the active patch stack.",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()

    protocol = read_protocol(args.result_dir / "protocol.env")
    paths = sorted(
        path
        for path in args.result_dir.glob("*_lp*_rep*.out")
        if not path.name.startswith("_warmup_")
    )
    rows = [parse_result(path) for path in paths]
    rows.sort(
        key=lambda row: (
            int(row["logprobs"]),
            row["config"],
            int(row["rep"]),
        )
    )
    validate(rows, protocol)
    comparisons = build_comparisons(rows)
    write_summary(args.result_dir / "summary.csv", rows)
    write_aggregate(args.result_dir / "aggregate.csv", rows)
    write_comparisons(
        args.result_dir / "paired_comparisons.csv",
        comparisons,
    )
    write_tables(
        args.result_dir / "tables.md",
        protocol,
        rows,
        comparisons,
    )
    write_readme(args.result_dir / "README.md", protocol)


if __name__ == "__main__":
    main()
