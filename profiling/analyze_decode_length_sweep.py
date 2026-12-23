#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

from analyze_api_scaling import mean_sd_ci95, read_protocol

CONFIG_LABELS = {
    "stock_api1": "Stock DP2 / API1",
    "stock_api2": "Stock DP2 / API2",
    "ft1_inline": "FT-opt 1 loop / inline",
    "ft2_inline": "FT-opt 2 loops / inline",
    "ft1_shard2": "FT-opt 1 loop / 2 shards total",
    "ft2_shard2": "FT-opt 2 loops / 4 shards total",
}
COMPARISONS = (
    ("stock_api2", "stock_api1", "Stock API2 / API1"),
    ("ft1_inline", "stock_api1", "FT-opt 1-loop inline / stock API1"),
    ("ft2_inline", "stock_api2", "FT-opt 2-loop inline / stock API2"),
    ("ft1_shard2", "stock_api1", "FT-opt 1-loop shard2 / stock API1"),
    ("ft2_shard2", "stock_api2", "FT-opt 2-loop shard2 / stock API2"),
    ("ft1_shard2", "ft1_inline", "FT-opt 1-loop shard2 / inline"),
    ("ft2_shard2", "ft2_inline", "FT-opt 2-loop shard2 / inline"),
    ("ft2_inline", "ft1_inline", "FT-opt inline 2-loop / 1-loop"),
    ("ft2_shard2", "ft1_shard2", "FT-opt shard2 2-loop / 1-loop"),
)
FILENAME_RE = re.compile(
    r"(?P<config>stock_api[12]|ft[12]_(?:inline|shard2))"
    r"_in(?P<input_len>\d+)_out(?P<output_len>\d+)"
    r"_(?P<mode>graphs)_c(?P<concurrency>\d+)_rep(?P<rep>\d+)\.out$"
)
METRICS = {
    "successful": r"Successful requests:\s+(\d+)",
    "failed": r"Failed requests:\s+(\d+)",
    "total_input_tokens": r"Total input tokens:\s+(\d+)",
    "total_output_tokens": r"Total generated tokens:\s+(\d+)",
    "request_throughput": r"Request throughput \(req/s\):\s+([\d.]+)",
    "output_token_throughput": (
        r"Output token throughput \(tok/s\):\s+([\d.]+)"
    ),
    "mean_ttft_ms": r"Mean TTFT \(ms\):\s+([\d.]+)",
    "median_ttft_ms": r"Median TTFT \(ms\):\s+([\d.]+)",
    "p99_ttft_ms": r"P99 TTFT \(ms\):\s+([\d.]+)",
    "mean_tpot_ms": r"Mean TPOT \(ms\):\s+([\d.]+)",
    "mean_itl_ms": r"Mean ITL \(ms\):\s+([\d.]+)",
    "p99_itl_ms": r"P99 ITL \(ms\):\s+([\d.]+)",
    "mean_e2el_ms": r"Mean E2EL \(ms\):\s+([\d.]+)",
    "p99_e2el_ms": r"P99 E2EL \(ms\):\s+([\d.]+)",
    "duration_s": r"Benchmark duration \(s\):\s+([\d.]+)",
}
IDENTITY_FIELDS = (
    "config",
    "input_len",
    "output_len",
    "mode",
    "concurrency",
    "rep",
)
SUMMARY_FIELDS = (*IDENTITY_FIELDS, *METRICS)
AGGREGATE_METRICS = (
    "request_throughput",
    "output_token_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "mean_itl_ms",
    "p99_itl_ms",
    "mean_e2el_ms",
    "p99_e2el_ms",
    "duration_s",
)


def protocol_ints(protocol: dict[str, str], key: str) -> list[int]:
    values = [int(value) for value in protocol[key].split()]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{key} must contain unique integers")
    return values


def parse_result(path: Path) -> dict[str, str]:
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


def validate(
    rows: list[dict[str, str]], protocol: dict[str, str]
) -> None:
    configs = protocol["configs"].split()
    unknown = set(configs) - CONFIG_LABELS.keys()
    if unknown:
        raise ValueError(f"unknown configs: {sorted(unknown)}")
    inputs = protocol_ints(protocol, "input_lengths")
    outputs = protocol_ints(protocol, "output_lengths")
    reps = range(1, int(protocol["reps"]) + 1)
    expected = {
        (config, input_len, output_len, rep)
        for config in configs
        for input_len in inputs
        for output_len in outputs
        for rep in reps
    }
    actual_list = [
        (
            row["config"],
            int(row["input_len"]),
            int(row["output_len"]),
            int(row["rep"]),
        )
        for row in rows
    ]
    actual = set(actual_list)
    if len(actual) != len(actual_list):
        raise ValueError("duplicate benchmark cells")
    if actual != expected:
        raise ValueError(
            f"incomplete matrix; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )

    expected_prompts = int(protocol["num_prompts"])
    expected_mode = protocol["mode"]
    expected_concurrency = int(protocol["concurrency"])
    for row in rows:
        label = (
            f"{row['config']} in={row['input_len']} "
            f"out={row['output_len']} rep={row['rep']}"
        )
        if row["mode"] != expected_mode:
            raise ValueError(f"{label}: mode mismatch")
        if int(row["concurrency"]) != expected_concurrency:
            raise ValueError(f"{label}: concurrency mismatch")
        if int(row["successful"]) != expected_prompts:
            raise ValueError(f"{label}: successful-request mismatch")
        if int(row["failed"]) != 0:
            raise ValueError(f"{label}: failed requests present")
        if int(row["total_input_tokens"]) != (
            expected_prompts * int(row["input_len"])
        ):
            raise ValueError(f"{label}: input-token mismatch")
        if int(row["total_output_tokens"]) != (
            expected_prompts * int(row["output_len"])
        ):
            raise ValueError(f"{label}: output-token mismatch")
        for metric in AGGREGATE_METRICS:
            value = float(row[metric])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label}: invalid {metric}")


def write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(
    rows: list[dict[str, str]],
) -> list[dict[str, int | float | str]]:
    groups: dict[tuple[str, int, int], list[dict[str, str]]] = {}
    for row in rows:
        key = (
            row["config"],
            int(row["input_len"]),
            int(row["output_len"]),
        )
        groups.setdefault(key, []).append(row)

    output_rows: list[dict[str, int | float | str]] = []
    for (config, input_len, output_len), group in sorted(groups.items()):
        output: dict[str, int | float | str] = {
            "config": config,
            "input_len": input_len,
            "output_len": output_len,
            "n": len(group),
        }
        for metric in AGGREGATE_METRICS:
            stats = mean_sd_ci95([float(row[metric]) for row in group])
            for suffix, value in zip(
                ("mean", "sd", "ci95_low", "ci95_high"), stats
            ):
                output[f"{metric}_{suffix}"] = value
        output_rows.append(output)
    return output_rows


def write_aggregate(
    path: Path, rows: list[dict[str, int | float | str]]
) -> None:
    fields = ["config", "input_len", "output_len", "n"]
    for metric in AGGREGATE_METRICS:
        fields.extend(
            f"{metric}_{suffix}"
            for suffix in ("mean", "sd", "ci95_low", "ci95_high")
        )
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_rows(
    rows: list[dict[str, str]], protocol: dict[str, str]
) -> list[dict[str, int | float | str]]:
    indexed = {
        (
            row["config"],
            int(row["input_len"]),
            int(row["output_len"]),
            int(row["rep"]),
        ): row
        for row in rows
    }
    configs = set(protocol["configs"].split())
    inputs = protocol_ints(protocol, "input_lengths")
    outputs = protocol_ints(protocol, "output_lengths")
    reps = list(range(1, int(protocol["reps"]) + 1))
    result: list[dict[str, int | float | str]] = []
    for numerator, denominator, comparison in COMPARISONS:
        if numerator not in configs or denominator not in configs:
            continue
        for input_len in inputs:
            for output_len in outputs:
                for metric in AGGREGATE_METRICS:
                    ratios = [
                        float(
                            indexed[
                                (numerator, input_len, output_len, rep)
                            ][metric]
                        )
                        / float(
                            indexed[
                                (denominator, input_len, output_len, rep)
                            ][metric]
                        )
                        for rep in reps
                    ]
                    mean, sd, low, high = mean_sd_ci95(ratios)
                    result.append(
                        {
                            "comparison": comparison,
                            "numerator": numerator,
                            "denominator": denominator,
                            "input_len": input_len,
                            "output_len": output_len,
                            "metric": metric,
                            "n": len(ratios),
                            "ratio_mean": mean,
                            "ratio_sd": sd,
                            "ratio_ci95_low": low,
                            "ratio_ci95_high": high,
                        }
                    )
    return result


def write_paired(
    path: Path, rows: list[dict[str, int | float | str]]
) -> None:
    fields = [
        "comparison",
        "numerator",
        "denominator",
        "input_len",
        "output_len",
        "metric",
        "n",
        "ratio_mean",
        "ratio_sd",
        "ratio_ci95_low",
        "ratio_ci95_high",
    ]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_tables(
    path: Path,
    aggregate: list[dict[str, int | float | str]],
    protocol: dict[str, str],
) -> None:
    indexed = {
        (row["config"], int(row["input_len"]), int(row["output_len"])): row
        for row in aggregate
    }
    configs = protocol["configs"].split()
    inputs = protocol_ints(protocol, "input_lengths")
    outputs = protocol_ints(protocol, "output_lengths")
    lines = [
        "Each cell is `output tok/s +/- sample SD / mean TPOT ms`.",
        "",
        "FT-opt includes the FT-only thread-local tokenizer optimization. "
        "These compare the optimized FT stack with stock, not transport alone.",
        "",
    ]
    for input_len in inputs:
        lines.extend(
            (
                f"### Input length {input_len} tokens",
                "",
                "| Output tokens | "
                + " | ".join(CONFIG_LABELS[config] for config in configs)
                + " |",
                "|---:|" + "---:|" * len(configs),
            )
        )
        for output_len in outputs:
            cells = []
            for config in configs:
                row = indexed[(config, input_len, output_len)]
                throughput = float(row["output_token_throughput_mean"])
                throughput_sd = float(row["output_token_throughput_sd"])
                tpot = float(row["mean_tpot_ms_mean"])
                cells.append(
                    f"{throughput:.1f} +/- {throughput_sd:.1f} / {tpot:.2f}"
                )
            lines.append(
                f"| {output_len} | " + " | ".join(cells) + " |"
            )
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    protocol = read_protocol(args.result_dir, "decode_length_sweep")
    required = {
        "configs",
        "input_lengths",
        "output_lengths",
        "reps",
        "mode",
        "concurrency",
        "num_prompts",
    }
    if missing := required - protocol.keys():
        raise ValueError(f"protocol.env missing keys: {sorted(missing)}")

    paths = sorted(
        path
        for path in args.result_dir.glob("*.out")
        if not path.name.startswith("_warmup_")
    )
    rows = [parse_result(path) for path in paths]
    rows.sort(
        key=lambda row: (
            row["config"],
            int(row["input_len"]),
            int(row["output_len"]),
            int(row["rep"]),
        )
    )
    validate(rows, protocol)
    write_summary(args.result_dir / "summary.csv", rows)
    aggregate = aggregate_rows(rows)
    write_aggregate(args.result_dir / "aggregate.csv", aggregate)
    write_paired(
        args.result_dir / "paired_comparisons.csv",
        paired_rows(rows, protocol),
    )
    write_tables(args.result_dir / "tables.md", aggregate, protocol)


if __name__ == "__main__":
    main()
