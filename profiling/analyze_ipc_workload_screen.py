#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path

FILENAME_RE = re.compile(
    r"(?P<config>stock1|ft1)_(?P<workload>.+)_"
    r"(?P<mode>stream|nonstream)_c(?P<concurrency>\d+)_"
    r"rep(?P<rep>\d+)\.out$"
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
STREAM_METRICS = {
    "successful": r"Successful requests:\s+(\d+)",
    "failed": r"Failed requests:\s+(\d+)",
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
SUMMARY_FIELDS = [
    "config",
    "workload",
    "mode",
    "concurrency",
    "rep",
    "successful",
    "failed",
    "request_throughput",
    "output_token_throughput",
    "duration_s",
    "mean_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "mean_itl_ms",
    "p99_itl_ms",
    "mean_e2el_ms",
    "p99_e2el_ms",
    "response_bytes",
    "mean_response_bytes",
]


def read_protocol(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.partition("=")
        if not separator or key in result:
            raise ValueError(f"invalid protocol line: {line}")
        result[key] = value
    return result


def parse_stream(text: str, path: Path) -> dict[str, str]:
    result = {}
    for name, pattern in STREAM_METRICS.items():
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f"{path}: missing {name}")
        result[name] = match.group(1)
    return result


def parse_nonstream(text: str, path: Path) -> dict[str, str]:
    line = next(
        (line for line in text.splitlines() if line.startswith("RESULT ")),
        None,
    )
    if line is None:
        raise ValueError(f"{path}: missing RESULT")
    result = {}
    for item in line.removeprefix("RESULT ").split():
        key, separator, value = item.partition("=")
        if not separator or key in result:
            raise ValueError(f"{path}: invalid RESULT item: {item}")
        result[key] = value
    required = {
        "successful",
        "failed",
        "duration_s",
        "request_throughput",
        "output_token_throughput",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "p99_latency_ms",
        "response_bytes",
        "mean_response_bytes",
    }
    if missing := required - result.keys():
        raise ValueError(f"{path}: missing RESULT fields: {sorted(missing)}")
    return result


def parse_result(path: Path) -> dict[str, str]:
    match = FILENAME_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"unexpected filename: {path.name}")
    row = {field: "" for field in SUMMARY_FIELDS}
    row.update(match.groupdict())
    text = path.read_text()
    if row["mode"] == "stream":
        row.update(parse_stream(text, path))
    else:
        row.update(parse_nonstream(text, path))
    return row


def mean_sd_ci95(values: list[float]) -> tuple[float, float, float, float]:
    mean = statistics.mean(values)
    if len(values) == 1:
        return mean, 0.0, mean, mean
    sd = statistics.stdev(values)
    critical = T_CRITICAL_95.get(len(values) - 1, 1.96)
    half_width = critical * sd / math.sqrt(len(values))
    return mean, sd, mean - half_width, mean + half_width


def write_summary(result_dir: Path, rows: list[dict[str, str]]) -> None:
    with (result_dir / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_aggregate(result_dir: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "config",
        "workload",
        "mode",
        "concurrency",
        "n",
        "request_throughput_mean",
        "request_throughput_sd",
        "request_throughput_ci95_low",
        "request_throughput_ci95_high",
        "latency_metric",
        "latency_mean_ms",
        "latency_sd_ms",
        "latency_ci95_low_ms",
        "latency_ci95_high_ms",
        "mean_response_bytes",
    ]
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["config"], row["workload"]), []).append(row)
    with (result_dir / "aggregate.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for (config, workload), group in sorted(groups.items()):
            throughput = [
                float(row["request_throughput"]) for row in group
            ]
            latency_metric = (
                "p99_e2el_ms"
                if group[0]["mode"] == "stream"
                else "p99_latency_ms"
            )
            latency = [float(row[latency_metric]) for row in group]
            throughput_stats = mean_sd_ci95(throughput)
            latency_stats = mean_sd_ci95(latency)
            response_sizes = [
                float(row["mean_response_bytes"])
                for row in group
                if row["mean_response_bytes"]
            ]
            writer.writerow(
                {
                    "config": config,
                    "workload": workload,
                    "mode": group[0]["mode"],
                    "concurrency": group[0]["concurrency"],
                    "n": len(group),
                    "request_throughput_mean": throughput_stats[0],
                    "request_throughput_sd": throughput_stats[1],
                    "request_throughput_ci95_low": throughput_stats[2],
                    "request_throughput_ci95_high": throughput_stats[3],
                    "latency_metric": latency_metric,
                    "latency_mean_ms": latency_stats[0],
                    "latency_sd_ms": latency_stats[1],
                    "latency_ci95_low_ms": latency_stats[2],
                    "latency_ci95_high_ms": latency_stats[3],
                    "mean_response_bytes": (
                        statistics.mean(response_sizes)
                        if response_sizes
                        else ""
                    ),
                }
            )


def write_paired(result_dir: Path, rows: list[dict[str, str]]) -> None:
    indexed = {
        (row["config"], row["workload"], int(row["rep"])): row
        for row in rows
    }
    workloads = sorted({row["workload"] for row in rows})
    reps = sorted({int(row["rep"]) for row in rows})
    fields = [
        "workload",
        "metric",
        "n",
        "ratio_mean",
        "ratio_sd",
        "ratio_ci95_low",
        "ratio_ci95_high",
        *[f"rep{rep}" for rep in reps],
    ]
    with (result_dir / "paired_ft_to_stock.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for workload in workloads:
            mode = indexed[("ft1", workload, reps[0])]["mode"]
            metrics = (
                [
                    "request_throughput",
                    "mean_ttft_ms",
                    "median_ttft_ms",
                    "p99_ttft_ms",
                    "mean_e2el_ms",
                    "p99_e2el_ms",
                ]
                if mode == "stream"
                else [
                    "request_throughput",
                    "mean_latency_ms",
                    "p50_latency_ms",
                    "p99_latency_ms",
                ]
            )
            for metric in metrics:
                ratios = [
                    float(indexed[("ft1", workload, rep)][metric])
                    / float(indexed[("stock1", workload, rep)][metric])
                    for rep in reps
                ]
                stats = mean_sd_ci95(ratios)
                output = {
                    "workload": workload,
                    "metric": metric,
                    "n": len(ratios),
                    "ratio_mean": stats[0],
                    "ratio_sd": stats[1],
                    "ratio_ci95_low": stats[2],
                    "ratio_ci95_high": stats[3],
                }
                output.update(
                    {
                        f"rep{rep}": ratio
                        for rep, ratio in zip(reps, ratios)
                    }
                )
                writer.writerow(output)


def validate(
    rows: list[dict[str, str]], protocol: dict[str, str]
) -> None:
    configs = protocol["configs"].split()
    workloads = protocol["workloads"].split()
    reps = range(1, int(protocol["reps"]) + 1)
    expected = {
        (config, workload, rep)
        for config in configs
        for workload in workloads
        for rep in reps
    }
    actual = {
        (row["config"], row["workload"], int(row["rep"]))
        for row in rows
    }
    if actual != expected:
        raise ValueError(
            f"incomplete matrix; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    for row in rows:
        if int(row["successful"]) <= 0 or int(row["failed"]) != 0:
            raise ValueError(f"invalid request counts: {row}")
        for field in ("request_throughput", "output_token_throughput"):
            value = float(row[field])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {field}: {row}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    protocol = read_protocol(args.result_dir / "protocol.env")
    if protocol.get("experiment") != "ipc_workload_screen":
        raise ValueError("wrong experiment")
    paths = sorted(
        path
        for path in args.result_dir.glob("*.out")
        if not path.name.startswith("_warmup")
    )
    rows = [parse_result(path) for path in paths]
    rows.sort(
        key=lambda row: (
            row["workload"],
            row["config"],
            int(row["rep"]),
        )
    )
    validate(rows, protocol)
    write_summary(args.result_dir, rows)
    write_aggregate(args.result_dir, rows)
    write_paired(args.result_dir, rows)


if __name__ == "__main__":
    main()
