#!/usr/bin/env python3

import argparse
import csv
import re
from pathlib import Path

from analyze_api_scaling import (
    METRICS as BASE_METRICS,
    mean_sd_ci95,
    protocol_int,
    protocol_ints,
    read_protocol,
    require_protocol_keys,
    validate_matrix,
)

METRICS = (
    *BASE_METRICS,
    "mean_ttft_ms",
    "p99_ttft_ms",
    "mean_e2el_ms",
    "p99_e2el_ms",
)


CONFIG_RE = re.compile(r"ft_api_threads(?P<count>\d+)$")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        match = CONFIG_RE.fullmatch(row["config"])
        if match is None:
            raise ValueError(f"unexpected config: {row['config']}")
        row["api_threads"] = match.group("count")
    return rows


def write_aggregate(result_dir: Path, rows: list[dict[str, str]]) -> None:
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(int(row["api_threads"]), []).append(row)

    fields = ["api_threads", "n"]
    for metric in METRICS:
        fields.extend(
            (
                f"{metric}_mean",
                f"{metric}_sd",
                f"{metric}_ci95_low",
                f"{metric}_ci95_high",
            )
        )

    with (result_dir / "aggregate.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for api_threads, group in sorted(grouped.items()):
            output: dict[str, int | float] = {
                "api_threads": api_threads,
                "n": len(group),
            }
            for metric in METRICS:
                values = [float(row[metric]) for row in group]
                mean, sd, low, high = mean_sd_ci95(values)
                output.update(
                    {
                        f"{metric}_mean": mean,
                        f"{metric}_sd": sd,
                        f"{metric}_ci95_low": low,
                        f"{metric}_ci95_high": high,
                    }
                )
            writer.writerow(output)


def write_paired_ratios(result_dir: Path, rows: list[dict[str, str]]) -> None:
    by_count_rep = {
        (int(row["api_threads"]), int(row["rep"])): row for row in rows
    }
    counts = sorted({count for count, _ in by_count_rep})
    reps = sorted({rep for _, rep in by_count_rep})
    if 1 not in counts:
        raise ValueError("api_threads=1 is required for paired ratios")

    fields = [
        "api_threads",
        "metric",
        "n",
        "ratio_mean",
        "ratio_sd",
        "ratio_ci95_low",
        "ratio_ci95_high",
        *[f"rep{rep}" for rep in reps],
    ]
    with (result_dir / "paired_to_api_threads1.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for api_threads in counts:
            for metric in METRICS:
                ratios = [
                    float(by_count_rep[(api_threads, rep)][metric])
                    / float(by_count_rep[(1, rep)][metric])
                    for rep in reps
                ]
                mean, sd, low, high = mean_sd_ci95(ratios)
                output: dict[str, int | float | str] = {
                    "api_threads": api_threads,
                    "metric": metric,
                    "n": len(ratios),
                    "ratio_mean": mean,
                    "ratio_sd": sd,
                    "ratio_ci95_low": low,
                    "ratio_ci95_high": high,
                }
                output.update(
                    {f"rep{rep}": ratio for rep, ratio in zip(reps, ratios)}
                )
                writer.writerow(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()

    protocol = read_protocol(args.result_dir, "ft_api_thread_scaling")
    require_protocol_keys(
        protocol,
        {
            "api_threads",
            "reps",
            "mode",
            "concurrency",
            "num_prompts",
            "input_len",
            "output_len",
        },
    )
    expected_threads = protocol_ints(protocol, "api_threads")
    if expected_threads is not None and any(
        count <= 0 for count in expected_threads
    ):
        raise ValueError("api_threads must all be positive")
    rows = read_rows(args.result_dir / "summary.csv")
    validate_matrix(
        rows,
        axis_field="api_threads",
        expected_axis_values=expected_threads,
        expected_reps=protocol_int(protocol, "reps"),
        expected_mode=protocol.get("mode"),
        expected_concurrency=protocol_int(protocol, "concurrency"),
        expected_prompts=protocol_int(protocol, "num_prompts"),
        expected_input_len=protocol_int(protocol, "input_len"),
        expected_output_len=protocol_int(protocol, "output_len"),
    )
    write_aggregate(args.result_dir, rows)
    write_paired_ratios(args.result_dir, rows)


if __name__ == "__main__":
    main()
