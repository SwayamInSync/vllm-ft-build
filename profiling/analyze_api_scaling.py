#!/usr/bin/env python3

import argparse
from collections import Counter
import csv
import math
import re
import statistics
from pathlib import Path


CONFIG_RE = re.compile(r"stock_api(?P<count>\d+)$")
METRICS = (
    "request_throughput",
    "output_token_throughput",
    "mean_tpot_ms",
    "mean_itl_ms",
    "p99_itl_ms",
    "median_ttft_ms",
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


def read_protocol(result_dir: Path, experiment: str) -> dict[str, str]:
    path = result_dir / "protocol.env"
    if not path.exists():
        return {}

    protocol: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text().splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or not key:
            raise ValueError(f"{path}:{line_number}: malformed protocol entry")
        if key in protocol:
            raise ValueError(f"{path}:{line_number}: duplicate protocol key {key}")
        protocol[key] = value

    if protocol.get("experiment") != experiment:
        raise ValueError(
            f"{path}: expected experiment={experiment}, "
            f"got {protocol.get('experiment')!r}"
        )
    if protocol.get("schema") != "1":
        raise ValueError(f"{path}: unsupported schema {protocol.get('schema')!r}")
    return protocol


def protocol_int(protocol: dict[str, str], key: str) -> int | None:
    value = protocol.get(key)
    return None if value is None else int(value)


def protocol_ints(protocol: dict[str, str], key: str) -> list[int] | None:
    value = protocol.get(key)
    if value is None:
        return None
    values = [int(item) for item in value.split()]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"protocol key {key} must contain unique integers")
    return values


def require_protocol_keys(
    protocol: dict[str, str],
    keys: set[str],
) -> None:
    if not protocol:
        return
    missing = sorted(keys - protocol.keys())
    if missing:
        raise ValueError(f"protocol.env is missing keys: {missing}")


def mean_sd_ci95(values: list[float]) -> tuple[float, float, float, float]:
    mean = statistics.mean(values)
    if len(values) == 1:
        return mean, 0.0, mean, mean
    sd = statistics.stdev(values)
    critical = T_CRITICAL_95.get(len(values) - 1, 1.96)
    half_width = critical * sd / math.sqrt(len(values))
    return mean, sd, mean - half_width, mean + half_width


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        match = CONFIG_RE.fullmatch(row["config"])
        if match is None:
            raise ValueError(f"unexpected config: {row['config']}")
        row["api_count"] = match.group("count")
    return rows


def validate_matrix(
    rows: list[dict[str, str]],
    *,
    axis_field: str,
    expected_axis_values: list[int] | None = None,
    expected_reps: int | None = None,
    expected_mode: str | None = None,
    expected_concurrency: int | None = None,
    expected_prompts: int | None = None,
    expected_input_len: int | None = None,
    expected_output_len: int | None = None,
) -> None:
    if not rows:
        raise ValueError("summary.csv contains no measured rows")

    modes = {row["mode"] for row in rows}
    concurrencies = {int(row["concurrency"]) for row in rows}
    if len(modes) != 1:
        raise ValueError(f"mixed benchmark modes in summary.csv: {sorted(modes)}")
    if len(concurrencies) != 1:
        raise ValueError(
            "mixed benchmark concurrencies in summary.csv: "
            f"{sorted(concurrencies)}"
        )
    if expected_mode is not None and modes != {expected_mode}:
        raise ValueError(f"expected mode={expected_mode}, got {sorted(modes)}")
    if (
        expected_concurrency is not None
        and concurrencies != {expected_concurrency}
    ):
        raise ValueError(
            f"expected concurrency={expected_concurrency}, "
            f"got {sorted(concurrencies)}"
        )

    cells = [
        (int(row[axis_field]), int(row["rep"]))
        for row in rows
    ]
    duplicates = sorted(cell for cell, count in Counter(cells).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate benchmark cells: {duplicates}")

    actual_axis_values = {axis_value for axis_value, _ in cells}
    actual_reps = {rep for _, rep in cells}
    if expected_axis_values is None:
        expected_axis = actual_axis_values
    else:
        expected_axis = set(expected_axis_values)
    if expected_reps is None:
        expected_rep_set = set(range(1, max(actual_reps) + 1))
    else:
        expected_rep_set = set(range(1, expected_reps + 1))

    expected_cells = {
        (axis_value, rep)
        for axis_value in expected_axis
        for rep in expected_rep_set
    }
    actual_cells = set(cells)
    if actual_cells != expected_cells:
        missing = sorted(expected_cells - actual_cells)
        extra = sorted(actual_cells - expected_cells)
        raise ValueError(
            f"incomplete or unexpected benchmark matrix; "
            f"missing={missing}, extra={extra}"
        )

    successful_counts = {int(row["successful"]) for row in rows}
    if len(successful_counts) != 1 or next(iter(successful_counts)) <= 0:
        raise ValueError(
            "successful-request count must be positive and constant across cells"
        )
    inferred_input_lengths: set[int] = set()
    inferred_output_lengths: set[int] = set()
    for row in rows:
        successful = int(row["successful"])
        if int(row["failed"]) != 0:
            raise ValueError(
                f"{row['config']} rep {row['rep']}: failed requests present"
            )
        input_tokens = int(row["total_input_tokens"])
        output_tokens = int(row["total_output_tokens"])
        if input_tokens <= 0 or input_tokens % successful:
            raise ValueError(
                f"{row['config']} rep {row['rep']}: invalid input-token total"
            )
        if output_tokens <= 0 or output_tokens % successful:
            raise ValueError(
                f"{row['config']} rep {row['rep']}: invalid output-token total"
            )
        inferred_input_lengths.add(input_tokens // successful)
        inferred_output_lengths.add(output_tokens // successful)
        for metric in METRICS:
            value = float(row[metric])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{row['config']} rep {row['rep']}: invalid {metric}"
                )

        if expected_prompts is not None:
            if successful != expected_prompts:
                raise ValueError(
                    f"{row['config']} rep {row['rep']}: expected "
                    f"{expected_prompts} successful requests"
                )
        if expected_prompts is not None and expected_input_len is not None:
            expected_tokens = expected_prompts * expected_input_len
            if input_tokens != expected_tokens:
                raise ValueError(
                    f"{row['config']} rep {row['rep']}: input-token mismatch"
                )
        if expected_prompts is not None and expected_output_len is not None:
            expected_tokens = expected_prompts * expected_output_len
            if output_tokens != expected_tokens:
                raise ValueError(
                    f"{row['config']} rep {row['rep']}: output-token mismatch"
                )
    if len(inferred_input_lengths) != 1:
        raise ValueError("input tokens per request vary across benchmark cells")
    if len(inferred_output_lengths) != 1:
        raise ValueError("output tokens per request vary across benchmark cells")


def write_aggregate(result_dir: Path, rows: list[dict[str, str]]) -> None:
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(int(row["api_count"]), []).append(row)

    fields = ["api_count", "n"]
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
        for api_count, group in sorted(grouped.items()):
            output: dict[str, int | float] = {
                "api_count": api_count,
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
        (int(row["api_count"]), int(row["rep"])): row for row in rows
    }
    counts = sorted({count for count, _ in by_count_rep})
    reps = sorted({rep for _, rep in by_count_rep})
    if 1 not in counts:
        raise ValueError("api_count=1 is required for paired ratios")

    fields = [
        "api_count",
        "metric",
        "n",
        "ratio_mean",
        "ratio_sd",
        "ratio_ci95_low",
        "ratio_ci95_high",
        *[f"rep{rep}" for rep in reps],
    ]
    with (result_dir / "paired_to_api1.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for api_count in counts:
            for metric in METRICS:
                ratios = [
                    float(by_count_rep[(api_count, rep)][metric])
                    / float(by_count_rep[(1, rep)][metric])
                    for rep in reps
                ]
                mean, sd, low, high = mean_sd_ci95(ratios)
                output: dict[str, int | float | str] = {
                    "api_count": api_count,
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

    protocol = read_protocol(args.result_dir, "stock_api_scaling")
    require_protocol_keys(
        protocol,
        {
            "api_counts",
            "reps",
            "mode",
            "concurrency",
            "num_prompts",
            "input_len",
            "output_len",
        },
    )
    expected_counts = protocol_ints(protocol, "api_counts")
    if expected_counts is not None and any(count <= 0 for count in expected_counts):
        raise ValueError("api_counts must all be positive")
    rows = read_rows(args.result_dir / "summary.csv")
    validate_matrix(
        rows,
        axis_field="api_count",
        expected_axis_values=expected_counts,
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
