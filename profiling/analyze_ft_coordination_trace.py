#!/usr/bin/env python3

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

MODES = ("ft_base", "ft_coord")
REQUIRED_SPANS = (
    "FT API submit request (reference)",
    "FT route request reference",
    "FT enqueue request reference",
    "Core preprocess request",
    "Core admit request to scheduler",
)


def read_env(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.partition("=")
        if not separator or not key or key in result:
            raise ValueError(f"{path}: invalid config line {line!r}")
        result[key] = value
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sum_rows(analysis: dict[str, Any], name: str, field: str) -> int:
    return sum(int(row[field]) for row in analysis["rows"] if row["name"] == name)


def validate_server_log(path: Path, coordinated: bool) -> dict[str, Any]:
    text = path.read_text()
    expected = (
        "FT coordination controls: "
        f"routing={coordinated} input_drain_max=0 "
        "frontend_backlog_weight=0"
    )
    if expected not in text:
        raise ValueError(f"{path}: missing coordination controls")
    matches = re.findall(r"FT engine routing: (\{[^\n]+\})", text)
    if not matches:
        raise ValueError(f"{path}: missing engine routing summary")
    routes = ast.literal_eval(matches[-1])
    if set(routes) != {0, 1}:
        raise ValueError(f"{path}: invalid engine set")
    for engine, stats in routes.items():
        if stats["submitted"] <= 0:
            raise ValueError(f"{path}: engine {engine} received no requests")
        for field in (
            "final_inflight",
            "final_route_work",
            "final_frontend_backlog",
        ):
            if stats[field] != 0:
                raise ValueError(f"{path}: engine {engine} {field} is nonzero")
    return routes


def validate_run(
    result_dir: Path,
    mode: str,
    config: dict[str, str],
) -> dict[str, Any]:
    directory = result_dir / mode
    prompts = int(config["measured_prompts"])
    input_len = int(config["input_len"])
    output_len = int(config["output_len"])
    benchmark = json.loads((directory / "bench.json").read_text())
    if benchmark["completed"] != prompts or benchmark.get("failed", 0):
        raise ValueError(f"{mode}: request count mismatch")
    if benchmark["total_input_tokens"] != prompts * input_len:
        raise ValueError(f"{mode}: input token mismatch")
    if benchmark["total_output_tokens"] != prompts * output_len:
        raise ValueError(f"{mode}: output token mismatch")
    if benchmark.get("input_lens") != [input_len] * prompts:
        raise ValueError(f"{mode}: per-request input lengths differ")
    if benchmark.get("output_lens") != [output_len] * prompts:
        raise ValueError(f"{mode}: per-request output lengths differ")
    if any(benchmark.get("errors", [])):
        raise ValueError(f"{mode}: request errors are present")

    analysis = json.loads((directory / "analysis.json").read_text())
    for span in REQUIRED_SPANS:
        count = sum_rows(analysis, span, "count")
        truncated = sum_rows(analysis, span, "truncated_count")
        if count != prompts or truncated:
            raise ValueError(f"{mode}: {span!r} count={count}, truncated={truncated}")
    steady = analysis["steady_state"]
    completion = steady["scheduler_to_final_output"]
    if completion["complete_pair_count"] != prompts:
        raise ValueError(f"{mode}: incomplete scheduler/output pairs")
    for field in (
        "duplicate_admission_count",
        "duplicate_completion_count",
        "truncated_admission_count",
        "unmatched_admission_count",
        "unmatched_completion_count",
        "invalid_count",
        "missing_output_token_count",
        "unexpected_output_token_count",
    ):
        if completion[field]:
            raise ValueError(f"{mode}: {field}={completion[field]}")
    if len(steady["gpu_tracks"]) != 2:
        raise ValueError(f"{mode}: expected two GPU tracks")
    if len(steady["engine_input_wait_tracks"]) != 2:
        raise ValueError(f"{mode}: expected two engine wait tracks")

    cropped = result_dir / (f"{mode}_short_c{config['concurrency']}.perfetto")
    with gzip.open(cropped, "rb") as file:
        if not file.read(1):
            raise ValueError(f"{mode}: empty cropped trace")

    routes = validate_server_log(
        directory / "server.log",
        coordinated=mode == "ft_coord",
    )
    waits = steady["engine_input_wait_tracks"]
    return {
        "benchmark": {
            "request_throughput": benchmark["request_throughput"],
            "mean_e2el_ms": benchmark["mean_e2el_ms"],
            "median_e2el_ms": benchmark["median_e2el_ms"],
            "p99_e2el_ms": benchmark["p99_e2el_ms"],
        },
        "steady_state": {
            "completed_requests_per_s": completion["completed_requests_per_s"],
            "gpu_active_pct": steady["gpu_active_pct"],
            "gpu_track_active_pct": [
                track["active_pct"] for track in steady["gpu_tracks"]
            ],
            "engine_wait_pct": [track["wait_pct"] for track in waits],
            "latency": completion["latency"],
            "scheduler_inflight": completion["scheduler_inflight"],
        },
        "service_window": {
            "model_submission_count": analysis["model_submission_count"],
            "output_bundle_count": analysis["output_bundles"]["count"],
            "mean_outputs_per_bundle": analysis["output_bundles"]["mean_outputs"],
            "gpu_idle_gaps_over_25ms": analysis["gpu_idle_gaps"]["over_25ms_count"],
            "gpu_idle_gaps_over_50ms": analysis["gpu_idle_gaps"]["over_50ms_count"],
        },
        "engine_routing": routes,
        "external_request_id_set_sha256": completion["external_request_id_set_sha256"],
        "cropped_trace": cropped.name,
    }


def percentage_change(candidate: float, baseline: float) -> float:
    return (candidate / baseline - 1) * 100


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()

    configs = {
        mode: read_env(args.result_dir / mode / "effective_config.env")
        for mode in MODES
    }
    differing = {
        key
        for key in configs["ft_base"].keys() | configs["ft_coord"].keys()
        if configs["ft_base"].get(key) != configs["ft_coord"].get(key)
    }
    if differing != {"coord_routing"}:
        raise ValueError(f"effective config differences: {sorted(differing)}")

    manifests = [args.result_dir / mode / "request_stream.tsv" for mode in MODES]
    if manifests[0].read_bytes() != manifests[1].read_bytes():
        raise ValueError("request stream manifests differ")

    runs = {mode: validate_run(args.result_dir, mode, configs[mode]) for mode in MODES}
    if (
        runs["ft_base"]["external_request_id_set_sha256"]
        != runs["ft_coord"]["external_request_id_set_sha256"]
    ):
        raise ValueError("traced request ID sets differ")

    base = runs["ft_base"]
    coord = runs["ft_coord"]
    changes = {
        "benchmark_throughput_pct": percentage_change(
            coord["benchmark"]["request_throughput"],
            base["benchmark"]["request_throughput"],
        ),
        "steady_throughput_pct": percentage_change(
            coord["steady_state"]["completed_requests_per_s"],
            base["steady_state"]["completed_requests_per_s"],
        ),
        "steady_p50_latency_pct": percentage_change(
            coord["steady_state"]["latency"]["p50_us"],
            base["steady_state"]["latency"]["p50_us"],
        ),
        "steady_p99_latency_pct": percentage_change(
            coord["steady_state"]["latency"]["p99_us"],
            base["steady_state"]["latency"]["p99_us"],
        ),
    }
    output = {
        "common_config": {
            key: value
            for key, value in configs["ft_base"].items()
            if key != "coord_routing"
        },
        "effective_config_diff_keys": sorted(differing),
        "request_stream_sha256": sha256(manifests[0]),
        "runs": runs,
        "changes": changes,
    }
    (args.result_dir / "summary.json").write_text(json.dumps(output, indent=2) + "\n")

    config = configs["ft_base"]
    lines = [
        "# FT coordination paired trace",
        "",
        f"Common workload: {config['input_len']} input -> "
        f"{config['output_len']} output token, c{config['concurrency']}, "
        f"{config['measured_prompts']} measured requests.",
        "",
        "| Mode | bench req/s | steady req/s | admit->final p50 / p99 | "
        "any GPU | GPU 0 / GPU 1 | engine waits | submissions | "
        "outputs/bundle | idle gaps >=25 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        run = runs[mode]
        steady = run["steady_state"]
        service = run["service_window"]
        tracks = " / ".join(f"{value:.1f}%" for value in steady["gpu_track_active_pct"])
        waits = " / ".join(f"{value:.1f}%" for value in steady["engine_wait_pct"])
        lines.append(
            f"| {mode} | {run['benchmark']['request_throughput']:.2f} | "
            f"{steady['completed_requests_per_s']:.2f} | "
            f"{steady['latency']['p50_us'] / 1000:.2f} / "
            f"{steady['latency']['p99_us'] / 1000:.2f} ms | "
            f"{steady['gpu_active_pct']:.1f}% | {tracks} | {waits} | "
            f"{service['model_submission_count']} | "
            f"{service['mean_outputs_per_bundle']:.2f} | "
            f"{service['gpu_idle_gaps_over_25ms']} |"
        )
    lines.extend(
        [
            "",
            "Candidate changes versus baseline: benchmark throughput "
            f"**{changes['benchmark_throughput_pct']:+.2f}%**, centered "
            "steady-window throughput "
            f"**{changes['steady_throughput_pct']:+.2f}%**, admit-to-final "
            f"p50 **{changes['steady_p50_latency_pct']:+.2f}%**, p99 "
            f"**{changes['steady_p99_latency_pct']:+.2f}%**.",
            "",
            "The effective configurations differ only in "
            "`coord_routing`; request manifests and traced request-ID sets "
            "match exactly.",
            "",
        ]
    )
    (args.result_dir / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
