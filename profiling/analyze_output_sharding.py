#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import ijson

from analyze_short_coordination import (
    _load_json,
    _read_env,
    _request_ids,
    _sha256,
    _validate_benchmark,
)

_RANDOM_SUFFIX = re.compile(r"-[0-9a-f]{8}$")
_REQUIRED_CROP_SPANS = {
    "Frontend process outputs",
    "FT await input reference",
}


def _trace_external_ids(path: Path) -> set[str]:
    request_ids = set()
    with gzip.open(path, "rb") as file:
        for event in ijson.items(file, "traceEvents.item", use_float=True):
            if event.get("name") != "Frontend process outputs":
                continue
            for request_id in event.get("args", {}).get("request_ids", []):
                if isinstance(request_id, str):
                    request_ids.add(_RANDOM_SUFFIX.sub("", request_id))
    return request_ids


def _validate_crop(path: Path) -> dict[str, Any]:
    counts = {name: 0 for name in sorted(_REQUIRED_CROP_SPANS)}
    clipped = {name: 0 for name in sorted(_REQUIRED_CROP_SPANS)}
    with gzip.open(path, "rb") as file:
        for event in ijson.items(file, "traceEvents.item", use_float=True):
            name = event.get("name")
            if name not in counts:
                continue
            counts[name] += 1
            if event.get("args", {}).get("cropped_to_steady_window"):
                clipped[name] += 1
    missing = [name for name, count in counts.items() if not count]
    if missing:
        raise ValueError(f"{path}: missing required spans: {missing}")
    clipped = {name: count for name, count in clipped.items() if count}
    if clipped:
        raise ValueError(f"{path}: clipped required spans: {clipped}")
    with gzip.open(path, "rb") as file:
        metadata = next(ijson.items(file, "metadata", use_float=True), {})
    if metadata.get("cropped_steady_window") != "true":
        raise ValueError(f"{path}: not marked as a steady-window crop")
    if metadata.get("partial_complete_event_policy") != "drop":
        raise ValueError(f"{path}: partial complete events were not dropped")
    window_us = float(metadata.get("window_duration_us", 0))
    if abs(window_us - 2_000_000) > 1e-3:
        raise ValueError(f"{path}: expected a 2-second crop")
    return {
        "path": path.name,
        "size_bytes": path.stat().st_size,
        "window_us": window_us,
        "required_span_counts": counts,
        "clipped_required_span_count": 0,
        "dropped_partial_complete_events": int(
            metadata.get("dropped_partial_complete_events", 0)
        ),
    }


def _format_percentiles(bench: dict[str, Any], prefix: str) -> str:
    return " / ".join(
        f"{float(bench[f'{name}_{prefix}_ms']):.2f}"
        for name in ("mean", "p50", "p95", "p99")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()

    configs = {
        mode: _read_env(args.result_dir / mode / "effective_config.env")
        for mode in ("inline", "shard2")
    }
    differing = {
        key
        for key in configs["inline"].keys() | configs["shard2"].keys()
        if configs["inline"].get(key) != configs["shard2"].get(key)
    }
    if differing != {"output_sharding"}:
        raise ValueError(f"effective config differences: {sorted(differing)}")
    common = dict(configs["inline"])
    common.pop("output_sharding")
    prompts = int(common["measured_prompts"])
    trace_prompts = int(common["trace_prompts"])
    input_len = int(common["input_len"])
    output_len = int(common["output_len"])
    concurrency = int(common["concurrency"])
    logprobs = int(common["logprobs"])
    api_frontends = int(common["api_frontends"])
    steady_window_offset_ms = float(common["steady_window_offset_ms"])

    manifests = {
        mode: args.result_dir / mode / "request_stream.tsv"
        for mode in ("inline", "shard2")
    }
    if manifests["inline"].read_bytes() != manifests["shard2"].read_bytes():
        raise ValueError("inline and shard2 request streams differ")
    manifest_ids = _request_ids(manifests["inline"])
    if len(manifest_ids) != prompts:
        raise ValueError("request-stream row count differs from measured prompts")
    if trace_prompts > prompts:
        raise ValueError("trace prompts exceed request-stream rows")
    expected_trace_external_ids = {
        f"cmpl-{request_id}-0"
        for request_id in manifest_ids[:trace_prompts]
    }

    runs = {}
    for mode, expected_threads in (
        ("inline", api_frontends),
        ("shard2", 2 * api_frontends),
    ):
        directory = args.result_dir / mode
        bench = _validate_benchmark(
            directory / "bench.json",
            prompts,
            input_len,
            output_len,
        )
        _validate_benchmark(
            directory / "trace_bench.json",
            trace_prompts,
            input_len,
            output_len,
        )
        analysis = _load_json(directory / "analysis.json")
        if len(analysis["steady_state"]["gpu_tracks"]) != 2:
            raise ValueError(f"{mode}: expected two GPU tracks")
        output_stage = analysis["frontend_output_processing"]
        if output_stage["thread_count"] != expected_threads:
            raise ValueError(
                f"{mode}: output threads={output_stage['thread_count']}, "
                f"expected={expected_threads}"
            )
        if output_stage["span_count"] <= 0 or output_stage["output_count"] <= 0:
            raise ValueError(f"{mode}: no output-processing work in trace")
        trace_ids = _trace_external_ids(
            directory / "full.perfetto.json.gz"
        )
        if trace_ids != expected_trace_external_ids:
            raise ValueError(
                f"{mode}: traced external request IDs differ from the manifest"
            )
        crop = _validate_crop(
            args.result_dir
            / f"ft_{mode}_lp{logprobs}_c{concurrency}.perfetto"
        )
        steady = analysis["steady_state"]
        completion = steady["scheduler_to_final_output"]
        for key in (
            "duplicate_admission_count",
            "duplicate_completion_count",
            "truncated_admission_count",
            "unmatched_admission_count",
            "unmatched_completion_count",
            "invalid_count",
        ):
            if completion[key]:
                raise ValueError(f"{mode}: {key}={completion[key]}")
        if completion["complete_pair_count"] != trace_prompts:
            raise ValueError(
                f"{mode}: complete pairs={completion['complete_pair_count']}"
            )
        runs[mode] = {
            "benchmark": {
                key: bench[key]
                for key in (
                    "request_throughput",
                    "output_throughput",
                    "mean_ttft_ms",
                    "p50_ttft_ms",
                    "p95_ttft_ms",
                    "p99_ttft_ms",
                    "mean_tpot_ms",
                    "p50_tpot_ms",
                    "p95_tpot_ms",
                    "p99_tpot_ms",
                    "mean_itl_ms",
                    "p50_itl_ms",
                    "p95_itl_ms",
                    "p99_itl_ms",
                    "mean_e2el_ms",
                    "p50_e2el_ms",
                    "p95_e2el_ms",
                    "p99_e2el_ms",
                )
            },
            "gpu_active_pct": steady["gpu_active_pct"],
            "gpu_tracks": steady["gpu_tracks"],
            "gpu_streams": steady["gpu_streams"],
            "full_window_gpu_active_pct": analysis["gpu_active_pct"],
            "full_window_gpu_tracks": analysis["gpu_tracks"],
            "engine_input_wait_tracks": steady[
                "engine_input_wait_tracks"
            ],
            "output_processing": output_stage,
            "steady_output_processing": steady[
                "frontend_output_processing"
            ],
            "scheduler_to_final_output": completion,
            "trace_external_request_count": len(trace_ids),
            "trace_external_request_set_sha256": hashlib.sha256(
                "\n".join(sorted(trace_ids)).encode()
            ).hexdigest(),
            "cropped_trace": crop,
        }

    inline_rate = float(runs["inline"]["benchmark"]["request_throughput"])
    shard_rate = float(runs["shard2"]["benchmark"]["request_throughput"])
    throughput_change = (shard_rate / inline_rate - 1) * 100
    inline_stage = runs["inline"]["steady_output_processing"]
    shard_stage = runs["shard2"]["steady_output_processing"]
    inline_gpu_max = max(
        float(track["active_pct"])
        for track in runs["inline"]["gpu_tracks"]
    )
    inline_engine_wait_min = min(
        (
            float(track["wait_pct"])
            for track in runs["inline"]["engine_input_wait_tracks"]
        ),
        default=0.0,
    )
    cpu_stage_bound = (
        float(inline_stage["summed_lane_occupancy_pct"]) >= 20
        and inline_gpu_max <= 30
        and inline_engine_wait_min >= 70
        and throughput_change >= 10
        and int(shard_stage["max_parallelism"])
        > int(inline_stage["max_parallelism"])
        and (
            float(runs["shard2"]["full_window_gpu_active_pct"])
            - float(runs["inline"]["full_window_gpu_active_pct"])
            >= 10
        )
    )
    summary = {
        "common_config": common,
        "effective_config_diff_keys": sorted(differing),
        "request_stream_sha256": _sha256(manifests["inline"]),
        "same_ordered_request_stream": True,
        "shard2_throughput_change_pct": throughput_change,
        "output_cpu_stage_bound": cpu_stage_bound,
        "classification_rule": {
            "inline_output_lane_occupancy_pct_min": 20,
            "inline_per_gpu_active_pct_max": 30,
            "inline_engine_input_wait_pct_min": 70,
            "shard2_throughput_change_pct_min": 10,
            "shard2_max_parallelism_gt_inline": True,
            "shard2_full_window_gpu_active_increase_points_min": 10,
        },
        "runs": runs,
    }
    (args.result_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    lines = [
        f"# FT output-sharding trace: LP{logprobs}, c{concurrency}",
        "",
        (
            f"Matched workload: {input_len} input -> {output_len} output "
            f"tokens, LP{logprobs}, {prompts} requests after "
            f"{common['warmup_prompts']} warmups, {api_frontends} FT API "
            "loop and two in-process engines."
        ),
        "",
        "| Output mode | req/s | output tok/s | "
        "TTFT mean / p50 / p95 / p99 ms | "
        "TPOT mean / p50 / p95 / p99 ms | "
        "ITL mean / p50 / p95 / p99 ms | "
        "E2E mean / p50 / p95 / p99 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ("inline", "shard2"):
        bench = runs[mode]["benchmark"]
        lines.append(
            f"| {mode} | {bench['request_throughput']:.2f} | "
            f"{bench['output_throughput']:.2f} | "
            f"{_format_percentiles(bench, 'ttft')} | "
            f"{_format_percentiles(bench, 'tpot')} | "
            f"{_format_percentiles(bench, 'itl')} | "
            f"{_format_percentiles(bench, 'e2el')} |"
        )
    inline_bench = runs["inline"]["benchmark"]
    shard_bench = runs["shard2"]["benchmark"]

    def change(metric: str) -> float:
        return (
            float(shard_bench[metric]) / float(inline_bench[metric]) - 1
        ) * 100

    lines.extend(
        [
            "",
            f"Output sharding throughput change: **{throughput_change:+.2f}%**.",
            (
                "Latency tradeoff: mean/p50 TTFT changed "
                f"**{change('mean_ttft_ms'):+.1f}%/"
                f"{change('p50_ttft_ms'):+.1f}%**, while p95/p99 TTFT "
                f"changed **{change('p95_ttft_ms'):+.1f}%/"
                f"{change('p99_ttft_ms'):+.1f}%**. Mean TPOT, ITL, and E2E "
                f"changed **{change('mean_tpot_ms'):+.1f}%/"
                f"{change('mean_itl_ms'):+.1f}%/"
                f"{change('mean_e2el_ms'):+.1f}%**."
            ),
            (
                "These are point estimates from one paired capture; the "
                "earlier repeated LP100 sweep remains the uncertainty check."
            ),
            "",
            "## Trace evidence",
            "",
            (
                f"Both 2-second crops begin {steady_window_offset_ms / 1000:g} "
                "seconds after their first traced request submission."
            ),
            "",
            "| Output mode | Output lanes active | Output-stage active wall | "
            "Summed lane occupancy | Mean / max parallelism | "
            "Engine input wait | 2s any GPU active | "
            "Full-window any GPU active | Admit-to-final outstanding mean / p95 | "
            "Per-GPU active (2s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for mode in ("inline", "shard2"):
        run = runs[mode]
        stage = run["steady_output_processing"]
        gpu_tracks = ", ".join(
            f"{track['active_pct']:.1f}%"
            for track in run["gpu_tracks"]
        )
        engine_wait = ", ".join(
            f"{track['wait_pct']:.1f}%"
            for track in run["engine_input_wait_tracks"]
        )
        inflight = run["scheduler_to_final_output"]["scheduler_inflight"]
        lines.append(
            f"| {mode} | {stage['thread_count']} | "
            f"{stage['active_wall_pct']:.1f}% | "
            f"{stage['summed_lane_occupancy_pct']:.1f}% | "
            f"{stage['mean_parallelism_when_active']:.2f} / "
            f"{stage['max_parallelism']} | "
            f"{engine_wait} | "
            f"{run['gpu_active_pct']:.1f}% | "
            f"{run['full_window_gpu_active_pct']:.1f}% | "
            f"{inflight['mean']:.1f} / {inflight['p95']:.1f} | "
            f"{gpu_tracks} |"
        )
    inline_wait = runs["inline"]["engine_input_wait_tracks"]
    shard_wait = runs["shard2"]["engine_input_wait_tracks"]
    lines.extend(
        [
            "",
            (
                "At the same service-relative time, inline holds "
                f"{runs['inline']['scheduler_to_final_output']['scheduler_inflight']['mean']:.1f} "
                "admit-to-final outstanding requests but its one output lane is "
                f"{inline_stage['summed_lane_occupancy_pct']:.1f}% occupied, "
                f"the engines wait {min(float(row['wait_pct']) for row in inline_wait):.1f}% "
                "or more, and the GPUs are idle. Shard2 runs two output lanes "
                f"at {shard_stage['summed_lane_occupancy_pct']:.1f}% combined "
                "occupancy, cuts engine wait to "
                f"{max(float(row['wait_pct']) for row in shard_wait):.1f}% or "
                f"less, and restores {runs['shard2']['gpu_active_pct']:.1f}% "
                "GPU activity."
            ),
        ]
    )
    lines.extend(
        [
            "",
            (
                "Operational classification: **output CPU-stage bound**."
                if cpu_stage_bound
                else (
                    "Operational classification: **the predeclared "
                    "output-CPU-bound criteria were not all met**."
                )
            ),
            "",
            "This classification means the configured output-processing lanes "
            "are the constrained application stage; it does not mean every "
            "host CPU core is saturated.",
            "",
            "Python stacks are intentionally disabled in these presentation "
            "traces: stack collection materially distorts this workload. The "
            "CPU-stage classification instead combines a controlled "
            "output-sharding intervention with the existing output-lane, "
            "engine-wait, and GPU-activity instrumentation.",
            "",
            "## Verification",
            "",
            "- Effective configs differ only in `output_sharding`.",
            "- Ordered request manifests are byte-for-byte identical.",
            f"- Both unprofiled {prompts}-request runs and both profiled "
            f"{trace_prompts}-request runs completed with exact "
            f"{input_len}->{output_len} token counts and no errors.",
            "- Traced external request-ID sets exactly match the shared manifest.",
            "- Every traced scheduler admission has one final output; there "
            "are no duplicate, unmatched, invalid, or truncated correlations.",
            "- Both presentation traces are clean 2-second crops with no "
            "boundary-clipped output/wait slices; complete events crossing a "
            "crop boundary are omitted rather than truncated.",
            "",
            "## Output-processing tracks",
            "",
        ]
    )
    for mode in ("inline", "shard2"):
        lines.append(f"**{mode}:**")
        for thread in runs[mode]["steady_output_processing"]["per_thread"]:
            lines.append(
                f"- `{thread['thread']}` (tid {thread['tid']}): "
                f"{thread['window_occupancy_pct']:.1f}% window occupancy, "
                f"{thread['span_count']} spans, "
                f"{thread['output_count']} outputs"
            )
        lines.append("")
    (args.result_dir / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
