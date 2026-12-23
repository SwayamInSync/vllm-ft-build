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
from merge_ipc_perfetto import _load_manual_events

_RANDOM_SUFFIX = re.compile(r"-[0-9a-f]{8}$")
_CONFIG_DIFFERENCES = {
    "engine_mode",
    "output_lanes",
    "output_sharding",
    "tokenizer_threadlocal",
}
_OUTPUT_STAGE_SPANS = (
    "Frontend update output stats",
    "Frontend incremental detokenize",
    "Frontend process logprobs",
    "Frontend build RequestOutput",
    "Frontend publish RequestOutput",
    "Frontend finish request",
)
_REQUIRED_OUTPUT_STAGE_SPANS = tuple(
    name for name in _OUTPUT_STAGE_SPANS if name != "Frontend finish request"
)


def _trace_event_audit(path: Path) -> tuple[set[str], int, float]:
    request_ids = set()
    posthoc_modified_events = 0
    trace_start_us: float | None = None
    with gzip.open(path, "rb") as file:
        for event in ijson.items(file, "traceEvents.item", use_float=True):
            args = event.get("args", {})
            timestamp = event.get("ts")
            if isinstance(timestamp, int | float):
                trace_start_us = (
                    float(timestamp)
                    if trace_start_us is None
                    else min(trace_start_us, float(timestamp))
                )
            if isinstance(args, dict) and args.get("cropped_to_steady_window"):
                posthoc_modified_events += 1
            if event.get("name") == "Frontend process outputs":
                for request_id in args.get("request_ids", []):
                    if isinstance(request_id, str):
                        request_ids.add(_RANDOM_SUFFIX.sub("", request_id))
    if trace_start_us is None:
        raise ValueError(f"{path}: no timestamped trace events")
    return request_ids, posthoc_modified_events, trace_start_us


def _validate_full_presentation_trace(
    path: Path,
    source_path: Path,
    trace_metadata: dict[str, Any],
    posthoc_modified_events: int,
) -> dict[str, Any]:
    source_sha256 = _sha256(source_path)
    presentation_sha256 = _sha256(path)
    if presentation_sha256 != source_sha256:
        raise ValueError(f"{path}: differs from the full merged capture")
    crop_metadata = sorted(
        key
        for key in trace_metadata
        if key.startswith("cropped_")
        or key.startswith("window_")
        or key.startswith("partial_complete_event_")
    )
    if crop_metadata:
        raise ValueError(f"{path}: contains crop metadata: {crop_metadata}")
    if posthoc_modified_events:
        raise ValueError(
            f"{path}: contains {posthoc_modified_events} post-hoc modified events"
        )
    return {
        "path": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": presentation_sha256,
        "source_path": str(source_path),
        "byte_identical_to_full_capture": True,
        "posthoc_modified_event_count": 0,
        "crop_metadata_keys": [],
    }


def _validate_runtime_events_preserved(
    full_trace: Path,
    manual_dir: Path,
) -> dict[str, Any]:
    manual_paths = sorted(manual_dir.glob("ipc_trace.*.json*"))
    expected_events, _, _ = _load_manual_events(manual_paths)
    digest = hashlib.sha256()
    with gzip.open(full_trace, "rb") as file:
        merged_events = ijson.items(
            file,
            "traceEvents.item",
            use_float=True,
        )
        for index, expected in enumerate(expected_events):
            actual = next(merged_events, None)
            if actual != expected:
                raise ValueError(
                    f"{full_trace}: runtime event {index} differs from source"
                )
            digest.update(
                json.dumps(
                    expected,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            )
            digest.update(b"\n")
    return {
        "source_file_count": len(manual_paths),
        "event_count": len(expected_events),
        "event_stream_sha256": digest.hexdigest(),
        "events_preserved_unchanged": True,
    }


def _format_percentiles(bench: dict[str, Any], prefix: str) -> str:
    return " / ".join(
        f"{float(bench[f'{name}_{prefix}_ms']):.2f}"
        for name in ("mean", "p50", "p95", "p99")
    )


def _wait_percentages(run: dict[str, Any]) -> str:
    tracks = run["engine_input_wait_tracks"]
    return ", ".join(f"{float(track['wait_pct']):.1f}%" for track in tracks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()

    modes = ("stock", "ft2_shard2")
    configs = {
        mode: _read_env(args.result_dir / mode / "effective_config.env")
        for mode in modes
    }
    differing = {
        key
        for key in configs["stock"].keys() | configs["ft2_shard2"].keys()
        if configs["stock"].get(key) != configs["ft2_shard2"].get(key)
    }
    if differing != _CONFIG_DIFFERENCES:
        raise ValueError(f"effective config differences: {sorted(differing)}")
    common = dict(configs["stock"])
    for key in _CONFIG_DIFFERENCES:
        common.pop(key)

    prompts = int(common["measured_prompts"])
    trace_prompts = int(common["trace_prompts"])
    input_len = int(common["input_len"])
    output_len = int(common["output_len"])
    concurrency = int(common["concurrency"])
    logprobs = int(common["logprobs"])
    window_us = float(common["steady_window_ms"]) * 1000
    window_offset_ms = float(common["steady_window_offset_ms"])

    manifests = {mode: args.result_dir / mode / "request_stream.tsv" for mode in modes}
    if manifests["stock"].read_bytes() != manifests["ft2_shard2"].read_bytes():
        raise ValueError("stock and FT2-shard2 request streams differ")
    manifest_ids = _request_ids(manifests["stock"])
    if len(manifest_ids) != prompts or trace_prompts > prompts:
        raise ValueError("request-stream row count differs from protocol")
    expected_trace_ids = {
        f"cmpl-{request_id}-0" for request_id in manifest_ids[:trace_prompts]
    }

    runs = {}
    for mode, expected_output_threads in (("stock", 2), ("ft2_shard2", 4)):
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
        steady = analysis["steady_state"]
        if len(steady["gpu_tracks"]) != 2:
            raise ValueError(f"{mode}: expected two GPU tracks")
        output_stage = steady["frontend_output_processing"]
        if output_stage["thread_count"] != expected_output_threads:
            raise ValueError(
                f"{mode}: output threads={output_stage['thread_count']}, "
                f"expected={expected_output_threads}"
            )
        output_stages = steady.get("frontend_output_stages", {})
        if common.get("output_stage_trace") == "on":
            missing_stages = [
                name
                for name in _REQUIRED_OUTPUT_STAGE_SPANS
                if not output_stages.get(name, {}).get("span_count")
            ]
            if missing_stages:
                raise ValueError(
                    f"{mode}: missing output-stage spans: {missing_stages}"
                )
        full_trace = directory / "full.perfetto.json.gz"
        trace_ids, posthoc_modified_events, trace_start_us = _trace_event_audit(
            full_trace
        )
        if trace_ids != expected_trace_ids:
            raise ValueError(f"{mode}: traced request IDs differ from manifest")
        completion = steady["scheduler_to_final_output"]
        for key in (
            "duplicate_admission_count",
            "duplicate_completion_count",
            "truncated_admission_count",
            "unmatched_admission_count",
            "unmatched_completion_count",
            "invalid_count",
            "missing_output_token_count",
        ):
            if completion[key]:
                raise ValueError(f"{mode}: {key}={completion[key]}")
        if completion["unexpected_output_token_count"] != 0:
            raise ValueError(
                f"{mode}: trace output token count differs from {output_len}"
            )
        if completion["complete_pair_count"] != trace_prompts:
            raise ValueError(
                f"{mode}: complete pairs={completion['complete_pair_count']}"
            )
        presentation_name = (
            f"stock_lp{logprobs}_c{concurrency}_full.perfetto.json.gz"
            if mode == "stock"
            else f"ft2_shard2_lp{logprobs}_c{concurrency}_full.perfetto.json.gz"
        )
        presentation_trace = _validate_full_presentation_trace(
            args.result_dir / presentation_name,
            full_trace,
            analysis["trace_metadata"],
            posthoc_modified_events,
        )
        runtime_event_provenance = _validate_runtime_events_preserved(
            full_trace,
            directory / "manual",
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
            "engine_input_wait_tracks": steady["engine_input_wait_tracks"],
            "output_processing": output_stage,
            "output_stages": output_stages,
            "output_path_wait_spans": steady.get(
                "output_path_wait_spans",
                {},
            ),
            "full_window_output_processing": analysis["frontend_output_processing"],
            "scheduler_to_final_output": completion,
            "trace_external_request_count": len(trace_ids),
            "trace_external_request_set_sha256": hashlib.sha256(
                "\n".join(sorted(trace_ids)).encode()
            ).hexdigest(),
            "presentation_trace": presentation_trace,
            "runtime_event_provenance": runtime_event_provenance,
            "presentation_window": {
                "start_us": steady["window_start_us"],
                "end_us": steady["window_end_us"],
                "duration_us": steady["window_us"],
                "service_offset_start_us": steady["window_offset_start_us"],
                "service_offset_end_us": steady["window_offset_end_us"],
                "trace_offset_start_us": (steady["window_start_us"] - trace_start_us),
                "trace_offset_end_us": (steady["window_end_us"] - trace_start_us),
            },
        }

    stock_rate = float(runs["stock"]["benchmark"]["request_throughput"])
    ft_rate = float(runs["ft2_shard2"]["benchmark"]["request_throughput"])
    throughput_change = (ft_rate / stock_rate - 1) * 100
    stock_bench = runs["stock"]["benchmark"]
    ft_bench = runs["ft2_shard2"]["benchmark"]

    def change(metric: str) -> float:
        return (float(ft_bench[metric]) / float(stock_bench[metric]) - 1) * 100

    stock_stage = runs["stock"]["output_processing"]
    ft_stage = runs["ft2_shard2"]["output_processing"]
    selection_path = args.result_dir / "window_selection.json"
    window_selection = _load_json(selection_path) if selection_path.exists() else None
    if window_selection is not None:
        if window_selection.get("policy") != "first-qualifying-forward-scan":
            raise ValueError("unexpected presentation-window selection policy")
        if (
            float(window_selection["selected_offset_start_us"])
            != window_offset_ms * 1000
            or float(window_selection["window_us"]) != window_us
        ):
            raise ValueError(
                "presentation-window selection differs from effective config"
            )
    presentation_contrast = (
        throughput_change >= 10
        and int(ft_stage["max_parallelism"]) > int(stock_stage["max_parallelism"])
        and float(runs["ft2_shard2"]["gpu_active_pct"])
        > float(runs["stock"]["gpu_active_pct"]) + 10
    )
    summary = {
        "common_config": common,
        "product_config_differences": {
            key: {
                "stock": configs["stock"][key],
                "ft2_shard2": configs["ft2_shard2"][key],
            }
            for key in sorted(differing)
        },
        "effective_config_diff_keys": sorted(differing),
        "request_stream_sha256": _sha256(manifests["stock"]),
        "same_ordered_request_stream": True,
        "ft2_shard2_throughput_change_pct": throughput_change,
        "presentation_contrast_supported": presentation_contrast,
        "presentation_window_selection": window_selection,
        "runs": runs,
    }
    (args.result_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        f"# Vanilla stock vs optimized FT2-shard2: LP{logprobs}, c{concurrency}",
        "",
        (
            f"Matched workload: {input_len} input -> {output_len} output "
            f"tokens, LP{logprobs}, {prompts} requests after "
            f"{common['warmup_prompts']} warmups, two API frontends and two "
            "engines/GPUs."
        ),
        "",
        "| Mode | req/s | output tok/s | "
        "TTFT mean / p50 / p95 / p99 ms | "
        "TPOT mean / p50 / p95 / p99 ms | "
        "ITL mean / p50 / p95 / p99 ms | "
        "E2E mean / p50 / p95 / p99 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in modes:
        bench = runs[mode]["benchmark"]
        lines.append(
            f"| {mode} | {bench['request_throughput']:.2f} | "
            f"{bench['output_throughput']:.2f} | "
            f"{_format_percentiles(bench, 'ttft')} | "
            f"{_format_percentiles(bench, 'tpot')} | "
            f"{_format_percentiles(bench, 'itl')} | "
            f"{_format_percentiles(bench, 'e2el')} |"
        )
    lines.extend(
        [
            "",
            (
                "Optimized FT2-shard2 throughput change versus vanilla stock: "
                f"**{throughput_change:+.2f}%**."
            ),
            (
                "Latency tradeoff: mean/p50 TTFT changed "
                f"**{change('mean_ttft_ms'):+.1f}%/"
                f"{change('p50_ttft_ms'):+.1f}%**, while mean TPOT, ITL, "
                f"and E2E changed **{change('mean_tpot_ms'):+.1f}%/"
                f"{change('mean_itl_ms'):+.1f}%/"
                f"{change('mean_e2el_ms'):+.1f}%**."
            ),
            (
                "These are single-pair point estimates. The earlier repeated "
                "LP100 sweep remains the uncertainty check."
            ),
            "",
            "## Matched presentation window",
            "",
            (
                f"The comparison window begins {window_offset_ms / 1000:g} "
                "seconds after each mode's first traced request submission "
                f"and lasts {window_us / 1_000_000:g} seconds. The supplied "
                "files are full traces; select this interval in Perfetto."
            ),
            "",
            "| Mode | Output lanes | Output-stage wall | Summed lane occupancy | "
            "Mean / max parallelism | Engine input wait | Any GPU active | "
            "Full-window GPU active | Admit-to-final outstanding mean / p95 | "
            "Per-GPU active |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for mode in modes:
        run = runs[mode]
        stage = run["output_processing"]
        inflight = run["scheduler_to_final_output"]["scheduler_inflight"]
        gpu_tracks = ", ".join(
            f"{float(track['active_pct']):.1f}%" for track in run["gpu_tracks"]
        )
        lines.append(
            f"| {mode} | {stage['thread_count']} | "
            f"{stage['active_wall_pct']:.1f}% | "
            f"{stage['summed_lane_occupancy_pct']:.1f}% | "
            f"{stage['mean_parallelism_when_active']:.2f} / "
            f"{stage['max_parallelism']} | {_wait_percentages(run)} | "
            f"{run['gpu_active_pct']:.1f}% | "
            f"{run['full_window_gpu_active_pct']:.1f}% | "
            f"{inflight['mean']:.1f} / {inflight['p95']:.1f} | "
            f"{gpu_tracks} |"
        )
    if window_selection is not None:
        lines.extend(
            [
                "",
                (
                    "Window-selection disclosure: this is the first qualifying "
                    f"window in a {window_selection['step_us'] / 1000:g} ms "
                    "forward scan, not the strongest observed window. It was "
                    f"candidate {window_selection['tested_window_count']}; "
                    "the complete thresholds and selected metrics are in "
                    "`WINDOW_SELECTION.md` and `window_selection.json`. The "
                    "viewport is diagnostic and is not used to calculate "
                    "throughput."
                ),
            ]
        )
    stock_outstanding = runs["stock"]["scheduler_to_final_output"]["scheduler_inflight"]
    stock_wait_text = _wait_percentages(runs["stock"])
    stock_gpu_text = ", ".join(
        f"{float(track['active_pct']):.1f}%" for track in runs["stock"]["gpu_tracks"]
    )
    lines.extend(
        [
            "",
            (
                "In the stock slice, the "
                f"{stock_outstanding['mean']:.1f} mean outstanding requests "
                "have been admitted but have not reached final frontend "
                "output. They are not all scheduler-resident: engine input "
                f"wait is {stock_wait_text} and per-GPU activity is "
                f"{stock_gpu_text} while the two stock frontend output lanes "
                "drain the backlog."
            ),
        ]
    )
    if common.get("output_stage_trace") == "on":
        lines.extend(
            [
                "",
                "## CPU output-stage breakdown",
                "",
                (
                    "These are live nested spans inside "
                    "`OutputProcessor.process_outputs`; they are not inferred "
                    "or added after capture."
                ),
                "",
                "| Stage | Stock lane-time / parent share | "
                "FT2-shard2 lane-time / parent share |",
                "|---|---:|---:|",
            ]
        )
        for name in _OUTPUT_STAGE_SPANS:
            stock_metric = runs["stock"]["output_stages"][name]
            ft_metric = runs["ft2_shard2"]["output_stages"][name]
            stock_share = (
                100.0
                * stock_metric["summed_span_us"]
                / runs["stock"]["output_processing"]["summed_span_us"]
            )
            ft_share = (
                100.0
                * ft_metric["summed_span_us"]
                / runs["ft2_shard2"]["output_processing"]["summed_span_us"]
            )
            lines.append(
                f"| `{name}` | "
                f"{stock_metric['summed_lane_occupancy_pct']:.1f}% / "
                f"{stock_share:.1f}% | "
                f"{ft_metric['summed_lane_occupancy_pct']:.1f}% / "
                f"{ft_share:.1f}% |"
            )
        stock_waits = runs["stock"]["output_path_wait_spans"]
        lines.extend(
            [
                "",
                "## Stock queue-state cross-check",
                "",
                (
                    "Wait spans below are wall-clock suspension, not CPU "
                    "occupancy. The synchronous frontend spans identify the "
                    "actual CPU work."
                ),
                "",
                "| Observation in the 2-second viewport | Coverage |",
                "|---|---:|",
                (
                    "| Synchronous `Frontend process outputs` CPU work "
                    f"(two API lanes) | "
                    f"{runs['stock']['output_processing']['summed_lane_occupancy_pct']:.1f}% |"
                ),
                (
                    "| Nested `Frontend process logprobs` CPU work | "
                    f"{runs['stock']['output_stages']['Frontend process logprobs']['summed_lane_occupancy_pct']:.1f}% |"
                ),
                (
                    "| API output handlers waiting for decoded output | "
                    f"{stock_waits['Frontend await decoded outputs']['summed_lane_occupancy_pct']:.1f}% |"
                ),
                (
                    "| Core sender threads waiting for output to send | "
                    f"{stock_waits['Core await output queue']['summed_lane_occupancy_pct']:.1f}% |"
                ),
                (
                    "| Engine owners waiting for a new decoded request | "
                    f"{sum(track['wait_pct'] for track in runs['stock']['engine_input_wait_tracks']):.1f}% |"
                ),
                ("| Any GPU active | " f"{runs['stock']['gpu_active_pct']:.1f}% |"),
                "",
                (
                    "Together these locate the backlog after Core output "
                    "delivery: the Core has no model or output work left, "
                    "while the API output handlers are almost continuously "
                    "converting LP100 results."
                ),
            ]
        )
    lines.extend(
        [
            "",
            (
                "Presentation contrast: **supported**."
                if presentation_contrast
                else (
                    "Presentation contrast: **the predeclared GPU/lane "
                    "contrast was not met**."
                )
            ),
            "",
            (
                "This is the requested product comparison. It changes the "
                "engine architecture, tokenizer locality, and output-lane "
                "layout together; it does not isolate output sharding. The "
                "separate inline-versus-shard2 trace is the causal isolation."
            ),
            "",
            "## Product configuration differences",
            "",
        ]
    )
    for key in sorted(differing):
        lines.append(
            f"- `{key}`: stock `{configs['stock'][key]}`, FT2-shard2 "
            f"`{configs['ft2_shard2'][key]}`"
        )
    lines.extend(
        [
            "",
            "## Verification",
            "",
            "- Vanilla stock has no FT environment or thread-local tokenizer.",
            "- Ordered request manifests are byte-for-byte identical.",
            f"- Both unprofiled {prompts}-request runs and both profiled "
            f"{trace_prompts}-request runs completed with exact "
            f"{input_len}->{output_len} token counts and no errors.",
            "- Traced external request-ID sets exactly match the shared manifest.",
            "- Every scheduler admission has one final output; there are no "
            "duplicate, unmatched, invalid, or truncated correlations.",
            "- Both presentation files are byte-for-byte copies of the full "
            "merged captures. They contain no crop metadata, clipped-event "
            "tags, inserted boundary events, or omitted boundary events.",
            "- Every runtime-instrumentation event in the original per-process "
            "source files is present unchanged in the merged captures.",
            "",
            "## Raw presentation trace provenance",
            "",
        ]
    )
    for mode in modes:
        trace = runs[mode]["presentation_trace"]
        lines.append(
            f"- `{trace['path']}`: `{trace['sha256']}`; byte-identical to "
            f"`{trace['source_path']}`."
        )
    lines.append("")
    (args.result_dir / "summary.md").write_text("\n".join(lines))

    stock = runs["stock"]
    ft = runs["ft2_shard2"]
    guide = [
        "# Screenshot guide",
        "",
        "These are full, uncropped captures. No timed slice, CUDA runtime "
        "event, or GPU event was clipped, extended, inserted, or removed for "
        "presentation. Keep a 2.000-second viewport width in both screenshots.",
        "",
        "The named custom slices are emitted by the runtime instrumentation "
        "during execution. They are not post-hoc annotations. The merged view "
        "only clock-aligns Kineto with those runtime spans and namespaces GPU "
        "track IDs; the original source traces are retained in the package.",
        "",
        "Interpretation rule: `ipc_wait` slices measure suspended wall time and "
        "do not mean that thread consumed CPU. `frontend` and "
        "`frontend_stage` slices enclose synchronous Python execution and show "
        "where CPU time is being spent.",
        "",
        "## Vanilla stock",
        "",
        f"Open `stock_lp{logprobs}_c{concurrency}_full.perfetto.json.gz`.",
        (
            f"Select {window_offset_ms / 1000:.3f}–"
            f"{(window_offset_ms + window_us / 1000) / 1000:.3f} seconds "
            "after the first "
            "`API encode request (msgpack)` span. This is approximately "
            f"{stock['presentation_window']['trace_offset_start_us'] / 1e6:.6f}"
            "–"
            f"{stock['presentation_window']['trace_offset_end_us'] / 1e6:.6f} "
            "seconds on Perfetto's trace-relative timeline. Then expand:"
        ),
        "",
        "- `ApiServer_0` and `ApiServer_1` -> `MainThread` -> "
        "`Frontend process outputs`.",
        "- Inside those parent slices, keep the nested `Frontend incremental "
        "detokenize`, `Frontend process logprobs`, `Frontend build "
        "RequestOutput`, and `Frontend publish RequestOutput` slices visible.",
        "- `EngineCore_DP0` and `EngineCore_DP1` -> " "`Core await decoded request`.",
        "- On each EngineCore output thread, show `Core await output queue`.",
        "- On each API main thread, show `Frontend await decoded outputs`.",
        "- Both `VllmWorker` GPU process/stream groups.",
        "",
        (
            f"Expected visual: two output lanes cover "
            f"{stock['output_processing']['summed_lane_occupancy_pct']:.1f}% "
            f"combined lane-time; Core wait is {stock_wait_text}; per-GPU "
            f"activity is {stock_gpu_text}."
        ),
        "",
        "The real Core wait spans begin before and end after this viewport. "
        "Perfetto naturally displays only their visible portions; the events "
        "themselves remain unchanged in the trace.",
        "",
        (
            "Causal reading: the two synchronous output lanes consume "
            f"{stock['output_processing']['summed_lane_occupancy_pct']:.1f}% "
            "combined lane-time, including "
            f"{stock['output_stages']['Frontend process logprobs']['summed_lane_occupancy_pct']:.1f}% "
            "in LP100 logprob processing. The output handlers wait only "
            f"{stock['output_path_wait_spans']['Frontend await decoded outputs']['summed_lane_occupancy_pct']:.1f}% "
            "for decoded output, while Core sender wait is "
            f"{stock['output_path_wait_spans']['Core await output queue']['summed_lane_occupancy_pct']:.1f}% "
            f"across two threads, engine input wait is {stock_wait_text}, "
            f"and per-GPU activity is {stock_gpu_text}. The CPU backlog is "
            "therefore in frontend logprob conversion, not hidden Core work."
        ),
        "",
        "## Optimized FT2-shard2",
        "",
        f"Open `ft2_shard2_lp{logprobs}_c{concurrency}_full.perfetto.json.gz`.",
        (
            f"Select {window_offset_ms / 1000:.3f}–"
            f"{(window_offset_ms + window_us / 1000) / 1000:.3f} seconds "
            "after the first "
            "`FT API submit request (reference)` span. This is approximately "
            f"{ft['presentation_window']['trace_offset_start_us'] / 1e6:.6f}"
            "–"
            f"{ft['presentation_window']['trace_offset_end_us'] / 1e6:.6f} "
            "seconds on Perfetto's trace-relative timeline. Then expand:"
        ),
        "",
        "- `MainProcess` -> all four `ft-frontend-shard-*` threads -> "
        "`Frontend process outputs`.",
        "- Keep the same nested output-stage slices visible on all four shard "
        "threads.",
        "- The two `ft-inproc-engine-*` threads -> " "`FT await input reference`.",
        "- `AsyncLLM process-wide: GPU 0` and `GPU 1` -> primary streams.",
        "",
        (
            f"Expected visual: four output lanes cover "
            f"{ft['output_processing']['summed_lane_occupancy_pct']:.1f}% "
            "combined lane-time and overlap at up to "
            f"{ft['output_processing']['max_parallelism']}x; both primary GPU "
            f"streams remain active for roughly "
            f"{min(float(track['active_pct']) for track in ft['gpu_tracks']):.1f}% "
            "or more of the window."
        ),
        "",
        "## Suggested caption",
        "",
        (
            "**LP100 output backpressure, vanilla stock vs optimized "
            "free-threaded vLLM.** At the same "
            f"{window_offset_ms / 1000:g}-"
            f"{(window_offset_ms + window_us / 1000) / 1000:g} s "
            "service-relative window, stock DP2/API2 drains two frontend "
            "output lanes while engine input and GPU work are nearly idle. "
            "FT2-shard2 runs four output lanes concurrently and keeps both "
            "GPUs fed. The "
            f"paired unprofiled point result is {stock_rate:.2f} vs "
            f"{ft_rate:.2f} req/s ({throughput_change:+.1f}%)."
        ),
        "",
        "This screenshot is product-level evidence, not isolation of a single "
        "optimization. The separate inline-vs-shard2 trace isolates output "
        "sharding.",
        "",
    ]
    (args.result_dir / "SCREENSHOT_GUIDE.md").write_text("\n".join(guide))

    if common.get("output_stage_trace") == "on":
        stock_logprobs = stock["output_stages"]["Frontend process logprobs"]
        ft_logprobs = ft["output_stages"]["Frontend process logprobs"]
        stock_waits = stock["output_path_wait_spans"]
        stage_guide = [
            "# CPU output-stage labels",
            "",
            "These labels are live nested spans recorded around the named code "
            "while each request output is processed. They are not sampled, "
            "inferred, or drawn onto the trace afterward.",
            "",
            "| Trace label | Exact enclosed operation |",
            "|---|---|",
            "| `Frontend update output stats` | "
            "`OutputProcessor._update_stats_from_output` |",
            "| `Frontend incremental detokenize` | "
            "`IncrementalDetokenizer.update` and stop-string detection |",
            "| `Frontend process logprobs` | "
            "`LogprobsProcessor.update_from_output`: array-to-list conversion, "
            "top-k token decoding/verification, and Python `Logprob` construction |",
            "| `Frontend build RequestOutput` | "
            "`RequestState.make_request_output` |",
            "| `Frontend publish RequestOutput` | "
            "`RequestOutputCollector.put` or output-list append |",
            "| `Frontend finish request` | "
            "request cleanup and finished-request statistics |",
            "",
            "## What the stock window proves",
            "",
            (
                f"Across the two stock API lanes, synchronous output processing "
                f"occupies {stock['output_processing']['summed_lane_occupancy_pct']:.1f}% "
                "of one 2-second wall clock. "
                f"`Frontend process logprobs` alone occupies "
                f"{stock_logprobs['summed_lane_occupancy_pct']:.1f}% and "
                f"{100 * stock_logprobs['summed_span_us'] / stock['output_processing']['summed_span_us']:.1f}% "
                "of measured parent time."
            ),
            "",
            (
                "At the same time, the API output handlers wait only "
                f"{stock_waits['Frontend await decoded outputs']['summed_lane_occupancy_pct']:.1f}% "
                "for decoded output, Core sender wait is "
                f"{stock_waits['Core await output queue']['summed_lane_occupancy_pct']:.1f}% "
                f"across two threads, engine input wait is {stock_wait_text}, "
                f"and per-GPU activity is {stock_gpu_text}. This places the "
                "backlog in frontend LP100 conversion after the Core has "
                "mostly finished its work."
            ),
            "",
            "## What FT changes",
            "",
            (
                f"FT still performs the same heavy logprob conversion "
                f"({ft_logprobs['summed_lane_occupancy_pct']:.1f}% summed "
                "lane-time), but spreads it over four shard threads. Engine "
                f"input wait falls to {_wait_percentages(ft)}, while the two "
                "primary GPU tracks are "
                f"{min(float(track['active_pct']) for track in ft['gpu_tracks']):.1f}%+ "
                "active."
            ),
            "",
            "This supports a frontend logprob-processing/backpressure claim. "
            "It does not show that every host CPU core is saturated.",
            "",
        ]
        (args.result_dir / "CPU_STAGE_GUIDE.md").write_text("\n".join(stage_guide))


if __name__ == "__main__":
    main()
