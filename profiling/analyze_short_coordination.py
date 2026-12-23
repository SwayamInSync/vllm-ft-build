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


def _read_env(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.partition("=")
        if not separator or not key or key in result:
            raise ValueError(f"{path}: invalid config line {line!r}")
        result[key] = value
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _request_ids(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    if not lines or lines[0] != (
        "index\trequest_id\tprompt_len\toutput_len\tprompt_sha256"
    ):
        raise ValueError(f"{path}: invalid request-stream header")
    request_ids = []
    for index, line in enumerate(lines[1:]):
        fields = line.split("\t")
        if len(fields) != 5 or fields[0] != str(index):
            raise ValueError(f"{path}: invalid request-stream row {line!r}")
        request_ids.append(fields[1])
    if len(request_ids) != len(set(request_ids)):
        raise ValueError(f"{path}: duplicate request IDs")
    return request_ids


def _request_id_set_sha256(request_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(request_ids)).encode()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _sum_rows(analysis: dict[str, Any], name: str, field: str) -> int:
    return sum(
        int(row[field])
        for row in analysis["rows"]
        if row["name"] == name
    )


def _validate_benchmark(
    path: Path,
    prompts: int,
    input_len: int,
    output_len: int,
) -> dict[str, Any]:
    result = _load_json(path)
    if result["completed"] != prompts:
        raise ValueError(f"{path}: completed={result['completed']}")
    if result.get("failed", 0) != 0:
        raise ValueError(f"{path}: failed={result['failed']}")
    if result["total_input_tokens"] != prompts * input_len:
        raise ValueError(f"{path}: total input token mismatch")
    if result["total_output_tokens"] != prompts * output_len:
        raise ValueError(f"{path}: total output token mismatch")
    if result.get("input_lens") != [input_len] * prompts:
        raise ValueError(f"{path}: per-request input lengths differ")
    if result.get("output_lens") != [output_len] * prompts:
        raise ValueError(f"{path}: per-request output lengths differ")
    if any(result.get("errors", [])):
        raise ValueError(f"{path}: request errors are present")
    return result


def _validate_trace(
    mode: str,
    analysis: dict[str, Any],
    prompts: int,
    output_len: int,
) -> None:
    required = _required_spans(mode)
    for name in required:
        count = _sum_rows(analysis, name, "count")
        truncated = _sum_rows(analysis, name, "truncated_count")
        if count != prompts or truncated:
            raise ValueError(
                f"{mode}: {name!r} count={count}, truncated={truncated}"
            )
    if len(analysis["gpu_tracks"]) != 2:
        raise ValueError(f"{mode}: expected two GPU tracks")
    completion = analysis["steady_state"]["scheduler_to_final_output"]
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
    if completion["complete_pair_count"] != prompts:
        raise ValueError(
            f"{mode}: complete pairs={completion['complete_pair_count']}"
        )
    if completion["unexpected_output_token_count"] != 0:
        raise ValueError(
            f"{mode}: trace output token count differs from {output_len}"
        )


def _required_spans(mode: str) -> tuple[str, ...]:
    return (
        (
            "API encode request (msgpack)",
            "API enqueue request (ZMQ)",
            "Core receive request (ZMQ)",
            "Core decode request (msgpack)",
            "Core preprocess request",
            "Core enqueue decoded request",
            "Core admit request to scheduler",
        )
        if mode == "stock"
        else (
            "FT API submit request (reference)",
            "FT route request reference",
            "FT enqueue request reference",
            "Core preprocess request",
            "Core admit request to scheduler",
        )
    )


def _validate_cropped_trace(
    path: Path,
    mode: str,
    expected_window_us: float,
) -> dict[str, Any]:
    required = _required_spans(mode) + ("Frontend process outputs",)
    counts = {name: 0 for name in required}
    clipped = {name: 0 for name in required}
    with gzip.open(path, "rb") as file:
        for event in ijson.items(file, "traceEvents.item", use_float=True):
            name = event.get("name")
            if name not in required:
                continue
            counts[name] += 1
            if event.get("args", {}).get("cropped_to_steady_window"):
                clipped[name] += 1
    missing = sorted(name for name, count in counts.items() if not count)
    if missing:
        raise ValueError(f"{mode}: cropped trace missing spans: {missing}")
    clipped = {name: count for name, count in clipped.items() if count}
    if clipped:
        raise ValueError(
            f"{mode}: cropped trace clips admission/output spans: {clipped}"
        )
    with gzip.open(path, "rb") as file:
        metadata = next(
            ijson.items(file, "metadata", use_float=True),
            {},
        )
    duration_us = float(metadata.get("window_duration_us", 0))
    if (
        metadata.get("cropped_steady_window") != "true"
        or abs(duration_us - expected_window_us) > 1e-3
    ):
        raise ValueError(f"{mode}: invalid cropped steady-window metadata")
    size_bytes = path.stat().st_size
    if size_bytes > 50 * 1024 * 1024:
        raise ValueError(f"{mode}: cropped trace exceeds 50 MiB")
    return {
        "path": path.name,
        "size_bytes": size_bytes,
        "window_us": duration_us,
        "required_span_counts": counts,
        "clipped_required_span_count": 0,
    }


def _fmt_latency(latency: dict[str, float | int]) -> str:
    return (
        f"{float(latency['mean_us']) / 1000:.3f} / "
        f"{float(latency['p50_us']) / 1000:.3f} / "
        f"{float(latency['p95_us']) / 1000:.3f} / "
        f"{float(latency['p99_us']) / 1000:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()

    stock_config = _read_env(args.result_dir / "stock/effective_config.env")
    ft_config = _read_env(args.result_dir / "ft/effective_config.env")
    differing = {
        key
        for key in stock_config.keys() | ft_config.keys()
        if stock_config.get(key) != ft_config.get(key)
    }
    if differing != {"engine_mode"}:
        raise ValueError(f"effective config differences: {sorted(differing)}")
    common = dict(stock_config)
    common.pop("engine_mode")
    prompts = int(common["measured_prompts"])
    input_len = int(common["input_len"])
    output_len = int(common["output_len"])
    concurrency = int(common["concurrency"])

    stock_manifest = args.result_dir / "stock/request_stream.tsv"
    ft_manifest = args.result_dir / "ft/request_stream.tsv"
    if stock_manifest.read_bytes() != ft_manifest.read_bytes():
        raise ValueError("stock and FT request stream manifests differ")
    manifest_sha256 = _sha256(stock_manifest)
    manifest_request_ids = _request_ids(stock_manifest)
    if len(manifest_request_ids) != prompts:
        raise ValueError(
            f"request stream has {len(manifest_request_ids)} rows, "
            f"expected {prompts}"
        )
    expected_trace_request_id_hash = _request_id_set_sha256(
        [
            f"cmpl-{request_id}-0"
            for request_id in manifest_request_ids
        ]
    )

    summaries = {}
    for mode in ("stock", "ft"):
        directory = args.result_dir / mode
        bench = _validate_benchmark(
            directory / "bench.json",
            prompts,
            input_len,
            output_len,
        )
        analysis = _load_json(directory / "analysis.json")
        _validate_trace(mode, analysis, prompts, output_len)
        completion = analysis["steady_state"][
            "scheduler_to_final_output"
        ]
        if completion["external_request_id_count"] != prompts:
            raise ValueError(
                f"{mode}: external request ID count="
                f"{completion['external_request_id_count']}"
            )
        if completion["duplicate_external_request_id_count"]:
            raise ValueError(
                f"{mode}: duplicate external request IDs="
                f"{completion['duplicate_external_request_id_count']}"
            )
        if completion["randomized_request_id_count"] != prompts:
            raise ValueError(
                f"{mode}: expected vLLM random suffixes on all request IDs"
            )
        request_id_hash = completion["external_request_id_set_sha256"]
        if request_id_hash != expected_trace_request_id_hash:
            raise ValueError(
                f"{mode}: traced external request IDs do not match the manifest"
            )
        cropped_trace = _validate_cropped_trace(
            args.result_dir / f"{mode}_short_c{concurrency}.perfetto",
            mode,
            float(common["steady_window_ms"]) * 1000,
        )
        summaries[mode] = {
            "benchmark": {
                "request_throughput": bench["request_throughput"],
                "output_throughput": bench["output_throughput"],
                "client_peak_concurrent_requests_1s_bucket": bench[
                    "max_concurrent_requests"
                ],
                "mean_e2el_ms": bench["mean_e2el_ms"],
                "median_e2el_ms": bench["median_e2el_ms"],
                "p99_e2el_ms": bench["p99_e2el_ms"],
            },
            "steady_state": analysis["steady_state"],
            "external_request_id_set_sha256": request_id_hash,
            "internal_request_id_set_sha256": completion[
                "complete_request_id_set_sha256"
            ],
            "cropped_trace": cropped_trace,
        }
    if (
        summaries["stock"]["external_request_id_set_sha256"]
        != summaries["ft"]["external_request_id_set_sha256"]
    ):
        raise ValueError("stock and FT traced external request ID sets differ")

    target = {}
    for mode in ("stock", "ft"):
        tracks = summaries[mode]["steady_state"]["gpu_tracks"]
        target[mode] = all(
            30.0 <= float(track["active_pct"]) <= 70.0
            for track in tracks
        )
    output = {
        "common_config": common,
        "engine_modes": {
            "stock": stock_config["engine_mode"],
            "ft": ft_config["engine_mode"],
        },
        "effective_config_diff_keys": sorted(differing),
        "request_stream_sha256": manifest_sha256,
        "expected_trace_external_request_id_set_sha256": (
            expected_trace_request_id_hash
        ),
        "same_request_stream": True,
        "same_traced_external_request_ids": True,
        "target_gpu_regime": target,
        "runs": summaries,
    }
    (args.result_dir / "summary.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )

    lines = [
        f"# Short coordination benchmark at c{concurrency}",
        "",
        (
            f"Common workload: `{common['model']}`, {input_len} input -> "
            f"{output_len} output token, {prompts} measured requests after "
            f"{common['warmup_prompts']} warmups, seed "
            f"{common['measurement_seed']}."
        ),
        "",
        "| Mode | Steady req/s | Steady output tok/s | "
        "Admit->final mean / p50 / p95 / p99 (ms) | "
        "Admit-to-final outstanding mean / p50 / p95 / peak | "
        "Any GPU | GPU tracks | Target 30-70% |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for mode in ("stock", "ft"):
        steady = summaries[mode]["steady_state"]
        completion = steady["scheduler_to_final_output"]
        inflight = completion["scheduler_inflight"]
        tracks = ", ".join(
            f"{track['active_pct']:.1f}%"
            for track in steady["gpu_tracks"]
        )
        lines.append(
            f"| {mode} | "
            f"{completion['completed_requests_per_s']:.2f} | "
            f"{completion['output_tokens_per_s']:.2f} | "
            f"{_fmt_latency(completion['latency'])} | "
            f"{inflight['mean']:.1f} / {inflight['p50']:.0f} / "
            f"{inflight['p95']:.0f} / {inflight['peak']} | "
            f"{steady['gpu_active_pct']:.1f}% | "
            f"{tracks} | {'yes' if target[mode] else 'no'} |"
        )
    stock_rate = summaries["stock"]["steady_state"][
        "scheduler_to_final_output"
    ]["completed_requests_per_s"]
    ft_rate = summaries["ft"]["steady_state"][
        "scheduler_to_final_output"
    ]["completed_requests_per_s"]
    stock_latency = summaries["stock"]["steady_state"][
        "scheduler_to_final_output"
    ]["latency"]
    ft_latency = summaries["ft"]["steady_state"][
        "scheduler_to_final_output"
    ]["latency"]
    latency_changes = {
        name: (
            float(ft_latency[name]) / float(stock_latency[name]) - 1
        )
        * 100
        for name in ("mean_us", "p50_us", "p95_us", "p99_us")
    }
    lines.extend(
        [
            "",
            f"FT steady-state throughput change: **{(ft_rate / stock_rate - 1) * 100:+.2f}%**.",
            (
                "FT admit-to-final latency change: "
                f"mean **{latency_changes['mean_us']:+.2f}%**, "
                f"p50 **{latency_changes['p50_us']:+.2f}%**, "
                f"p95 **{latency_changes['p95_us']:+.2f}%**, "
                f"p99 **{latency_changes['p99_us']:+.2f}%**. "
                "The result is not an across-the-board latency gain."
            ),
            "",
            "## Verification",
            "",
            "- Effective config diff: **only `engine_mode`**.",
            "- Ordered stock/FT request-stream manifests are byte-for-byte "
            f"identical (SHA-256 `{manifest_sha256}`).",
            "- Both traces contain the exact external request-ID set derived "
            "from the manifest. Raw internal IDs retain vLLM's expected "
            "per-request random suffix.",
            f"- Exact per-request token lengths: **{input_len} input / "
            f"{output_len} output for all {prompts} requests**.",
            "- All required custom admission spans are complete and "
            "stop-truncation count is zero.",
            "- The 2-second presentation crops contain every required custom "
            "slice type and no boundary-clipped admission/output slices.",
            "",
            "## CUDA streams",
            "",
        ]
    )
    for mode in ("stock", "ft"):
        lines.append(f"**{mode}:**")
        for stream in summaries[mode]["steady_state"]["gpu_streams"]:
            lines.append(
                f"- GPU {stream['device']} / context {stream['context']} / "
                f"stream {stream['stream']}: {stream['active_pct']:.2f}%"
            )
        lines.append("")
    lines.extend(["## Engine input wait", ""])
    for mode in ("stock", "ft"):
        tracks = summaries[mode]["steady_state"][
            "engine_input_wait_tracks"
        ]
        lines.append(f"**{mode}:**")
        if not tracks:
            lines.append("- No engine input-wait spans in the steady window.")
        else:
            for track in tracks:
                lines.append(
                    f"- {track['process']} / thread {track['tid']} "
                    f"({track['span']}): {track['wait_pct']:.2f}%"
                )
        lines.append("")
    (args.result_dir / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
