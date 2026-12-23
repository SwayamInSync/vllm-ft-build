#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import ijson

_GPU_CATEGORIES = {"gpu_memcpy", "gpu_memset", "kernel"}
_THRESHOLDS = {
    "stock_output_lane_pct_min": 100.0,
    "stock_logprob_lane_pct_min": 80.0,
    "stock_engine_wait_pct_min": 150.0,
    "stock_gpu_active_pct_max": 10.0,
    "ft_output_lane_pct_min": 250.0,
    "ft_engine_wait_pct_max": 50.0,
    "ft_gpu_active_pct_min": 50.0,
}


@dataclass
class TraceIntervals:
    service_start_us: float
    service_end_us: float
    output: list[tuple[float, float]]
    logprobs: list[tuple[float, float]]
    engine_wait: list[tuple[float, float]]
    gpu: list[tuple[float, float]]


def _open(path: Path) -> BinaryIO:
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def _merge(
    intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _coverage(
    intervals: list[tuple[float, float]],
    window_start: float,
    window_end: float,
) -> float:
    return sum(
        max(0.0, min(end, window_end) - max(start, window_start))
        for start, end in intervals
        if end > window_start and start < window_end
    )


def _load_trace(
    path: Path,
    service_start_span: str,
    engine_wait_span: str,
) -> TraceIntervals:
    output: list[tuple[float, float]] = []
    logprobs: list[tuple[float, float]] = []
    engine_wait: list[tuple[float, float]] = []
    gpu: list[tuple[float, float]] = []
    service_start_us = None
    service_end_us = None
    with _open(path) as file:
        for event in ijson.items(file, "traceEvents.item", use_float=True):
            if event.get("ph") != "X":
                continue
            start = event.get("ts")
            duration = event.get("dur")
            if not isinstance(start, int | float) or not isinstance(
                duration, int | float
            ):
                continue
            start = float(start)
            end = start + float(duration)
            name = event.get("name")
            if name == service_start_span:
                service_start_us = (
                    start if service_start_us is None else min(service_start_us, start)
                )
            if name == "Frontend process outputs":
                output.append((start, end))
                service_end_us = (
                    end if service_end_us is None else max(service_end_us, end)
                )
            elif name == "Frontend process logprobs":
                logprobs.append((start, end))
            elif name == engine_wait_span:
                engine_wait.append((start, end))
            if event.get("cat") in _GPU_CATEGORIES:
                gpu.append((start, end))
    if service_start_us is None or service_end_us is None:
        raise ValueError(f"{path}: missing request-service boundaries")
    return TraceIntervals(
        service_start_us=service_start_us,
        service_end_us=service_end_us,
        output=output,
        logprobs=logprobs,
        engine_wait=engine_wait,
        gpu=_merge(gpu),
    )


def _window_metrics(
    trace: TraceIntervals,
    offset_us: float,
    window_us: float,
) -> dict[str, float]:
    start = trace.service_start_us + offset_us
    end = start + window_us
    return {
        "output_lane_pct": 100.0 * _coverage(trace.output, start, end) / window_us,
        "logprob_lane_pct": (100.0 * _coverage(trace.logprobs, start, end) / window_us),
        "engine_wait_pct": (
            100.0 * _coverage(trace.engine_wait, start, end) / window_us
        ),
        "gpu_active_pct": 100.0 * _coverage(trace.gpu, start, end) / window_us,
    }


def _qualifies(
    stock: dict[str, float],
    ft: dict[str, float],
) -> bool:
    return (
        stock["output_lane_pct"] >= _THRESHOLDS["stock_output_lane_pct_min"]
        and stock["logprob_lane_pct"] >= _THRESHOLDS["stock_logprob_lane_pct_min"]
        and stock["engine_wait_pct"] >= _THRESHOLDS["stock_engine_wait_pct_min"]
        and stock["gpu_active_pct"] <= _THRESHOLDS["stock_gpu_active_pct_max"]
        and ft["output_lane_pct"] >= _THRESHOLDS["ft_output_lane_pct_min"]
        and ft["engine_wait_pct"] <= _THRESHOLDS["ft_engine_wait_pct_max"]
        and ft["gpu_active_pct"] >= _THRESHOLDS["ft_gpu_active_pct_min"]
    )


def select_first_window(
    stock: TraceIntervals,
    ft: TraceIntervals,
    window_us: float,
    step_us: float,
) -> dict:
    max_offset = (
        min(
            stock.service_end_us - stock.service_start_us,
            ft.service_end_us - ft.service_start_us,
        )
        - window_us
    )
    offset_us = 0.0
    tested = 0
    while offset_us <= max_offset:
        stock_metrics = _window_metrics(stock, offset_us, window_us)
        ft_metrics = _window_metrics(ft, offset_us, window_us)
        tested += 1
        if _qualifies(stock_metrics, ft_metrics):
            return {
                "policy": "first-qualifying-forward-scan",
                "window_us": window_us,
                "step_us": step_us,
                "tested_window_count": tested,
                "selected_offset_start_us": offset_us,
                "selected_offset_end_us": offset_us + window_us,
                "thresholds": _THRESHOLDS,
                "stock": stock_metrics,
                "ft2_shard2": ft_metrics,
            }
        offset_us += step_us
    raise ValueError("no matched window satisfies the bottleneck criteria")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--window-ms", type=float, default=2000.0)
    parser.add_argument("--step-ms", type=float, default=250.0)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args()
    stock = _load_trace(
        args.result_dir / "stock" / "full.perfetto.json.gz",
        "API encode request (msgpack)",
        "Core await decoded request",
    )
    ft = _load_trace(
        args.result_dir / "ft2_shard2" / "full.perfetto.json.gz",
        "FT API submit request (reference)",
        "FT await input reference",
    )
    result = select_first_window(
        stock,
        ft,
        args.window_ms * 1000,
        args.step_ms * 1000,
    )
    payload = json.dumps(result, indent=2) + "\n"
    if args.json_output:
        args.json_output.write_text(payload)
    else:
        print(payload, end="")
    if args.markdown_output:
        start_s = result["selected_offset_start_us"] / 1_000_000
        end_s = result["selected_offset_end_us"] / 1_000_000
        lines = [
            "# Presentation-window selection",
            "",
            (
                f"Selected **{start_s:.3f}–{end_s:.3f} seconds** after each "
                "mode's first traced submission."
            ),
            "",
            "Policy: scan forward in 250 ms increments and take the first "
            "matched 2-second window satisfying all declared thresholds.",
            "",
            "```json",
            json.dumps(result, indent=2),
            "```",
            "",
        ]
        args.markdown_output.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
