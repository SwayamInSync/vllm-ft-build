#!/usr/bin/env python3
"""Summarize IPC spans and their overlap with GPU activity."""

from __future__ import annotations

import argparse
import bisect
import gzip
import hashlib
import itertools
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, BinaryIO

import ijson

_MANUAL_CATEGORIES = {
    "api_core_ipc",
    "core_api_ipc",
    "core_schedule",
    "core_worker_ipc",
    "frontend",
    "frontend_stage",
    "ft_handoff",
    "ipc_wait",
    "shm_ipc",
    "worker",
}
_GPU_CATEGORIES = {"gpu_memcpy", "gpu_memset", "kernel"}
_GPU_PID_BASE = 10_000_000
_MAX_CLOCK_SYNC_UNCERTAINTY_NS = 1_000_000
_CUDA_LAUNCH_NAMES = {
    "cuLaunchKernel",
    "cuLaunchKernelEx",
    "cudaGraphLaunch",
    "cudaLaunchKernel",
}
_STOCK_SERVICE_START_SPAN = "API encode request (msgpack)"
_FT_SERVICE_START_SPAN = "FT API submit request (reference)"
_SERVICE_END_SPAN = "Frontend process outputs"
_FRONTEND_OUTPUT_STAGE_SPANS = (
    "Frontend update output stats",
    "Frontend incremental detokenize",
    "Frontend process logprobs",
    "Frontend build RequestOutput",
    "Frontend publish RequestOutput",
    "Frontend finish request",
)
_OUTPUT_PATH_WAIT_SPANS = (
    "API await Core outputs (ZMQ)",
    "Frontend await decoded outputs",
    "Core await output queue",
)
_REQUEST_ID_RANDOM_SUFFIX = re.compile(r"-[0-9a-f]{8}$")
_STOCK_IPC_OPERATION_SPANS = {
    "API decode Core outputs (msgpack)",
    "API encode request (msgpack)",
    "API enqueue request (ZMQ)",
    "Core decode request (msgpack)",
    "Core encode outputs (msgpack)",
    "Core enqueue outputs (ZMQ)",
    "Core receive request (ZMQ)",
    "SHM deserialize (pickle)",
    "SHM notify readers",
    "SHM ring write",
    "SHM serialize (pickle)",
}
_FT_HANDOFF_OPERATION_SPANS = {
    "Core admit request to scheduler",
    "FT API submit request (reference)",
    "FT add request to Core (reference)",
    "FT enqueue output references",
    "FT enqueue request reference",
    "FT route output references",
    "FT route request reference",
}
_STOCK_ADMISSION_OPERATION_SPANS = {
    "API encode request (msgpack)",
    "API enqueue request (ZMQ)",
    "Core admit request to scheduler",
    "Core decode request (msgpack)",
    "Core enqueue decoded request",
    "Core receive request (ZMQ)",
}
_FT_ADMISSION_OPERATION_SPANS = {
    "Core admit request to scheduler",
    "FT API submit request (reference)",
    "FT add request to Core (reference)",
    "FT enqueue request reference",
    "FT route request reference",
}
_STEADY_BOUNDARY_SPANS = (
    _STOCK_ADMISSION_OPERATION_SPANS
    | _FT_ADMISSION_OPERATION_SPANS
    | {"Core preprocess request", _SERVICE_END_SPAN}
)
_ENGINE_INPUT_WAIT_SPANS = {
    "Core await decoded request",
    "FT await input reference",
}


def _open_binary(path: Path) -> BinaryIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def _merge_intervals(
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


def _steady_window_bounds(
    manual_events: list[dict[str, Any]],
    service_start: float,
    service_end: float,
    duration: float,
    alignment: str = "center",
    avoid_boundary_spans: bool = True,
    offset: float | None = None,
) -> tuple[float, float]:
    if offset is not None:
        centered_start = service_start + offset
    elif alignment == "center":
        centered_start = (
            service_start + (service_end - service_start - duration) / 2
        )
    elif alignment == "end":
        centered_start = service_end - duration
    else:
        raise ValueError(f"unknown steady-window alignment: {alignment}")
    centered_end = centered_start + duration
    if centered_start < service_start or centered_end > service_end:
        raise ValueError("steady window falls outside request-service window")
    if not avoid_boundary_spans:
        return centered_start, centered_end
    minimum_delta = service_start - centered_start
    maximum_delta = service_end - centered_end
    forbidden_deltas = []
    for event in manual_events:
        if event.get("name") not in _STEADY_BOUNDARY_SPANS:
            continue
        start = event.get("ts")
        event_duration = event.get("dur")
        if not isinstance(start, int | float) or not isinstance(
            event_duration, int | float
        ):
            continue
        end = float(start) + float(event_duration)
        forbidden_deltas.extend(
            (
                (float(start) - centered_start, end - centered_start),
                (float(start) - centered_end, end - centered_end),
            )
        )
    merged_forbidden: list[list[float]] = []
    for start, end in sorted(forbidden_deltas):
        if end <= start:
            continue
        if not merged_forbidden or start >= merged_forbidden[-1][1]:
            merged_forbidden.append([start, end])
        else:
            merged_forbidden[-1][1] = max(merged_forbidden[-1][1], end)
    for start, end in merged_forbidden:
        if start < 0 < end:
            candidates = [
                delta
                for delta in (start, end)
                if minimum_delta <= delta <= maximum_delta
            ]
            if not candidates:
                raise ValueError(
                    "cannot place steady-window boundaries outside "
                    "request admission spans"
                )
            delta = min(candidates, key=lambda value: (abs(value), value))
            return centered_start + delta, centered_end + delta
    return centered_start, centered_end


def _overlap(
    start: float,
    end: float,
    intervals: list[tuple[float, float]],
    interval_ends: list[float],
) -> float:
    total = 0.0
    first = bisect.bisect_right(interval_ends, start)
    for index in range(first, len(intervals)):
        other_start, other_end = intervals[index]
        if other_start >= end:
            break
        total += max(0.0, min(end, other_end) - max(start, other_start))
    return total


def _idle_gap_summary(
    active_intervals: list[tuple[float, float]],
    window_start: float,
    window_end: float,
) -> dict[str, Any]:
    gaps: list[tuple[float, float]] = []
    cursor = window_start
    for start, end in active_intervals:
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < window_end:
        gaps.append((cursor, window_end))

    internal_gaps = [
        (start, end)
        for start, end in gaps
        if start > window_start and end < window_end
    ]
    durations = [end - start for start, end in internal_gaps]
    largest = sorted(
        internal_gaps, key=lambda interval: interval[1] - interval[0], reverse=True
    )[:10]
    return {
        "internal_count": len(internal_gaps),
        "over_1ms_count": sum(duration >= 1_000 for duration in durations),
        "over_5ms_count": sum(duration >= 5_000 for duration in durations),
        "over_10ms_count": sum(duration >= 10_000 for duration in durations),
        "over_25ms_count": sum(duration >= 25_000 for duration in durations),
        "over_50ms_count": sum(duration >= 50_000 for duration in durations),
        "largest_internal": [
            {
                "start_offset_us": start - window_start,
                "end_offset_us": end - window_start,
                "duration_us": end - start,
            }
            for start, end in largest
        ],
    }


def _operation_union_summary(
    manual_events: list[dict[str, Any]],
    operation_names: set[str],
    gpu_intervals: list[tuple[float, float]],
    gpu_interval_ends: list[float],
) -> tuple[float, float, float]:
    operation_intervals = _merge_intervals(
        [
            (float(event["ts"]), float(event["ts"]) + float(event["dur"]))
            for event in manual_events
            if event.get("name") in operation_names
        ]
    )
    operation_us = sum(end - start for start, end in operation_intervals)
    gpu_overlap_us = sum(
        _overlap(start, end, gpu_intervals, gpu_interval_ends)
        for start, end in operation_intervals
    )
    return operation_us, gpu_overlap_us, operation_us - gpu_overlap_us


def _latency_distribution(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean_us": statistics.mean(values) if values else 0.0,
        "p50_us": _percentile(values, 0.50),
        "p95_us": _percentile(values, 0.95),
        "p99_us": _percentile(values, 0.99),
        "max_us": max(values, default=0.0),
    }


def _admission_latency_summary(
    manual_events: list[dict[str, Any]],
    ft_trace: bool,
    gpu_intervals: list[tuple[float, float]],
) -> dict[str, Any]:
    has_scheduler_endpoint = any(
        event.get("name") == "Core admit request to scheduler"
        and isinstance(event.get("args", {}).get("request_id"), str)
        for event in manual_events
    )
    if ft_trace:
        if has_scheduler_endpoint:
            stage_specs = {
                "start": ("FT API submit request (reference)", "start"),
                "owner_queued": ("FT enqueue request reference", "end"),
                "owner_accepted": ("Core preprocess request", "start"),
                "ready": ("Core admit request to scheduler", "end"),
            }
        else:
            stage_specs = {
                "start": ("FT API submit request (reference)", "start"),
                "owner_queued": ("FT API submit request (reference)", "end"),
                "owner_accepted": ("Core preprocess request", "start"),
                "ready": ("FT add request to Core (reference)", "end"),
            }
    else:
        stage_specs = {
            "start": ("API encode request (msgpack)", "start"),
            "owner_queued": ("Core enqueue decoded request", "end"),
            "owner_accepted": (
                "Core admit request to scheduler"
                if has_scheduler_endpoint
                else "Core enqueue decoded request",
                "start" if has_scheduler_endpoint else "end",
            ),
            "ready": (
                "Core admit request to scheduler"
                if has_scheduler_endpoint
                else "Core enqueue decoded request",
                "end",
            ),
        }
    stages: dict[str, dict[str, list[float]]] = {
        stage: defaultdict(list) for stage in stage_specs
    }
    for event in manual_events:
        request_id = event.get("args", {}).get("request_id")
        if not isinstance(request_id, str):
            continue
        for stage, (event_name, edge) in stage_specs.items():
            if event.get("name") != event_name:
                continue
            timestamp = float(event["ts"])
            if edge == "end":
                timestamp += float(event["dur"])
            stages[stage][request_id].append(timestamp)

    total_latencies = []
    to_owner_queue_latencies = []
    owner_queue_wait_latencies = []
    scheduler_processing_latencies = []
    total_gpu_overlap_us = 0.0
    positive_owner_wait_us = 0.0
    positive_owner_wait_gpu_overlap_us = 0.0
    gpu_interval_ends = [end for _, end in gpu_intervals]
    unmatched = 0
    invalid = 0
    request_ids = set().union(
        *(stage_values.keys() for stage_values in stages.values())
    )
    for request_id in request_ids:
        values_by_stage = {
            stage: sorted(stage_values.get(request_id, []))
            for stage, stage_values in stages.items()
        }
        stage_counts = [len(values) for values in values_by_stage.values()]
        complete_count = min(stage_counts)
        unmatched += sum(max(stage_counts) - count for count in stage_counts)
        for index in range(complete_count):
            start = values_by_stage["start"][index]
            owner_queued = values_by_stage["owner_queued"][index]
            owner_accepted = values_by_stage["owner_accepted"][index]
            ready = values_by_stage["ready"][index]
            if (
                owner_queued < start
                or owner_accepted < start
                or ready < start
                or ready < owner_accepted
            ):
                invalid += 1
                continue
            total_latencies.append(ready - start)
            to_owner_queue_latencies.append(owner_queued - start)
            owner_queue_wait_latencies.append(owner_accepted - owner_queued)
            scheduler_processing_latencies.append(ready - owner_accepted)
            total_gpu_overlap_us += _overlap(
                start, ready, gpu_intervals, gpu_interval_ends
            )
            if owner_accepted > owner_queued:
                positive_owner_wait_us += owner_accepted - owner_queued
                positive_owner_wait_gpu_overlap_us += _overlap(
                    owner_queued,
                    owner_accepted,
                    gpu_intervals,
                    gpu_interval_ends,
                )

    total_us = sum(total_latencies)
    return {
        "endpoint_kind": (
            "scheduler-admission"
            if ft_trace or has_scheduler_endpoint
            else "input-queue"
        ),
        "unmatched_count": unmatched,
        "invalid_count": invalid,
        "total": _latency_distribution(total_latencies),
        "to_owner_queue": _latency_distribution(to_owner_queue_latencies),
        "owner_queue_wait": _latency_distribution(owner_queue_wait_latencies),
        "scheduler_processing": _latency_distribution(
            scheduler_processing_latencies
        ),
        "total_gpu_overlap_pct": (
            100.0 * total_gpu_overlap_us / total_us if total_us else 0.0
        ),
        "positive_owner_queue_wait_gpu_overlap_pct": (
            100.0 * positive_owner_wait_gpu_overlap_us / positive_owner_wait_us
            if positive_owner_wait_us
            else 0.0
        ),
    }


def _weighted_percentile(
    weighted_values: list[tuple[int, float]],
    percentile: float,
) -> float:
    total_weight = sum(weight for _, weight in weighted_values)
    if total_weight <= 0:
        return 0.0
    threshold = total_weight * percentile
    cumulative = 0.0
    for value, weight in sorted(weighted_values):
        cumulative += weight
        if cumulative >= threshold:
            return float(value)
    return float(max(value for value, _ in weighted_values))


def _span_parallelism_summary(
    events: list[dict[str, Any]],
    span_name: str,
    window_start: float,
    window_end: float,
    process_names: dict[int, str] | None = None,
    thread_names: dict[tuple[int, int], str] | None = None,
) -> dict[str, Any]:
    process_names = process_names or {}
    thread_names = thread_names or {}
    intervals_by_thread: dict[
        tuple[int, int], list[tuple[float, float]]
    ] = defaultdict(list)
    count_by_thread: Counter[tuple[int, int]] = Counter()
    output_count_by_thread: Counter[tuple[int, int]] = Counter()
    for event in events:
        if event.get("name") != span_name:
            continue
        start = float(event["ts"])
        end = start + float(event["dur"])
        if end <= window_start or start >= window_end:
            continue
        key = (int(event["pid"]), int(event["tid"]))
        intervals_by_thread[key].append(
            (max(start, window_start), min(end, window_end))
        )
        count_by_thread[key] += 1
        output_count = event.get("args", {}).get("output_count")
        if isinstance(output_count, int):
            output_count_by_thread[key] += output_count

    merged_by_thread = {
        key: _merge_intervals(intervals)
        for key, intervals in intervals_by_thread.items()
    }
    all_intervals = [
        interval
        for intervals in merged_by_thread.values()
        for interval in intervals
    ]
    active_union = _merge_intervals(all_intervals)
    summed_span_us = sum(
        end - start for start, end in all_intervals
    )
    active_wall_us = sum(end - start for start, end in active_union)
    changes: list[tuple[float, int]] = []
    for start, end in all_intervals:
        changes.extend(((start, 1), (end, -1)))
    parallelism = 0
    max_parallelism = 0
    for _, delta in sorted(changes, key=lambda item: (item[0], item[1])):
        parallelism += delta
        max_parallelism = max(max_parallelism, parallelism)

    window_us = window_end - window_start
    per_thread = []
    for (pid, tid), intervals in sorted(merged_by_thread.items()):
        active_us = sum(end - start for start, end in intervals)
        per_thread.append(
            {
                "process": process_names.get(pid, f"pid-{pid}"),
                "pid": pid,
                "thread": thread_names.get((pid, tid), f"tid-{tid}"),
                "tid": tid,
                "span_count": count_by_thread[(pid, tid)],
                "output_count": output_count_by_thread[(pid, tid)],
                "active_us": active_us,
                "window_occupancy_pct": (
                    100.0 * active_us / window_us if window_us else 0.0
                ),
            }
        )
    return {
        "span": span_name,
        "thread_count": len(per_thread),
        "span_count": sum(count_by_thread.values()),
        "output_count": sum(output_count_by_thread.values()),
        "summed_span_us": summed_span_us,
        "summed_lane_occupancy_pct": (
            100.0 * summed_span_us / window_us if window_us else 0.0
        ),
        "active_wall_us": active_wall_us,
        "active_wall_pct": (
            100.0 * active_wall_us / window_us if window_us else 0.0
        ),
        "mean_parallelism_when_active": (
            summed_span_us / active_wall_us if active_wall_us else 0.0
        ),
        "max_parallelism": max_parallelism,
        "per_thread": per_thread,
    }


def _scheduler_to_final_output_summary(
    manual_events: list[dict[str, Any]],
    window_start: float,
    window_end: float,
    expected_output_len: int | None,
) -> dict[str, Any]:
    admissions: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    completion_times: dict[str, list[float]] = defaultdict(list)
    output_tokens: dict[str, int] = defaultdict(int)
    for event in manual_events:
        args = event.get("args", {})
        if event.get("name") == "Core admit request to scheduler":
            request_id = args.get("request_id")
            if isinstance(request_id, str):
                admissions[request_id].append(
                    (
                        float(event["ts"]) + float(event["dur"]),
                        bool(args.get("truncated_at_trace_stop")),
                    )
                )
        elif event.get("name") == _SERVICE_END_SPAN:
            request_ids = args.get("request_ids")
            finished_ids = args.get("finished_request_ids")
            token_counts = args.get("output_token_counts")
            if (
                not isinstance(request_ids, list)
                or not all(isinstance(item, str) for item in request_ids)
                or not isinstance(finished_ids, list)
                or not all(isinstance(item, str) for item in finished_ids)
                or not isinstance(token_counts, list)
                or len(token_counts) != len(request_ids)
                or not all(isinstance(item, int) for item in token_counts)
            ):
                continue
            for request_id, token_count in zip(
                request_ids, token_counts, strict=True
            ):
                output_tokens[request_id] += token_count
            completion_time = float(event["ts"]) + float(event["dur"])
            for request_id in finished_ids:
                completion_times[request_id].append(completion_time)

    completions = {
        request_id: [
            (completion_time, output_tokens.get(request_id))
            for completion_time in times
        ]
        for request_id, times in completion_times.items()
    }

    duplicate_admissions = sum(
        max(0, len(values) - 1) for values in admissions.values()
    )
    duplicate_completions = sum(
        max(0, len(values) - 1) for values in completions.values()
    )
    truncated_admissions = sum(
        truncated
        for values in admissions.values()
        for _, truncated in values
    )
    unmatched_admissions = set(admissions) - set(completions)
    unmatched_completions = set(completions) - set(admissions)
    invalid_count = 0
    complete_pairs: list[tuple[str, float, float, int | None]] = []
    for request_id in admissions.keys() & completions.keys():
        if len(admissions[request_id]) != 1 or len(completions[request_id]) != 1:
            continue
        admitted, _ = admissions[request_id][0]
        completed, token_count = completions[request_id][0]
        if completed < admitted:
            invalid_count += 1
            continue
        complete_pairs.append(
            (request_id, admitted, completed, token_count)
        )

    selected_pairs = [
        pair
        for pair in complete_pairs
        if window_start <= pair[2] <= window_end
    ]
    latencies = [completed - admitted for _, admitted, completed, _ in selected_pairs]
    selected_token_counts = [
        token_count
        for _, _, _, token_count in selected_pairs
        if token_count is not None
    ]

    changes: dict[float, int] = defaultdict(int)
    initial_inflight = 0
    for _, admitted, completed, _ in complete_pairs:
        if admitted <= window_start < completed:
            initial_inflight += 1
        if window_start < admitted < window_end:
            changes[admitted] += 1
        if window_start < completed < window_end:
            changes[completed] -= 1
    weighted_inflight: list[tuple[int, float]] = []
    inflight = initial_inflight
    cursor = window_start
    for timestamp, delta in sorted(changes.items()):
        if timestamp > cursor:
            weighted_inflight.append((inflight, timestamp - cursor))
        inflight += delta
        cursor = timestamp
    if cursor < window_end:
        weighted_inflight.append((inflight, window_end - cursor))
    weighted_duration = sum(weight for _, weight in weighted_inflight)
    peak_inflight = max(
        (value for value, weight in weighted_inflight if weight > 0),
        default=0,
    )
    peak_duration = sum(
        weight
        for value, weight in weighted_inflight
        if value == peak_inflight
    )
    window_us = window_end - window_start
    complete_request_ids = [
        request_id for request_id, *_ in complete_pairs
    ]
    external_request_ids = [
        _REQUEST_ID_RANDOM_SUFFIX.sub("", request_id)
        for request_id in complete_request_ids
    ]
    return {
        "available": bool(admissions and completions),
        "admission_count": len(admissions),
        "completion_count": len(completions),
        "complete_pair_count": len(complete_pairs),
        "complete_request_id_set_sha256": hashlib.sha256(
            "\n".join(sorted(complete_request_ids)).encode()
        ).hexdigest(),
        "external_request_id_set_sha256": hashlib.sha256(
            "\n".join(sorted(set(external_request_ids))).encode()
        ).hexdigest(),
        "external_request_id_count": len(set(external_request_ids)),
        "duplicate_external_request_id_count": (
            len(external_request_ids) - len(set(external_request_ids))
        ),
        "randomized_request_id_count": sum(
            external_id != internal_id
            for internal_id, external_id in zip(
                complete_request_ids,
                external_request_ids,
                strict=True,
            )
        ),
        "selected_completion_count": len(selected_pairs),
        "duplicate_admission_count": duplicate_admissions,
        "duplicate_completion_count": duplicate_completions,
        "truncated_admission_count": truncated_admissions,
        "unmatched_admission_count": len(unmatched_admissions),
        "unmatched_completion_count": len(unmatched_completions),
        "invalid_count": invalid_count,
        "latency": _latency_distribution(latencies),
        "completed_requests_per_s": (
            len(selected_pairs) * 1_000_000 / window_us
            if window_us
            else 0.0
        ),
        "output_token_count": sum(selected_token_counts),
        "output_tokens_per_s": (
            sum(selected_token_counts) * 1_000_000 / window_us
            if window_us
            else 0.0
        ),
        "missing_output_token_count": (
            len(selected_pairs) - len(selected_token_counts)
        ),
        "unexpected_output_token_count": (
            sum(
                token_count != expected_output_len
                for token_count in selected_token_counts
            )
            if expected_output_len is not None
            else None
        ),
        "scheduler_inflight": {
            "mean": (
                sum(value * weight for value, weight in weighted_inflight)
                / weighted_duration
                if weighted_duration
                else 0.0
            ),
            "p50": _weighted_percentile(weighted_inflight, 0.50),
            "p95": _weighted_percentile(weighted_inflight, 0.95),
            "peak": peak_inflight,
            "peak_window_pct": (
                100.0 * peak_duration / weighted_duration
                if weighted_duration
                else 0.0
            ),
        },
    }


def analyze_trace(
    path: Path,
    require_dp2_topology: bool = False,
    require_ft2_topology: bool = False,
    steady_window_us: float | None = None,
    allow_incomplete_admission: bool = False,
    use_full_profile_window: bool = False,
    steady_window_alignment: str = "center",
    avoid_steady_boundary_spans: bool = True,
    steady_window_offset_us: float | None = None,
) -> dict[str, Any]:
    if require_dp2_topology and require_ft2_topology:
        raise ValueError("stock DP2 and FT in-process topology checks are exclusive")

    manual_events: list[dict[str, Any]] = []
    gpu_intervals: list[tuple[float, float]] = []
    gpu_intervals_by_owner: dict[int, list[tuple[float, float]]] = defaultdict(list)
    gpu_intervals_by_pid: dict[int, list[tuple[float, float]]] = defaultdict(list)
    gpu_intervals_by_stream: dict[
        tuple[int, int, int, int], list[tuple[float, float]]
    ] = defaultdict(list)
    cuda_launch_events: list[tuple[float, str]] = []
    gpu_activity_events: list[tuple[float, float, str]] = []
    process_names: dict[int, str] = {}
    thread_names: dict[tuple[int, int], str] = {}
    process_parents: dict[int, int] = {}
    torch_source_cpu_pids: dict[int, int] = {}
    torch_source_labels: dict[int, str] = {}
    torch_source_clock_sync: dict[int, dict[str, float | int | None]] = {}
    with _open_binary(path) as file:
        for event in ijson.items(file, "traceEvents.item", use_float=True):
            if (
                event.get("ph") == "M"
                and event.get("name") == "process_name"
                and isinstance(event.get("pid"), int)
            ):
                process_names[event["pid"]] = event.get("args", {}).get(
                    "name", f"pid-{event['pid']}"
                )
                continue
            if (
                event.get("ph") == "M"
                and event.get("name") == "thread_name"
                and isinstance(event.get("pid"), int)
                and isinstance(event.get("tid"), int)
            ):
                thread_names[(event["pid"], event["tid"])] = event.get(
                    "args", {}
                ).get("name", f"tid-{event['tid']}")
                continue
            if (
                event.get("ph") == "M"
                and event.get("name") == "vllm_process_info"
                and isinstance(event.get("pid"), int)
            ):
                parent_pid = event.get("args", {}).get("parent_pid")
                if isinstance(parent_pid, int):
                    process_parents[event["pid"]] = parent_pid
                continue
            if (
                event.get("ph") == "M"
                and event.get("name") == "vllm_torch_source"
                and isinstance(event.get("pid"), int)
            ):
                source_index = event.get("args", {}).get("source_index")
                if isinstance(source_index, int):
                    torch_source_cpu_pids[source_index] = event["pid"]
                    torch_source_labels[event["pid"]] = event.get("args", {}).get(
                        "source_label", f"torch-source-{source_index}"
                    )
                    torch_source_clock_sync[event["pid"]] = {
                        "base_time_ns": event.get("args", {}).get("base_time_ns"),
                        "timestamp_shift_us": event.get("args", {}).get(
                            "timestamp_shift_us"
                        ),
                        "uncertainty_ns": event.get("args", {}).get(
                            "clock_sync_uncertainty_ns"
                        ),
                    }
                    gpu_intervals_by_owner[event["pid"]]
                continue
            if event.get("ph") != "X" or "dur" not in event:
                continue
            category = event.get("cat")
            start = float(event["ts"])
            end = start + float(event["dur"])
            event_name = event.get("name")
            if event_name in _CUDA_LAUNCH_NAMES:
                cuda_launch_events.append((start, event_name))
            if category in _MANUAL_CATEGORIES:
                manual_events.append(event)
            elif category in _GPU_CATEGORIES:
                gpu_intervals.append((start, end))
                gpu_activity_events.append((start, end, category))
                gpu_pid = event.get("pid")
                if isinstance(gpu_pid, int) and gpu_pid >= _GPU_PID_BASE:
                    gpu_intervals_by_pid[gpu_pid].append((start, end))
                    args = event.get("args", {})
                    device = args.get("device")
                    context = args.get("context")
                    stream = args.get("stream")
                    if all(
                        isinstance(value, int)
                        for value in (device, context, stream)
                    ):
                        gpu_intervals_by_stream[
                            (gpu_pid, device, context, stream)
                        ].append((start, end))
                    source_index = (gpu_pid - _GPU_PID_BASE) // 1000
                    if owner_pid := torch_source_cpu_pids.get(source_index):
                        gpu_intervals_by_owner[owner_pid].append((start, end))

    if not manual_events:
        raise ValueError(f"{path}: no IPC trace spans")
    profile_window_start = min(float(event["ts"]) for event in manual_events)
    profile_window_end = max(
        float(event["ts"]) + float(event["dur"]) for event in manual_events
    )
    if require_dp2_topology:
        if len(torch_source_cpu_pids) != 2:
            raise ValueError(
                f"expected two Worker Torch sources, found {len(torch_source_cpu_pids)}"
            )
        parent_pids = set()
        for worker_pid in torch_source_cpu_pids.values():
            worker_name = process_names.get(worker_pid, "")
            parent_pid = process_parents.get(worker_pid)
            parent_name = process_names.get(parent_pid, "")
            if not worker_name.startswith("VllmWorker-"):
                raise ValueError(
                    f"Torch source PID {worker_pid} is not a traced Worker"
                )
            if parent_pid is None or not parent_name.startswith("EngineCore_DP"):
                raise ValueError(
                    f"Worker PID {worker_pid} has no traced EngineCore parent"
                )
            parent_pids.add(parent_pid)
        if len(parent_pids) != 2:
            raise ValueError(
                f"expected two distinct EngineCore parents, found {parent_pids}"
            )
    elif require_ft2_topology:
        if len(torch_source_cpu_pids) != 1:
            raise ValueError(
                "expected one process-wide FT Torch source, found "
                f"{len(torch_source_cpu_pids)}"
            )
        manual_pids = {event["pid"] for event in manual_events}
        source_pid = next(iter(torch_source_cpu_pids.values()))
        if manual_pids != {source_pid}:
            raise ValueError(
                "expected one traced FT process shared by manual and Torch events; "
                f"manual PIDs={manual_pids}, Torch PID={source_pid}"
            )
        engine_indices = {
            event.get("args", {}).get("engine_index")
            for event in manual_events
            if event.get("name")
            in {
                "Core admit request to scheduler",
                "FT add request to Core (reference)",
            }
        }
        if engine_indices != {0, 1} and not (
            allow_incomplete_admission
            and engine_indices
            and engine_indices <= {0, 1}
        ):
            raise ValueError(
                "expected requests to reach both FT in-process engines, found "
                f"engine indices {engine_indices}"
            )
        if allow_incomplete_admission:
            for pid, name in process_names.items():
                if name in {
                    "AsyncLLM process-wide: GPU 0",
                    "AsyncLLM process-wide: GPU 1",
                }:
                    gpu_intervals_by_pid[pid]

    ft_trace = require_ft2_topology or any(
        event.get("cat") == "ft_handoff" for event in manual_events
    )
    service_start_span = (
        _FT_SERVICE_START_SPAN if ft_trace else _STOCK_SERVICE_START_SPAN
    )
    service_starts = [
        float(event["ts"])
        for event in manual_events
        if event.get("name") == service_start_span
    ]
    service_ends = [
        float(event["ts"]) + float(event["dur"])
        for event in manual_events
        if event.get("name") == _SERVICE_END_SPAN
    ]
    if use_full_profile_window:
        window_start = profile_window_start
        window_end = profile_window_end
        window_kind = "full-manual"
    elif service_starts and service_ends:
        window_start = min(service_starts)
        window_end = max(service_ends)
        window_kind = "request-service"
    else:
        if require_dp2_topology or require_ft2_topology:
            raise ValueError(
                "unable to identify request-service window from "
                f"{service_start_span!r} and {_SERVICE_END_SPAN!r}"
            )
        window_start = profile_window_start
        window_end = profile_window_end
        window_kind = "full-manual"
    if window_end <= window_start:
        raise ValueError(f"{path}: invalid analysis window")
    with _open_binary(path) as file:
        trace_metadata = next(
            ijson.items(file, "metadata", use_float=True),
            {},
        )
    expected_output_len = None
    if isinstance(trace_metadata, dict):
        raw_output_len = trace_metadata.get("output_len")
        if isinstance(raw_output_len, int):
            expected_output_len = raw_output_len
        elif isinstance(raw_output_len, str) and raw_output_len.isdigit():
            expected_output_len = int(raw_output_len)
    if require_dp2_topology or require_ft2_topology:
        for source_pid in torch_source_cpu_pids.values():
            clock_sync = torch_source_clock_sync.get(source_pid, {})
            base_time_ns = clock_sync.get("base_time_ns")
            timestamp_shift_us = clock_sync.get("timestamp_shift_us")
            uncertainty_ns = clock_sync.get("uncertainty_ns")
            if (
                not isinstance(base_time_ns, int)
                or base_time_ns <= 0
                or not isinstance(timestamp_shift_us, int | float)
                or not math.isfinite(timestamp_shift_us)
                or not isinstance(uncertainty_ns, int)
                or uncertainty_ns < 0
            ):
                raise ValueError(
                    f"Torch source PID {source_pid} has incomplete clock "
                    "alignment metadata"
                )
            if uncertainty_ns > _MAX_CLOCK_SYNC_UNCERTAINTY_NS:
                raise ValueError(
                    f"Torch source PID {source_pid} clock sync uncertainty "
                    f"{uncertainty_ns} ns exceeds "
                    f"{_MAX_CLOCK_SYNC_UNCERTAINTY_NS} ns"
                )
            if not any(
                end > window_start and start < window_end
                for start, end in gpu_intervals_by_owner[source_pid]
            ):
                raise ValueError(
                    f"Torch source PID {source_pid} GPU activity does not overlap "
                    "the request-service window; verify Kineto clock alignment"
                )
    if require_ft2_topology:
        active_gpu_pids = {
            gpu_pid
            for gpu_pid, intervals in gpu_intervals_by_pid.items()
            if any(
                end > window_start and start < window_end for start, end in intervals
            )
        }
        valid_active_count = (
            1 <= len(active_gpu_pids) <= 2
            if allow_incomplete_admission
            else len(active_gpu_pids) == 2
        )
        if not valid_active_count:
            raise ValueError(
                "unexpected FT GPU activity tracks, found "
                f"{active_gpu_pids}"
            )

    clipped_manual_events = []
    for event in manual_events:
        original_start = float(event["ts"])
        original_end = original_start + float(event["dur"])
        start = max(original_start, window_start)
        end = min(original_end, window_end)
        if end <= start:
            continue
        clipped = dict(event)
        clipped["ts"] = start
        clipped["dur"] = end - start
        if start != original_start or end != original_end:
            clipped["args"] = dict(event.get("args", {}))
            clipped["args"]["clipped_to_analysis_window"] = True
        clipped_manual_events.append(clipped)
    manual_events = clipped_manual_events

    merged_gpu = _merge_intervals(
        [
            (max(start, window_start), min(end, window_end))
            for start, end in gpu_intervals
            if end > window_start and start < window_end
        ]
    )
    gpu_active_us = sum(end - start for start, end in merged_gpu)
    gpu_interval_ends = [end for _, end in merged_gpu]
    admission_latency = _admission_latency_summary(manual_events, ft_trace, merged_gpu)
    if require_dp2_topology or require_ft2_topology:
        if not admission_latency["total"]["count"]:
            raise ValueError("no request-correlated admission latencies found")
        if admission_latency["invalid_count"] or (
            admission_latency["unmatched_count"]
            and not allow_incomplete_admission
        ):
            raise ValueError(
                f"incomplete request-correlated admission spans: {admission_latency}"
            )
    selected_operation_spans = (
        _FT_HANDOFF_OPERATION_SPANS if ft_trace else _STOCK_IPC_OPERATION_SPANS
    )
    selected_operation_label = "reference-handoff" if ft_trace else "IPC-path"
    (
        selected_operation_us,
        selected_operation_gpu_overlap_us,
        selected_operation_all_gpu_idle_us,
    ) = _operation_union_summary(
        manual_events,
        selected_operation_spans,
        merged_gpu,
        gpu_interval_ends,
    )
    admission_operation_spans = (
        _FT_ADMISSION_OPERATION_SPANS if ft_trace else _STOCK_ADMISSION_OPERATION_SPANS
    )
    (
        admission_operation_us,
        admission_operation_gpu_overlap_us,
        admission_operation_all_gpu_idle_us,
    ) = _operation_union_summary(
        manual_events,
        admission_operation_spans,
        merged_gpu,
        gpu_interval_ends,
    )
    sensitivity_rows = []
    source_pids = sorted(torch_source_cpu_pids.values())
    shift_options = []
    for source_pid in source_pids:
        uncertainty_ns = torch_source_clock_sync.get(source_pid, {}).get(
            "uncertainty_ns"
        )
        uncertainty_us = (
            float(uncertainty_ns) / 1000
            if isinstance(uncertainty_ns, int | float)
            else 0.0
        )
        shift_options.append(sorted({-uncertainty_us, 0.0, uncertainty_us}))
    for shifts in itertools.product(*shift_options):
        shifted_gpu = _merge_intervals(
            [
                (
                    max(start + shift, window_start),
                    min(end + shift, window_end),
                )
                for source_pid, shift in zip(source_pids, shifts, strict=True)
                for start, end in gpu_intervals_by_owner[source_pid]
                if end + shift > window_start and start + shift < window_end
            ]
        )
        shifted_ends = [end for _, end in shifted_gpu]
        _, selected_overlap_us, selected_idle_us = _operation_union_summary(
            manual_events,
            selected_operation_spans,
            shifted_gpu,
            shifted_ends,
        )
        _, admission_overlap_us, admission_idle_us = _operation_union_summary(
            manual_events,
            admission_operation_spans,
            shifted_gpu,
            shifted_ends,
        )
        sensitivity_rows.append(
            {
                "gpu_active_us": sum(end - start for start, end in shifted_gpu),
                "selected_gpu_overlap_us": selected_overlap_us,
                "selected_all_gpu_idle_us": selected_idle_us,
                "admission_gpu_overlap_us": admission_overlap_us,
                "admission_all_gpu_idle_us": admission_idle_us,
            }
        )
    clock_alignment_sensitivity = {
        "combinations": len(sensitivity_rows),
        "max_source_uncertainty_us": max(
            (
                float(sync.get("uncertainty_ns", 0)) / 1000
                for sync in torch_source_clock_sync.values()
            ),
            default=0.0,
        ),
        "gpu_active_us_min": min(
            (row["gpu_active_us"] for row in sensitivity_rows),
            default=gpu_active_us,
        ),
        "gpu_active_us_max": max(
            (row["gpu_active_us"] for row in sensitivity_rows),
            default=gpu_active_us,
        ),
        "selected_all_gpu_idle_us_min": min(
            (row["selected_all_gpu_idle_us"] for row in sensitivity_rows),
            default=selected_operation_all_gpu_idle_us,
        ),
        "selected_all_gpu_idle_us_max": max(
            (row["selected_all_gpu_idle_us"] for row in sensitivity_rows),
            default=selected_operation_all_gpu_idle_us,
        ),
        "admission_all_gpu_idle_us_min": min(
            (row["admission_all_gpu_idle_us"] for row in sensitivity_rows),
            default=admission_operation_all_gpu_idle_us,
        ),
        "admission_all_gpu_idle_us_max": max(
            (row["admission_all_gpu_idle_us"] for row in sensitivity_rows),
            default=admission_operation_all_gpu_idle_us,
        ),
    }

    merged_gpu_by_owner: dict[int, list[tuple[float, float]]] = {}
    for owner_pid, intervals in gpu_intervals_by_owner.items():
        merged_gpu_by_owner[owner_pid] = _merge_intervals(
            [
                (max(start, window_start), min(end, window_end))
                for start, end in intervals
                if end > window_start and start < window_end
            ]
        )
    workers_by_parent: dict[int, list[int]] = defaultdict(list)
    for worker_pid in merged_gpu_by_owner:
        if parent_pid := process_parents.get(worker_pid):
            workers_by_parent[parent_pid].append(worker_pid)

    gpu_scope_by_pid: dict[int, tuple[str, list[tuple[float, float]], list[float]]] = {}
    for pid in {event["pid"] for event in manual_events}:
        owner_pids = (
            [pid] if pid in merged_gpu_by_owner else workers_by_parent.get(pid, [])
        )
        if owner_pids:
            intervals = _merge_intervals(
                [
                    interval
                    for owner_pid in owner_pids
                    for interval in merged_gpu_by_owner[owner_pid]
                ]
            )
            gpu_scope_by_pid[pid] = (
                "process-local" if require_ft2_topology else "rank-local",
                intervals,
                [end for _, end in intervals],
            )
        else:
            gpu_scope_by_pid[pid] = (
                "global-any",
                merged_gpu,
                gpu_interval_ends,
            )

    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for event in manual_events:
        method = event.get("args", {}).get("method")
        display_name = f"{event['name']}: {method}" if method else event["name"]
        grouped[(event["pid"], event["cat"], display_name)].append(event)

    rows = []
    for (pid, category, display_name), events in sorted(grouped.items()):
        gpu_scope, overlap_intervals, overlap_interval_ends = gpu_scope_by_pid[pid]
        durations = [float(event["dur"]) for event in events]
        overlap_us = sum(
            _overlap(
                float(event["ts"]),
                float(event["ts"]) + float(event["dur"]),
                overlap_intervals,
                overlap_interval_ends,
            )
            for event in events
        )
        byte_values = [
            float(event.get("args", {}).get("payload_bytes"))
            for event in events
            if event.get("args", {}).get("payload_bytes") is not None
        ]
        total_us = sum(durations)
        rows.append(
            {
                "process": f"{process_names.get(pid, f'pid-{pid}')} ({pid})",
                "category": category,
                "name": display_name,
                "gpu_scope": gpu_scope,
                "count": len(events),
                "total_us": total_us,
                "mean_us": statistics.mean(durations),
                "p50_us": _percentile(durations, 0.50),
                "p95_us": _percentile(durations, 0.95),
                "gpu_overlap_pct": (100.0 * overlap_us / total_us if total_us else 0.0),
                "truncated_count": sum(
                    bool(event.get("args", {}).get("truncated_at_trace_stop"))
                    for event in events
                ),
                "boundary_clipped_count": sum(
                    bool(event.get("args", {}).get("clipped_to_analysis_window"))
                    for event in events
                ),
                "mean_payload_bytes": (
                    statistics.mean(byte_values) if byte_values else None
                ),
            }
        )

    window_us = window_end - window_start
    gpu_tracks = []
    track_intervals = (
        {
            pid: _merge_intervals(
                [
                    (max(start, window_start), min(end, window_end))
                    for start, end in intervals
                    if end > window_start and start < window_end
                ]
            )
            for pid, intervals in gpu_intervals_by_pid.items()
        }
        if require_ft2_topology
        else merged_gpu_by_owner
    )
    for pid, merged in sorted(track_intervals.items()):
        active_us = sum(end - start for start, end in merged)
        gpu_tracks.append(
            {
                "process": process_names.get(
                    pid, torch_source_labels.get(pid, f"worker-pid-{pid}")
                ),
                "pid": pid,
                "active_us": active_us,
                "active_pct": 100.0 * active_us / window_us,
                "idle_gaps": _idle_gap_summary(
                    merged, window_start, window_end
                ),
            }
        )
    cuda_launch_counts = Counter(
        name
        for timestamp, name in cuda_launch_events
        if window_start <= timestamp < window_end
    )
    gpu_activity_counts = Counter(
        category
        for start, end, category in gpu_activity_events
        if end > window_start and start < window_end
    )
    output_bundle_sizes = [
        int(output_count)
        for event in manual_events
        if event.get("name") == _SERVICE_END_SPAN
        and isinstance(
            output_count := event.get("args", {}).get("output_count"), int
        )
    ]
    output_bundle_summary = {
        "count": len(output_bundle_sizes),
        "total_outputs": sum(output_bundle_sizes),
        "mean_outputs": (
            statistics.mean(output_bundle_sizes) if output_bundle_sizes else 0.0
        ),
        "p50_outputs": _percentile(output_bundle_sizes, 0.50),
        "p95_outputs": _percentile(output_bundle_sizes, 0.95),
        "max_outputs": max(output_bundle_sizes, default=0),
    }
    dual_gpu_active_us = None
    exactly_one_gpu_active_us = None
    if len(track_intervals) == 2:
        aggregate_track_active_us = sum(
            end - start
            for intervals in track_intervals.values()
            for start, end in intervals
        )
        dual_gpu_active_us = max(0.0, aggregate_track_active_us - gpu_active_us)
        exactly_one_gpu_active_us = max(0.0, gpu_active_us - dual_gpu_active_us)
    steady_state = None
    if steady_window_us is not None:
        if steady_window_us <= 0:
            raise ValueError("steady_window_us must be positive")
        if steady_window_us > window_us:
            raise ValueError(
                f"requested {steady_window_us:.0f} us steady window exceeds "
                f"{window_us:.0f} us request-service window"
            )
        steady_start, steady_end = _steady_window_bounds(
            manual_events,
            window_start,
            window_end,
            steady_window_us,
            steady_window_alignment,
            avoid_steady_boundary_spans,
            steady_window_offset_us,
        )
        steady_gpu_tracks = []
        steady_track_intervals: dict[int, list[tuple[float, float]]] = {}
        for pid, intervals in sorted(track_intervals.items()):
            merged = _merge_intervals(
                [
                    (max(start, steady_start), min(end, steady_end))
                    for start, end in intervals
                    if end > steady_start and start < steady_end
                ]
            )
            steady_track_intervals[pid] = merged
            active_us = sum(end - start for start, end in merged)
            steady_gpu_tracks.append(
                {
                    "process": process_names.get(
                        pid,
                        torch_source_labels.get(pid, f"worker-pid-{pid}"),
                    ),
                    "pid": pid,
                    "active_us": active_us,
                    "active_pct": 100.0 * active_us / steady_window_us,
                }
            )
        steady_gpu_union = _merge_intervals(
            [
                interval
                for intervals in steady_track_intervals.values()
                for interval in intervals
            ]
        )
        steady_gpu_streams = []
        for (pid, device, context, stream), intervals in sorted(
            gpu_intervals_by_stream.items()
        ):
            merged = _merge_intervals(
                [
                    (max(start, steady_start), min(end, steady_end))
                    for start, end in intervals
                    if end > steady_start and start < steady_end
                ]
            )
            active_us = sum(end - start for start, end in merged)
            if active_us:
                steady_gpu_streams.append(
                    {
                        "process": process_names.get(
                            pid,
                            torch_source_labels.get(pid, f"gpu-pid-{pid}"),
                        ),
                        "pid": pid,
                        "device": device,
                        "context": context,
                        "stream": stream,
                        "active_us": active_us,
                        "active_pct": 100.0 * active_us / steady_window_us,
                    }
                )
        engine_input_wait_tracks = []
        wait_groups: dict[
            tuple[int, int, str], list[tuple[float, float]]
        ] = defaultdict(list)
        for event in manual_events:
            if event.get("name") not in _ENGINE_INPUT_WAIT_SPANS:
                continue
            start = float(event["ts"])
            end = start + float(event["dur"])
            if end > steady_start and start < steady_end:
                wait_groups[
                    (event["pid"], event["tid"], event["name"])
                ].append(
                    (max(start, steady_start), min(end, steady_end))
                )
        for (pid, tid, name), intervals in sorted(wait_groups.items()):
            wait_us = sum(
                end - start for start, end in _merge_intervals(intervals)
            )
            engine_input_wait_tracks.append(
                {
                    "process": process_names.get(pid, f"pid-{pid}"),
                    "pid": pid,
                    "tid": tid,
                    "span": name,
                    "wait_us": wait_us,
                    "wait_pct": 100.0 * wait_us / steady_window_us,
                }
            )
        steady_state = {
            "window_start_us": steady_start,
            "window_end_us": steady_end,
            "window_us": steady_window_us,
            "window_offset_start_us": steady_start - window_start,
            "window_offset_end_us": steady_end - window_start,
            "gpu_active_us": sum(
                end - start for start, end in steady_gpu_union
            ),
            "gpu_active_pct": (
                100.0
                * sum(end - start for start, end in steady_gpu_union)
                / steady_window_us
            ),
            "gpu_tracks": steady_gpu_tracks,
            "gpu_streams": steady_gpu_streams,
            "engine_input_wait_tracks": engine_input_wait_tracks,
            "frontend_output_processing": _span_parallelism_summary(
                manual_events,
                _SERVICE_END_SPAN,
                steady_start,
                steady_end,
                process_names,
                thread_names,
            ),
            "frontend_output_stages": {
                name: _span_parallelism_summary(
                    manual_events,
                    name,
                    steady_start,
                    steady_end,
                    process_names,
                    thread_names,
                )
                for name in _FRONTEND_OUTPUT_STAGE_SPANS
            },
            "output_path_wait_spans": {
                name: _span_parallelism_summary(
                    manual_events,
                    name,
                    steady_start,
                    steady_end,
                    process_names,
                    thread_names,
                )
                for name in _OUTPUT_PATH_WAIT_SPANS
            },
            "scheduler_to_final_output": (
                _scheduler_to_final_output_summary(
                    manual_events,
                    steady_start,
                    steady_end,
                    expected_output_len,
                )
            ),
        }
    result = {
        "trace": str(path),
        "trace_metadata": trace_metadata,
        "window_kind": window_kind,
        "window_start_us": window_start,
        "window_end_us": window_end,
        "window_us": window_us,
        "profile_window_start_us": profile_window_start,
        "profile_window_end_us": profile_window_end,
        "profile_window_us": profile_window_end - profile_window_start,
        "gpu_active_us": gpu_active_us,
        "gpu_active_pct": 100.0 * gpu_active_us / window_us,
        "gpu_idle_us": window_us - gpu_active_us,
        "gpu_idle_gaps": _idle_gap_summary(
            merged_gpu, window_start, window_end
        ),
        "dual_gpu_active_us": dual_gpu_active_us,
        "dual_gpu_active_pct": (
            100.0 * dual_gpu_active_us / window_us
            if dual_gpu_active_us is not None
            else None
        ),
        "exactly_one_gpu_active_us": exactly_one_gpu_active_us,
        "exactly_one_gpu_active_pct": (
            100.0 * exactly_one_gpu_active_us / window_us
            if exactly_one_gpu_active_us is not None
            else None
        ),
        "cuda_launch_counts": {
            name: cuda_launch_counts[name] for name in sorted(_CUDA_LAUNCH_NAMES)
        },
        "gpu_activity_counts": {
            category: gpu_activity_counts[category]
            for category in sorted(_GPU_CATEGORIES)
        },
        "model_submission_count": sum(
            event.get("name") == "Core submit execute_model"
            for event in manual_events
        ),
        "output_bundles": output_bundle_summary,
        "frontend_output_processing": _span_parallelism_summary(
            manual_events,
            _SERVICE_END_SPAN,
            window_start,
            window_end,
            process_names,
            thread_names,
        ),
        "frontend_output_stages": {
            name: _span_parallelism_summary(
                manual_events,
                name,
                window_start,
                window_end,
                process_names,
                thread_names,
            )
            for name in _FRONTEND_OUTPUT_STAGE_SPANS
        },
        "selected_operation_label": selected_operation_label,
        "selected_operation_us": selected_operation_us,
        "selected_operation_pct": 100.0 * selected_operation_us / window_us,
        "selected_operation_gpu_overlap_pct": (
            100.0 * selected_operation_gpu_overlap_us / selected_operation_us
            if selected_operation_us
            else 0.0
        ),
        "selected_operation_all_gpu_idle_us": selected_operation_all_gpu_idle_us,
        "selected_operation_all_gpu_idle_pct": (
            100.0 * selected_operation_all_gpu_idle_us / window_us
        ),
        "admission_operation_us": admission_operation_us,
        "admission_operation_pct": 100.0 * admission_operation_us / window_us,
        "admission_operation_gpu_overlap_pct": (
            100.0 * admission_operation_gpu_overlap_us / admission_operation_us
            if admission_operation_us
            else 0.0
        ),
        "admission_operation_all_gpu_idle_us": admission_operation_all_gpu_idle_us,
        "admission_operation_all_gpu_idle_pct": (
            100.0 * admission_operation_all_gpu_idle_us / window_us
        ),
        "admission_latency": admission_latency,
        "clock_alignment_sensitivity": clock_alignment_sensitivity,
        "gpu_tracks": gpu_tracks,
        "torch_source_clock_sync": torch_source_clock_sync,
        "rows": rows,
    }
    if steady_state is not None:
        result["steady_state"] = steady_state
    if not ft_trace:
        result.update(
            {
                "ipc_operation_us": selected_operation_us,
                "ipc_operation_pct": 100.0 * selected_operation_us / window_us,
                "ipc_operation_gpu_overlap_pct": (
                    100.0 * selected_operation_gpu_overlap_us / selected_operation_us
                    if selected_operation_us
                    else 0.0
                ),
                "ipc_operation_both_gpu_idle_us": (selected_operation_all_gpu_idle_us),
                "ipc_operation_both_gpu_idle_pct": (
                    100.0 * selected_operation_all_gpu_idle_us / window_us
                ),
            }
        )
    return result


def render_markdown(result: dict[str, Any]) -> str:
    operation_label = result["selected_operation_label"]
    idle_gaps = result["gpu_idle_gaps"]
    largest_idle_gaps = ", ".join(
        f"{gap['duration_us'] / 1000:.3f}"
        for gap in idle_gaps["largest_internal"][:5]
    )
    lines = [
        f"# IPC/GPU trace summary: `{Path(result['trace']).name}`",
        "",
        (f"- Full profile capture: **{result['profile_window_us'] / 1000:.3f} ms**"),
        (f"- Analyzed request-service window: **{result['window_us'] / 1000:.3f} ms**"),
        (
            f"- Any-GPU active union: **{result['gpu_active_us'] / 1000:.3f} ms "
            f"({result['gpu_active_pct']:.1f}%)**"
        ),
        f"- Both GPUs idle: **{result['gpu_idle_us'] / 1000:.3f} ms**",
        (
            "- Internal all-GPU-idle macro gaps: "
            f"**{idle_gaps['over_25ms_count']} >=25 ms**, "
            f"**{idle_gaps['over_50ms_count']} >=50 ms**; "
            f"five largest: **{largest_idle_gaps} ms**"
        ),
        (
            "- CUDA launch APIs in the service window: "
            f"`cudaGraphLaunch` **{result['cuda_launch_counts']['cudaGraphLaunch']}**, "
            f"`cudaLaunchKernel` **{result['cuda_launch_counts']['cudaLaunchKernel']}**, "
            f"`cuLaunchKernel[Ex]` "
            f"**{result['cuda_launch_counts']['cuLaunchKernel'] + result['cuda_launch_counts']['cuLaunchKernelEx']}**"
        ),
        (
            "- Model submissions / frontend output bundles / mean outputs per bundle: "
            f"**{result['model_submission_count']} / "
            f"{result['output_bundles']['count']} / "
            f"{result['output_bundles']['mean_outputs']:.2f}**"
        ),
        (
            f"- Selected foreground {operation_label} operation wall-clock union "
            "(excluding explicit wait wrappers): "
            f"**{result['selected_operation_us'] / 1000:.3f} ms "
            f"({result['selected_operation_pct']:.1f}% of service)**"
        ),
        (
            f"- {operation_label.capitalize()} operation coincidence with any GPU: "
            f"**{result['selected_operation_gpu_overlap_pct']:.1f}%**; "
            f"selected operations while all captured GPUs were idle: "
            f"**{result['selected_operation_all_gpu_idle_us'] / 1000:.3f} ms "
            f"({result['selected_operation_all_gpu_idle_pct']:.1f}% of service)**"
        ),
        (
            "- Architecture-specific API-to-Core admission-operation union: "
            f"**{result['admission_operation_us'] / 1000:.3f} ms "
            f"({result['admission_operation_pct']:.1f}% of service)**; "
            f"while all captured GPUs were idle: "
            f"**{result['admission_operation_all_gpu_idle_us'] / 1000:.3f} ms "
            f"({result['admission_operation_all_gpu_idle_pct']:.1f}% of service)**"
        ),
        (
            "- Request-correlated API-submit to "
            f"{result['admission_latency']['endpoint_kind']}: "
            f"**p50 {result['admission_latency']['total']['p50_us']:.2f} us, "
            f"p95 {result['admission_latency']['total']['p95_us']:.2f} us, "
            f"p99 {result['admission_latency']['total']['p99_us']:.2f} us** "
            f"({result['admission_latency']['total']['count']} complete requests)"
        ),
        (
            "- Admission p50 decomposition: API to engine-owner queue "
            f"**{result['admission_latency']['to_owner_queue']['p50_us']:.2f} us**, "
            "engine-owner queue wait "
            f"**{result['admission_latency']['owner_queue_wait']['p50_us']:.2f} us**, "
            "owner-thread scheduler processing "
            f"**{result['admission_latency']['scheduler_processing']['p50_us']:.2f} us**"
        ),
        (
            "- Duration-weighted coincidence with any GPU across request "
            "admission intervals: total "
            f"**{result['admission_latency']['total_gpu_overlap_pct']:.1f}%**, "
            "positive engine-owner queue waits "
            f"**{result['admission_latency']['positive_owner_queue_wait_gpu_overlap_pct']:.1f}%**"
        ),
        (
            "- Clock-alignment sensitivity "
            f"(all +/-{result['clock_alignment_sensitivity']['max_source_uncertainty_us']:.3f} us "
            "source shifts): admission operations during all-GPU idle "
            f"**{result['clock_alignment_sensitivity']['admission_all_gpu_idle_us_min'] / 1000:.3f}-"
            f"{result['clock_alignment_sensitivity']['admission_all_gpu_idle_us_max'] / 1000:.3f} ms**"
        ),
    ]
    if steady := result.get("steady_state"):
        completion = steady["scheduler_to_final_output"]
        latency = completion["latency"]
        inflight = completion["scheduler_inflight"]
        lines[1:1] = [
            "",
            "## Centered steady-state window",
            "",
            (
                f"- Window: **{steady['window_us'] / 1_000_000:.3f} s**, "
                f"offset **{steady['window_offset_start_us'] / 1000:.3f}-"
                f"{steady['window_offset_end_us'] / 1000:.3f} ms**"
            ),
            (
                "- Completed requests / output tokens: "
                f"**{completion['completed_requests_per_s']:.2f} req/s / "
                f"{completion['output_tokens_per_s']:.2f} tok/s**"
            ),
            (
                "- Scheduler-admit to final frontend output: "
                f"**mean {latency['mean_us'] / 1000:.3f} ms, "
                f"p50 {latency['p50_us'] / 1000:.3f} ms, "
                f"p95 {latency['p95_us'] / 1000:.3f} ms, "
                f"p99 {latency['p99_us'] / 1000:.3f} ms** "
                f"({latency['count']} requests)"
            ),
            (
                "- Scheduler-admitted in-flight requests: "
                f"**mean {inflight['mean']:.1f}, p50 {inflight['p50']:.0f}, "
                f"p95 {inflight['p95']:.0f}, peak {inflight['peak']}**"
            ),
            (
                "- Any-GPU active in steady window: "
                f"**{steady['gpu_active_pct']:.1f}%**"
            ),
            "",
        ]
    if result["dual_gpu_active_us"] is not None:
        lines.insert(
            6,
            (
                "- Two-GPU concurrency: both active "
                f"**{result['dual_gpu_active_us'] / 1000:.3f} ms "
                f"({result['dual_gpu_active_pct']:.1f}%)**, exactly one active "
                f"**{result['exactly_one_gpu_active_us'] / 1000:.3f} ms "
                f"({result['exactly_one_gpu_active_pct']:.1f}%)**"
            ),
        )
    lines.extend(
        f"- {track['process']} ({track['pid']}): "
        f"**{track['active_us'] / 1000:.3f} ms "
        f"active ({track['active_pct']:.1f}%)**"
        for track in result["gpu_tracks"]
    )
    lines.extend(
        [
            "",
            (
                "Boundary-crossing spans are clipped to the request-service "
                "window. Counts include every intersecting span instance. The "
                f"selected {operation_label} operation union excludes explicit wait "
                "wrappers; it is wall-clock coverage, not CPU occupancy, pure "
                "transport cost, or removable critical-path time. "
                "The admission union uses architecture-specific operations and "
                "is not a direct subtraction of equivalent primitives. "
                "A negative per-request engine-owner queue wait means the "
                "receiver began before the queue-put span returned. "
                "Legacy traces without the scheduler-admission span report an "
                "input-queue endpoint and are not scheduler-latency evidence. "
                "Idle-gap counts exclude the leading and trailing service-window "
                "boundaries. CUDA API counts describe replay in this measured "
                "window, not whether graphs were captured at startup. "
                "Per-event totals are not additive when spans are nested or "
                "different threads overlap."
            ),
            "",
            "| Process | Category | Span | GPU scope | Count | Boundary-clipped | Stop-truncated | Total ms | Mean us | P50 us | P95 us | GPU overlap | Mean bytes |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["rows"]:
        mean_bytes = row["mean_payload_bytes"]
        lines.append(
            "| {process} | {category} | {name} | {scope} | {count} | "
            "{boundary_clipped} | "
            "{truncated} | "
            "{total:.3f} | "
            "{mean:.2f} | {p50:.2f} | {p95:.2f} | {overlap:.1f}% | "
            "{bytes} |".format(
                process=row["process"],
                category=row["category"],
                name=row["name"],
                scope=row["gpu_scope"],
                count=row["count"],
                boundary_clipped=row["boundary_clipped_count"],
                truncated=row["truncated_count"],
                total=row["total_us"] / 1000,
                mean=row["mean_us"],
                p50=row["p50_us"],
                p95=row["p95_us"],
                overlap=row["gpu_overlap_pct"],
                bytes=(f"{mean_bytes:.0f}" if mean_bytes is not None else ""),
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--require-dp2-topology", action="store_true")
    parser.add_argument("--require-ft2-topology", action="store_true")
    parser.add_argument("--steady-window-ms", type=float)
    parser.add_argument(
        "--steady-window-offset-ms",
        type=float,
        help="Place the steady window at this offset from service start.",
    )
    parser.add_argument("--allow-incomplete-admission", action="store_true")
    parser.add_argument("--full-profile-window", action="store_true")
    parser.add_argument(
        "--allow-steady-boundary-overlap",
        action="store_true",
        help=(
            "Keep the requested steady-window placement even when a complete "
            "span crosses a boundary. Pair with crop_perfetto.py "
            "--drop-partial-complete-events for a clean presentation crop."
        ),
    )
    parser.add_argument(
        "--steady-window-align",
        choices=("center", "end"),
        default="center",
    )
    args = parser.parse_args()

    result = analyze_trace(
        args.trace,
        require_dp2_topology=args.require_dp2_topology,
        require_ft2_topology=args.require_ft2_topology,
        allow_incomplete_admission=args.allow_incomplete_admission,
        use_full_profile_window=args.full_profile_window,
        steady_window_alignment=args.steady_window_align,
        avoid_steady_boundary_spans=not args.allow_steady_boundary_overlap,
        steady_window_offset_us=(
            args.steady_window_offset_ms * 1000
            if args.steady_window_offset_ms is not None
            else None
        ),
        steady_window_us=(
            args.steady_window_ms * 1000
            if args.steady_window_ms is not None
            else None
        ),
    )
    markdown = render_markdown(result)
    if args.output:
        args.output.write_text(markdown)
    else:
        print(markdown, end="")
    if args.json_output:
        args.json_output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
