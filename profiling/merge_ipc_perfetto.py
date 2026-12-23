#!/usr/bin/env python3
"""Merge vLLM manual spans and Torch traces into one Perfetto trace."""

from __future__ import annotations

import argparse
import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import ijson

_GPU_PID_BASE = 10_000_000
_CPU_CATEGORIES = {
    "cpu_op",
    "cuda_driver",
    "cuda_runtime",
    "python_function",
    "user_annotation",
}


def _open_binary(path: Path) -> BinaryIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def _open_text(path: Path, mode: str) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def _iter_trace_events(path: Path) -> Iterator[dict[str, Any]]:
    with _open_binary(path) as file:
        yield from ijson.items(file, "traceEvents.item", use_float=True)


def _read_base_time_ns(path: Path) -> int | None:
    with _open_binary(path) as file:
        for prefix, event, value in ijson.parse(file, use_float=True):
            if prefix == "baseTimeNanoseconds" and event == "number":
                return int(value)
            if prefix == "traceEvents" and event == "start_array":
                return None
    return None


def _discover_cpu_pid(path: Path) -> int:
    for event in _iter_trace_events(path):
        pid = event.get("pid")
        if isinstance(pid, int) and event.get("cat") in _CPU_CATEGORIES:
            return pid
    raise ValueError(f"{path}: unable to identify Torch CPU process id")


def _namespace_identifier(value: Any, source_index: int) -> str:
    return f"{source_index}:{value}"


class _TorchEventRewriter:
    def __init__(
        self,
        source_index: int,
        source_label: str,
        cpu_pid: int,
        manual_pids: set[int],
        timestamp_shift_us: float,
    ):
        self.source_index = source_index
        self.source_label = source_label
        self.cpu_pid = cpu_pid
        self.manual_pids = manual_pids
        self.timestamp_shift_us = timestamp_shift_us
        self._pid_map: dict[tuple[type, Any], int] = {}

    def _remap_pid(self, pid: Any) -> Any:
        if pid == self.cpu_pid:
            return pid
        key = (type(pid), pid)
        mapped = self._pid_map.get(key)
        if mapped is None:
            mapped = _GPU_PID_BASE + self.source_index * 1000 + len(self._pid_map)
            self._pid_map[key] = mapped
        return mapped

    def rewrite(self, event: dict[str, Any]) -> dict[str, Any] | None:
        event = dict(event)
        timestamp = event.get("ts")
        if isinstance(timestamp, int | float):
            event["ts"] = float(timestamp) + self.timestamp_shift_us
        original_pid = event.get("pid")
        event["pid"] = self._remap_pid(original_pid)

        if (
            original_pid == self.cpu_pid
            and self.cpu_pid in self.manual_pids
            and event.get("ph") == "M"
            and event.get("name")
            in ("process_name", "process_labels", "process_sort_index")
        ):
            return None

        if event.get("ph") == "M" and event.get("name") == "process_name":
            args = dict(event.get("args", {}))
            original_name = args.get("name", "track")
            track_name = (
                original_name if original_pid == self.cpu_pid else f"GPU {original_pid}"
            )
            args["name"] = f"{self.source_label}: {track_name}"
            event["args"] = args
        elif event.get("ph") == "M" and event.get("name") == "process_labels":
            args = dict(event.get("args", {}))
            original_label = args.get("labels", "")
            args["labels"] = f"{self.source_label} / {original_label}".strip(" /")
            event["args"] = args
        elif event.get("ph") == "M" and event.get("name") == "process_sort_index":
            args = dict(event.get("args", {}))
            args["sort_index"] = event["pid"]
            event["args"] = args

        for key in ("id", "bind_id", "flow_id"):
            if key in event:
                event[key] = _namespace_identifier(event[key], self.source_index)
        if isinstance(event.get("id2"), dict):
            event["id2"] = {
                key: _namespace_identifier(value, self.source_index)
                for key, value in event["id2"].items()
            }
        return event


def _load_manual_events(
    paths: Iterable[Path],
) -> tuple[list[dict[str, Any]], set[int], dict[int, tuple[int, int]]]:
    events: list[dict[str, Any]] = []
    pids: set[int] = set()
    clock_offsets: dict[int, tuple[int, int]] = {}
    for path in paths:
        with _open_text(path, "r") as file:
            data = json.load(file)
        other_data = data.get("otherData", {})
        trace_pid = other_data.get("pid")
        clock_sync = other_data.get("clock_sync")
        if isinstance(trace_pid, int) and isinstance(clock_sync, dict):
            monotonic_ns = clock_sync.get("monotonic_ns")
            realtime_ns = clock_sync.get("realtime_ns")
            uncertainty_ns = clock_sync.get("uncertainty_ns")
            if (
                not isinstance(monotonic_ns, int)
                or not isinstance(realtime_ns, int)
                or not isinstance(uncertainty_ns, int)
            ):
                raise ValueError(f"{path}: invalid manual clock_sync metadata")
            clock_offsets[trace_pid] = (
                realtime_ns - monotonic_ns,
                uncertainty_ns,
            )
        for event in data.get("traceEvents", []):
            events.append(event)
            pid = event.get("pid")
            if isinstance(pid, int):
                pids.add(pid)
    events.sort(key=lambda event: event.get("ts", 0))
    return events, pids, clock_offsets


def merge_traces(
    manual_paths: list[Path],
    torch_paths: list[Path],
    output: Path,
    metadata: dict[str, str] | None = None,
) -> tuple[int, int]:
    if not manual_paths:
        raise ValueError("no manual trace files found")
    if not torch_paths:
        raise ValueError("no Torch trace files found")

    manual_events, manual_pids, clock_offsets = _load_manual_events(manual_paths)
    manual_start_us = min(
        float(event["ts"])
        for event in manual_events
        if isinstance(event.get("ts"), int | float)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    event_count = 0

    output_file = (
        gzip.open(temporary, "wt", encoding="utf-8")
        if output.suffix == ".gz"
        else temporary.open("w", encoding="utf-8")
    )
    with output_file as file:
        file.write('{"traceEvents":[')
        first = True

        def write_event(event: dict[str, Any]) -> None:
            nonlocal first, event_count
            if not first:
                file.write(",")
            json.dump(event, file, separators=(",", ":"))
            first = False
            event_count += 1

        for event in manual_events:
            write_event(event)

        for source_index, path in enumerate(torch_paths, start=1):
            cpu_pid = _discover_cpu_pid(path)
            base_time_ns = _read_base_time_ns(path)
            timestamp_shift_us = 0.0
            uncertainty_ns = 0
            if base_time_ns is not None:
                clock_offset = clock_offsets.get(cpu_pid)
                if clock_offset is None:
                    raise ValueError(
                        f"{path}: Kineto baseTimeNanoseconds requires "
                        f"CLOCK_MONOTONIC sync metadata for Worker PID {cpu_pid}"
                    )
                epoch_minus_monotonic_ns, uncertainty_ns = clock_offset
                timestamp_shift_us = (base_time_ns - epoch_minus_monotonic_ns) / 1000.0
            source_label = path.name.split(".pt.trace", 1)[0]
            if ".async_llm." in source_label:
                source_label = "AsyncLLM process-wide"
            write_event(
                {
                    "name": "vllm_torch_source",
                    "ph": "M",
                    "pid": cpu_pid,
                    "tid": 0,
                    "ts": manual_start_us,
                    "args": {
                        "base_time_ns": base_time_ns,
                        "clock_sync_uncertainty_ns": uncertainty_ns,
                        "source_index": source_index,
                        "source_label": source_label,
                        "timestamp_shift_us": timestamp_shift_us,
                    },
                }
            )
            rewriter = _TorchEventRewriter(
                source_index=source_index,
                source_label=source_label,
                cpu_pid=cpu_pid,
                manual_pids=manual_pids,
                timestamp_shift_us=timestamp_shift_us,
            )
            for event in _iter_trace_events(path):
                rewritten = rewriter.rewrite(event)
                if rewritten is not None:
                    write_event(rewritten)

        file.write('],"displayTimeUnit":"ns","metadata":')
        json.dump(metadata or {}, file, separators=(",", ":"))
        file.write("}")

    temporary.replace(output)
    return event_count, len(manual_events)


def _parse_metadata(values: list[str]) -> dict[str, str]:
    metadata = {}
    for value in values:
        key, separator, item = value.partition("=")
        if not separator or not key or key in metadata:
            raise ValueError(f"invalid or duplicate metadata item: {value}")
        metadata[key] = item
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-dir", required=True, type=Path)
    parser.add_argument("--torch-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata", action="append", default=[])
    args = parser.parse_args()

    manual_paths = sorted(args.manual_dir.glob("ipc_trace.*.json*"))
    torch_paths = sorted(args.torch_dir.glob("*.pt.trace.json*"))
    event_count, manual_count = merge_traces(
        manual_paths,
        torch_paths,
        args.output,
        _parse_metadata(args.metadata),
    )
    print(
        f"merged {len(manual_paths)} manual and {len(torch_paths)} Torch traces: "
        f"{event_count:,} events ({manual_count:,} manual) -> {args.output}"
    )


if __name__ == "__main__":
    main()
