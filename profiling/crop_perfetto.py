#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import ijson


def _open_binary(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def _read_top_level(path: Path, prefix: str, default: Any) -> Any:
    with _open_binary(path) as file:
        return next(ijson.items(file, prefix, use_float=True), default)


def _crop_event(
    event: dict[str, Any],
    window_start_us: float,
    window_end_us: float,
    drop_partial_complete_events: bool = False,
    clip_partial_complete_event_names: frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    event = dict(event)
    if event.get("ph") == "M":
        event["ts"] = window_start_us
        return event
    timestamp = event.get("ts")
    if not isinstance(timestamp, int | float):
        return event
    if event.get("ph") == "X" and isinstance(
        duration := event.get("dur"), int | float
    ):
        event_end = float(timestamp) + float(duration)
        if event_end <= window_start_us or timestamp >= window_end_us:
            return None
        if drop_partial_complete_events and (
            timestamp < window_start_us or event_end > window_end_us
        ) and event.get("name") not in clip_partial_complete_event_names:
            return None
        clipped_start = max(float(timestamp), window_start_us)
        clipped_end = min(event_end, window_end_us)
        event["ts"] = clipped_start
        event["dur"] = clipped_end - clipped_start
        if clipped_start != timestamp or clipped_end != event_end:
            event["args"] = dict(event.get("args", {}))
            event["args"]["cropped_to_steady_window"] = True
        return event
    if window_start_us <= timestamp < window_end_us:
        return event
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window-start-us", required=True, type=float)
    parser.add_argument("--window-end-us", required=True, type=float)
    parser.add_argument(
        "--drop-partial-complete-events",
        action="store_true",
        help=(
            "Omit complete events that cross either crop boundary instead of "
            "truncating them."
        ),
    )
    parser.add_argument(
        "--clip-partial-complete-event",
        action="append",
        default=[],
        help=(
            "When dropping partial complete events, retain and clip this "
            "specific span name. May be repeated."
        ),
    )
    args = parser.parse_args()

    if args.window_end_us <= args.window_start_us:
        raise ValueError("crop window must have positive duration")
    metadata = _read_top_level(args.trace, "metadata", {})
    display_time_unit = _read_top_level(
        args.trace,
        "displayTimeUnit",
        "ns",
    )
    metadata = dict(metadata)
    metadata.update(
        {
            "cropped_steady_window": "true",
            "window_start_us": str(args.window_start_us),
            "window_end_us": str(args.window_end_us),
            "window_duration_us": str(
                args.window_end_us - args.window_start_us
            ),
            "partial_complete_event_policy": (
                "drop"
                if args.drop_partial_complete_events
                else "clip"
            ),
        }
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    count = 0
    dropped_partial_complete_events = 0
    clipped_partial_complete_event_names = frozenset(
        args.clip_partial_complete_event
    )
    with gzip.open(temporary, "wt", encoding="utf-8") as output:
        output.write('{"traceEvents":[')
        first = True
        with _open_binary(args.trace) as source:
            for event in ijson.items(
                source,
                "traceEvents.item",
                use_float=True,
            ):
                cropped = _crop_event(
                    event,
                    args.window_start_us,
                    args.window_end_us,
                    args.drop_partial_complete_events,
                    clipped_partial_complete_event_names,
                )
                if cropped is None:
                    timestamp = event.get("ts")
                    duration = event.get("dur")
                    if (
                        args.drop_partial_complete_events
                        and event.get("ph") == "X"
                        and isinstance(timestamp, int | float)
                        and isinstance(duration, int | float)
                        and float(timestamp) + float(duration)
                        > args.window_start_us
                        and float(timestamp) < args.window_end_us
                        and event.get("name")
                        not in clipped_partial_complete_event_names
                    ):
                        dropped_partial_complete_events += 1
                    continue
                if not first:
                    output.write(",")
                json.dump(cropped, output, separators=(",", ":"))
                first = False
                count += 1
        output.write('],"displayTimeUnit":')
        json.dump(display_time_unit, output)
        output.write(',"metadata":')
        metadata["dropped_partial_complete_events"] = str(
            dropped_partial_complete_events
        )
        metadata["clipped_partial_complete_event_names"] = ",".join(
            sorted(clipped_partial_complete_event_names)
        )
        json.dump(metadata, output, separators=(",", ":"))
        output.write("}")
    temporary.replace(args.output)
    print(
        f"cropped {count:,} events over "
        f"{(args.window_end_us - args.window_start_us) / 1_000_000:.3f}s "
        f"to {args.output}; dropped "
        f"{dropped_partial_complete_events:,} boundary-crossing complete events"
    )


if __name__ == "__main__":
    main()
