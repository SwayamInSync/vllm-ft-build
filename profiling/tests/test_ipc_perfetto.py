import gzip
import hashlib
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from analyze_ipc_perfetto import (
    _idle_gap_summary,
    _scheduler_to_final_output_summary,
    _span_parallelism_summary,
    _steady_window_bounds,
    analyze_trace,
)
from analyze_stock_ft2_shard2 import (
    _trace_event_audit,
    _validate_full_presentation_trace,
    _validate_runtime_events_preserved,
)
from crop_perfetto import _crop_event
from merge_ipc_perfetto import merge_traces
from select_stock_ft2_bottleneck_window import (
    TraceIntervals,
    select_first_window,
)


def _load_ipc_trace(monkeypatch, tmp_path):
    control = tmp_path / "control"
    control.write_bytes(b"\0")
    trace_dir = tmp_path / "manual"
    monkeypatch.setenv("VLLM_IPC_TRACE_DIR", str(trace_dir))
    monkeypatch.setenv("VLLM_IPC_TRACE_CONTROL", str(control))
    import vllm.profiler.ipc_trace as ipc_trace

    ipc_trace = importlib.reload(ipc_trace)
    return ipc_trace, trace_dir


def test_idle_gap_summary_excludes_boundaries_and_ranks_macro_gaps():
    summary = _idle_gap_summary(
        [(0, 1_000), (30_000, 40_000), (100_000, 110_000)],
        0,
        120_000,
    )

    assert summary["internal_count"] == 2
    assert summary["over_25ms_count"] == 2
    assert summary["over_50ms_count"] == 1
    assert summary["largest_internal"][0] == {
        "start_offset_us": 40_000,
        "end_offset_us": 100_000,
        "duration_us": 60_000,
    }


def test_ipc_trace_records_concurrent_thread_buffers(monkeypatch, tmp_path):
    ipc_trace, trace_dir = _load_ipc_trace(monkeypatch, tmp_path)
    ipc_trace.start_trace()

    def record_spans():
        for index in range(20):
            with ipc_trace.trace_span("test span", "shm_ipc") as span:
                span.add_arg("payload_bytes", index)

    threads = [
        threading.Thread(target=record_spans, name=f"writer-{index}")
        for index in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    ipc_trace.stop_trace()
    ipc_trace.flush_trace()
    ipc_trace._get_tracer().shutdown()

    paths = list(trace_dir.glob("ipc_trace.*.json.gz"))
    assert len(paths) == 1
    with gzip.open(paths[0], "rt") as file:
        data = json.load(file)
    events = data["traceEvents"]
    clock_sync = data["otherData"]["clock_sync"]
    assert set(clock_sync) == {
        "monotonic_ns",
        "realtime_ns",
        "uncertainty_ns",
    }
    assert clock_sync["uncertainty_ns"] >= 0
    spans = [event for event in events if event.get("ph") == "X"]
    assert len(spans) == 80
    assert {event["args"]["payload_bytes"] for event in spans} == set(range(20))
    thread_names = {
        event["args"]["name"] for event in events if event.get("name") == "thread_name"
    }
    assert thread_names == {f"writer-{index}" for index in range(4)}


def test_ipc_trace_is_noop_without_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_IPC_TRACE_DIR", raising=False)
    monkeypatch.delenv("VLLM_IPC_TRACE_CONTROL", raising=False)
    sys.modules.pop("vllm.profiler.ipc_trace", None)
    import vllm.profiler.ipc_trace as ipc_trace

    with ipc_trace.trace_span("disabled", "shm_ipc") as span:
        assert not span
    assert not list(tmp_path.iterdir())


def test_ipc_trace_truncates_open_spans_at_stop(monkeypatch, tmp_path):
    ipc_trace, trace_dir = _load_ipc_trace(monkeypatch, tmp_path)
    ipc_trace.start_trace()
    span = ipc_trace.trace_span("blocking receive", "ipc_wait")
    span.__enter__()
    time.sleep(0.005)
    ipc_trace.stop_trace()
    time.sleep(0.030)
    span.__exit__(None, None, None)
    ipc_trace.flush_trace()
    ipc_trace._get_tracer().shutdown()

    path = next(trace_dir.glob("ipc_trace.*.json.gz"))
    with gzip.open(path, "rt") as file:
        events = json.load(file)["traceEvents"]
    event = next(event for event in events if event.get("ph") == "X")
    assert event["dur"] < 20_000
    assert event["args"]["truncated_at_trace_stop"] is True


def test_finish_timing_excludes_metadata_bookkeeping(monkeypatch, tmp_path):
    ipc_trace, trace_dir = _load_ipc_trace(monkeypatch, tmp_path)
    ipc_trace.start_trace()
    with ipc_trace.trace_span("timed operation", "shm_ipc") as span:
        time.sleep(0.005)
        span.finish_timing()
        time.sleep(0.030)
        span.add_arg("payload_bytes", 123)
    ipc_trace.stop_trace()
    ipc_trace.flush_trace()
    ipc_trace._get_tracer().shutdown()

    path = next(trace_dir.glob("ipc_trace.*.json.gz"))
    with gzip.open(path, "rt") as file:
        events = json.load(file)["traceEvents"]
    event = next(event for event in events if event.get("ph") == "X")
    assert event["dur"] < 20_000
    assert event["args"]["payload_bytes"] == 123


def test_ipc_wait_open_before_start_is_clipped_to_profile_window(monkeypatch, tmp_path):
    ipc_trace, trace_dir = _load_ipc_trace(monkeypatch, tmp_path)
    span = ipc_trace.trace_span("preexisting receive", "ipc_wait")
    span.__enter__()
    assert not span
    start_ns = time.monotonic_ns()
    ipc_trace.start_trace()
    assert span
    time.sleep(0.005)
    ipc_trace.stop_trace()
    span.__exit__(None, None, None)
    ipc_trace.flush_trace()
    ipc_trace._get_tracer().shutdown()

    path = next(trace_dir.glob("ipc_trace.*.json.gz"))
    with gzip.open(path, "rt") as file:
        events = json.load(file)["traceEvents"]
    event = next(event for event in events if event.get("ph") == "X")
    assert event["ts"] >= start_ns / 1000
    assert event["dur"] < 20_000
    assert event["args"]["truncated_at_trace_stop"] is True


def test_shared_control_flushes_all_processes(monkeypatch, tmp_path):
    ipc_trace, trace_dir = _load_ipc_trace(monkeypatch, tmp_path)
    monkeypatch.setenv("VLLM_IPC_TRACE_EXPECTED_PROCESSES", "3")
    code = """
import os
import time
from pathlib import Path
from vllm.profiler.ipc_trace import trace_span

span = trace_span("child blocking receive", "ipc_wait")
span.__enter__()
Path(os.environ["TRACE_READY"]).write_text("ready")
time.sleep(0.2)
span.__exit__(None, None, None)
"""
    processes = []
    ready_paths = []
    for index in range(2):
        ready = tmp_path / f"ready-{index}"
        env = os.environ.copy()
        env["TRACE_READY"] = str(ready)
        processes.append(
            subprocess.Popen(
                [sys.executable, "-c", code],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        )
        ready_paths.append(ready)

    deadline = time.monotonic() + 10
    while not all(path.exists() for path in ready_paths):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    start_ns = time.monotonic_ns()
    ipc_trace.start_trace()
    time.sleep(0.020)
    ipc_trace.stop_trace()
    for process in processes:
        assert process.wait(timeout=10) == 0
    ipc_trace._get_tracer().shutdown()

    paths = list(trace_dir.glob("ipc_trace.*.json.gz"))
    assert len(paths) == 2
    for path in paths:
        with gzip.open(path, "rt") as file:
            events = json.load(file)["traceEvents"]
        event = next(event for event in events if event.get("ph") == "X")
        assert event["ts"] >= start_ns / 1000
        assert event["args"]["truncated_at_trace_stop"] is True


def test_control_watcher_reads_state_under_condition(monkeypatch, tmp_path):
    ipc_trace, _ = _load_ipc_trace(monkeypatch, tmp_path)
    tracer = ipc_trace._get_tracer()
    assert tracer is not None
    state_read = threading.Event()
    release_read = threading.Event()
    setter_done = threading.Event()
    original_enabled = tracer.enabled

    def blocking_enabled():
        state_read.set()
        assert release_read.wait(timeout=2)
        return original_enabled()

    tracer.enabled = blocking_enabled
    assert state_read.wait(timeout=2)
    setter = threading.Thread(
        target=lambda: (tracer.set_enabled(False), setter_done.set())
    )
    setter.start()
    assert not setter_done.wait(timeout=0.02)
    release_read.set()
    setter.join(timeout=2)
    tracer.enabled = original_enabled
    assert setter_done.is_set()
    tracer.shutdown()


def _write_trace(path: Path, events, **top_level):
    opener = gzip.open if path.suffix == ".gz" else path.open
    payload = {**top_level, "traceEvents": events}
    if path.suffix == ".gz":
        with opener(path, "wt") as file:
            json.dump(payload, file)
    else:
        with opener("w") as file:
            json.dump(payload, file)


def test_full_presentation_trace_rejects_posthoc_modification(tmp_path):
    source = tmp_path / "full.json.gz"
    presentation = tmp_path / "presentation.json.gz"
    events = [
        {
            "name": "Frontend process outputs",
            "ph": "X",
            "ts": 10,
            "dur": 5,
            "args": {"request_ids": ["cmpl-request-0-deadbeef"]},
        }
    ]
    _write_trace(source, events, metadata={"mode": "stock"})
    presentation.write_bytes(source.read_bytes())

    request_ids, modified, trace_start_us = _trace_event_audit(presentation)
    result = _validate_full_presentation_trace(
        presentation,
        source,
        {"mode": "stock"},
        modified,
    )

    assert request_ids == {"cmpl-request-0"}
    assert trace_start_us == 10
    assert result["byte_identical_to_full_capture"] is True
    assert result["posthoc_modified_event_count"] == 0

    events[0]["args"]["cropped_to_steady_window"] = True
    _write_trace(source, events, metadata={"mode": "stock"})
    presentation.write_bytes(source.read_bytes())
    _, modified, _ = _trace_event_audit(presentation)
    with pytest.raises(ValueError, match="post-hoc modified"):
        _validate_full_presentation_trace(
            presentation,
            source,
            {"mode": "stock"},
            modified,
        )


def test_full_presentation_trace_rejects_crop_metadata(tmp_path):
    source = tmp_path / "full.json.gz"
    presentation = tmp_path / "presentation.json.gz"
    _write_trace(source, [], metadata={"mode": "stock"})
    presentation.write_bytes(source.read_bytes())

    with pytest.raises(ValueError, match="crop metadata"):
        _validate_full_presentation_trace(
            presentation,
            source,
            {"mode": "stock", "cropped_steady_window": "true"},
            0,
        )


def test_full_trace_preserves_runtime_events_unchanged(tmp_path):
    manual_dir = tmp_path / "manual"
    manual_dir.mkdir()
    events = [
        {
            "name": "runtime span",
            "ph": "X",
            "pid": 1,
            "tid": 2,
            "ts": 10,
            "dur": 5,
        }
    ]
    _write_trace(
        manual_dir / "ipc_trace.MainProcess.1.1.json.gz",
        events,
    )
    full_trace = tmp_path / "full.json.gz"
    _write_trace(full_trace, events)

    result = _validate_runtime_events_preserved(full_trace, manual_dir)

    assert result["source_file_count"] == 1
    assert result["event_count"] == 1
    assert result["events_preserved_unchanged"] is True

    changed = [dict(events[0], dur=6)]
    _write_trace(full_trace, changed)
    with pytest.raises(ValueError, match="differs from source"):
        _validate_runtime_events_preserved(full_trace, manual_dir)


def test_bottleneck_window_selector_uses_first_qualifying_window():
    stock = TraceIntervals(
        service_start_us=0,
        service_end_us=5_000_000,
        output=[(1_000_000, 5_000_000)] * 2,
        logprobs=[(1_000_000, 5_000_000)] * 2,
        engine_wait=[(1_000_000, 5_000_000)] * 3,
        gpu=[],
    )
    ft = TraceIntervals(
        service_start_us=0,
        service_end_us=5_000_000,
        output=[(1_000_000, 5_000_000)] * 5,
        logprobs=[(1_000_000, 5_000_000)] * 3,
        engine_wait=[],
        gpu=[(1_000_000, 5_000_000)],
    )

    result = select_first_window(
        stock,
        ft,
        window_us=1_000_000,
        step_us=250_000,
    )

    assert result["selected_offset_start_us"] == 500_000
    assert result["tested_window_count"] == 3


def test_merge_aligns_kineto_and_monotonic_clocks(tmp_path):
    manual = tmp_path / "ipc_trace.worker.201.1.json.gz"
    _write_trace(
        manual,
        [
            {
                "name": "Worker execute RPC",
                "cat": "worker",
                "ph": "X",
                "pid": 201,
                "tid": 201,
                "ts": 1000,
                "dur": 100,
            }
        ],
        otherData={
            "pid": 201,
            "clock_sync": {
                "monotonic_ns": 1_000_000,
                "realtime_ns": 11_000_000,
                "uncertainty_ns": 200,
            },
        },
    )
    torch_trace = tmp_path / "worker.pt.trace.json.gz"
    _write_trace(
        torch_trace,
        [
            {
                "name": "cpu",
                "cat": "cuda_runtime",
                "ph": "X",
                "pid": 201,
                "tid": 201,
                "ts": 4000,
                "dur": 10,
            },
            {
                "name": "kernel",
                "cat": "kernel",
                "ph": "X",
                "pid": 0,
                "tid": 7,
                "ts": 4020,
                "dur": 50,
            },
        ],
        baseTimeNanoseconds=7_000_000,
    )

    output = tmp_path / "aligned.json.gz"
    merge_traces([manual], [torch_trace], output)
    with gzip.open(output, "rt") as file:
        events = json.load(file)["traceEvents"]

    kernel = next(event for event in events if event.get("cat") == "kernel")
    source = next(event for event in events if event.get("name") == "vllm_torch_source")
    assert kernel["ts"] == 1020
    assert source["args"]["timestamp_shift_us"] == -3000
    assert source["args"]["clock_sync_uncertainty_ns"] == 200


def test_merge_remaps_gpu_processes_and_flow_ids(tmp_path):
    manual = tmp_path / "ipc_trace.api.100.1.json.gz"
    _write_trace(
        manual,
        [
            {
                "name": "API encode request (msgpack)",
                "cat": "api_core_ipc",
                "ph": "X",
                "pid": 100,
                "tid": 100,
                "ts": 1000,
                "dur": 100,
            }
        ],
    )
    torch_paths = []
    for index, cpu_pid in enumerate((201, 202)):
        path = tmp_path / f"worker{index}.pt.trace.json.gz"
        _write_trace(
            path,
            [
                {
                    "name": "cpu",
                    "cat": "cuda_runtime",
                    "ph": "X",
                    "pid": cpu_pid,
                    "tid": cpu_pid,
                    "ts": 1000,
                    "dur": 10,
                },
                {
                    "name": "kernel",
                    "cat": "kernel",
                    "ph": "X",
                    "pid": 0,
                    "tid": 7,
                    "ts": 1020,
                    "dur": 50,
                },
                {
                    "name": "ac2g",
                    "cat": "ac2g",
                    "ph": "f",
                    "pid": 0,
                    "tid": 7,
                    "ts": 1020,
                    "id": 1,
                },
            ],
        )
        torch_paths.append(path)

    output = tmp_path / "merged.json.gz"
    merge_traces([manual], torch_paths, output, {"workload": "test"})
    with gzip.open(output, "rt") as file:
        data = json.load(file)

    kernels = [event for event in data["traceEvents"] if event.get("cat") == "kernel"]
    flows = [event for event in data["traceEvents"] if event.get("cat") == "ac2g"]
    assert len({event["pid"] for event in kernels}) == 2
    assert len({event["id"] for event in flows}) == 2
    assert data["metadata"]["workload"] == "test"

    analysis = analyze_trace(output)
    assert analysis["window_us"] == 100
    assert analysis["gpu_active_us"] == 50
    assert analysis["gpu_active_pct"] == 50


def test_analyzer_validates_one_process_two_gpu_ft_trace(tmp_path):
    manual = tmp_path / "ipc_trace.MainProcess.401.1.json.gz"
    _write_trace(
        manual,
        [
            {
                "name": "process_name",
                "ph": "M",
                "pid": 401,
                "tid": 0,
                "ts": 1000,
                "args": {"name": "MainProcess"},
            },
            {
                "name": "FT API submit request (reference)",
                "cat": "ft_handoff",
                "ph": "X",
                "pid": 401,
                "tid": 401,
                "ts": 1000,
                "dur": 10,
                "args": {"request_id": "r0"},
            },
            {
                "name": "FT API submit request (reference)",
                "cat": "ft_handoff",
                "ph": "X",
                "pid": 401,
                "tid": 401,
                "ts": 1000,
                "dur": 10,
                "args": {"request_id": "r1"},
            },
            {
                "name": "FT enqueue request reference",
                "cat": "ft_handoff",
                "ph": "X",
                "pid": 401,
                "tid": 401,
                "ts": 1006,
                "dur": 2,
                "args": {"engine_index": 0, "request_id": "r0"},
            },
            {
                "name": "FT enqueue request reference",
                "cat": "ft_handoff",
                "ph": "X",
                "pid": 401,
                "tid": 401,
                "ts": 1007,
                "dur": 3,
                "args": {"engine_index": 1, "request_id": "r1"},
            },
            {
                "name": "Core preprocess request",
                "cat": "core_schedule",
                "ph": "X",
                "pid": 401,
                "tid": 402,
                "ts": 1015,
                "dur": 2,
                "args": {"request_id": "r0"},
            },
            {
                "name": "Core preprocess request",
                "cat": "core_schedule",
                "ph": "X",
                "pid": 401,
                "tid": 403,
                "ts": 1017,
                "dur": 2,
                "args": {"request_id": "r1"},
            },
            {
                "name": "Core admit request to scheduler",
                "cat": "core_schedule",
                "ph": "X",
                "pid": 401,
                "tid": 402,
                "ts": 1020,
                "dur": 5,
                "args": {"engine_index": 0, "request_id": "r0"},
            },
            {
                "name": "Core admit request to scheduler",
                "cat": "core_schedule",
                "ph": "X",
                "pid": 401,
                "tid": 403,
                "ts": 1025,
                "dur": 5,
                "args": {"engine_index": 1, "request_id": "r1"},
            },
            {
                "name": "Frontend process outputs",
                "cat": "frontend",
                "ph": "X",
                "pid": 401,
                "tid": 401,
                "ts": 1090,
                "dur": 10,
                "args": {
                    "output_count": 2,
                    "request_ids": ["r0", "r1"],
                    "finished_request_ids": ["r0", "r1"],
                    "output_token_counts": [1, 1],
                },
            },
            {
                "name": "Frontend process logprobs",
                "cat": "frontend_stage",
                "ph": "X",
                "pid": 401,
                "tid": 401,
                "ts": 1091,
                "dur": 4,
            },
        ],
        otherData={
            "pid": 401,
            "clock_sync": {
                "monotonic_ns": 1_000_000,
                "realtime_ns": 8_000_000,
                "uncertainty_ns": 200,
            },
        },
    )
    torch_trace = tmp_path / "process-wide.pt.trace.json.gz"
    _write_trace(
        torch_trace,
        [
            {
                "name": "cudaGraphLaunch",
                "cat": "cuda_runtime",
                "ph": "X",
                "pid": 401,
                "tid": 401,
                "ts": 1000,
                "dur": 1,
            },
            {
                "name": "cudaLaunchKernel",
                "cat": "cuda_runtime",
                "ph": "X",
                "pid": 401,
                "tid": 402,
                "ts": 1030,
                "dur": 1,
            },
            {
                "name": "gpu0 kernel",
                "cat": "kernel",
                "ph": "X",
                "pid": 0,
                "tid": 7,
                "ts": 1030,
                "dur": 40,
                "args": {"device": 0, "context": 1, "stream": 7},
            },
            {
                "name": "gpu1 kernel",
                "cat": "kernel",
                "ph": "X",
                "pid": 1,
                "tid": 8,
                "ts": 1040,
                "dur": 40,
                "args": {"device": 1, "context": 2, "stream": 11},
            },
        ],
        baseTimeNanoseconds=7_000_000,
    )

    output = tmp_path / "ft-two-gpu.json.gz"
    merge_traces(
        [manual],
        [torch_trace],
        output,
        metadata={"output_len": "1"},
    )
    analysis = analyze_trace(
        output,
        require_ft2_topology=True,
        steady_window_us=100,
    )

    assert analysis["window_us"] == 100
    assert analysis["gpu_active_us"] == 50
    assert len(analysis["gpu_tracks"]) == 2
    assert analysis["dual_gpu_active_us"] == 30
    assert analysis["exactly_one_gpu_active_us"] == 20
    assert analysis["gpu_idle_gaps"]["internal_count"] == 0
    assert analysis["cuda_launch_counts"]["cudaGraphLaunch"] == 1
    assert analysis["cuda_launch_counts"]["cudaLaunchKernel"] == 1
    assert analysis["gpu_activity_counts"]["kernel"] == 2
    assert analysis["output_bundles"]["total_outputs"] == 2
    assert analysis["output_bundles"]["mean_outputs"] == 2
    assert analysis["selected_operation_label"] == "reference-handoff"
    assert analysis["selected_operation_us"] == 20
    assert analysis["selected_operation_all_gpu_idle_us"] == 20
    assert analysis["admission_operation_us"] == 20
    assert analysis["admission_operation_all_gpu_idle_us"] == 20
    assert analysis["admission_latency"]["total"]["count"] == 2
    assert analysis["admission_latency"]["total"]["p50_us"] == 27.5
    assert analysis["admission_latency"]["endpoint_kind"] == "scheduler-admission"
    assert analysis["admission_latency"]["to_owner_queue"]["p50_us"] == 9
    assert analysis["admission_latency"]["owner_queue_wait"]["p50_us"] == 7
    assert analysis["admission_latency"]["scheduler_processing"]["p50_us"] == 11.5
    steady = analysis["steady_state"]
    completion = steady["scheduler_to_final_output"]
    logprob_stage = steady["frontend_output_stages"]["Frontend process logprobs"]
    assert logprob_stage["span_count"] == 1
    assert logprob_stage["summed_span_us"] == 4
    assert completion["complete_pair_count"] == 2
    assert completion["selected_completion_count"] == 2
    assert completion["latency"]["p50_us"] == 72.5
    assert completion["output_token_count"] == 2
    assert completion["unexpected_output_token_count"] == 0
    assert completion["truncated_admission_count"] == 0
    assert completion["scheduler_inflight"]["peak"] == 2
    assert len(steady["gpu_streams"]) == 2
    sensitivity = analysis["clock_alignment_sensitivity"]
    assert sensitivity["combinations"] == 3
    assert sensitivity["max_source_uncertainty_us"] == 0.2
    assert round(sensitivity["admission_all_gpu_idle_us_min"], 6) == 19.8
    assert sensitivity["admission_all_gpu_idle_us_max"] == 20
    assert "ipc_operation_us" not in analysis
    add_row = next(
        row
        for row in analysis["rows"]
        if row["name"] == "Core admit request to scheduler"
    )
    assert add_row["gpu_scope"] == "process-local"


def test_scheduler_to_final_output_reports_incomplete_boundaries():
    events = [
        {
            "name": "Core admit request to scheduler",
            "ts": 10,
            "dur": 2,
            "args": {"request_id": "before"},
        },
        {
            "name": "Core admit request to scheduler",
            "ts": 20,
            "dur": 2,
            "args": {"request_id": "inside"},
        },
        {
            "name": "Core admit request to scheduler",
            "ts": 95,
            "dur": 2,
            "args": {"request_id": "after"},
        },
        {
            "name": "Frontend process outputs",
            "ts": 60,
            "dur": 2,
            "args": {
                "request_ids": ["before", "inside"],
                "finished_request_ids": ["before", "inside"],
                "output_token_counts": [1, 1],
            },
        },
        {
            "name": "Frontend process outputs",
            "ts": 110,
            "dur": 2,
            "args": {
                "request_ids": ["after"],
                "finished_request_ids": ["after"],
                "output_token_counts": [1],
            },
        },
    ]

    summary = _scheduler_to_final_output_summary(events, 50, 100, 1)

    assert summary["complete_pair_count"] == 3
    assert summary["selected_completion_count"] == 2
    assert summary["latency"]["p50_us"] == 45
    assert summary["scheduler_inflight"]["peak"] == 2
    assert summary["scheduler_inflight"]["p50"] == 0


def test_scheduler_to_final_output_accumulates_streamed_token_deltas():
    events = [
        {
            "name": "Core admit request to scheduler",
            "ts": 10,
            "dur": 1,
            "args": {"request_id": "streamed"},
        },
        {
            "name": "Frontend process outputs",
            "ts": 20,
            "dur": 1,
            "args": {
                "request_ids": ["streamed"],
                "finished_request_ids": [],
                "output_token_counts": [2],
            },
        },
        {
            "name": "Frontend process outputs",
            "ts": 30,
            "dur": 1,
            "args": {
                "request_ids": ["streamed"],
                "finished_request_ids": [],
                "output_token_counts": [2],
            },
        },
        {
            "name": "Frontend process outputs",
            "ts": 40,
            "dur": 1,
            "args": {
                "request_ids": ["streamed"],
                "finished_request_ids": ["streamed"],
                "output_token_counts": [1],
            },
        },
    ]

    summary = _scheduler_to_final_output_summary(events, 0, 100, 5)

    assert summary["complete_pair_count"] == 1
    assert summary["output_token_count"] == 5
    assert summary["missing_output_token_count"] == 0
    assert summary["unexpected_output_token_count"] == 0


def test_scheduler_to_final_output_canonicalizes_vllm_request_ids():
    events = []
    internal_ids = (
        "cmpl-short-100001-0-0-deadbeef",
        "cmpl-short-100001-1-0-0123abcd",
    )
    for index, request_id in enumerate(internal_ids):
        events.extend(
            [
                {
                    "name": "Core admit request to scheduler",
                    "ts": 10 + index,
                    "dur": 1,
                    "args": {"request_id": request_id},
                },
                {
                    "name": "Frontend process outputs",
                    "ts": 20 + index,
                    "dur": 1,
                    "args": {
                        "request_ids": [request_id],
                        "finished_request_ids": [request_id],
                        "output_token_counts": [1],
                    },
                },
            ]
        )

    summary = _scheduler_to_final_output_summary(events, 0, 100, 1)
    external_ids = (
        "cmpl-short-100001-0-0",
        "cmpl-short-100001-1-0",
    )
    expected_hash = hashlib.sha256("\n".join(external_ids).encode()).hexdigest()

    assert summary["external_request_id_set_sha256"] == expected_hash
    assert summary["external_request_id_count"] == 2
    assert summary["duplicate_external_request_id_count"] == 0
    assert summary["randomized_request_id_count"] == 2


def test_steady_window_boundaries_do_not_crop_admission_spans():
    start, end = _steady_window_bounds(
        [
            {
                "name": "API enqueue request (ZMQ)",
                "ts": 145,
                "dur": 10,
            }
        ],
        service_start=0,
        service_end=200,
        duration=100,
    )

    assert end in (145, 155)
    assert end - start == 100


def test_steady_window_can_align_to_profile_end():
    start, end = _steady_window_bounds(
        [],
        service_start=0,
        service_end=200,
        duration=100,
        alignment="end",
    )

    assert (start, end) == (100, 200)


def test_steady_window_can_allow_boundary_overlap():
    start, end = _steady_window_bounds(
        [
            {
                "name": "Frontend process outputs",
                "ts": 0,
                "dur": 200,
            }
        ],
        service_start=0,
        service_end=200,
        duration=100,
        avoid_boundary_spans=False,
    )

    assert (start, end) == (50, 150)


def test_steady_window_can_use_service_relative_offset():
    start, end = _steady_window_bounds(
        [],
        service_start=100,
        service_end=500,
        duration=100,
        offset=200,
    )

    assert (start, end) == (300, 400)


def test_crop_can_drop_partial_complete_events():
    event = {
        "name": "Frontend process outputs",
        "ph": "X",
        "ts": 40,
        "dur": 20,
    }

    assert _crop_event(event, 50, 100, True) is None
    assert _crop_event(event, 50, 100, False) == {
        **event,
        "ts": 50.0,
        "dur": 10.0,
        "args": {"cropped_to_steady_window": True},
    }


def test_crop_can_preserve_named_partial_complete_event():
    event = {
        "name": "Core await decoded request",
        "ph": "X",
        "ts": 40,
        "dur": 100,
    }

    assert _crop_event(
        event,
        50,
        100,
        True,
        frozenset({"Core await decoded request"}),
    ) == {
        **event,
        "ts": 50.0,
        "dur": 50.0,
        "args": {"cropped_to_steady_window": True},
    }


def test_span_parallelism_summary_reports_output_lane_overlap():
    events = [
        {
            "name": "Frontend process outputs",
            "pid": 10,
            "tid": 11,
            "ts": 10,
            "dur": 50,
            "args": {"output_count": 4},
        },
        {
            "name": "Frontend process outputs",
            "pid": 10,
            "tid": 12,
            "ts": 30,
            "dur": 50,
            "args": {"output_count": 6},
        },
    ]

    summary = _span_parallelism_summary(
        events,
        "Frontend process outputs",
        0,
        100,
        {10: "MainProcess"},
        {(10, 11): "shard-0", (10, 12): "shard-1"},
    )

    assert summary["thread_count"] == 2
    assert summary["span_count"] == 2
    assert summary["output_count"] == 10
    assert summary["summed_lane_occupancy_pct"] == 100
    assert summary["active_wall_pct"] == 70
    assert summary["mean_parallelism_when_active"] == 10 / 7
    assert summary["max_parallelism"] == 2
    assert [row["thread"] for row in summary["per_thread"]] == [
        "shard-0",
        "shard-1",
    ]


def test_analyzer_crops_idle_profile_time_to_request_service(tmp_path):
    manual = tmp_path / "ipc_trace.api.100.1.json.gz"
    _write_trace(
        manual,
        [
            {
                "name": "idle wait",
                "cat": "ipc_wait",
                "ph": "X",
                "pid": 100,
                "tid": 100,
                "ts": 0,
                "dur": 1000,
            },
            {
                "name": "API encode request (msgpack)",
                "cat": "api_core_ipc",
                "ph": "X",
                "pid": 100,
                "tid": 100,
                "ts": 100,
                "dur": 10,
            },
            {
                "name": "Frontend process outputs",
                "cat": "frontend",
                "ph": "X",
                "pid": 100,
                "tid": 100,
                "ts": 190,
                "dur": 10,
            },
        ],
    )
    torch_trace = tmp_path / "worker.pt.trace.json.gz"
    _write_trace(
        torch_trace,
        [
            {
                "name": "cpu",
                "cat": "cuda_runtime",
                "ph": "X",
                "pid": 201,
                "tid": 201,
                "ts": 100,
                "dur": 1,
            },
            {
                "name": "kernel",
                "cat": "kernel",
                "ph": "X",
                "pid": 0,
                "tid": 7,
                "ts": 120,
                "dur": 60,
            },
        ],
    )

    output = tmp_path / "cropped.json.gz"
    merge_traces([manual], [torch_trace], output)
    analysis = analyze_trace(output)

    assert analysis["profile_window_us"] == 1000
    assert analysis["window_kind"] == "request-service"
    assert analysis["window_us"] == 100
    assert analysis["gpu_active_us"] == 60
    assert analysis["ipc_operation_us"] == 10
    assert analysis["ipc_operation_both_gpu_idle_us"] == 10
    wait_row = next(row for row in analysis["rows"] if row["name"] == "idle wait")
    assert wait_row["total_us"] == 100
    assert wait_row["boundary_clipped_count"] == 1


def test_analyzer_uses_rank_local_gpu_overlap_for_core_spans(tmp_path):
    manual = tmp_path / "ipc_trace.core.301.1.json.gz"
    _write_trace(
        manual,
        [
            {
                "name": "process_name",
                "ph": "M",
                "pid": 301,
                "tid": 0,
                "ts": 1050,
                "args": {"name": "EngineCore_DP0"},
            },
            {
                "name": "process_name",
                "ph": "M",
                "pid": 302,
                "tid": 0,
                "ts": 1050,
                "args": {"name": "EngineCore_DP1"},
            },
            {
                "name": "process_name",
                "ph": "M",
                "pid": 201,
                "tid": 0,
                "ts": 1050,
                "args": {"name": "VllmWorker-0"},
            },
            {
                "name": "process_name",
                "ph": "M",
                "pid": 202,
                "tid": 0,
                "ts": 1050,
                "args": {"name": "VllmWorker-0"},
            },
            {
                "name": "vllm_process_info",
                "ph": "M",
                "pid": 201,
                "tid": 0,
                "ts": 1050,
                "args": {
                    "process_name": "VllmWorker-0",
                    "parent_pid": 301,
                },
            },
            {
                "name": "vllm_process_info",
                "ph": "M",
                "pid": 202,
                "tid": 0,
                "ts": 1050,
                "args": {
                    "process_name": "VllmWorker-0",
                    "parent_pid": 302,
                },
            },
            {
                "name": "Core enqueue Worker RPC",
                "cat": "core_worker_ipc",
                "ph": "X",
                "pid": 301,
                "tid": 301,
                "ts": 1050,
                "dur": 40,
            },
            {
                "name": "API encode request (msgpack)",
                "cat": "api_core_ipc",
                "ph": "X",
                "pid": 303,
                "tid": 303,
                "ts": 1040,
                "dur": 1,
                "args": {"request_id": "r0"},
            },
            {
                "name": "API enqueue request (ZMQ)",
                "cat": "api_core_ipc",
                "ph": "X",
                "pid": 303,
                "tid": 303,
                "ts": 1042,
                "dur": 3,
                "args": {"request_id": "r0"},
            },
            {
                "name": "Core decode request (msgpack)",
                "cat": "api_core_ipc",
                "ph": "X",
                "pid": 301,
                "tid": 301,
                "ts": 1080,
                "dur": 1,
                "args": {"request_id": "r0"},
            },
            {
                "name": "Core enqueue decoded request",
                "cat": "api_core_ipc",
                "ph": "X",
                "pid": 301,
                "tid": 301,
                "ts": 1090,
                "dur": 1,
                "args": {"request_id": "r0"},
            },
            {
                "name": "Core admit request to scheduler",
                "cat": "core_schedule",
                "ph": "X",
                "pid": 301,
                "tid": 301,
                "ts": 1092,
                "dur": 2,
                "args": {"request_id": "r0"},
            },
            {
                "name": "Frontend process outputs",
                "cat": "frontend",
                "ph": "X",
                "pid": 303,
                "tid": 303,
                "ts": 1099,
                "dur": 1,
            },
        ],
        otherData={
            "pid": 201,
            "clock_sync": {
                "monotonic_ns": 1_000_000,
                "realtime_ns": 8_000_000,
                "uncertainty_ns": 200,
            },
        },
    )
    worker_two_clock = tmp_path / "ipc_trace.worker.202.1.json.gz"
    _write_trace(
        worker_two_clock,
        [],
        otherData={
            "pid": 202,
            "clock_sync": {
                "monotonic_ns": 1_000_000,
                "realtime_ns": 8_000_000,
                "uncertainty_ns": 200,
            },
        },
    )
    torch_paths = []
    for index, (cpu_pid, kernel) in enumerate(((201, (1040, 5)), (202, (1040, 60)))):
        path = tmp_path / f"rank{index}.pt.trace.json.gz"
        events = [
            {
                "name": "cpu",
                "cat": "cuda_runtime",
                "ph": "X",
                "pid": cpu_pid,
                "tid": cpu_pid,
                "ts": 1000,
                "dur": 1,
            }
        ]
        if kernel is not None:
            start, duration = kernel
            events.append(
                {
                    "name": "kernel",
                    "cat": "kernel",
                    "ph": "X",
                    "pid": 0,
                    "tid": 7,
                    "ts": start,
                    "dur": duration,
                }
            )
        _write_trace(
            path,
            events,
            baseTimeNanoseconds=7_000_000,
        )
        torch_paths.append(path)

    output = tmp_path / "rank-local.json.gz"
    merge_traces([manual, worker_two_clock], torch_paths, output)
    analysis = analyze_trace(output, require_dp2_topology=True)
    core_row = next(
        row for row in analysis["rows"] if row["name"] == "Core enqueue Worker RPC"
    )
    assert analysis["gpu_active_pct"] == 100
    assert core_row["gpu_scope"] == "rank-local"
    assert core_row["gpu_overlap_pct"] == 0
    admission = analysis["admission_latency"]
    assert admission["endpoint_kind"] == "scheduler-admission"
    assert admission["total"]["p50_us"] == 54
    assert admission["to_owner_queue"]["p50_us"] == 51
    assert admission["owner_queue_wait"]["p50_us"] == 1
    assert admission["scheduler_processing"]["p50_us"] == 2
