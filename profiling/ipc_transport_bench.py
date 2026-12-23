#!/usr/bin/env python
"""Measure synchronous cross-process ZMQ transport of EngineCoreOutputs.

This is a deliberately conservative upper bound for the stock output path:
each iteration encodes one realistic decode-step batch, sends it over an
``ipc://`` PAIR socket with ``copy=False``, waits for typed decode in another
process, and receives an acknowledgement. Production pipelines output sends
and receives asynchronously, so its critical-path transport cost can be lower.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path

import zmq

sys.path.insert(0, str(Path(__file__).parent))

from ipc_serialization_bench import make_batch
from vllm_ft_profiling.certify import certify_runtime


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percent)
    return ordered[index]


def receiver(endpoint: str, iterations: int) -> None:
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.serial_utils import MsgpackDecoder

    decoder = MsgpackDecoder(EngineCoreOutputs)
    context = zmq.Context()
    socket = context.socket(zmq.PAIR)
    socket.linger = 0
    socket.connect(endpoint)
    socket.send(b"READY")
    try:
        for _ in range(iterations):
            frames = socket.recv_multipart(copy=False)
            start_ns = time.perf_counter_ns()
            outputs = decoder.decode(frames)
            decode_ns = time.perf_counter_ns() - start_ns
            if not isinstance(outputs, EngineCoreOutputs):
                raise TypeError(type(outputs))
            socket.send(struct.pack("!Q", decode_ns))
            del outputs, frames
    finally:
        socket.close()
        context.term()


def receive_from_child(
    socket: zmq.Socket,
    process: mp.Process,
    phase: str,
    timeout_s: float,
) -> bytes:
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout must be finite and positive")
    deadline = time.monotonic() + timeout_s
    while True:
        remaining_ms = int((deadline - time.monotonic()) * 1000)
        if remaining_ms <= 0:
            raise TimeoutError(f"receiver timed out during {phase}")
        if socket.poll(min(remaining_ms, 100), zmq.POLLIN):
            return socket.recv()
        if process.exitcode is not None:
            raise RuntimeError(
                f"receiver exited with {process.exitcode} during {phase}"
            )


def run_case(
    batch_size: int,
    num_logprobs: int,
    size_threshold: int | None,
    warmup: int,
    iterations: int,
    timeout_s: float,
) -> None:
    from vllm.v1.serial_utils import MsgpackEncoder

    batch = make_batch(batch_size, num_logprobs)
    encoder = MsgpackEncoder(size_threshold=size_threshold)
    encode_buffer = bytearray()
    total_iterations = warmup + iterations

    with tempfile.TemporaryDirectory(prefix="vllm-ipc-bench-") as temp_dir:
        endpoint = f"ipc://{temp_dir}/transport.sock"
        context = zmq.Context()
        socket = context.socket(zmq.PAIR)
        socket.linger = 0
        socket.bind(endpoint)

        process = mp.get_context("spawn").Process(
            target=receiver,
            args=(endpoint, total_iterations),
        )
        process.start()
        encode_ms: list[float] = []
        send_return_ms: list[float] = []
        decode_ms: list[float] = []
        roundtrip_ms: list[float] = []
        frame_count = byte_count = 0
        try:
            if (
                receive_from_child(
                    socket, process, "readiness", timeout_s
                )
                != b"READY"
            ):
                raise RuntimeError("receiver failed readiness handshake")
            for iteration in range(total_iterations):
                start_ns = time.perf_counter_ns()
                frames = encoder.encode_into(batch, encode_buffer)
                encoded_ns = time.perf_counter_ns()
                socket.send_multipart(frames, copy=False)
                sent_ns = time.perf_counter_ns()
                ack = receive_from_child(
                    socket,
                    process,
                    f"iteration {iteration + 1}",
                    timeout_s,
                )
                receiver_decode_ns = struct.unpack("!Q", ack)[0]
                done_ns = time.perf_counter_ns()

                if iteration >= warmup:
                    encode_ms.append((encoded_ns - start_ns) / 1e6)
                    send_return_ms.append((sent_ns - encoded_ns) / 1e6)
                    decode_ms.append(receiver_decode_ns / 1e6)
                    roundtrip_ms.append((done_ns - start_ns) / 1e6)
                frame_count = len(frames)
                byte_count = sum(memoryview(frame).nbytes for frame in frames)
        finally:
            socket.close()
            context.term()
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
                process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"receiver exited with {process.exitcode}")

    residual_ms = [
        total - encode - decode
        for total, encode, decode in zip(roundtrip_ms, encode_ms, decode_ms)
    ]
    print(
        "RESULT "
        f"batch={batch_size} num_logprobs={num_logprobs} "
        f"threshold={encoder.size_threshold} frames={frame_count} "
        f"bytes={byte_count} "
        f"encode_mean_ms={statistics.mean(encode_ms):.4f} "
        f"send_return_mean_ms={statistics.mean(send_return_ms):.4f} "
        f"decode_mean_ms={statistics.mean(decode_ms):.4f} "
        f"transport_ack_residual_mean_ms={statistics.mean(residual_ms):.4f} "
        f"roundtrip_mean_ms={statistics.mean(roundtrip_ms):.4f} "
        f"roundtrip_p50_ms={percentile(roundtrip_ms, 0.50):.4f} "
        f"roundtrip_p95_ms={percentile(roundtrip_ms, 0.95):.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", default="8,32,128,256")
    parser.add_argument("--num-logprobs", type=int, default=0)
    parser.add_argument("--size-threshold", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    cert = certify_runtime()
    print(cert, flush=True)
    print(f"RUNTIME {cert.as_kv()}", flush=True)

    for batch_size in (
        int(value) for value in args.batch_sizes.split(",") if value
    ):
        run_case(
            batch_size,
            args.num_logprobs,
            args.size_threshold,
            args.warmup,
            args.iters,
            args.timeout,
        )


if __name__ == "__main__":
    main()
