#!/usr/bin/env python
"""Measure vLLM's EngineCoreOutputs msgpack codec cost per decode step.

In vLLM V1's multi-process mode, every engine step ships an ``EngineCoreOutputs``
batch from the EngineCore process to the frontend process via ZMQ. Production
uses ``MsgpackEncoder.encode_into`` with a reusable top-level bytearray and
``MsgpackDecoder.decode`` over the received multipart frames. NumPy arrays at
or above ``VLLM_MSGPACK_ZERO_COPY_THRESHOLD`` become auxiliary frames.

This microbenchmark builds the same compact NumPy-backed logprob structures
used by the scheduler and times only encode and typed decode. It intentionally
does not claim to measure ZMQ, scheduling, tracker lifetime, or contention.
"""

from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from vllm_ft_profiling.certify import certify_runtime


def make_batch(batch_size, num_logprobs, vocab=49152, seed=0):
    import numpy as np

    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
    from vllm.v1.outputs import LogprobsLists

    rng = np.random.default_rng(seed)
    outs = []
    for i in range(batch_size):
        lp = None
        if num_logprobs > 0:
            # The sampled token is present in addition to the requested top-k.
            width = num_logprobs + 1
            lp = LogprobsLists(
                logprob_token_ids=rng.integers(
                    0, vocab, size=(1, width), dtype=np.int32
                ),
                logprobs=rng.random((1, width), dtype=np.float32),
                sampled_token_ranks=rng.integers(
                    0, width, size=(1,), dtype=np.int32
                ),
            )
        outs.append(
            EngineCoreOutput(
                request_id=f"req-{i:06d}",
                new_token_ids=[int(rng.integers(0, vocab))],
                new_logprobs=lp,
            )
        )
    return EngineCoreOutputs(engine_index=0, outputs=outs, timestamp=time.time())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-sizes", default="8,32,128,256")
    p.add_argument("--num-logprobs", type=int, default=0,
                   help="Sample logprobs per token (0 = none).")
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument(
        "--size-threshold",
        type=int,
        default=None,
        help="Override VLLM_MSGPACK_ZERO_COPY_THRESHOLD.",
    )
    args = p.parse_args()

    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    cert = certify_runtime()
    print(cert, flush=True)
    print(f"RUNTIME {cert.as_kv()}", flush=True)

    enc = MsgpackEncoder(size_threshold=args.size_threshold)
    dec = MsgpackDecoder(EngineCoreOutputs)

    for bs in [int(x) for x in args.batch_sizes.split(",") if x]:
        batch = make_batch(bs, args.num_logprobs)
        # Warm up.
        encode_buffer = bytearray()
        for _ in range(50):
            dec.decode(enc.encode_into(batch, encode_buffer))

        t0 = time.perf_counter()
        for _ in range(args.iters):
            enc.encode_into(batch, encode_buffer)
        enc_s = (time.perf_counter() - t0) / args.iters

        frames = enc.encode_into(batch, encode_buffer)
        t0 = time.perf_counter()
        for _ in range(args.iters):
            dec.decode(frames)
        dec_s = (time.perf_counter() - t0) / args.iters

        t0 = time.perf_counter()
        for _ in range(args.iters):
            tuple(bytes(frame) for frame in frames)
        frame_copy_s = (time.perf_counter() - t0) / args.iters

        nbytes = sum(memoryview(frame).nbytes for frame in frames)
        roundtrip_ms = (enc_s + dec_s) * 1e3
        print(
            f"RESULT batch={bs} num_logprobs={args.num_logprobs} "
            f"threshold={enc.size_threshold} frames={len(frames)} bytes={nbytes} "
            f"encode_ms={enc_s*1e3:.4f} decode_ms={dec_s*1e3:.4f} "
            f"codec_ms_per_step={roundtrip_ms:.4f} "
            f"materialize_frames_ms={frame_copy_s*1e3:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
