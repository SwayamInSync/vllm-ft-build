#!/usr/bin/env python
"""Measure the IPC serialization tax that multi-process vLLM pays per step.

In vLLM V1's multi-process mode, every engine step ships an ``EngineCoreOutputs``
batch from the EngineCore process to the frontend process via ZMQ, which
requires ``MsgpackEncoder.encode`` on the engine side and ``MsgpackDecoder.decode``
on the frontend side (vllm/v1/engine/core_client.py:979, serial_utils.py). The
in-process (free-threaded) path (``InprocClient``, core_client.py:288) passes the
SAME object by reference -- zero encode, zero decode, zero transport.

This microbench builds a realistic decode-step batch (B requests, 1 new token
each, optional sample logprobs) and times encode + decode. That time is pure
overhead multi-processing pays and in-process free-threading eliminates -- the
first component of "FT frontend beats multi-process".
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
            lp = LogprobsLists(
                logprob_token_ids=rng.integers(
                    0, vocab, size=(1, num_logprobs)
                ).tolist(),
                logprobs=rng.random((1, num_logprobs)).astype("float32").tolist(),
                sampled_token_ranks=rng.integers(0, num_logprobs or 1, size=(1,)).tolist(),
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
    args = p.parse_args()

    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    cert = certify_runtime()
    print(cert, flush=True)
    print(f"RUNTIME {cert.as_kv()}", flush=True)

    enc = MsgpackEncoder()
    dec = MsgpackDecoder(EngineCoreOutputs)

    for bs in [int(x) for x in args.batch_sizes.split(",") if x]:
        batch = make_batch(bs, args.num_logprobs)
        # Warm up.
        for _ in range(50):
            dec.decode(enc.encode(batch))

        t0 = time.perf_counter()
        for _ in range(args.iters):
            enc.encode(batch)
        enc_s = (time.perf_counter() - t0) / args.iters

        frames = enc.encode(batch)
        t0 = time.perf_counter()
        for _ in range(args.iters):
            dec.decode(frames)
        dec_s = (time.perf_counter() - t0) / args.iters

        nbytes = sum(len(bytes(f)) for f in frames)
        roundtrip_ms = (enc_s + dec_s) * 1e3
        print(
            f"RESULT batch={bs} num_logprobs={args.num_logprobs} "
            f"bytes={nbytes} encode_ms={enc_s*1e3:.4f} decode_ms={dec_s*1e3:.4f} "
            f"ipc_tax_ms_per_step={roundtrip_ms:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
