"""Differential-GIL microbench of the serving hot-path object churn.

Answers a specific optimization question raised in the FT deep-dive: is the
per-token Python object graph the sharded frontend builds and frees
(RequestOutput -> [CompletionOutput] -> {token_id: Logprob}) a free-threading
bottleneck worth optimizing (e.g. with __slots__ / object pooling)?

Two scaling regimes, N workers each:
  PRIVATE  each worker builds AND frees its own objects (no handoff)  -> pure
           allocation/refcount scaling ceiling.
  HANDOFF  producer thread builds, consumer thread frees via a queue  -> the
           real inproc2shard cross-thread-free pattern.
Plus a slotted-replica column under HANDOFF to isolate whether removing the
per-instance __dict__ helps under free-threading.

Run both builds to see the effect (LP sets logprobs/token):
  PYTHON_GIL=0 LP=1  .../python bench_object_churn.py   # free-threaded
  PYTHON_GIL=1 LP=1  .../python bench_object_churn.py   # GIL

Finding on 2xRTX2060 / py3.14t (see REPORT.md Table 7): the object graph scales
~7x under FT (85-95% per-worker efficiency) and COLLAPSES to ~7% under the GIL
(~12x FT-vs-GIL at 8 threads), while __slots__ is negligible under FT
(~1.0-1.1x). => The __dict__ is not the FT bottleneck; do not ship __slots__ for
free-threading. The residual FT-vs-multiprocess gap is the cross-thread handoff
+ single event loop, not object-dict churn.
"""
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass

from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput

LP = int(os.environ.get("LP", "1"))          # logprobs per token
PAIRS = [int(x) for x in os.environ.get("PAIRS", "1,2,4,8").split(",")]
ITERS = int(os.environ.get("ITERS", "40000"))  # tokens per worker


def make_logprob_dict(n):
    return {1000 + i: Logprob(logprob=-0.12 * i, rank=i + 1, decoded_token=f"t{i}")
            for i in range(n)}


def build_real(i):
    co = CompletionOutput(index=0, text="hello", token_ids=[1000 + i],
                          cumulative_logprob=-1.5, logprobs=[make_logprob_dict(LP)],
                          finish_reason=None, stop_reason=None)
    return RequestOutput(request_id="r", prompt=None, prompt_token_ids=[1, 2, 3],
                         prompt_logprobs=None, outputs=[co], finished=False)


@dataclass(slots=True)
class LogprobS:
    logprob: float
    rank: int | None = None
    decoded_token: str | None = None


@dataclass(slots=True)
class CompletionOutputS:
    index: int
    text: str
    token_ids: list
    cumulative_logprob: float | None
    logprobs: list | None
    finish_reason: str | None = None
    stop_reason: object = None


class RequestOutputS:
    __slots__ = ("request_id", "prompt", "prompt_token_ids", "prompt_logprobs",
                 "outputs", "finished")

    def __init__(self, request_id, prompt, prompt_token_ids, prompt_logprobs,
                 outputs, finished):
        self.request_id = request_id
        self.prompt = prompt
        self.prompt_token_ids = prompt_token_ids
        self.prompt_logprobs = prompt_logprobs
        self.outputs = outputs
        self.finished = finished


def build_slots(i):
    d = {1000 + j: LogprobS(logprob=-0.12 * j, rank=j + 1, decoded_token=f"t{j}")
         for j in range(LP)}
    co = CompletionOutputS(index=0, text="hello", token_ids=[1000 + i],
                           cumulative_logprob=-1.5, logprobs=[d])
    return RequestOutputS(request_id="r", prompt=None, prompt_token_ids=[1, 2, 3],
                          prompt_logprobs=None, outputs=[co], finished=False)


def run(build, pairs):
    qs = [queue.Queue(maxsize=256) for _ in range(pairs)]
    stop = object()

    def producer(q):
        for i in range(ITERS):
            q.put(build(i))
        q.put(stop)

    def consumer(q):
        while True:
            x = q.get()
            if x is stop:
                return
            del x  # cross-thread free

    threads = []
    for q in qs:
        threads.append(threading.Thread(target=consumer, args=(q,)))
        threads.append(threading.Thread(target=producer, args=(q,)))
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return (pairs * ITERS) / (time.perf_counter() - t0)


def run_private(build, workers):
    def worker():
        for i in range(ITERS):
            x = build(i)
            del x

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return (workers * ITERS) / (time.perf_counter() - t0)


def main():
    gil = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    print(f"gil_enabled={gil}  lp={LP}  iters/worker={ITERS}")
    print(f"{'n':>3} | {'PRIVATE real':>13} {'eff':>5} | {'HANDOFF real':>13} {'eff':>5} "
          f"| {'HANDOFF slots':>13} {'slot x':>6}")
    base_priv = base_hand = None
    for p in PAIRS:
        priv = run_private(build_real, p)
        hand = run(build_real, p)
        hslot = run(build_slots, p)
        if base_priv is None:
            base_priv, base_hand = priv, hand
        pe = priv / (base_priv * p)
        he = hand / (base_hand * p)
        print(f"{p:>3} | {priv:>13,.0f} {pe:>4.0%} | {hand:>13,.0f} {he:>4.0%} "
              f"| {hslot:>13,.0f} {hslot / hand:>5.2f}x")


if __name__ == "__main__":
    main()
