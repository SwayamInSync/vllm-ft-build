#!/usr/bin/env python3
"""
Analyze a vLLM torch/Perfetto CPU trace (.pt.trace.json[.gz]) to surface CPU
bottleneck areas. Computes SELF (exclusive) time per Python function, broken
down per named thread, from the with_stack python_function events.

Self time = a frame's own CPU time, i.e. its duration minus the duration of its
direct children (the time it is the deepest frame on the stack). This is what
tells you where CPU is actually spent, unlike inclusive time which is dominated
by long-lived wrapper frames (_bootstrap, event-loop run, etc.).

Usage: analyze_trace.py TRACE.pt.trace.json.gz [--top N] [--thread SUBSTR]
"""
import argparse
import collections
import gzip
import json
import os
import sys


def load_events(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        data = json.load(fh)
    return data


def thread_names(events):
    names = {}
    for e in events:
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            names[(e.get("pid"), e.get("tid"))] = e["args"]["name"]
    return names


def self_time_by_thread(events, cats=("python_function",)):
    """Return dict tid -> Counter(name -> self_us), Counter(tid->total_self_us), span."""
    by_tid = collections.defaultdict(list)
    for e in events:
        if e.get("ph") == "X" and "dur" in e and e.get("cat") in cats:
            by_tid[e["tid"]].append(e)
    total_self = collections.Counter()
    span = {}
    # Clean nested-interval exclusive computation per tid. Torch python_function
    # events are properly nested (a call tree) on each thread, so a stack keyed
    # on end-time recovers each frame's own children total.
    self_by_tid = {}
    for tid, evs in by_tid.items():
        evs.sort(key=lambda e: (e["ts"], -e["dur"]))
        tmin = min(e["ts"] for e in evs)
        tmax = max(e["ts"] + e["dur"] for e in evs)
        span[tid] = (tmax - tmin) / 1e3
        self_us = collections.Counter()
        stack = []  # list of dict(end, name, dur, child)
        for e in evs:
            ts, dur, name = e["ts"], e["dur"], e["name"]
            end = ts + dur
            while stack and stack[-1]["end"] <= ts:
                top = stack.pop()
                self_us[top["name"]] += top["dur"] - top["child"]
                if stack:
                    stack[-1]["child"] += top["dur"]
            stack.append({"end": end, "name": name, "dur": dur, "child": 0.0})
        while stack:
            top = stack.pop()
            self_us[top["name"]] += top["dur"] - top["child"]
            if stack:
                stack[-1]["child"] += top["dur"]
        self_by_tid[tid] = self_us
        total_self[tid] = sum(self_us.values())
    return self_by_tid, total_self, span


def shorten(name, width=78):
    # collapse absolute vllm paths to vllm/...
    if "/vllm/" in name:
        name = "vllm/" + name.split("/vllm/", 1)[1]
    return name if len(name) <= width else name[: width - 1] + "…"


# Classify a leaf frame. torch with_stack durations are wall-clock, so we must
# separate genuine on-CPU compute (WORK) from parked time (WAIT), GPU spin-wait
# (GPU), and idle background threads (IDLE) to find true bottlenecks.
def classify(name):
    n = name
    # idle background/reporter threads (sleep loops that absorb their own sleep)
    if "_report_continuous_usage" in n or "_report_usage_worker" in n:
        return "idle"
    # GPU synchronization (default torch.Event spins on the CPU while waiting)
    gpu = (
        "synchronize of torch.Event",
        "synchronize of torch.cuda",
        "cudaEventSynchronize",
        "cudaDeviceSynchronize",
        "query of torch.Event",
        "method synchronize",
    )
    if any(g in n for g in gpu):
        return "gpu"
    waits = (
        "acquire of _thread.lock",
        "__enter__ of _thread.lock",
        "get of _queue.SimpleQueue",
        "_queue.SimpleQueue",
        "method poll of select.",
        "method select.",
        "epoll",
        "of _io.BufferedReader",
        "os.read",
        "time.sleep",
        "method sleep",
        "method connect",
        "method recv",
        "method accept",
    )
    if any(w in n for w in waits):
        return "wait"
    if n.endswith("): wait") or n.endswith("): get") or n.endswith("): _worker"):
        return "wait"
    if n.endswith("): _bootstrap") or n.endswith("): _bootstrap_inner") or n.endswith("): run"):
        return "wait"
    return "work"


def shorten(name, width=78):
    if "/vllm/" in name:
        name = "vllm/" + name.split("/vllm/", 1)[1]
    return name if len(name) <= width else name[: width - 1] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--thread", default=None, help="only threads whose name contains this")
    args = ap.parse_args()

    data = load_events(args.trace)
    events = data.get("traceEvents", [])
    names = thread_names(events)
    self_by_tid, total_self, span = self_time_by_thread(events)

    def tname(tid):
        for (p, t), nm in names.items():
            if t == tid:
                return nm
        return f"tid{tid}"

    xs = [e for e in events if e.get("cat") == "Trace" and e.get("ph") == "X"]
    win = max((e["dur"] for e in xs), default=0) / 1e3
    print(f"trace: {os.path.basename(args.trace)}")
    print(f"events: {len(events):,}   profiled window ~ {win:.0f} ms")
    print("=" * 92)

    # per-thread 4-way split
    print(f"PER-THREAD self-time [ms]  (window ~{win:.0f} ms):  "
          f"WORK=on-CPU compute  GPU=event-sync spin  WAIT=parked  IDLE=bg sleep")
    order = []
    work_by_tid = {}
    for tid, sc in self_by_tid.items():
        buckets = collections.Counter()
        wc = collections.Counter()
        for nm, us in sc.items():
            k = classify(nm)
            buckets[k] += us
            if k == "work":
                wc[nm] += us
        work_by_tid[tid] = wc
        order.append((buckets["work"], buckets, tid))
    order.sort(reverse=True)
    for work, buckets, tid in order:
        busy = 100 * work / (win * 1e3) if win else 0
        print(
            f"  WORK {buckets['work']/1e3:8.1f}  GPU {buckets['gpu']/1e3:7.1f}  "
            f"WAIT {buckets['wait']/1e3:8.1f}  IDLE {buckets['idle']/1e3:7.1f}  "
            f"cpu~{busy:5.1f}%   {tname(tid)}  (tid {tid})"
        )
    print("=" * 92)

    glob = collections.Counter()
    for tid, wc in work_by_tid.items():
        glob.update(wc)
    print(f"GLOBAL top {args.top} CPU-WORK functions (self, all threads):")
    for name, us in glob.most_common(args.top):
        print(f"   {us/1e3:9.1f} ms  {shorten(name)}")
    print("=" * 92)

    for work, buckets, tid in order:
        nm = tname(tid)
        if args.thread and args.thread.lower() not in nm.lower():
            continue
        wc = work_by_tid.get(tid, {})
        if not args.thread and sum(wc.values()) < 2000:
            continue
        print(f"\n### '{nm}' (tid {tid})  WORK {work/1e3:.1f} ms  — top {args.top} self CPU:")
        for name, us in collections.Counter(wc).most_common(args.top):
            print(f"   {us/1e3:9.1f} ms  {shorten(name)}")


if __name__ == "__main__":
    main()
