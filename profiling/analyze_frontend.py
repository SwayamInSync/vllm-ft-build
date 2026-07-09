#!/usr/bin/env python
"""Aggregate frontend_gil_bench RESULT lines into a differential-GIL table.

Reads one or more benchmark log files (each containing ``RESULT ...`` lines
from ``frontend_gil_bench.py`` run under a fixed GIL state) and prints, per
workload and thread width, the GIL-on vs GIL-off throughput and the
free-threading speedup (``tokens_per_s`` GIL-off / GIL-on).

Usage:
    analyze_frontend.py logs/*.log
"""

from __future__ import annotations

import glob
import sys
from collections import defaultdict


def parse_results(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.startswith("RESULT "):
                    continue
                kv = {}
                for tok in line.split()[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        kv[k] = v
                rows.append(kv)
    return rows


def main():
    args = sys.argv[1:]
    if not args:
        args = ["logs/*.log"]
    paths = []
    for a in args:
        paths.extend(sorted(glob.glob(a)))
    if not paths:
        print("no log files matched", file=sys.stderr)
        sys.exit(1)

    rows = parse_results(paths)
    # key: (workload, threads) -> {gil_runtime: tokens_per_s}
    table = defaultdict(dict)
    for r in rows:
        try:
            wl = r["workload"]
            threads = int(r["threads"])
            gil = r["gil_runtime"]  # 'True' or 'False'
            tps = float(r["tokens_per_s"])
        except (KeyError, ValueError):
            continue
        table[(wl, threads)][gil] = tps

    workloads = sorted({wl for wl, _ in table})
    print(f"Parsed {len(rows)} RESULT rows from {len(paths)} file(s).\n")

    for wl in workloads:
        print(f"== {wl} ==")
        print(
            f"{'threads':>7} | {'GIL-on tok/s':>14} | {'GIL-off tok/s':>14} | "
            f"{'FT speedup':>10} | {'off-scaling':>11}"
        )
        print("-" * 70)
        base_off = None
        widths = sorted({t for w, t in table if w == wl})
        for t in widths:
            cell = table[(wl, t)]
            on = cell.get("True")
            off = cell.get("False")
            if off is not None and base_off is None:
                base_off = off
            speedup = (off / on) if (on and off) else float("nan")
            scaling = (off / base_off) if (off and base_off) else float("nan")
            on_s = f"{on:14.1f}" if on is not None else f"{'--':>14}"
            off_s = f"{off:14.1f}" if off is not None else f"{'--':>14}"
            print(
                f"{t:>7} | {on_s} | {off_s} | {speedup:>10.2f} | {scaling:>11.2f}"
            )
        print()


if __name__ == "__main__":
    main()
