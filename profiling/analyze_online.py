#!/usr/bin/env python
"""Aggregate online_load.py RESULT lines into a GIL-on vs GIL-off table.

Usage:
    analyze_online.py <gil1_client.log> <gil0_client.log>

Each log holds ``RESULT concurrency=... req_per_s=... ...`` lines from a single
GIL setting. Files are matched to a GIL state by their ``gil1``/``gil0`` name.
"""

from __future__ import annotations

import re
import sys


def parse(path):
    rows = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("RESULT "):
                continue
            kv = {}
            for tok in line.split()[1:]:
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                kv[k] = v
            try:
                c = int(kv["concurrency"])
            except (KeyError, ValueError):
                continue
            rows[c] = kv
    return rows


def _num(s):
    if s is None:
        return None
    m = re.match(r"[-+0-9.eE]+", s)
    return float(m.group(0)) if m else None


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    gil1 = parse(sys.argv[1])
    gil0 = parse(sys.argv[2])
    concs = sorted(set(gil1) | set(gil0))
    if not concs:
        print("no RESULT rows parsed", file=sys.stderr)
        sys.exit(1)

    print(
        f"{'conc':>5} | {'req/s on':>9} {'req/s off':>9} {'FT x':>5} | "
        f"{'tok/s on':>9} {'tok/s off':>9} {'FT x':>5} | "
        f"{'p99 e2e on':>10} {'p99 e2e off':>11}"
    )
    print("-" * 84)
    for c in concs:
        a = gil1.get(c, {})
        b = gil0.get(c, {})
        r_on = _num(a.get("req_per_s"))
        r_off = _num(b.get("req_per_s"))
        t_on = _num(a.get("out_tok_per_s"))
        t_off = _num(b.get("out_tok_per_s"))
        e_on = _num(a.get("e2e_p99"))
        e_off = _num(b.get("e2e_p99"))
        rx = (r_off / r_on) if (r_on and r_off) else float("nan")
        tx = (t_off / t_on) if (t_on and t_off) else float("nan")

        def f(x, w, prec=2):
            return f"{x:{w}.{prec}f}" if isinstance(x, float) else f"{'--':>{w}}"

        print(
            f"{c:>5} | {f(r_on,9)} {f(r_off,9)} {f(rx,5)} | "
            f"{f(t_on,9,1)} {f(t_off,9,1)} {f(tx,5)} | "
            f"{f(e_on,10,3)} {f(e_off,11,3)}"
        )
    print(
        "\nFT x > 1.0 => free-threading faster. Watch p99 e2e: a serving win "
        "shows as higher req/s or lower tail latency at high concurrency."
    )


if __name__ == "__main__":
    main()
