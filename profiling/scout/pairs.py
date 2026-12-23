"""Stock and the fork at the same count, side by side. pairs.py OUTDIR
Ratios are fork / stock. The first number divides the averages, so that it matches the two columns; the numbers in brackets are the single repeats. Above 1 is better for requests, below 1 is better for times and CPU. A lead is only called when at least two repeats agree and it is above 3%."""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path
import fairness

out = Path(sys.argv[1]); D = defaultdict(lambda: defaultdict(dict))
if (out / "REHEARSAL").exists(): print("**REHEARSAL. Not benchmark numbers.**\n")
elif bad := [b for b in fairness.check_run(out)[0] if " has no " not in b and " ran " not in b]: print("**NOT FAIR YET:** " + "; ".join(bad) + "\n")
for x in map(json.loads, (out / "results.jsonl").read_text().splitlines()):
    b, _, conf, rep, cell = x["key"]
    if not x["failed"]: D[b, cell][conf][rep] = x
g = lambda x, *p: g(x.get(p[0]) or {}, *p[1:]) if len(p) > 1 else x.get(p[0])
F = {"req/s": lambda x: x["req_s"], "first token p50": lambda x: g(x, "ttft_ms", "p50"), "first token p99": lambda x: g(x, "ttft_ms", "p99"), "slowest gap": lambda x: g(x, "itl_ms", "max"), "gap p99": lambda x: g(x, "itl_ms", "p99"),
     "cores": lambda x: g(x, "server", "cores"), "RAM GB": lambda x: g(x, "server", "rss_mib") / 1024, "GPU %": lambda x: st.mean(x["gpu_util"]), "cache hits %": lambda x: None if x["hit_rate"] is None else 100 * x["hit_rate"], "picture first token p50": lambda x: g(x, "injected", "ttft_ms", "p50")}
for (b, cell), C in D.items():
    print(f"\n### {b}: {cell}\n\n| Count | " + " | ".join(F) + " | fork / stock, requests | Verdict |\n|" + "---|" * (len(F) + 3))
    for n in sorted({c.lstrip("PFT") for c in C}, key=int):
        P, T = C.get("P" + n, {}), C.get("FT" + n, {}); reps = sorted(P.keys() & T.keys())
        if not reps: continue
        v = lambda R, f: (lambda q: st.mean(q) if q else None)([f(R[r]) for r in reps if f(R[r]) is not None]); show = lambda R, f: (lambda q: "" if q is None else f"{q:.1f}" if q < 1000 else f"{q:.0f}")(v(R, f))
        q = [T[r]["req_s"] / P[r]["req_s"] for r in reps]; m = v(T, F["req/s"]) / v(P, F["req/s"]); w = "one repeat only" if len(q) < 2 else "fork ahead" if min(q) > 1 and m > 1.03 else "stock ahead" if max(q) < 1 and m < .97 else "level" if all(abs(z - 1) <= .05 for z in q) else "unclear"
        print(f"| {n} | " + " | ".join(f"{show(P, f)} → {show(T, f)}" if show(P, f) else "" for f in F.values()) + f" | {m:.2f} ({', '.join(f'{z:.2f}' for z in q)}) | {w} |")
