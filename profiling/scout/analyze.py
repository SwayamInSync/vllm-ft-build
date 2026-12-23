"""Tables from runner.py results. analyze.py OUTDIR [--md]
Ratio: a config against the best stock config of that cell, paired by rep. Every config of a cell answered the same number of requests."""
import argparse, functools, json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

import fairness

ap = argparse.ArgumentParser(); ap.add_argument("out"); a = ap.parse_args()
if (Path(a.out) / "REHEARSAL").exists(): print("**REHEARSAL on stand-in models. Not benchmark numbers.**\n")
elif bad := fairness.check_run(a.out)[0]: sys.exit("No tables: this run is not fair.\n  " + "\n  ".join(bad))
D = defaultdict(lambda: defaultdict(dict)); order = []
for x in map(json.loads, (Path(a.out) / "results.jsonl").read_text().splitlines()):
    b, model, conf, rep, cell = x["key"]
    if x["failed"] or "req_s" not in x: continue
    k = (b, model, cell); order.append(k) if k not in order else None; D[k][conf][rep] = x  # a rerun replaces the earlier line
get = lambda x, *p: next((v for v in [functools.reduce(lambda o, q: (o or {}).get(q), p, x)] if v is not None), None)
mean = lambda v: st.mean(v) if v else None
f = lambda v, d=1: "" if v is None else f"{v:,.{d}f}"
for k in order:
    C = D[k]; stock = [c for c in C if c.startswith(("P", "LLM2"))]
    rate = {c: mean([x["req_s"] for x in C[c].values()]) for c in C}; best = max(stock, key=rate.get) if stock else None
    n = {x.get("prompts") for c in C.values() for x in c.values()}
    print(f"\n### {k[0]} {k[1]}: {k[2].replace('>', '→')}\n\n{'/'.join(map(str, n))} requests per run" + ("" if len(n) == 1 else " **NOT EQUAL**") + (f". Ratio against {best}, the best stock setup here." if best else "") + "\n")
    print("| Config | Reps | req/s | output tok/s | Ratio (per rep) | First token p50 / p99, ms | Token gap p99 / max, ms | Hit rate | Server cores | GPU % | Notes |\n|" + "---|" * 11)
    for c in C:
        R = C[c]; xs = list(R.values()); m = lambda *p: mean([v for x in xs if (v := get(x, *p)) is not None])
        rr = [R[i]["req_s"] / C[best][i]["req_s"] for i in R if best and i in C[best]]
        v = [x["req_s"] for x in xs]
        flags = (("client busy", any(get(x, "client", "busy") for x in xs)), ("log problem", any(x.get("log_problems") for x in xs)),
                 ("short run", any((x.get("duration_s") or 99) < 10 for x in xs)), (f"reps differ {max(v) / min(v) - 1:.0%}", max(v) / min(v) > 1.05))
        notes = [w for w, bad in flags if bad]
        gpu = [mean(x["gpu_util"]) for x in xs if x.get("gpu_util")]
        print(f"| {c} | {len(xs)} | {f(rate[c], 2)} | {f(m('out_tok_s'), 0)} | {f(mean(rr), 2)} ({', '.join(f(v, 2) for v in rr)}) | {f(m('ttft_ms', 'p50'))} / {f(m('ttft_ms', 'p99'))} | "
              f"{f(m('itl_ms', 'p99'))} / {f(m('itl_ms', 'max'))} | {f(m('hit_rate'), 3)} | {f(m('server', 'cores'))} | {f(mean(gpu), 0)} | {', '.join(notes)} |")
