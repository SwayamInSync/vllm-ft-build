"""report.py OUTDIR: what users feel. Rows: stock, the fork, and other setups. Everything from the raw request times, so nothing runs inside the servers.
A stall is time in which not one request of the whole server finishes (batch loads) or not one user gets a token (chats)."""
import collections, gzip, json, re, statistics as s, sys
from pathlib import Path
out = Path(sys.argv[1]); rows = [json.loads(l) for l in open(out / "results.jsonl")]; G = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows: G[tuple(r["key"][:2]) + (r["key"][4],)][r["key"][2]].append(r)
def raw(r):
    b, m, c, rep, cell = r["key"]; i = list(dict.fromkeys(x["key"][4] for x in rows if x["key"][:2] == [b, m])).index(cell); f = out / "raw" / f"{b}.{m}.{c.replace(' ', '')}.r{rep}.{i}.json.gz"
    return json.load(gzip.open(f)) if f.exists() else {}
def feel(r):
    d = raw(r)
    if "reqs" not in d: return {}
    b = d["begin"]; ok = [q for q in d["reqs"] if not q[6]]; end = max(q[2][-1] for q in ok); last = max(q[1] for q in ok)  # after the last start the load runs out
    t = sorted(x for q in ok for x in q[2] if b < x <= last); gaps = [y - x for x, y in zip(t, t[1:])]
    n = collections.Counter(int(q[2][-1] - b) for q in ok); sec = [n[k] for k in range(2, int(last - b))]; mid = s.median(sec) if sec else 0
    e = [x for q in ok for x in [q[2][-1] - q[1]]]; big = [g for g in gaps if g > 1]
    return dict(stall=max(gaps, default=0), stalls=len(big), stalled=sum(big), worst=min(sec, default=0) / mid if mid else 0, slowest=max(e), over1=sum(x > 1 for x in e), pause=max((y - x for q in ok for x, y in zip(q[2], q[2][1:])), default=0), dur=end - b)
def order(c): return (c[0] != "P", len(c), c)
for (b, m, cell), C in G.items():
    print(f"\n### {b} {m}: {cell}\n\n| Setup | per second | repeats | slowest request, s | p99, ms | longest stall of the server, s | stalls over 1 s, total | worst second | longest pause of a stream, s | side load, prompts/s | CPU cores | GPU % | memory, GB |\n|" + "---|" * 13)
    for c in sorted(C, key=order):
        R = sorted(C[c], key=lambda r: r["key"][3]); F = [feel(r) for r in R]; M = lambda f: s.mean(map(f, R)); v = lambda k, a=max: a(x[k] for x in F) if all(F) else None
        t = lambda x, p=2: "" if x is None else f"{x:.{p}f}"
        print(f"| {c} | {M(lambda r: r['req_s']):,.1f} | {', '.join(f'{r['req_s']:,.1f}' for r in R)} | {t(max(((r.get('e2e_ms') or {}).get('max') or 0) for r in R) / 1e3)} | {M(lambda r: r['e2e_ms']['p99']):,.0f} | {t(v('stall'))} | {'' if v('stalls', sum) is None else str(v('stalls', sum)) + ', ' + t(v('stalled', sum), 1) + ' s'} | {'' if v('worst', min) is None else f'{v('worst', min):.0%}'} | {t(v('pause'))} | {', '.join(f'{r['side']['prompts_s']:,.0f}' for r in R if r.get('side'))} | {M(lambda r: r['server']['cores']):.1f} | {M(lambda r: s.mean(r['gpu_util'] or [0])):.0f} | {M(lambda r: r['server']['rss_mib']) / 1024:.1f} |")
