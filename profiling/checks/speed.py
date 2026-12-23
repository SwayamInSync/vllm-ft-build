"""Is one build of the fork as fast as another? Run it before and after a change.

speed.py OUT.jsonl A_DIR B_DIR [--rounds 4] [--threads 2] [--both-gpus] [--cells "20 logprobs, c256|32 > 1, c256"]
A_DIR and B_DIR are environments made by build_ft.sh. Both run at once, one on each GPU with its own half of the server and client cores, and swap GPUs every
round, so that a faster card or a busy machine hits both alike. With --both-gpus they take turns on two GPUs, and the order changes every round. It uses SmolLM2-360M, which fits any GPU. These are not benchmark results."""
import argparse, json, os, statistics as st, subprocess as sp, sys
from pathlib import Path

HERE = Path(__file__).resolve(); sys.path.insert(0, str(HERE.parents[1] / "scout"))
CELLS = {"32 > 1, c256": (0, 32, 1, 256, 1, 4500), "128 > 96, c16": (0, 128, 96, 16, .8, 130), "128 > 96, c256": (0, 128, 96, 256, .8, 1400), "20 logprobs, c256": (0, 128, 96, 256, .8, 1400)}
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("out"); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--rounds", type=int, default=4); ap.add_argument("--threads", default="2")
ap.add_argument("--both-gpus", action="store_true"); ap.add_argument("--cells", default="|".join(CELLS)); ap.add_argument("--one", default="", help=argparse.SUPPRESS); o = ap.parse_args(); out = Path(o.out).resolve(); names = o.cells.split("|")

if o.one:  # one side: FT_DIR says which build
    import runner
    from paths import small_model
    gpu, rnd = o.one.split(":"); runner.GATE = False; side = o.a
    rows = [list(map(int, l.split(","))) for l in sp.run(["lscpu", "-p=CPU,CORE"], capture_output=True, text=True).stdout.splitlines() if l[0] != "#"]; core = {}
    for cpu, c in rows: core.setdefault(c, []).append(cpu)
    two = "," in gpu; half = [c for i, c in enumerate(core.values()) if two or i % 2 == int(gpu)]; k = max(2, len(half) * 3 // 8); j = lambda x: ",".join(str(n) for c in x for n in c)
    mdl = {"path": small_model(), "kv_bytes": 1_500_000_000, "max_len": 4096}; m = {"port": 8910 + 40 * int(gpu[0]), "client_procs": 8 if two else 4, "client_cores": j(half[-k:]), "vocab": 49000, "tokenizer": small_model()}
    s = runner.Server("FT" + o.threads, mdl, gpu, m["port"], j(half[:-k]), f"{out}.{side}.r{rnd}.log")
    try:
        for n in names:
            p, new, tokens, c, spread, prompts = CELLS[n]; cell = runner.cell(p, new, tokens, c, range=spread) | ({"logprobs": 20} if "logprobs" in n else {})
            runner.client(m, s, cell, max(32, c), 901, "warm"); x = runner.client(m, s, cell, prompts * (1 + two), 5, side)
            with open(out, "a") as f: f.write(json.dumps(dict(side=side, gpu=gpu, round=int(rnd), cell=n, req_s=x["req_s"], failed=x["failed"], problems=s.problems())) + "\n")
    finally: s.stop()
    sys.exit()

for r in range(o.rounds):
    pair = [("A", o.a), ("B", o.b)][::-1 if r % 2 else 1]
    go = lambda gpu, side, d: sp.Popen([sys.executable, "-B", str(HERE), str(out), side, "-", "--threads", o.threads, "--cells", o.cells, "--one", f"{gpu}:{r}"], env=os.environ | {"FT_DIR": str(Path(d).resolve())})
    if o.both_gpus: codes = [go("0,1", *x).wait() for x in pair]
    else: codes = [p.wait() for p in [go(g, *x) for g, x in enumerate(pair)]]
    if any(codes): sys.exit("a side failed, see the logs next to the results")
D = {}
for x in map(json.loads, out.read_text().splitlines()):
    if x["failed"] or x["problems"]: print("PROBLEM", x)
    D.setdefault(x["cell"], {}).setdefault(x["round"], {})[x["side"]] = x["req_s"]
for n, R in D.items():
    q = [v["B"] / v["A"] for v in R.values() if len(v) == 2]; mean = lambda s: st.mean(v[s] for v in R.values())
    print(f"{n:20} A {mean('A'):7.1f}  B {mean('B'):7.1f} req/s   B/A {st.geometric_mean(q):.3f}  per round {', '.join(f'{z:.3f}' for z in q)}")
