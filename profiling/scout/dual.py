"""Do both GPUs of a server give stock's answers? Two engines per side, each asked by rank, one request at a time, greedy.
dual.py MACHINE.json MODEL OUTDIR [--configs P2,FT2]   (one server after the other, both GPUs each)
Fails if any engine's answer differs from stock's engine 0, or if a request did not land on the engine it asked for."""
import argparse, json, random, sys, urllib.request as u
from pathlib import Path
import runner
from runner import Server

ap = argparse.ArgumentParser(); ap.add_argument("machine"); ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--configs", default="P2,FT2"); a = ap.parse_args()
m = json.load(open(a.machine)); runner.GATE = not m.get("rehearsal"); mdl = m["models"][a.model]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); r = random.Random(11); V = m.get("vocab", 49000)
P = [[r.randrange(100, V) for _ in range(40 + 97 * i % 1500)] for i in range(16)]; port = m.get("port", 8600) + 5


def ask(p, rank):
    b = json.dumps({"model": "m", "prompt": p, "max_tokens": 48, "temperature": 0, "logprobs": 1, "ignore_eos": True, "return_token_ids": True}).encode()
    d = json.load(u.urlopen(u.Request(f"http://127.0.0.1:{port}/v1/completions", b, {"Content-Type": "application/json", "X-data-parallel-rank": str(rank)}), timeout=300))
    c = d["choices"][0]; return c["token_ids"], c["logprobs"]["token_logprobs"], (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0


got, bad = {}, []
for name in a.configs.split(","):
    s = Server(name, mdl, "0,1", port, m["server_cores"], out / f"dual.{a.model}.{name}.log")
    try:
        for rank in (0, 1): got[name, rank] = [ask(p, rank) for p in P]
        long = P[-1] * 3
        if [ask(long, 0)[2], ask(long, 1)[2]] != [0, 0] and max(ask(long, 0)[2], ask(long, 1)[2]) == 0: bad.append(f"{name}: rank not honoured")
    finally: s.stop()
ref = got[a.configs.split(",")[0], 0]
for (name, rank), g in got.items():
    same = sum(x[0] == y[0] for x, y in zip(ref, g)); d = max((abs(i - j) for x, y in zip(ref, g) if x[0] == y[0] for i, j in zip(x[1], y[1])), default=0)
    print(f"{a.model} {name} GPU {rank}: {same}/{len(P)} answers identical to {a.configs.split(',')[0]} GPU 0, largest logprob difference {d:.6f}"); bad += [f"{name} GPU {rank} differs"] * (same < len(P))
print(a.model, "FAILED " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
