"""Same answers for requests with many prompts? batch_answers.py MACHINE.json OUTDIR: stock twice, the fork, and its second build in env/ftg if there is one. Greedy text and embeddings.
Which prompts share a step on the GPU changes some greedy answers, so stock against itself is the yardstick."""
import asyncio, base64, json, random, sys
from pathlib import Path
import aiohttp, numpy as np
import runner
from runner import FTG, Server
m = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); runner.GATE = not m.get("rehearsal"); port = m.get("port", 8600); r = random.Random(11); V = m.get("vocab", 40000)
W = ["the", "river", "engine", "seven", "green", "paper", "north", "quietly", "market", "signal", "winter", "copper", "nobody", "train", "opens", "because"]
text = lambda k: f"Note {k}: " + " ".join(r.choice(W) for _ in range(r.randint(8, 60))) + "."
B = [[text(100 * i + j) for j in range(n)] for i, n in enumerate([64] * 6 + [8] * 12 + [3] * 12 + [1] * 12)]
async def ask(embed):
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=600)) as s:
        async def one(p):
            body = dict(model="m", input=p, encoding_format="base64") if embed else dict(model="m", prompt=p, max_tokens=24, temperature=0, ignore_eos=True)
            async with s.post(f"http://127.0.0.1:{port}/v1/{'embeddings' if embed else 'completions'}", json=body) as x:
                d = await x.json(); assert x.status == 200, str(d)[:300]
            if embed: assert [e["index"] for e in d["data"]] == list(range(len(p))); return [e["embedding"] for e in d["data"]]
            assert [c["index"] for c in d["choices"]] == list(range(len(p))) and d["usage"]["completion_tokens"] == 24 * len(p); return [c["text"] for c in d["choices"]]
        sem = asyncio.Semaphore(12)
        async def g(p):
            async with sem: return await one(p)
        return dict(alone=[await one(p) for p in B], crowd=await asyncio.gather(*map(g, B)))
def side(name, model, tag):
    s = Server(name, m["models"][model], m["gpus"], port, m["server_cores"], out / f"{model}.{tag}.log")
    try: d = asyncio.run(ask(model.startswith("E"))); p = s.problems(); assert not p, p; return d
    finally: s.stop()
ok = True
for model in [x for x in ("0.6B", "E0.6B") if x in m["models"]]:
    R = {t: side(n, model, t) for t, n in (("stock", "P4"), ("stock_again", "P4"), ("fork", "FT4"), ("second", "FT4 +g")) if t != "second" or Path(FTG).exists()}; res = {}
    for t in list(R)[1:]:
        for k in ("alone", "crowd"):
            pairs = [(a, b) for x, y in zip(R["stock"]["alone"], R[t][k]) for a, b in zip(x, y)]
            if model.startswith("E"): v = [tuple(np.frombuffer(base64.b64decode(z), np.float32) for z in p) for p in pairs]; res[t, k] = min(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)) for a, b in v); print(f"{model} {t:12} {k:6} against stock: lowest similarity of {len(v)} vectors {res[t, k]:.6f}", flush=True)
            else: res[t, k] = sum(a == b for a, b in pairs) / len(pairs); by = {}; [by.setdefault(len(x), []).append(a == b) for x, y in zip(R["stock"]["alone"], R[t][k]) for a, b in zip(x, y)]; print("   by prompts per request:", {n: f"{sum(v)}/{len(v)}" for n, v in by.items()}); print(f"{model} {t:12} {k:6} against stock: {sum(a == b for a, b in pairs)} of {len(pairs)} answers identical", flush=True)
    for t in list(R)[2:]:
        for k in ("alone", "crowd"): ok &= res[t, k] >= (.9999 if model.startswith("E") and res["stock_again", k] >= .9999 else res["stock_again", k] - .03)
print("PASS" if ok else "DIFFERENT"); sys.exit(not ok)
