"""Do stock and FT give the same tokens? One server per GPU, side by side, greedy, with a shared-prefix cache.
equiv.py MACHINE.json MODEL OUTDIR [--configs P1,FT4] [--long 100000] [--chat]
Fails if c1 answers differ, a request fails, FT turned the GIL on, or the prefix cache was not hit. Batched answers (c16) are
compared too, next to stock against itself, because batching alone changes some greedy answers."""
import argparse, asyncio, json, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import aiohttp
import fairness, runner
from runner import Server

ap = argparse.ArgumentParser(); ap.add_argument("machine"); ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--configs", default="P1,FT4")
ap.add_argument("--long", type=int, default=100000); ap.add_argument("--short", type=int, default=5000); ap.add_argument("--new", type=int, default=900, help="longest unshared part"); ap.add_argument("--chat", action="store_true"); a = ap.parse_args()
m = json.load(open(a.machine)); runner.GATE = not m.get("rehearsal"); mdl = m["models"][a.model]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); r = random.Random(3); a.long = min(a.long, mdl["max_len"] - a.new - 40); V = m.get("vocab", 49000)
ids = lambda n: [r.randrange(100, V) for _ in range(n)]
T = [ids(a.short) for _ in range(4)]; P = [T[i % 4] + ids(20 + 37 * i % a.new) for i in range(48)]; L = ids(a.long); PL = [L + ids(a.new // 4 * (i + 1)) for i in range(4)] if a.long else []


async def ask(port):
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=900)) as s:
        async def one(p, n=32):
            try: return await post(p, n)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e: return [f"{type(e).__name__}: {e}"[:300], [], -1]
        async def post(p, n):
            async with s.post(f"http://127.0.0.1:{port}/v1/completions", json={"model": "m", "prompt": p, "max_tokens": n, "temperature": 0, "logprobs": 1, "ignore_eos": True, "return_token_ids": True}) as x:
                d = await x.json()
                if x.status != 200: return [str(d)[:300], [], -1]
                c = d["choices"][0]; return [c["token_ids"], c["logprobs"]["token_logprobs"], (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0]
        async def many(ps, c):
            sem = asyncio.Semaphore(c)
            async def g(p):
                async with sem: return await one(p)
            return await asyncio.gather(*map(g, ps))
        res = {"c1": [await one(p) for p in P[:24]], "long c1": [await one(p) for p in PL]}
        res |= {"c16": await many(P, 16), "c16 again": await many(P, 16), "long c4": await many(PL, 4)}
        if a.chat:
            res["chat"] = []
            for q in ("What is 17 times 23?", "Name three moons of Jupiter.", "Write one sentence about rain."):
                async with s.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": q}], "max_tokens": 200, "temperature": 0}) as x:
                    d = await x.json(); 
                    g = d["choices"][0]["message"] if x.status == 200 else {}
                    res["chat"].append([[g.get("content"), g.get("reasoning"), g.get("reasoning_content")], [], 0] if g else [str(d)[:300], [], -1])
        return res


def side(k, name):
    gpu, cores = m["split"][k]; port = m.get("port", 8600) + 1 + k
    s = Server(name, mdl, gpu, port, cores, out / f"{a.model}.{name.replace(' ', '')}.log")
    try:
        d = asyncio.run(ask(port)); prob = s.problems(); t = s.log.read_text(errors="replace")
        back = sorted(set(re.findall(r"Using (\w+) (?:attention )?backend", t)))
        return d, prob, s.start_s, back
    finally: s.stop()


names = a.configs.split(",")
with ThreadPoolExecutor(2) as ex: (A, pa, sa, ba), (B, pb, sb, bb) = ex.map(side, (0, 1), names)
json.dump({names[0]: A, names[1]: B}, open(out / f"{a.model}.json", "w")); bad = []
def cmp(x, y):
    same = sum(p[0] == q[0] for p, q in zip(x, y)); err = sum(isinstance(p[0], str) and p[2] < 0 for p in x + y)
    dl = max((abs(u - v) for p, q in zip(x, y) if p[0] == q[0] for u, v in zip(p[1], q[1])), default=0)
    return same, len(x), err, dl
for k in A:
    if not A[k]: continue
    s, n, e, d = cmp(A[k], B[k]); print(f"{a.model} {names[1]} vs {names[0]} {k}: {s}/{n} identical, {e} errors, largest logprob difference {d:.6f}, cached tokens {max(x[2] for x in A[k])}/{max(x[2] for x in B[k])}")
    if k == "chat":  # no scout block uses chat, so this only warns
        if e or s < n: print("WARNING chat", *[x[0] for x in A[k] + B[k]], sep="\n  ")
        continue
    if e: bad.append(f"{k}: {[x[0] for x in A[k] + B[k] if x[2] < 0][0]}")
    if k.endswith("c1") and s < n: bad.append(f"{k} differs")
    if k.startswith("long") and min(max(x[2] for x in A[k]), max(x[2] for x in B[k])) < a.long * .95: bad.append(f"{k}: prefix cache not used")
s, n, _, d = cmp(A["c16"], A["c16 again"]); print(f"{a.model} {names[0]} vs itself c16: {s}/{n} identical, {d:.6f}")
s, n, _, d = cmp(B["c16"], B["c16 again"]); print(f"{a.model} {names[1]} vs itself c16: {s}/{n} identical, {d:.6f}")
print("distinct first answers", len({tuple(x[0]) for x in A["c1"]}), "of", len(A["c1"]), "| start", sa, sb, "s | backends", ba, bb)
if ba != bb: bad.append(f"different attention backends {ba} {bb}")
if m.get("forbid_backends") and (not ba or not bb or any(x in ba + bb for x in m["forbid_backends"])): bad.append(f"slow or unknown attention backend {ba} {bb}")
if runner.GATE: bad += fairness.check_pair(names[0], out / f"{a.model}.{names[0]}.log", names[1], out / f"{a.model}.{names[1]}.log")
if pa or pb: bad.append(f"log problems {pa} {pb}")
print(a.model, "FAILED " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
