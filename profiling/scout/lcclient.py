"""Benchmark client for the H200 passes: long cached prompts, token-ID or text, one or many client processes.

Request i has the same content on every server and for every --procs, so both sides answer the same prompts.
  closed loop:  --c 32 --prompts 600          open loop:  --rate 20 --dist poisson --prompts 600
  stalls:       --c 64 ... --inject-rate 1 --inject-prefix 100000   (long prompts arrive while the streams run)
  pictures:     --text TOKENIZER --images 1 --image-size mix          (chat requests; every picture is new to every cache)
  same picture: --images 1 --turns 6                                  (each user asks 6 questions in a row about one picture)
  embeddings:   --embed --batch 64                                    (64 texts per request, as when documents are indexed)
  side load:    --side-c 8 --side-batch 64 --side-new 32 --side-out 1 (batch requests that run beside the measured ones until those are done)
                --side-rate 30 in place of --side-c 8: the same batch work on every server, however fast it answers
Prints one JSON line. --raw keeps every request. Exit status 1 if any request failed.
"""
import argparse, asyncio, base64, ctypes, gzip, io, json, multiprocessing as mp, os, random, resource, signal, sys, time

import aiohttp

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
A = ap.add_argument
A("--port", type=int, required=True); A("--model", required=True); A("--tag", default="")
A("--prefix", type=int, default=0, help="shared, warm prefix tokens"); A("--new", type=int, default=875); A("--out", type=int, default=16)
A("--c", type=int, default=0, help="closed loop: requests in flight"); A("--rate", type=float, default=0, help="open loop: requests per second")
A("--arrive", type=float, default=0, help="closed loop: the users arrive over this many seconds, at most 100 ms apart. 0: all at once, as `vllm bench serve` does")
A("--dist", choices=("constant", "poisson"), default="poisson"); A("--prompts", type=int, required=True, help="timed HTTP requests, the same for every config")
A("--batch", type=int, default=1, help="prompts per HTTP request, not streamed when above 1")
A("--inject-rate", type=float, default=0); A("--inject-prefix", type=int, default=100000); A("--inject-new", type=int, default=875); A("--inject-out", type=int, default=16)
A("--engines", type=int, default=1, help="warm the prefix on this many engines"); A("--logprobs", type=int, default=0)
A("--text", default="", metavar="TOKENIZER", help="send text instead of token IDs"); A("--vocab", type=int, default=49000, help="random token IDs come from [100, VOCAB)")
A("--range", type=float, default=1, help="request i gets new and output lengths drawn from [RANGE*n, n], so equal streams do not restart in lockstep")
A("--images", type=int, default=0, help="pictures per chat request"); A("--images-min", type=int, default=0, help="draw 1 to --images pictures per request, at least this many")
A("--image-size", default="1920x1080", help="WxH, or mix for four common sizes"); A("--turns", type=int, default=1, help="questions per user about the same pictures, one after the other")
A("--sticky", action="store_true", help="each user keeps one connection, so stock sends all of a user's turns to one API process")
A("--inject-images", type=int, default=0, help="the injected requests carry pictures instead of a long prompt")
A("--embed", action="store_true", help="embedding requests of --batch texts")
A("--side-c", type=int, default=0, help="batch requests in flight beside the measured ones"); A("--side-batch", type=int, default=64); A("--side-new", type=int, default=32); A("--side-out", type=int, default=1)
A("--side-rate", type=float, default=0, help="batch requests per second beside the measured ones, sent whether or not earlier ones are answered, in place of --side-c")
A("--side-pause", type=float, default=0, help="each --side-c client waits a random time of up to this many ms before its next batch request")
A("--procs", type=int, default=1); A("--pgid", type=int, default=0, help="server process group, for CPU and memory"); A("--gpus", default="")
A("--seed", type=int, default=0, help="changes the new tokens, not the shared prefix"); A("--raw", default=""); A("--timeout", type=float, default=600)
a = ap.parse_args()
if bool(a.c) == bool(a.rate): ap.error("give either --c or --rate")
if (a.images or a.inject_images) and not a.text: ap.error("pictures go through the chat endpoint, which needs --text TOKENIZER")
if a.turns > 1 and (a.rate or not a.images or a.prompts % a.turns): ap.error("--turns needs --c, --images and a multiple of TURNS prompts")
if a.inject_images: a.inject_prefix = 0
gap = min(.1, a.arrive / a.c) if a.c else 0
URL, HDR = f"http://127.0.0.1:{a.port}/v1/", {"Content-Type": "application/json"}
now = time.perf_counter  # CLOCK_MONOTONIC, shared by all client processes
TOK = None
if a.text:
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(a.text)


def ids(n, *key, seed=None):
    r = random.Random(":".join(map(str, (a.seed if seed is None else seed, *key))))
    return [r.randrange(100, a.vocab) for _ in range(n)]


def enc(t):  # a prompt, or a piece of one, without its closing bracket or quote
    if not TOK: return ",".join(map(str, t))
    n = len(t)
    for _ in range(8):  # random IDs do not survive decode and encode unchanged: trim or pad until the length holds
        t = TOK.encode(TOK.decode(t), add_special_tokens=False)
        if len(t) == n: break
        t = t[:n] + t[: max(0, n - len(t))]
    return json.dumps(TOK.decode(t))[1:-1]


SIZES = {"mix": ((640, 640), (1024, 768), (1280, 720), (1920, 1080))}.get(a.image_size) or (tuple(map(int, a.image_size.split("x"))),)
BASE = {}  # size: a few JPEG files, base64 from byte 2 on


def photos():
    """Photo-like pictures (1/f spectrum), so the file size and the cost of decoding are close to a real photo's."""
    import numpy as np
    from PIL import Image
    for w, h in SIZES:
        BASE[w, h] = []
        for k in range(6):
            r = np.random.default_rng([w, h, k]); f = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]); amp = np.maximum(f, 1 / max(w, h)) ** -1.15
            z = lambda: r.normal(size=f.shape) + 1j * r.normal(size=f.shape)
            grey, ch = z(), []
            for _ in range(3): x = np.fft.irfft2((grey + .35 * z()) * amp, s=(h, w)); ch.append(np.clip((x - x.mean()) / x.std() * 52 + 122, 0, 255))
            b = io.BytesIO(); Image.fromarray(np.stack(ch, -1).astype(np.uint8)).save(b, "JPEG", quality=90); BASE[w, h].append(base64.b64encode(b.getvalue()[2:]).decode())


def picture(*key):
    """A JPEG no cache has seen: one of the base pictures with a comment of its own. vLLM recognises pictures by the bytes of the file."""
    r = random.Random(":".join(map(str, (a.seed, "pic", *key)))); note = f"{a.seed}:{':'.join(map(str, key))}:{r.random()}".encode()
    note += b" " * (-(6 + len(note)) % 3)  # so that the head is a whole number of base64 groups
    head = b"\xff\xd8\xff\xfe" + (len(note) + 2).to_bytes(2, "big") + note
    return '{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,' + base64.b64encode(head).decode() + r.choice(BASE[r.choice(SIZES)]) + '"}}'


def chat(kind, i, images, new, out):
    """Turn i % TURNS of user i // TURNS: the pictures, then the questions so far. Earlier answers are fixed text, the same on every server."""
    conv, turn = divmod(i, a.turns if kind == "req" else 1); r = random.Random(f"{a.seed}:len:{kind}:{i}")
    if kind == "req" and a.images_min: images = random.Random(f"{a.seed}:pics:{conv}").randint(a.images_min, images)
    if a.range < 1: out = r.randint(max(1, round(out * a.range)), out)
    ask = lambda t: '{"type":"text","text":"' + enc(ids(new, kind, conv, t)) + '"}'
    m = ['{"role":"user","content":[' + ",".join([*(picture(kind, conv, k) for k in range(images)), ask(0)]) + "]}"]
    for t in range(1, turn + 1): m += ['{"role":"assistant","content":"' + enc(ids(out, kind, conv, t, "answer")) + '"}', '{"role":"user","content":[' + ask(t) + "]}"]
    return f'{{"model":{json.dumps(a.model)},"max_tokens":{out},"ignore_eos":true,"temperature":0,"stream":true,"stream_options":{{"include_usage":true}},"messages":[{",".join(m)}]}}'.encode()


POOL = {}


def numbered(n, k):
    """A text of about n tokens for requests with many of them. Its number comes first, so no cache has seen it. The rest is one of a few prepared pieces, or the client would be the slow part."""
    if n not in POOL: POOL[n] = [enc(ids(max(1, n - 15), "piece", n, x, seed=0)) for x in range(min(256, max(16, 8192 // n)))]
    return f"Document {k}: {POOL[n][k * 7919 % len(POOL[n])]}"


PRE = {n: enc(ids(n, "prefix", n, seed=0)) for n in {a.prefix, a.inject_prefix if a.inject_rate else 0} if n}


def body(kind, i, prefix, new, out, batch=1):
    if kind == "req" and a.images: return chat(kind, i, a.images, new, out)
    if kind == "inj" and a.inject_images: return chat(kind, i, a.inject_images, new, out)

    def one(j):
        if TOK and batch > 2: return '"' + PRE.get(prefix, "") + numbered(new, (a.seed + 1) * 10**9 + (kind == "side") * 5 * 10**8 + i * batch + j) + '"'
        parts = [p for p in (PRE.get(prefix), enc(ids(new, kind, i, j))) if p]
        return '"' + "".join(parts) + '"' if TOK else "[" + ",".join(parts) + "]"
    if kind == "req" and a.range < 1:
        r = random.Random(f"{a.seed}:len:{i}"); new, out = (r.randint(max(1, round(n * a.range)), n) for n in (new, out))
    if a.embed and kind != "side": return f'{{"model":{json.dumps(a.model)},"encoding_format":"base64","input":[{",".join(one(j) for j in range(batch))}]}}'.encode()
    p = one(0) if batch == 1 else "[" + ",".join(one(j) for j in range(batch)) + "]"
    s = ',"stream":true,"stream_options":{"include_usage":true}' if batch == 1 else ""
    lp = f',"logprobs":{a.logprobs}' if a.logprobs else ""
    return f'{{"model":{json.dumps(a.model)},"max_tokens":{out},"ignore_eos":true,"temperature":0{lp}{s},"prompt":{p}}}'.encode()


async def send(s, data, stream=True, rank=None):
    """One request: [start, [chunk times], tokens out, tokens in, cached tokens, error]."""
    t0, ts, u, err, buf = now(), [], {}, "", b""
    try:
        path = "chat/completions" if b'"messages":[' in data else "embeddings" if b'"encoding_format":' in data[:200] else "completions"
        async with s.post(URL + path, data=data, headers=HDR if rank is None else {**HDR, "X-data-parallel-rank": str(rank)}) as r:
            if r.status != 200:
                err = f"HTTP {r.status}: {(await r.text())[:200]}"
            elif not stream:
                d = await r.read(); ts.append(now()); u = json.loads(d)["usage"]
            else:
                while chunk := await r.content.readany():
                    t = now(); buf += chunk
                    *events, buf = buf.split(b"\n\n")
                    for e in events:
                        if e.startswith(b"data: [DONE]"): continue
                        if b'"choices":[]' in e: u = json.loads(e[6:])["usage"]
                        elif b'"delta":{"role":' in e: continue  # chat opens with a chunk that has no token
                        elif b'"choices":[' in e: ts.append(t)
                        else: err = e[:200].decode(errors="replace")
                if not (u and ts) and not err: err = "stream ended early"
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError) as e:
        err = f"{type(e).__name__}: {e}"[:200]
    return [t0, ts, u.get("completion_tokens", 0), u.get("prompt_tokens", 0), (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, err]


def session(limit=0):
    # The server closes a connection after 5 idle seconds (vLLM's default). Dropping it earlier avoids sending a request into one that is just closing.
    return aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=limit, keepalive_timeout=4), timeout=aiohttp.ClientTimeout(total=a.timeout), read_bufsize=2**20)


async def warm():
    """Put every shared prefix on every engine, then prove it with a second round."""
    out = {}
    async with session() as s:
        for n in PRE:
            for k in range(2):
                rs = [await send(s, body("warm", f"{n}.{k}.{e}", n, 16, 2), rank=e if a.engines > 1 else None) for e in range(a.engines)]
                if bad := [r[5] for r in rs if r[5]]: sys.exit(f"warm-up failed: {bad[0]}")
            out[n] = [r[4] for r in rs]
    return out


def arrivals(rate, dist, n, *key):
    r, t, out = random.Random(":".join(map(str, (a.seed, "arrivals", *key)))), 0.0, []
    for _ in range(n):
        out.append(t); t += r.expovariate(rate) if dist == "poisson" else 1 / rate
    return out


def client(rank, nxt, begin, stop, q):
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: never outlive the main process
    async def run():
        reqs, inj, lag, side = [], [], [], []
        loop_c = a.c // a.procs + (rank < a.c % a.procs)

        def take():
            with nxt.get_lock():
                i = nxt.value; nxt.value += 1
            return i

        async def slot(s, user):
            await asyncio.sleep(user * gap)
            own = session(1) if a.sticky else None
            while (k := take() * a.turns) < a.prompts:
                for i in range(k, k + a.turns): reqs.append([i, *await send(own or s, bodies(i), a.batch == 1 and not a.embed)])
            if own: await own.close()

        async def beside(s, k):
            r = random.Random(f"{a.seed}:pause:{k}")
            while not stop.is_set():
                side.append([k, *await send(s, body("side", k, 0, a.side_new, a.side_out, a.side_batch), False)]); k += a.side_c
                if a.side_pause: await asyncio.sleep(r.random() * a.side_pause / 1e3)

        async def beside_at_rate(s):
            live = []
            for k, t in enumerate(arrivals(a.side_rate, "poisson", int(a.timeout * a.side_rate), "side")):
                if k % a.procs != rank: continue
                await asyncio.sleep(max(0, begin.value + t - now()))
                if stop.is_set(): break
                async def one(k=k): side.append([k, *await send(s, body("side", k, 0, a.side_new, a.side_out, a.side_batch), False)])
                live.append(asyncio.create_task(one()))
            await asyncio.gather(*live)

        async def at(s, t, i, data, sink, sched):
            await asyncio.sleep(max(0, begin.value + t - now()))
            if not stop.is_set(): sink.append([i, *await send(s, data), begin.value + t])

        async def ticker():
            while True:
                t = now(); await asyncio.sleep(.005); lag.append(now() - t - .005)

        cache = {}
        def bodies(i): return cache.pop(i, None) or body("req", i, a.prefix, a.new, a.out, a.batch)
        async with session() as s:
            tasks, inject = [], []
            if a.rate:
                tasks = [(t, i, body("req", i, a.prefix, a.new, a.out, a.batch)) for i, t in enumerate(arrivals(a.rate, a.dist, a.prompts, "main")) if i % a.procs == rank]
            elif not a.prefix and not a.images and a.prompts * a.new * a.batch < 2e7:
                cache = {i: body("req", i, a.prefix, a.new, a.out, a.batch) for i in range(a.prompts)}
            if a.inject_rate and rank == 0:
                n = int(a.timeout * a.inject_rate)
                inject = [(t, i) for i, t in enumerate(arrivals(a.inject_rate, "constant", n, "inject"))]
            if TOK and a.batch > 2: [numbered(n, 0) for n in range(max(1, round(a.new * a.range)), a.new + 1)]
            if TOK and (a.side_c or a.side_rate): numbered(a.side_new, 0)
            q.put("ready")
            while not begin.value: await asyncio.sleep(.01)
            await asyncio.sleep(max(0, begin.value - now()))
            c0, tick = sum(resource.getrusage(resource.RUSAGE_SELF)[:2]), asyncio.create_task(ticker())

            async def injector():
                live = []
                for t, i in inject:
                    data = body("inj", i, a.inject_prefix, a.inject_new, a.inject_out)
                    await asyncio.sleep(max(0, begin.value + t - now()))
                    if stop.is_set(): break
                    live.append(asyncio.create_task(at(s, t, i, data, inj, True)))
                await asyncio.gather(*live)
            bg = asyncio.gather(injector(), *([beside_at_rate(s)] if a.side_rate else []), *(beside(s, k) for k in range(rank, a.side_c, a.procs)))
            await asyncio.gather(*([at(s, t, i, d, reqs, True) for t, i, d in tasks] if a.rate else [slot(s, rank + a.procs * j) for j in range(loop_c)]))
            wall, cpu = now() - begin.value, sum(resource.getrusage(resource.RUSAGE_SELF)[:2]) - c0
            q.put("done"); await bg; tick.cancel()
        return dict(reqs=reqs, inj=inj, side=side, lag=sorted(lag), cpu=cpu / wall)
    q.put(asyncio.run(run()))


HZ = os.sysconf("SC_CLK_TCK")
def server_usage():
    """CPU seconds per process and per thread, resident memory and thread count of the server's process group."""
    procs, threads = {}, {}
    for p in filter(str.isdigit, os.listdir("/proc")) if a.pgid else ():
        try:
            f = open(f"/proc/{p}/stat").read(); r = f[f.rindex(")") + 2:].split()
            if int(r[2]) != a.pgid: continue
            name = open(f"/proc/{p}/cmdline").read().replace("\0", " ").strip()[:60]
            procs[p] = [name, (int(r[11]) + int(r[12])) / HZ, int(r[17]), int(r[21]) * os.sysconf("SC_PAGE_SIZE") / 2**20]
            for t in os.listdir(f"/proc/{p}/task"):
                f = open(f"/proc/{p}/task/{t}/stat").read(); r = f[f.rindex(")") + 2:].split()
                threads[p, t] = [f[f.index("(") + 1:f.rindex(")")], (int(r[11]) + int(r[12])) / HZ]
        except (OSError, ValueError): pass
    return procs, threads


def q_(v, *qs, scale=1e3):
    v = sorted(v)
    return [round(v[min(len(v) - 1, int(x * len(v)))] * scale, 3) for x in qs] if v else None


def stats(rs):
    ok = [r for r in rs if not r[6]]
    ttft = [r[2][0] - r[1] for r in ok]; e2e = [r[2][-1] - r[1] for r in ok]
    tpot = [(r[2][-1] - r[2][0]) / (r[3] - 1) for r in ok if r[3] > 1 and len(r[2]) > 1]
    gaps = [y - x for r in ok for x, y in zip(r[2], r[2][1:])]
    d = {k: dict(zip(("p50", "p90", "p99", "max"), q_(v, .5, .9, .99, 1) or (), strict=False), mean=round(sum(v) / len(v) * 1e3, 3)) for k, v in
         (("ttft_ms", ttft), ("tpot_ms", tpot), ("itl_ms", gaps), ("e2e_ms", e2e)) if v}
    if gaps: d["tokens_per_chunk"] = round(sum(r[3] for r in ok) / sum(len(r[2]) for r in ok), 3)
    if lat := [r[1] - r[7] for r in rs if len(r) > 7]: d["send_delay_ms_p99"] = q_(lat, .99)[0]
    return d


def main():
    if a.images or a.inject_images: photos()
    cached = asyncio.run(warm())
    ctx = mp.get_context("fork"); nxt, begin, stop, q = ctx.Value("q", 0), ctx.Value("d", 0.0), ctx.Event(), ctx.Queue()
    ps = [ctx.Process(target=client, args=(k, nxt, begin, stop, q)) for k in range(a.procs)]
    [p.start() for p in ps]
    for _ in ps: assert q.get(timeout=300) == "ready"
    nv = []
    if a.gpus:
        import pynvml; pynvml.nvmlInit(); nv = [pynvml.nvmlDeviceGetHandleByIndex(int(g)) for g in a.gpus.split(",")]
    u0, t0 = server_usage(), now(); begin.value = t0 + .2
    parts, done, util = [], 0, []
    while len(parts) < a.procs:
        try: m = q.get(timeout=.25)
        except mp.queues.Empty:
            if any(p.exitcode for p in ps): sys.exit("a client process died")
            if nv and not stop.is_set(): util.append([pynvml.nvmlDeviceGetUtilizationRates(h).gpu for h in nv])
            continue
        if m == "done":
            done += 1
            if done == a.procs: stop.set(); u1, t1 = server_usage(), now()
        else: parts.append(m)
    [p.join() for p in ps]
    rs = sorted(r for p in parts for r in p["reqs"]); inj = [r for p in parts for r in p["inj"]]; side = sorted(r for p in parts for r in p["side"])
    ok = [r for r in rs if not r[6]]; bad = [r[6] for r in rs + inj + side if r[6]]
    out = dict(tag=a.tag, **{k: v for k, v in vars(a).items() if k in ("prefix", "new", "out", "c", "rate", "batch", "inject_rate", "logprobs", "prompts", "procs", "seed", "range", "images", "images_min", "image_size", "turns", "sticky", "inject_images", "arrive", "embed", "side_c", "side_rate", "side_pause", "side_batch", "side_new", "side_out")}, text=bool(a.text),
               failed=len(bad), error=bad[0] if bad else "")
    if ok:
        first, last = begin.value, max(r[2][-1] for r in ok); dur = last - first
        tin, tout = sum(r[4] for r in ok), sum(r[3] for r in ok)
        out |= dict(duration_s=round(dur, 3), req_s=round(len(ok) * a.batch / dur, 3), out_tok_s=round(tout / dur, 1), total_tok_s=round((tin + tout) / dur, 1))
        ends = sorted(r[2][-1] for r in ok); lo, hi = (max(ends[a.c - 1], first + gap * a.c), max(r[1] for r in ok)) if a.c and len(ok) > a.c else (0, 0)
        if hi > lo:  # every user is there, as many requests as users have finished, and nobody has run out of work
            tok = sum(r[3] * sum(lo < t <= hi for t in r[2]) / len(r[2]) for r in ok)
            out["steady"] = dict(s=round(hi - lo, 3), req_s=round(sum(lo < t <= hi for t in ends) * a.batch / (hi - lo), 3), out_tok_s=round(tok / (hi - lo), 1))
            if gap:  # the time before everyone was there does not count
                s = out["steady"]; out |= dict(whole={k: out[k] for k in ("req_s", "out_tok_s", "total_tok_s")}, req_s=s["req_s"], out_tok_s=s["out_tok_s"], total_tok_s=round(s["req_s"] / a.batch * (tin + tout) / len(ok), 1))
        out |= stats(rs)
        out |= dict(prompt_tokens=[min(r[4] for r in ok), max(r[4] for r in ok)], hit_rate=round(sum(r[5] for r in ok) / tin, 4), warm_cached=cached)
    if inj: out["injected"] = dict(n=len(inj), **stats(inj))
    if side and ok: out["side"] = dict(n=len(side), prompts_s=round(sum(not r[6] and r[2][-1] <= last for r in side) * a.side_batch / dur, 1), **stats(side))
    procs, thr = u1; n = t1 - t0 - .2
    use = sorted(((round((v[1] - u0[0].get(k, v)[1]) / n, 3), v[0]) for k, v in procs.items()), reverse=True)
    tu = sorted(((round((v[1] - u0[1].get(k, [0, 0])[1]) / n, 3), v[0]) for k, v in thr.items()), reverse=True)
    lag = [x for p in parts for x in p["lag"]]
    out |= dict(server=dict(cores=round(sum(c for c, _ in use), 2), procs=len(procs), threads=sum(v[2] for v in procs.values()), rss_mib=round(sum(v[3] for v in procs.values())),
                            by_proc=[x for x in use if x[0] > .02][:12], by_thread=[x for x in tu if x[0] > .02][:20]) if a.pgid else None,
                gpu_util=[round(sum(c) / len(c)) for c in zip(*util)] or None,
                client=dict(cores=[round(p["cpu"], 2) for p in parts], loop_lag_ms_p99=q_(lag, .99)[0] if lag else None, busy=max(p["cpu"] for p in parts) > .7))
    print(json.dumps(out))
    if a.raw:
        with gzip.open(a.raw, "wt") as f: json.dump(dict(args=vars(a), begin=begin.value, reqs=rs, injected=inj, side=side), f)
    sys.exit(bool(bad) or not ok)


if __name__ == "__main__": main()
