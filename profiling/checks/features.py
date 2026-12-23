"""Features beside plain requests, on real servers: metrics, traces, KV events, LoRA, cache resets, sleep and wake, pausing, automatic length, a
mixture-of-experts model. Run it for stock and for the fork and compare the two JSON files. Run make_models.py first.

features.py NAME GPUS PORT OUT.json [TREE]: NAME is P<n> or FT<n>, for example FT2 0,1 9000 ft2.json; TREE is another copy of the fork's Python files.
PART=admin,auto,moe picks parts. OUT.json must be an absolute path. A server needs about 2 GB of memory per GPU.
The first start of the mixture-of-experts model can take many minutes, because FlashInfer compiles its kernels then."""
import asyncio, collections, json, os, re, signal, socket, subprocess as sp, sys, threading, time, http.server, glob, gzip
from pathlib import Path
import aiohttp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scout")); import runner; from paths import CHECK_MODELS, small_model
S = str(CHECK_MODELS); name, gpus, port, outf = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; tree = sys.argv[5] if len(sys.argv) > 5 else ""
BASE = small_model(); n = len(gpus.split(",")); out = {}; U = f"http://127.0.0.1:{port}"
spans = collections.Counter()
class Col(http.server.BaseHTTPRequestHandler):
    def do_POST(s):
        b = s.rfile.read(int(s.headers["Content-Length"])); b = gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b; spans["llm_request"] += b.count(b"llm_request"); s.send_response(200); s.end_headers()
    def log_message(s, *a): pass
col = http.server.ThreadingHTTPServer(("127.0.0.1", port + 1), Col); threading.Thread(target=col.serve_forever, daemon=True).start()
events = collections.Counter()
def listen(rank):
    import zmq
    s = zmq.Context.instance().socket(zmq.SUB); s.connect(f"tcp://127.0.0.1:{port + 10 + rank}"); s.setsockopt(zmq.SUBSCRIBE, b""); s.setsockopt(zmq.RCVTIMEO, 500)
    while True:
        try: m = s.recv_multipart(); events[rank] += m[-1].count(b"BlockStored")
        except zmq.Again: pass
for r in range(n): threading.Thread(target=listen, args=(r,), daemon=True).start()
def start(tag, model, args, env):
    py, e, a = runner.config(name); e = e | env | ({"PYTHONPATH": tree} if tree else {})
    cmd = [py, "-m", "vllm.entrypoints.cli.main", "serve", model, "--served-model-name", "m", "--port", str(port), "--no-enable-log-requests", "--disable-uvicorn-access-log", "--enable-prompt-tokens-details", "--gpu-memory-utilization", "0.28", *a, *(["--data-parallel-size", str(n)] if n > 1 else []), *args]
    log = outf.replace(".json", f".{tag}.log"); t0 = time.time()
    p = sp.Popen(cmd, env=runner.base_env(gpus) | e | {"VLLM_SERVER_DEV_MODE": "1"} | ({"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1"} if name[-1] == "1" else {}), stdout=open(log, "w"), stderr=sp.STDOUT, stdin=sp.DEVNULL, start_new_session=True, cwd="/"); opened = None
    import urllib.request
    while True:
        if opened is None:
            try: socket.create_connection(("127.0.0.1", port), .2).close(); opened = time.time() - t0
            except OSError: pass
        try:
            if urllib.request.urlopen(U + "/health", timeout=1).status == 200: break
        except OSError: pass
        if p.poll() is not None or time.time() - t0 > 1500: stop(p); raise RuntimeError(f"{tag} did not start, see {log}")
        time.sleep(.05)
    out[f"{tag}: port opened before ready"] = f"{time.time() - t0 - opened:.1f} s"; return p
def stop(p):
    for sig, t in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try: os.killpg(p.pid, sig)
        except ProcessLookupError: return
        try: p.wait(t)
        except sp.TimeoutExpired: continue
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        return
def mem():
    q = sp.run(["nvidia-smi", "-i", gpus, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(); return list(map(int, q))
async def post(s, path, body=None, **k):
    try:
        async with s.post(U + path, json=body, **k) as r:
            t = await r.text()
            try: return r.status, json.loads(t)
            except ValueError: return r.status, t
    except Exception as e: return 0, type(e).__name__
async def get(s, path):
    async with s.get(U + path) as r: return await r.text()
async def ask(s, prompt, rank=None, model="m", tokens=12, **k):
    st, r = await post(s, "/v1/completions", dict(model=model, prompt=prompt, max_tokens=tokens, temperature=0, ignore_eos=True) | k, headers={"X-data-parallel-rank": str(rank)} if rank is not None and n > 1 else {})
    return (r["choices"][0]["text"], (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"), r["choices"][0]["finish_reason"]) if st == 200 else (f"HTTP {st} {str(r)[:120]}", None, None)
def total(text, metric, **lab): return sum(float(l.rsplit(" ", 1)[1]) for l in text.splitlines() if l.startswith(metric + "{") and all(f'{k}="{v}"' in l for k, v in lab.items()))
Q = [f"Question {i}: what is {i} plus {i}? Answer:" for i in range(8)]; LONG = "The quick brown fox jumps over the lazy dog. " * 30
async def admin():
    conn = lambda: aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=True), timeout=aiohttp.ClientTimeout(total=60))
    async with conn() as s:
        a = await asyncio.gather(*(ask(s, Q[i % 8], i % n) for i in range(48))); out["48 requests answered"] = sum(x[2] == "length" for x in a); await asyncio.sleep(1.2)
        ms = await asyncio.gather(*(get(s, "/metrics") for _ in range(12))); f = lambda t: dict(finished=total(t, "vllm:request_success_total"), by_gpu=[total(t, "vllm:request_success_total", engine=r) for r in range(n)], tokens=total(t, "vllm:generation_tokens_total"), http=total(t, "http_requests_total", handler="/v1/completions"), blocks=re.findall(r'num_gpu_blocks="(\w+)"', t)[:1])
        out["metrics after them"] = f(ms[0]); out["12 scrapes agree"] = len({json.dumps(f(t)) for t in ms}) == 1
        base = {(r, q): (await ask(s, q, r))[0] for r in range(n) for q in Q}; out["answers"] = [base[0, q] for q in Q]; out["both GPUs agree"] = all(base[0, q] == base[r, q] for r in range(n) for q in Q)
        lo = {(r, q): (await ask(s, q, r, model="lora0"))[0] for r in range(n) for q in Q}; out["lora0 answers"] = [lo[0, q] for q in Q]; out["lora0 same on both GPUs"] = all(lo[0, q] == lo[r, q] for r in range(n) for q in Q)
        out["load lora1"] = (await post(s, "/v1/load_lora_adapter", dict(lora_name="lora1", lora_path=S + "/lora1")))[0]
        got = collections.Counter()
        for i in range(24 * (name[-1] == "1")): got[(await ask(s, Q[0], i % n, model="lora1"))[0][:60]] += 1
        out["lora1 answers of 24"] = dict(got.most_common(3))
        for r in range(n): await ask(s, LONG, r)
        out["cached tokens before reset"] = [(await ask(s, LONG, r))[1] for r in range(n)]; out["reset_prefix_cache"] = (await post(s, "/reset_prefix_cache"))[0]; out["cached tokens after reset"] = [(await ask(s, LONG, r))[1] for r in range(n)]
        out["reset_mm_cache, reset_encoder_cache"] = [(await post(s, x))[0] for x in ("/reset_mm_cache", "/reset_encoder_cache")]
        m0 = mem(); st = (await post(s, "/sleep?level=1"))[0]; m1 = mem(); sl = await get(s, "/is_sleeping"); w = (await post(s, "/wake_up"))[0]; m2 = mem()
        out["sleep, is_sleeping, wake_up"] = [st, sl, w]; out["GPU memory freed by sleep, MiB"] = [a - b for a, b in zip(m0, m1)]; out["taken back"] = [b - a for a, b in zip(m1, m2)]
        af = {(r, q): (await ask(s, q, r))[0] for r in range(n) for q in Q}; out["same answers after sleep"] = sum(af[k] == base[k] for k in af); out["of"] = len(af)
        for mode in ("wait", "abort", "keep"):
            t = [asyncio.create_task(ask(s, f"Story {i}", i % n, tokens=400)) for i in range(6)]; await asyncio.sleep(.6); p = (await post(s, f"/pause?mode={mode}"))[0]; paused = await get(s, "/is_paused"); late = [asyncio.create_task(ask(s, "New", r)) for r in range(n)]; await asyncio.sleep(.5)
            ended = collections.Counter(str(x.result()[2]) for x in t if x.done()); held = sum(not x.done() for x in late); re_ = (await post(s, "/resume"))[0]; r2 = await asyncio.wait_for(asyncio.gather(*t, *late), 60)
            out[f"pause {mode}"] = dict(status=[p, re_], paused=paused, ended_while_paused=dict(ended), new_requests_held=held, finally_=dict(collections.Counter(str(x[2]) for x in r2)))
        out["alive at the end"] = (await ask(s, Q[0]))[2]
        before = sum(events.values()); await asyncio.sleep(6)
        out["llm_request spans > 48"] = spans["llm_request"] > 48; out["BlockStored events per GPU > 0"] = [events[r] > 0 for r in range(n)]
async def auto():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as s:
        ml = json.loads(await get(s, "/v1/models"))["data"][0]["max_model_len"]; out["auto length reported"] = ml
        a = await asyncio.gather(*(ask(s, [7] * (ml + 100), r, tokens=4) for r in range(n))); out["prompt longer than it"] = sorted({x[0][:95] for x in a}); b = await asyncio.gather(*(ask(s, "Hi", r) for r in range(n) for _ in range(4))); out["short ones afterwards"] = dict(collections.Counter(x[2] or x[0] for x in b))
async def moe():
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=90)) as s:
        P = [[(i * 37 + j * j) % 40000 + 10 for j in range(40 + 13 * i)] for i in range(12)]
        one = {(r, i): (await ask(s, p, r, tokens=24))[0] for r in range(n) for i, p in enumerate(P)}; out["moe answers"] = [one[0, i] for i in range(len(P))]; out["moe both GPUs agree"] = sum(one[0, i] == one[n - 1, i] for i in range(len(P)))
        many = await asyncio.gather(*(ask(s, P[i % 12], i % n, tokens=200) for i in range(240))); out["moe 240 at once"] = dict(collections.Counter(x[2] if x[2] else x[0][:80] for x in many))
        again = {(r, i): (await ask(s, p, r, tokens=24))[0] for r in range(n) for i, p in enumerate(P)}; out["moe same answers afterwards"] = sum(again[k] == one[k] for k in one)
KV = ["--kv-cache-memory-bytes", "300000000", "--max-num-seqs", "64", "--max-num-batched-tokens", "4096"]; which = (os.environ.get("PART") or "admin,auto,moe").split(",")
parts = {"admin": (BASE, KV + ["--max-model-len", "4096", "--enable-sleep-mode", "--enable-lora", "--max-loras", "2", "--max-lora-rank", "8", "--lora-modules", f"lora0={S}/lora0", "--otlp-traces-endpoint", f"http://127.0.0.1:{port + 1}/v1/traces", "--kv-events-config", json.dumps(dict(enable_kv_cache_events=True, publisher="zmq", endpoint=f"tcp://*:{port + 10}"))], {"OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf"}, admin),
         "auto": (BASE, ["--kv-cache-memory-bytes", "20000000", "--max-num-seqs", "16", "--max-model-len", "auto"], {}, auto), "moe": (S + "/moe", KV + ["--max-model-len", "4096"], {}, moe)}
for tag in which:
    model, args, env, f = parts[tag]; p = None
    try: p = start(tag, model, args, env); asyncio.run(asyncio.wait_for(f(), 200))
    except Exception as e: out[f"{tag}: FAILED"] = f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        if p: out[f"{tag}: process alive"] = p.poll() is None; stop(p)
    json.dump(out, open(outf, "w"), indent=1)
os._exit(0)
