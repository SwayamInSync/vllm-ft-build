"""Ground truth for lcclient.py: fixed first-token delay and token gap, one stall of known length, hashes of every prompt seen.
mock_server.py PORT TTFT_MS GAP_MS [STALL_EVERY STALL_MS]"""
import asyncio, base64, hashlib, io, json, sys
from PIL import Image
from aiohttp import web
port, ttft, gap = int(sys.argv[1]), float(sys.argv[2]) / 1e3, float(sys.argv[3]) / 1e3
every, stall = (int(sys.argv[4]), float(sys.argv[5]) / 1e3) if len(sys.argv) > 4 else (0, 0)
seen, live, peak, count, chats = [], 0, 0, 0, []
async def comp(req):
    global live, peak, count
    d = json.loads(await req.read()); live += 1; peak = max(peak, live); count += 1; k = count
    seen.append((req.headers.get("X-data-parallel-rank"), hashlib.md5(json.dumps(d["prompt"]).encode()).hexdigest(), len(d["prompt"])))
    n = d["max_tokens"]; loop = asyncio.get_running_loop(); t = loop.time() + ttft
    if not d.get("stream"):
        b = len(d["prompt"]); await asyncio.sleep(ttft + gap * (n - 1)); live -= 1
        return web.json_response({"choices": [{}] * b, "usage": {"prompt_tokens": sum(map(len, d["prompt"])), "completion_tokens": n * b}})
    r = web.StreamResponse(headers={"Content-Type": "text/event-stream"}); await r.prepare(req)
    for i in range(n):
        await asyncio.sleep(max(0, t - loop.time())); t += gap
        if every and k % every == 0 and i == n // 2: t += stall
        await r.write(b'data: {"id":"x","choices":[{"index":0,"text":"a"}]}\n\n')
    p = len(d["prompt"])
    await r.write(b'data: ' + json.dumps({"id": "x", "choices": [], "usage": {"prompt_tokens": p, "completion_tokens": n, "prompt_tokens_details": {"cached_tokens": p // 16 * 16 - 16}}}, separators=(",", ":")).encode() + b'\n\ndata: [DONE]\n\n')
    live -= 1; return r
async def chat(req):
    """Chat with pictures: records which pictures and texts came, on which connection, and when. Opens with a chunk without a token, as vLLM does."""
    d = json.loads(await req.read()); t = asyncio.get_running_loop().time(); parts = [c for m in d["messages"] if m["role"] == "user" for c in m["content"]]; n = d.get("max_tokens") or d["max_completion_tokens"]
    pics = [base64.b64decode(c["image_url"]["url"].split(",", 1)[1], validate=True) for c in parts if c["type"] == "image_url"]
    chats.append(dict(pics=pics, texts=[c["text"] for c in parts if c["type"] == "text"], roles=[m["role"] for m in d["messages"]], port=req.transport.get_extra_info("peername")[1], out=n))
    r = web.StreamResponse(headers={"Content-Type": "text/event-stream"}); await r.prepare(req)
    for i in range(n):
        await asyncio.sleep(max(0, t + ttft + i * gap - asyncio.get_running_loop().time()))
        await r.write((b'data: {"id":"x","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}\n\n' if not i else b"") + b'data: {"id":"x","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n')
    await r.write(b'data: ' + json.dumps({"id": "x", "choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": n}}, separators=(",", ":")).encode() + b'\n\ndata: [DONE]\n\n'); return r
async def dumpchat(req):  # decoded only now: doing it during the run would disturb the timing
    x = [{**c, "pics": [hashlib.md5(p).hexdigest() for p in c["pics"]], "sizes": [Image.open(io.BytesIO(p)).convert("RGB").size for p in c["pics"]]} for c in chats]; chats.clear(); return web.json_response(x)
async def dump(req): 
    global peak
    x = {"seen": list(seen), "peak": peak}; seen.clear(); peak = 0; return web.json_response(x)
app = web.Application(client_max_size=2**28); app.router.add_post("/v1/completions", comp); app.router.add_get("/dump", dump); app.router.add_post("/v1/chat/completions", chat); app.router.add_get("/dumpchat", dumpchat)
web.run_app(app, port=port, print=None)
