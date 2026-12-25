"""Check lcclient.py against mock_server.py, where every answer is known. Run: python test_client.py TOKENIZER_DIR"""
import json, subprocess as sp, sys, time, urllib.request
PY, ok = sys.executable, True
def check(name, cond, got):
    global ok; ok &= bool(cond); print("PASS" if cond else "FAIL", name, got, flush=True)
def near(x, want, tol): return abs(x - want) <= tol
def mock(port, *args):
    p = sp.Popen([PY, "mock_server.py", str(port), *map(str, args)])
    for _ in range(100):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/dump").read(); return p
        except OSError: time.sleep(.05)
def dump(port): return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/dump").read())
def run(port, *args, rc=0):
    r = sp.run([PY, "lcclient.py", "--port", str(port), "--model", "m", "--arrive", "0", *map(str, args)], capture_output=True, text=True)
    assert r.returncode == rc, (r.returncode, r.stdout[-500:], r.stderr[-1500:]); return json.loads(r.stdout) if r.stdout else r.stderr
m = [mock(8191, 50, 10), mock(8192, 50, 10, 10, 300)]
try:
    base = ("--prefix", 1000, "--new", 50, "--out", 11, "--c", 8, "--prompts", 160)
    seen = []
    for procs in (1, 4):
        d = run(8191, *base, "--procs", procs, "--engines", 2); s = dump(8191); seen.append(sorted(x[1] for x in s["seen"][4:]))
        check(f"procs={procs} first token 50 ms", near(d["ttft_ms"]["p50"], 50, 3), d["ttft_ms"])
        check(f"procs={procs} gap 10 ms", near(d["itl_ms"]["p50"], 10, .5) and near(d["tpot_ms"]["mean"], 10, .3), (d["itl_ms"], d["tpot_ms"]))
        check(f"procs={procs} end to end 150 ms", near(d["e2e_ms"]["mean"], 150, 4), d["e2e_ms"])
        check(f"procs={procs} rate is 8/0.15 s", near(d["req_s"], 8 / .15, 3) and near(d["steady"]["req_s"], 8 / .15, 3), (d["req_s"], d["steady"]))
        check(f"procs={procs} token rate", near(d["out_tok_s"], d["req_s"] * 11, 1) and near(d["steady"]["out_tok_s"], 8 / .15 * 11, 35) and near(d["total_tok_s"], d["req_s"] * 1061, 60), (d["out_tok_s"], d["steady"], d["total_tok_s"]))
        check(f"procs={procs} concurrency 8", s["peak"] == 8, s["peak"])
        check(f"procs={procs} 160 requests, warm-up on engines 0 and 1 twice", len(s["seen"]) == 164 and [x[0] for x in s["seen"][:4]] == ["0", "1", "0", "1"], len(s["seen"]))
        check(f"procs={procs} prompt length and hit rate", d["prompt_tokens"] == [1050, 1050] and near(d["hit_rate"], 1024 / 1050, .001), (d["prompt_tokens"], d["hit_rate"]))
    check("the same prompts for 1 and 4 processes, all different", seen[0] == seen[1] and len(set(seen[0])) == 160, len(set(seen[0])))
    for procs in (1, 4):
        d = run(8191, *base, "--procs", procs, "--arrive", .8); s = dump(8191)
        check(f"procs={procs}: 8 users arrive over 0.8 s, the rate is taken once all are there", near(d["req_s"], 8 / .15, 3) and near(d["out_tok_s"], 8 / .15 * 11, 35) and d["whole"]["req_s"] < 8 / .15 - 4 and s["peak"] == 8 and sorted(x[1] for x in s["seen"][-160:]) == seen[0], (d["req_s"], d["whole"], s["peak"]))
    dump(8191); got = []
    for procs in (1, 3):
        d = run(8191, "--new", 100, "--out", 20, "--c", 8, "--prompts", 200, "--range", .8, "--procs", procs); s = dump(8191); got.append(sorted(x[1:] for x in s["seen"]))
    n = [x[1] for x in got[0]]
    check("lengths vary over 80-100% and match for 1 and 3 processes", got[0] == got[1] and min(n) == 80 and max(n) == 100 and near(sum(n) / len(n), 90, 2) and near(d["out_tok_s"] / d["req_s"], 18, .5), (min(n), max(n), sum(n) / len(n), d["out_tok_s"] / d["req_s"]))
    d = run(8192, "--new", 50, "--out", 40, "--c", 4, "--prompts", 40, "--procs", 2)
    check("a 300 ms stall shows as the longest gap", near(d["itl_ms"]["max"], 310, 5) and near(d["itl_ms"]["p50"], 10, .5), d["itl_ms"])
    dump(8191); t = time.time(); d = run(8191, "--new", 50, "--out", 101, "--c", 4, "--prompts", 16, "--inject-rate", 5, "--inject-prefix", 3000, "--inject-new", 10, "--inject-out", 2); s = dump(8191)
    check("5 injected prompts per second while 4 streams run 4.2 s", d["injected"]["n"] in (21, 22) and sum(x[2] == 3010 for x in s["seen"]) == d["injected"]["n"] and len(s["seen"]) == 18 + d["injected"]["n"], d["injected"]["n"])
    check("injected prompts stay out of the main numbers", near(d["req_s"], 4 / 1.05, .1) and near(d["ttft_ms"]["p50"], 50, 3) and d["prompt_tokens"] == [50, 50], (d["req_s"], d["prompt_tokens"]))
    d = run(8191, "--new", 50, "--out", 2, "--rate", 100, "--dist", "constant", "--prompts", 200, "--procs", 2)
    check("open loop at 100 req/s", near(d["duration_s"], 199 / 100 + .06, .03) and d["send_delay_ms_p99"] < 5, (d["duration_s"], d["send_delay_ms_p99"]))
    d = run(8191, "--new", 50, "--out", 2, "--rate", 100, "--prompts", 1000, "--procs", 2)
    check("Poisson at 100 req/s", near(d["req_s"], 100, 10), d["req_s"])
    d = run(8191, "--new", 32, "--out", 1, "--batch", 64, "--c", 4, "--prompts", 80); s = dump(8191)
    check("64 prompts per request count as 64", near(d["req_s"], 4 * 64 / .05, 500) and s["seen"][-1][2] == 64, d["req_s"])
    d = run(8191, "--new", 50, "--out", 11, "--c", 4, "--prompts", 80, "--procs", 2, "--text", sys.argv[1], "--side-rate", 40, "--side-batch", 4)
    n = d["side"]["n"] / d["duration_s"]; check("40 batch requests per second beside the chats, however fast they are answered", near(n, 40, 9) and near(d["itl_ms"]["p50"], 10, .5), (round(n, 1), d["itl_ms"]["p50"]))
    a, b = (run(8191, "--new", 50, "--out", 11, "--c", 4, "--prompts", 80, "--procs", 2, "--text", sys.argv[1], "--side-c", 4, "--side-batch", 4, *x) for x in ((), ("--side-pause", 200)))
    a, b = (4 / (x["side"]["n"] / x["duration_s"]) * 1e3 for x in (a, b)); check("batch clients that pause for 0 to 200 ms take about 100 ms longer per round", near(b - a, 100, 25), (round(a), round(b)))
    d = run(8199, "--new", 5, "--c", 1, "--prompts", 2, rc=1); check("a dead server is a failure", d["failed"] == 2, d["error"])
    p = m[0].pid; d = run(8191, "--new", 50, "--out", 101, "--c", 64, "--prompts", 128, "--pgid", __import__("os").getpgid(p), "--procs", 2)
    check("server and client CPU are reported", d["server"]["procs"] >= 1 and d["server"]["cores"] > 0 and len(d["client"]["cores"]) == 2, (d["server"]["cores"], d["client"]))
    TOK = sys.argv[1]
    dc = lambda: json.loads(urllib.request.urlopen("http://127.0.0.1:8191/dumpchat").read()); got = []; dc()
    for procs in (1, 3):
        d = run(8191, "--text", TOK, "--images", 3, "--images-min", 1, "--image-size", "mix", "--new", 40, "--out", 10, "--range", .8, "--c", 6, "--prompts", 60, "--procs", procs); x = dc(); got.append(sorted(json.dumps([y[k] for k in ("pics", "sizes", "texts", "out")]) for y in x))
        check(f"pictures, procs={procs}: first token 50 ms plus the upload of a few MB, gap 10 ms, one time per token", 50 <= d["ttft_ms"]["p50"] <= 60 and near(d["itl_ms"]["p50"], 10, .6) and d["tokens_per_chunk"] == 1, (d["ttft_ms"]["p50"], d["itl_ms"]["p50"], d["tokens_per_chunk"]))
    P = [p for y in x for p in y["pics"]]
    check("every picture is a valid file and no two are the same", len(set(P)) == len(P) and len(x) == 60, len(P))
    check("1 to 3 pictures per request in four sizes", {len(y["pics"]) for y in x} == {1, 2, 3} and {tuple(z) for y in x for z in y["sizes"]} == {(640, 640), (1024, 768), (1280, 720), (1920, 1080)}, sorted({tuple(z) for y in x for z in y["sizes"]}))
    check("the same picture requests for 1 and 3 processes", got[0] == got[1], len(got[0]))
    A = ("--text", TOK, "--images", 1, "--image-size", "640x640", "--new", 30, "--out", 5, "--c", 4, "--prompts", 48, "--turns", 6, "--procs", 2); by = {}
    d = run(8191, *A, "--sticky"); x = dc(); [by.setdefault(y["pics"][0], []).append(y) for y in x]
    check("8 users ask 6 questions each about their own picture", len(by) == 8 and all([len(y["texts"]) for y in v] == [1, 2, 3, 4, 5, 6] and all(b["texts"][:-1] == a["texts"] for a, b in zip(v, v[1:])) and v[5]["roles"] == ["user", "assistant"] * 5 + ["user"] for v in by.values()), len(by))
    check("with --sticky a user stays on one connection", all(len({y["port"] for y in v}) == 1 for v in by.values()) and len({y["port"] for y in x}) == 4, len({y["port"] for y in x}))
    dc(); dump(8191); d = run(8191, "--text", TOK, "--new", 50, "--out", 101, "--c", 4, "--prompts", 16, "--inject-rate", 5, "--inject-images", 2, "--image-size", "640x640", "--inject-new", 10, "--inject-out", 2); x = dc()
    check("5 picture requests per second arrive while 4 text streams run", d["injected"]["n"] in (21, 22) and len(x) == d["injected"]["n"] and all(len(y["pics"]) == 2 for y in x) and len(dump(8191)["seen"]) == 16 and near(d["itl_ms"]["p50"], 10, .5), (d["injected"]["n"], d["itl_ms"]))
finally: [x.kill() for x in m]
print("ALL PASS" if ok else "FAILED"); sys.exit(not ok)
