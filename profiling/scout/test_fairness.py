"""Break one thing at a time and require the gate to notice. Run: python test_fairness.py"""
import base64, copy, hashlib, sys, tempfile
from pathlib import Path
import fairness as f, runner

ok, T = True, Path(__file__).parent / "testdata"
def check(name, bad, want):
    """want: words that must appear in a violation, or None for a clean setup."""
    global ok; good = not bad if want is None else any(want in b for b in bad); ok &= good; print("PASS" if good else "FAIL", name, "->", (bad or ["fair"])[0][:120])

mdl = {"path": "M", "kv_bytes": 1, "max_len": 2}
def cmd(name, extra=(), env=None):
    c, e = runner.serve_cmd(name, mdl, "0,1", 1, "0"); return f.check_command(name, [*c, *extra], e | (env or {}))
for n in ("P1", "P2", "P4", "P8", "FT1", "FT4", "FT8"): check(f"plain {n}", cmd(n), None)
check("stock with xxhash", cmd("P4", ["--prefix-caching-hash-algo", "xxhash"]), "prefix_caching_hash_algo")
check("stock with bigger cache blocks", cmd("P4", ["--block-size", "64"]), "block_size")
check("torch.compile off", cmd("P4", ["-cc.mode=none"]), "-cc.mode=none")
check("eager mode on FT only", cmd("FT4", ["--enforce-eager"]), "enforce_eager")
check("a speed variable on stock", cmd("P4", env={"VLLM_USE_DEEP_GEMM": "0"}), "VLLM_USE_DEEP_GEMM")
check("an allocator preloaded on stock", cmd("P4", env={"LD_PRELOAD": "libtcmalloc.so"}), "LD_PRELOAD")
try: runner.config("P4x"); check("runner accepts P4x", [], "refused")
except ValueError: check("runner refuses P4x", ["refused"], "refused")
for bad in ("P4 +g", "FT-MP4 +g", "FT4 -s", "FT4h1"):
    try: runner.config(bad); check(f"runner accepts {bad}", [], "refused")
    except ValueError: check(f"runner refuses {bad}", ["refused"], "refused")
check("a fork variant has stock's options", cmd("FT-MP4"), None)

tmp = Path(tempfile.mkdtemp())
def logs(name, side, *swap):
    t = (T / f"{side}.log").read_text()
    for a, b in swap: assert a in t, a; t = t.replace(a, b)
    p = tmp / f"{name}.{side}.log".replace(" ", "_"); p.write_text(t); return p
P, F = T / "P1.log", T / "FT4.log"
check("real logs, stock", f.check_loaded("P1", P), None); check("real logs, FT", f.check_loaded("FT4", F), None); check("real logs, pair", f.check_pair("P1", P, "FT4", F), None)
off = ("CompilationMode.VLLM_COMPILE: 3", "CompilationMode.NONE: 0")
pool = ("pooler_config=None", "pooler_config=PoolerConfig(task=None)"); piece = ("FULL_AND_PIECEWISE", "PIECEWISE")
check("an embedding model with vLLM's own graph setting", f.check_loaded("P1", logs("pool", "P1", pool, piece)), None)
check("the embedding models' graph setting on another model", f.check_loaded("P1", logs("piece", "P1", piece)), "cudagraph_mode")
check("both sides loaded compile off", f.check_loaded("P1", logs("c", "P1", off)), "mode is NONE")
check("only FT loaded compile off", f.check_pair("P1", P, "FT4", logs("c", "FT4", off)), "different engine settings")
check("graphs differ", f.check_loaded("P1", logs("g", "P1", ("CUDAGraphMode.FULL_AND_PIECEWISE", "CUDAGraphMode.FULL_DECODE_ONLY"))), "cudagraph_mode")
check("FT has a bigger KV cache", f.check_pair("P1", P, "FT4", logs("k", "FT4", ("60000000000", "90000000000"))), "kv_cache_memory_bytes")
check("a hidden option got loaded", f.check_loaded("P1", logs("h", "P1", ("'disable_log_stats': True", "'disable_log_stats': True, 'block_size': 64"))), "block_size")
check("attention backends differ", f.check_pair("P1", P, "FT4", logs("b", "FT4", ("Using FLASH_ATTN", "Using TRITON_ATTN"))), "attention backends")
check("only the GPU's name differs", f.check_pair("P1", P, "FT4", logs("n", "FT4", ("device_config=cuda,", "device_config=cuda:1,"))), None)
check("FT on another kind of device", f.check_pair("P1", P, "FT4", logs("d", "FT4", ("device_config=cuda,", "device_config=cpu,"))), "different engine settings")
check("another number type on FT", f.check_pair("P1", P, "FT4", logs("t", "FT4", ("dtype=torch.bfloat16", "dtype=torch.float16"))), "different engine settings")
check("prefix caching off", f.check_loaded("P1", logs("p", "P1", ("enable_prefix_caching=True", "enable_prefix_caching=False"))), "enable_prefix_caching")
check("a log without settings", f.check_loaded("P1", logs("e", "P1", ("non-default args", "x"))), "does not show")
g = tmp / "gil.log"; g.write_text(F.read_text() + "\nThe global interpreter lock (GIL) has been enabled to load module 'x'\n"); check("the GIL came back on FT", f.check_loaded("FT4", g), "GIL")
g.write_text(F.read_text() + "\nWARNING Serving from several processes, because of a test.\n"); check("FT fell back to processes", f.check_loaded("FT4", g), "processes"); check("FT-MP uses processes", f.check_loaded("FT-MP4", g), None)

def run(conf, rep, **kw):
    return dict(key=["B", "m", conf, rep, "cell"], prompts=100, range=.8, new=1, out=16, prefix=0, c=8, batch=1, inject_rate=0, logprobs=0, seed=rep, prompt_tokens=[8, 10], failed=0, client={"busy": False}, hit_rate=.99, arrive=0) | kw
R = [run(c, r) for c in ("P4", "P8", "FT4", "FT8") for r in range(2)]
def res(**at):  # change one field of one run
    x = copy.deepcopy(R); [x[4].__setitem__(k, v) for k, v in at.items()]; return f.check_results(x)
check("fair results", f.check_results(R), None)
check("FT8 without stock 8", f.check_results([x for x in R if x["key"][2] != "P8"]), "FT8 has no P8")
check("stock 8 without FT8", f.check_results([x for x in R if x["key"][2] != "FT8"]), "P8 has no FT8")
check("FT ran once more", f.check_results(R + [run("FT4", 2)]), "ran 2 times and FT4 3")
check("fewer requests for FT", res(prompts=90), "different prompts"); check("other prompts for FT", res(seed=7), "different prompts in rep")
check("longer prompts for FT", res(prompt_tokens=[8, 12]), "prompt lengths differ"); check("a failed request", res(failed=1), "failed")
check("users arrive differently", res(arrive=3.2), "different arrive"); check("another tool on one side", res(tool="vllm bench serve"), "different tool"); check("the client was the limit", res(client={"busy": True}), "bottleneck"); check("FT hits the cache more", res(hit_rate=.9), "cache hits differ"); check("other hits in conversations are a result", f.check_results([x | {"turns": 6} | ({"hit_rate": .9} if i == 4 else {}) for i, x in enumerate(R)]), None)
check("all answers equally long", f.check_results([x | {"range": 1} for x in R]), "same length"); check("one-token answers may be equal", f.check_results([x | {"range": 1, "out": 1} for x in R]), None)

v = tmp / "venv"; sp = v / "lib/python3.14/site-packages"; d = sp / "pkg-1.0.dist-info"; d.mkdir(parents=True); (sp / "pkg.py").write_text("x = 1\n")
h = base64.urlsafe_b64encode(hashlib.sha256(b"x = 1\n").digest()).rstrip(b"=").decode()
(d / "METADATA").write_text("Name: pkg\nVersion: 1.0\n"); (d / "RECORD").write_text(f"pkg.py,sha256={h},6\n"); z = tmp / "freeze.txt"; z.write_text("pkg==1.0\n"); e = lambda: f.check_env(v, z)
check("clean environment", e(), None)
(sp / "pkg.py").write_text("x = 2\n"); check("a patched file in stock", e(), "changed in stock"); (sp / "pkg.py").write_text("x = 1\n")
(sp / "extra.py").write_text(""); check("a file added to stock", e(), "added to stock"); (sp / "extra.py").unlink()
n = sp / "xxhash-3.6.0.dist-info"; n.mkdir(); (n / "METADATA").write_text("Name: xxhash\nVersion: 3.6.0\n"); (n / "RECORD").write_text(""); check("a package added to stock", e(), "extra package: xxhash")
z.write_text("pkg==1.1\nxxhash==3.6.0\n"); check("another version in stock", e(), "instead of 1.1")
print("ALL PASS" if ok else "FAILED"); sys.exit(not ok)
