"""The fairness gate. No benchmark runs, and no table is built, unless every check here passes.

Rules (user, 22 Dec 2026): stock is exactly what vLLM ships. It is never tuned, patched or given extra packages. Optimizations go
into the fork only. Both sides get the same launch options, the same requests and the same server/thread count.

  fairness.py env                 stock's environment against its original package list and every file's checksum
  fairness.py logs STOCK FT       what two servers really loaded, read from their logs
  fairness.py run OUTDIR          a whole run: every server log, every pair, every request count
Exit status 1 and a list of violations if anything is off. runner.py calls these by itself."""
import ast, base64, csv, hashlib, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from paths import STOCK_DIR

STOCK_VENV, FREEZE = STOCK_DIR / ".venv", STOCK_DIR / "freeze.txt"
# Every option that may differ from vLLM's defaults, and why. Anything else is a violation, on either side.
ALLOWED = {
    "model": "the model", "model_tag": "the model", "served_model_name": "a short name for the client", "port": "the port",
    "max_model_len": "the context length the workload needs",
    "kv_cache_memory_bytes": "the same KV cache size on both sides",
    "enable_prompt_tokens_details": "adds the cache-hit count to each response",
    "disable_log_stats": "statistics logging off; FT cannot collect it with several API threads, and off is not slower for stock",
    "disable_uvicorn_access_log": "no log line per request",
    "data_parallel_size": "one engine per GPU", "api_server_count": "the count being compared"}
COUNTS = {"data_parallel_size", "api_server_count"}  # checked from the command line: the fork maps them to threads before it logs
DEFAULTS = {"mode": "VLLM_COMPILE", "cudagraph_mode": "FULL_AND_PIECEWISE", "enforce_eager": "False", "enable_prefix_caching": "True", "enable_chunked_prefill": "True"}
STOCK_ENV = {"CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "HF_HOME", "HF_HUB_OFFLINE", "VLLM_NO_USAGE_STATS"}
WATCHED_ENV = ("VLLM_", "PYTHON", "CUDA_", "HF_", "TORCH", "PYTORCH", "OMP_", "MKL_", "LD_", "NCCL_", "FLASHINFER", "TOKENIZERS_", "TRITON")


def check_env(venv=STOCK_VENV, freeze=FREEZE, hashes=True):
    """Same packages and versions as the original install, no file changed, no file added."""
    sp = next((venv / "lib").glob("python3*/site-packages")); bad = []
    norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
    want = {norm(a): b for a, b in (x.strip().split("==") for x in freeze.read_text().splitlines() if "==" in x)}
    have, files = {}, {}
    for d in sp.glob("*.dist-info"):
        t = (d / "METADATA").read_text(errors="replace"); have[norm(re.search(r"^Name: (.+)$", t, re.M)[1])] = re.search(r"^Version: (.+)$", t, re.M)[1].strip()
        for row in csv.reader((d / "RECORD").read_text().splitlines()): files.setdefault(os.path.normpath(sp / row[0]), set()).add(row[1])  # two packages may own one path
    bad += [f"stock has an extra package: {k}=={have[k]}" for k in have.keys() - want.keys()]
    bad += [f"stock lacks a package: {k}" for k in want.keys() - have.keys()]
    bad += [f"stock has {k} {have[k]} instead of {want[k]}" for k in have.keys() & want.keys() if have[k] != want[k]]
    extra = [p for p in sp.rglob("*") if p.is_file() and p.suffix in (".py", ".so", ".pth", ".json", ".yaml") and str(p) not in files and p.name not in ("_virtualenv.py", "_virtualenv.pth")]  # those two come with every uv environment
    bad += [f"file added to stock: {p.relative_to(sp)}" for p in extra[:5]]
    if hashes:
        def one(x):
            p, hs = x; hs = {h for h in hs if h}
            if not hs or p.endswith((".pyc", "RECORD", "INSTALLER", "REQUESTED", "direct_url.json")): return None
            try: got = "sha256=" + base64.urlsafe_b64encode(hashlib.file_digest(open(p, "rb"), "sha256").digest()).rstrip(b"=").decode()
            except FileNotFoundError: return f"file missing from stock: {p}"
            return None if got in hs else f"file changed in stock: {p}"
        with ThreadPoolExecutor(16) as ex: res = [x for x in ex.map(one, files.items()) if x]
        bad += [x for x in res if "/bin/" not in x][:10]  # installers rewrite the first line of scripts in bin/
    return bad


def options(cmd):
    """Launch options of a vllm serve command as {name: value}; the count options stay out of the comparison of values."""
    a = cmd[cmd.index("serve") + 1:]; o = {"model": a[0]}; i = 1
    while i < len(a):
        k = a[i]
        if not k.startswith("-"): raise ValueError(f"unexpected argument {k}")
        v = a[i + 1] if i + 1 < len(a) and not a[i + 1].startswith("-") else True; i += 1 if v is True else 2
        o[k.lstrip("-").removeprefix("no-").replace("-", "_") if not k.startswith("-cc") else k] = v if not k.startswith("--no-") else False
    return o


def check_command(name, cmd, env):
    """One server, before it starts."""
    bad = [f"{name}: option {k} is not on the allowed list" for k in options(cmd) if k not in ALLOWED and k != "enable_log_requests"]
    if name.startswith("P"):
        if not re.fullmatch(r"P\d+", name): bad.append(f"{name}: stock has only its server count, no variants")
        if not next(x for x in cmd if x.endswith("/python")).startswith(str(STOCK_VENV)): bad.append(f"{name}: not stock's own Python environment")
        bad += [f"{name}: environment variable {k}={v} on stock" for k, v in env.items() if k.startswith(WATCHED_ENV) and k not in STOCK_ENV]
    return bad


def loaded(log):
    """What a server really loaded: its non-default arguments and its engine settings."""
    t = Path(log).read_text(errors="replace"); m = re.search(r"non-default args: (\{.*\})", t); c = re.search(r"Initializing a V1 LLM engine \(\S+\) with config: (.*)", t)
    args = ast.literal_eval(re.sub(r"<(\w+\.\w+): .*?>", r"'\1'", m[1])) if m else None  # enums print as <Name.VALUE: 3>
    return dict(args=args, config=c[1] if c else None, backend=sorted(set(re.findall(r"Using (\w+) attention backend", t))),
                gil="has been enabled to load module" in t or "has turned the GIL on" in t, text=t)


def check_loaded(name, log):
    """One server, after it started."""
    x = loaded(log); bad = []
    if x["args"] is None or x["config"] is None: return [f"{name}: its log does not show the settings it loaded"]
    bad += [f"{name}: loaded non-default {k}={x['args'][k]}" for k in x["args"] if k not in ALLOWED]
    for k, v in DEFAULTS.items():
        if k == "cudagraph_mode" and "pooler_config=PoolerConfig" in x["config"]: v = "PIECEWISE"  # what vLLM itself picks for embedding models
        got = re.search(rf"'?\b{k}'?[=:] ?<?(?:\w+\.)?(\w+)", x["config"])
        if not got or got[1] != v: bad.append(f"{name}: {k} is {got[1] if got else 'unknown'}, vLLM ships {v}")
    if name.startswith("FT") and x["gil"]: bad.append(f"{name}: a module turned the GIL back on")
    if re.match(r"FT\d", name) and (why := re.search(r"Serving from several processes, because (.*)", x["text"])): bad.append(f"{name}: used stock's processes, because {why[1]}")
    return bad


def check_pair(a, log_a, b, log_b):
    """Stock against FT: identical arguments and engine settings."""
    x, y = loaded(log_a), loaded(log_b); bad = []; skip = COUNTS | {"port"}
    if None in (x["args"], y["args"], x["config"], y["config"]): return [f"{a} and {b}: settings missing from a log"]
    ax, ay = ({k: v for k, v in z["args"].items() if k not in skip} for z in (x, y))
    bad += [f"{a} and {b} differ in {k}: {ax.get(k)} and {ay.get(k)}" for k in ax.keys() | ay.keys() if ax.get(k) != ay.get(k)]
    # Not settings: the engine count (checked above), and the GPU's name. Stock has one process per GPU, which it calls "cuda";
    # FT holds all GPUs in one process and must say "cuda:0" and "cuda:1".
    cut = lambda s: re.sub(r"device_config=cuda:\d+,", "device_config=cuda,", re.sub(r"data_parallel_size=\d+, ", "", s))
    if cut(x["config"]) != cut(y["config"]):
        p, q = (re.split(r", (?=['\w]+[=:])", cut(z["config"])) for z in (x, y)); bad.append(f"{a} and {b} loaded different engine settings: {[(i, j) for i, j in zip(p, q) if i != j][:4]}")
    if x["backend"] != y["backend"]: bad.append(f"{a} and {b} use different attention backends: {x['backend']} and {y['backend']}")
    return bad


def check_results(lines):
    """Requests: same number, same lengths, same seeds, equal counts, no failures, a client that keeps up."""
    bad, cells = [], {}
    for x in lines:
        b, model, conf, rep, cell = x["key"]; cells.setdefault((b, model, cell), {}).setdefault(conf, {})[rep] = x
    for k, C in cells.items():
        w = " ".join(k); P = {c for c in C if c.startswith("P")}; F = {c for c in C if re.fullmatch(r"FT\d+", c)}
        for c in P:
            if "FT" + c[1:] not in F: bad.append(f"{w}: {c} has no FT{c[1:]} next to it")
        for c in F:
            if "P" + c[2:] not in P: bad.append(f"{w}: {c} has no P{c[2:]} next to it")
        for c in P:
            f = C.get("FT" + c[1:], {})
            if set(C[c]) != set(f): bad.append(f"{w}: {c} ran {len(C[c])} times and FT{c[1:]} {len(f)}")
        for field in ("prompts", "range", "new", "out", "prefix", "c", "batch", "inject_rate", "logprobs", "images", "images_min", "image_size", "turns", "sticky", "inject_images", "arrive", "embed", "side_c", "side_batch", "side_new", "side_out", "tool", "ratio", "text"):
            v = {json.dumps(x.get(field)) for R in C.values() for x in R.values()}
            if len(v) > 1: bad.append(f"{w}: setups got a different {field}: {sorted(v)}")
        for rep in {r for R in C.values() for r in R}:
            if len({x[rep]["seed"] for x in C.values() if rep in x}) > 1: bad.append(f"{w}: setups got different prompts in rep {rep}")
            if len({tuple(x[rep]["prompt_tokens"]) for x in C.values() if rep in x}) > 1: bad.append(f"{w}: prompt lengths differ in rep {rep}")
        for c, R in C.items():
            for r, x in R.items():
                if x["failed"]: bad.append(f"{w}: {c} rep {r} had {x['failed']} failed requests")
                if x["client"]["busy"]: bad.append(f"{w}: the client was the bottleneck for {c} rep {r}")
                if x["out"] > 1 and x["range"] >= 1: bad.append(f"{w}: every answer has the same length, so streams can restart in lockstep")
        hit = [x["hit_rate"] for R in C.values() for x in R.values() if x["hit_rate"] is not None] or [0]  # vLLM's tool does not report hits
        talk = any((x.get("turns") or 1) > 1 for R in C.values() for x in R.values())  # which GPU gets a user's next question decides the hits: a result, shown in the table
        if not talk and max(hit) - min(hit) > .01: bad.append(f"{w}: cache hits differ between setups, {min(hit)} to {max(hit)}")
    return sorted(set(bad))


def check_run(out):
    out = Path(out); bad = []; logs = {}
    for f in sorted((out / "logs").glob("*.log")):
        block, rest = f.name.split(".", 1); m = re.fullmatch(r"(.+)\.([^.]+)\.r(\d+)\.log", rest); name = m[2]; logs[block, m[1], m[3], name] = f
        head = json.loads(f.open().readline()); bad += check_command(name, head["cmd"], head["env"]) + check_loaded(name, f)
    for (b, model, rep, name), f in logs.items():
        if not re.fullmatch(r"P\d+", name): continue
        for (*k, other), g in logs.items():  # variants of the fork, such as FT4-s, too
            if k == [b, model, rep] and re.match(rf"FT{name[1:]}(?!\d)", other): bad += [f"{b} {model} r{rep}: {x}" for x in check_pair(name, f, other, g)]
    res = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()] if (out / "results.jsonl").exists() else []
    return sorted(set(bad)) + check_results(res), len(logs), len(res)


def record(log):
    """The options that differ from vLLM's defaults, for the report."""
    return [(k, v, ALLOWED[k]) for k, v in loaded(log)["args"].items() if k in ALLOWED and k not in ("model_tag",)]


if __name__ == "__main__":
    what, a = sys.argv[1], sys.argv[2:]
    if what == "env": bad = check_env(*map(Path, a)); note = "stock's environment is exactly the original install"
    elif what == "logs": bad = check_loaded("P1", a[0]) + check_loaded("FT1", a[1]) + check_pair("P1", a[0], "FT1", a[1]); note = "both servers loaded the same settings, all at vLLM's defaults except the allowed ones"
    elif what == "run": bad, n, k = check_run(a[0]); note = f"{n} server logs and {k} timed runs are fair"
    print("\n".join(f"VIOLATION {x}" for x in bad) if bad else f"FAIR: {note}"); sys.exit(bool(bad))
