"""Benchmark runner: stock against the fork, resumable after an interruption.

runner.py MACHINE.json OUTDIR [--blocks B1,B2] [--deadline EPOCH] [--dry]
MACHINE.json: gpus, server_cores, client_cores, client_procs, models {name: {path, kv_bytes, max_len, args}}, optional window_s, reps.
results.jsonl gets one line per timed run. A finished (block, model, config, rep, cell) is never run again.
Prompt counts are measured once per cell on the first config and stored in plan.json, so every config answers the same requests.
"""
import argparse, json, os, re, signal, subprocess as sp, sys, time, urllib.request
from pathlib import Path

import fairness, vbench
from paths import FT_DIR, FT_PY as FT, HF_HOME, REPO, STOCK_PY as STOCK

HERE = Path(__file__).resolve().parent
K = 1000
FTG = str(Path(os.environ.get("FTG_DIR", REPO / "env/ftg")) / ".venv/bin/python")
GATE = True  # off only for devbox rehearsals with stand-in models, whose results are marked and never tabled


# Prompts are text, so the server tokenizes them, as it does for users and in `vllm bench serve`. text=False sends token IDs, which leaves that work out.
def cell(prefix, new, out, c, batch=1, inject=0, range=1, text=True): return dict(prefix=prefix, new=new, out=out, c=c, batch=batch, inject=inject, range=range, text=text)
def pics(new, out, c, images, size, low=0, turns=1, sticky=False): return cell(0, new, out, c, range=.8) | dict(images=images, images_min=low, image_size=size, turns=turns, sticky=sticky)


def bench(prefix, new, out, c, prompts, ratio=.1, **kw): return cell(prefix, new, out, c, range=.9) | dict(tool="vllm bench serve", prompts=prompts, ratio=ratio) | kw  # lengths vary by 10% both ways


# Stock runs exactly as vLLM ships it (user rule): no tuned stock setup, no added packages. P<n> is compared with FT<n>.
# Request lengths vary over 80-100%, the same on both sides, so equal answers do not restart in lockstep.
EQUAL = ["P4", "P8", "FT4", "FT8"]
V = .8
BLOCKS = {  # name: models, configs, {cell name: cell}, window, reps
    "B1": (["7B-1M"], EQUAL, {"100K cached + 128 > 16, c32": cell(100 * K, 128, 16, 32, range=V), "100K cached + 875 > 16, c32": cell(100 * K, 875, 16, 32, range=V),
                              "100K cached + 875 > 214, c32": cell(100 * K, 875, 214, 32, range=V),
                              "1K>1K c64 + one 100K prompt per s": cell(0, 1024, 1024, 64, inject=1, range=V), "1K>1K c64 alone": cell(0, 1024, 1024, 64, range=V)}, 45, 3),  # B1 and B2
    "B3": (["oss20B"], ["P1", "P4", "FT1", "FT4"], {"100K cached + 128 > 16, c16": cell(100 * K, 128, 16, 16, range=V), "100K cached + 875 > 16, c16": cell(100 * K, 875, 16, 16, range=V),
                                                    "32K cached + 256 > 16, c32": cell(32 * K, 256, 16, 32, range=V)}, 45, 3),
    "B4": (["7B", "0.6B"], EQUAL, {"32>1 c256": cell(0, 32, 1, 256), "32>1 c1024": cell(0, 32, 1, 1024), "64 prompts per request, 32>1, c16": cell(0, 32, 1, 16, 64)}, 20, 2),
    "B5": (["7B", "0.6B"], ["P2", "P4", "FT2", "FT4"], {"1K>1K c512": cell(0, 1024, 1024, 512, range=V)}, 60, 2),
    # Pictures. Stock starts one API server per GPU by default, so P2 and FT2 are the defaults on two GPUs, P1 and FT1 on one.
    "V1": (["VL8B"], ["P2", "P8", "FT2", "FT8"], {
        "1 new picture, c64": pics(64, 16, 64, 1, "mix"),
        "6 questions about 1 picture, c64": pics(64, 32, 64, 1, "mix", turns=6),
        "6 questions about 1 picture, one connection per user, c64": pics(64, 32, 64, 1, "mix", turns=6, sticky=True),
        "6 questions about 4 screenshots, c32": pics(64, 32, 32, 4, "1920x1080", turns=6),
        "1-4 pictures of 640x640, 400 > 150, c64": pics(400, 150, 64, 4, "640x640", low=1),
        "4-6 pages, short answer, c32": pics(64, 8, 32, 6, "896x1152", low=4),
        "1K>1K c64 + 4 picture requests per s": cell(0, 1024, 1024, 64, inject=4, range=.8) | dict(inject_images=1, image_size="mix")}, 40, 2),
    "L1": (["0.6B", "360M"], ["P1", "P4", "FT1", "FT4"], {"20 logprobs, 1K>256 c64": cell(0, 1024, 256, 64, range=V) | {"logprobs": 20}}, 60, 2),  # one GPU
    "V2": (["VL8B"], ["P1", "P4", "FT1", "FT4"], {
        "1 new picture, c32": pics(64, 16, 32, 1, "mix"), "6 questions about 4 screenshots, c16": pics(64, 32, 16, 4, "1920x1080", turns=6)}, 40, 2),
    # vLLM's own benchmark where it can express the workload, and our client with users arriving at once and one after another.
    "B1bench": (["7B-1M"], EQUAL, {
        "vllm bench: 100K shared prefix + 128 > 16, c32": bench(100 * K, 128, 16, 32, 600), "vllm bench: 1K > 1K, c64": bench(0, 1024, 1024, 64, 512, warm=64),
        "100K cached + 128 > 16, c32, at once": cell(100 * K, 128, 16, 32, range=V), "100K cached + 128 > 16, c32, one by one": cell(100 * K, 128, 16, 32, range=V) | dict(arrive=3.2)}, 35, 3),
    "V1bench": (["VL8B"], ["P2", "P8", "FT2", "FT8"], {
        "vllm bench: 1 picture of 1280x720, 64 > 16, c64": bench(0, 64, 16, 64, 1200, images=1, image_size="1280x720"),
        "6 questions about 1 picture, c64, at once": pics(64, 32, 64, 1, "mix", turns=6), "6 questions about 1 picture, c64, one by one": pics(64, 32, 64, 1, "mix", turns=6) | dict(arrive=3.2),
        "6 questions about 4 screenshots, c32, at once": pics(64, 32, 32, 4, "1920x1080", turns=6), "6 questions about 4 screenshots, c32, one by one": pics(64, 32, 32, 4, "1920x1080", turns=6) | dict(arrive=3.2)}, 35, 3),
    "L1bench": (["0.6B", "360M"], ["P1", "P4", "FT1", "FT4"], {"vllm bench: 1K > 256, 20 logprobs, c64": bench(0, 1024, 256, 64, 1600, logprobs=20, warm=64),
                                                                     "20 logprobs, 1K>256 c64": cell(0, 1024, 256, 64, range=V) | {"logprobs": 20}}, 35, 2),  # one GPU. One client process may be too slow for the tool here: see "limited"
    # What FT-47 and FT-48 bring: the fork as it is, with both off (-s), with as many tokenizing threads (-x) or picture threads (-p) as API threads. +p is 8 picture threads, the default since FT-49.
    "B1share": (["7B-1M"], ["P4", "P8", "FT4", "FT8", "FT4 -s", "FT8 -s", "FT4 -x"], {
        "vllm bench: 100K shared prefix + 128 > 16, c32": bench(100 * K, 128, 16, 32, 600), "100K cached + 128 > 16, c32": cell(100 * K, 128, 16, 32, range=V), "32>1 c256": cell(0, 32, 1, 256, range=V)}, 30, 3),
    "V1share": (["VL8B"], ["P2", "P8", "FT2", "FT8", "FT2 -s", "FT8 -s", "FT2 -p"], {
        "vllm bench: 1 picture of 1280x720, 64 > 16, c64": bench(0, 64, 16, 64, 1200, images=1, image_size="1280x720"),
        "6 questions about 1 picture, c64": pics(64, 32, 64, 1, "mix", turns=6), "6 questions about 4 screenshots, c32": pics(64, 32, 32, 4, "1920x1080", turns=6)}, 35, 3),
}
BLOCKS |= {  # requests with many prompts, and the users beside them: where garbage collection froze the fork before patch 11
    "G4": (["0.6B"], ["P4", "FT4"], {
        "64 prompts per request, 32 > 1, c16": cell(0, 32, 1, 16, 64) | dict(window=60),
        "chats 512 > 256, c32, beside 8 batch requests": cell(0, 512, 256, 32, range=V) | dict(side=(8, 64, 32, 1), window=90),
        "32 > 1, c256": cell(0, 32, 1, 256) | dict(window=20)}, 60, 3),
    "G8": (["0.6B"], ["P8", "FT8"], {"64 prompts per request, 32 > 1, c16": cell(0, 32, 1, 16, 64) | dict(window=60)}, 60, 3),
    "GE": (["E0.6B"], ["P4", "FT4"], {"embeddings, 64 texts of 128 per request, c32": cell(0, 128, 1, 32, 64, range=V) | dict(embed=True, window=100)}, 100, 3),
    "G7": (["7B-1M"], ["P4", "FT4"], {
        "64 prompts per request, 32 > 1, c16": cell(0, 32, 1, 16, 64) | dict(window=200), "8 prompts per request, 512 > 64, c16": cell(0, 512, 64, 16, 8, range=V) | dict(window=40),
        "vllm bench: 1K > 256, c64": bench(0, 1024, 256, 64, 1200, warm=64)}, 60, 3),
}
BLOCKS |= {  # steps too large for a recorded graph, where the model call was slow with two engines in one process, and loads that must not change
    "N1": (["0.6B"], ["P4", "FT4"], {
        "chats 512 > 256, c32, beside 8 batch requests": cell(0, 512, 256, 32, range=V) | dict(side=(8, 64, 32, 1), window=60),
        "chats 512 > 256, c32": cell(0, 512, 256, 32, range=V) | dict(window=25), "chats 512 > 256, c256": cell(0, 512, 256, 256, range=V) | dict(window=30),
        "64 prompts per request, 32 > 1, c8": cell(0, 32, 1, 8, 64) | dict(window=25), "32 > 1, c256": cell(0, 32, 1, 256) | dict(window=20),
        "4K > 1, c32": cell(0, 4096, 1, 32) | dict(window=20)}, 60, 3),
    "N7": (["7B-1M"], ["P4", "FT4"], {
        "chats 512 > 256, c32, beside 8 batch requests": cell(0, 512, 256, 32, range=V) | dict(side=(8, 64, 32, 1), window=60),
        "vllm bench: 1K > 256, c64": bench(0, 1024, 256, 64, 1200, warm=64), "32 > 1, c256": cell(0, 32, 1, 256) | dict(window=20)}, 60, 3),
}
BLOCKS |= {  # chats beside batch requests on full GPUs: clients that wait for their answers, and a fixed number of batch requests per second, which is the same work on both sides
    "N8": (["7B-1M"], ["P4", "FT4"], {
        "chats 512 > 256, c32, beside 8 batch requests": cell(0, 512, 256, 32, range=V) | dict(side=(8, 64, 32, 1), window=60),
        "chats 512 > 256, c32, beside 24 batch requests per s": cell(0, 512, 256, 32, range=V) | dict(side=(0, 64, 32, 1), side_rate=24, window=40),
        "chats 512 > 256, c32, beside 36 batch requests per s": cell(0, 512, 256, 32, range=V) | dict(side=(0, 64, 32, 1), side_rate=36, window=50),
        "vllm bench: 1K > 256, c64": bench(0, 1024, 256, 64, 1200, warm=64), "32 > 1, c256": cell(0, 32, 1, 256) | dict(window=20)}, 60, 3),
}
ONE_GPU = ("V2", "L1", "L1bench")


def config(name):
    """Plan name to (python, environment, arguments). FT only: h1 is one hash thread per engine, -h, -m and -s switch an option off, -x, -p and +p set the threads that API servers share. +g is a second build of the fork in env/ftg (FTG_DIR), to time a change before it goes in."""
    m = re.fullmatch(r"(P(?=\d+$)|FT-MP|FT)(\d+)(h1)?( -h)?( -m)?( -s| -x| -p| \+p| \+g)?", name)
    if not m: raise ValueError(name)
    kind, n, h1, no_h, no_m, shared = m.groups()
    args = ["--api-server-count", n]
    # DeepGEMM would turn the GIL back on; it only serves FP8 and DeepSeek models, none of which are benchmarked
    env = {} if kind == "P" else {"PYTHON_GIL": "0", "VLLM_USE_DEEP_GEMM": "0", "FLASHINFER_WORKSPACE_BASE": str(FT_DIR / "fi-workspace")}
    if kind == "FT-MP": env |= {"VLLM_FT_INPROC": "0", "VLLM_FT_TOKENIZER_THREADLOCAL": "1"}
    if h1: env["VLLM_FT_PREHASH_THREADS"] = "h1"  # one per engine, filled in by serve_cmd
    if no_h: env["VLLM_FT_PREHASH_THREADS"] = "0"
    if no_m: env["VLLM_FT_MODEL_THREAD"] = "0"
    env |= {None: {}, " -s": {"VLLM_FT_ENCODE_THREADS": "0", "VLLM_FT_MM_THREADS": "0"}, " -x": {"VLLM_FT_ENCODE_THREADS": n}, " -p": {"VLLM_FT_MM_THREADS": n}, " +p": {"VLLM_FT_MM_THREADS": "8"}, " +g": {}}[shared]
    return (STOCK if kind == "P" else FTG if shared == " +g" else FT), env, args


def base_env(gpus):
    keep = {k: v for k, v in os.environ.items() if not k.startswith(fairness.WATCHED_ENV) and k != "VIRTUAL_ENV"}  # nothing leaks in from the shell
    return keep | {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpus, "HF_HOME": HF_HOME, "HF_HUB_OFFLINE": "1",
                   "VLLM_NO_USAGE_STATS": "1"}


def serve_cmd(name, mdl, gpus, port, cores):
    py, env, args = config(name); n = len(gpus.split(","))
    if env.get("VLLM_FT_PREHASH_THREADS") == "h1": env["VLLM_FT_PREHASH_THREADS"] = str(n)
    if n > 1: args = ["--data-parallel-size", str(n), *args]
    # vLLM's own defaults for everything that affects speed, torch.compile and CUDA graphs included. Both sides get the same few options:
    # the KV cache and context sizes, a usage field that reports cache hits, and logging off (several FT API threads cannot collect stats).
    common = [mdl["path"], "--served-model-name", "m", "--port", str(port), "--enable-prompt-tokens-details", "--max-model-len", str(mdl["max_len"]), "--kv-cache-memory-bytes", str(mdl["kv_bytes"]),
              "--no-enable-log-requests", "--disable-log-stats", "--disable-uvicorn-access-log", *mdl.get("args", [])]
    return ["taskset", "-c", cores, py, "-m", "vllm.entrypoints.cli.main", "serve", *common, *args], base_env(gpus) | env


class Server:
    def __init__(self, name, mdl, gpus, port, cores, log, wait=900):
        cmd, env = serve_cmd(name, mdl, gpus, port, cores)
        self.log, self.gpus, t0 = Path(log), gpus, time.time()
        if GATE and (bad := fairness.check_command(name, cmd, env)): raise RuntimeError("UNFAIR " + "; ".join(bad))
        with open(log, "w") as f:
            f.write(json.dumps({"cmd": cmd, "env": {k: v for k, v in env.items() if k.startswith(("VLLM", "PYTHON", "CUDA", "FLASH"))}}) + "\n"); f.flush()
            self.p = sp.Popen(cmd, env=env, stdout=f, stderr=sp.STDOUT, stdin=sp.DEVNULL, start_new_session=True, cwd="/")
        self.pgid = self.p.pid
        try:
            while True:
                try:
                    if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200: break
                except OSError: pass
                if self.p.poll() is not None or time.time() - t0 > wait: raise RuntimeError(f"{name} did not start, see {log}")
                time.sleep(.5)
        except BaseException: self.stop(); raise
        self.start_s = round(time.time() - t0, 1)
        if GATE and (bad := fairness.check_loaded(name, log)): self.stop(); raise RuntimeError("UNFAIR " + "; ".join(bad))

    def alive(self):
        for p in filter(str.isdigit, os.listdir("/proc")):
            try:
                f = open(f"/proc/{p}/stat").read(); r = f[f.rindex(")") + 2:].split()
                if int(r[2]) == self.pgid and r[0] != "Z": return True
            except (OSError, ValueError): pass
        return False

    def stop(self):
        for sig, t in ((signal.SIGTERM, 40), (signal.SIGKILL, 20)):
            try: os.killpg(self.pgid, sig)
            except ProcessLookupError: pass
            end = time.time() + t
            while time.time() < end:
                self.p.poll()
                if not self.alive(): break
                time.sleep(.3)
            else: continue
            break
        for _ in range(60):
            used = sp.run(["nvidia-smi", "-i", self.gpus, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
            if used and max(map(int, used)) < 1500: return
            time.sleep(1)
        raise RuntimeError(f"GPU memory still held after stopping {self.pgid}")

    def problems(self):
        t = self.log.read_text(errors="replace")
        return [w for w in ("has been enabled to load module", "Traceback (most recent call last)", "Fatal Python error") if w in t]


def client(m, srv, c, prompts, seed, tag, raw=""):
    if c.get("tool"): return vbench.run(m, srv, c, prompts, seed, tag, m["client_cores"], STOCK, base_env(srv.gpus), raw)
    cmd = ["taskset", "-c", m["client_cores"], STOCK, str(HERE / "lcclient.py"), "--port", str(m["port"]), "--model", "m", "--tag", tag, "--prompts", str(prompts), "--seed", str(seed),
           "--engines", str(len(srv.gpus.split(","))), "--procs", str(min(m["client_procs"], c["c"])), "--pgid", str(srv.pgid), "--gpus", srv.gpus, "--vocab", str(m.get("vocab", 49000))]
    for k in ("prefix", "new", "out", "c", "batch", "range"): cmd += [f"--{k}", str(c[k])]
    if c.get("text") or c.get("images") or c.get("inject_images"): cmd += ["--text", m["tokenizer"]]
    if c.get("images") or c.get("inject_images"):
        cmd += ["--images", str(c.get("images", 0)), "--images-min", str(c.get("images_min", 0)), "--image-size", c["image_size"], "--turns", str(c.get("turns", 1)), *["--sticky"] * c.get("sticky", False)]
    if c.get("inject_images"): cmd += ["--inject-rate", str(c["inject"]), "--inject-images", str(c["inject_images"]), "--inject-new", "64"]
    elif c["inject"]: cmd += ["--inject-rate", str(c["inject"]), "--inject-prefix", str(m.get("inject_prefix", 100 * K))]
    if c.get("logprobs"): cmd += ["--logprobs", str(c["logprobs"])]
    if c.get("embed"): cmd += ["--embed"]
    if c.get("side"): cmd += [x for k, v in zip(("c", "batch", "new", "out"), c["side"]) for x in (f"--side-{k}", str(v))]
    if c.get("side_rate"): cmd += ["--side-rate", str(c["side_rate"])]
    if c.get("side_pause"): cmd += ["--side-pause", str(c["side_pause"])]
    if c.get("arrive"): cmd += ["--arrive", str(c["arrive"])]
    if raw: cmd += ["--raw", str(raw)]
    r = sp.run(cmd, capture_output=True, text=True, env=base_env(srv.gpus))
    if not r.stdout.strip(): raise RuntimeError(f"{tag}: {r.stderr[-1500:]}")
    return json.loads(r.stdout.splitlines()[-1])


def prompts_only(m, a):
    """Build the prompts of vLLM's tool for all repeats at once, on every core, before anything is timed."""
    jobs = {json.dumps(vbench.arguments(c, m["models"][x]["path"], m["port"], c["prompts"], 10 * r + i)) for b in a.blocks.split(",") for x in BLOCKS[b][0] if x in m["models"] for r in range(a.reps or m.get("reps", BLOCKS[b][4])) for i, c in enumerate(BLOCKS[b][2].values()) if c.get("tool")}
    Path(m["prompts"]).mkdir(parents=True, exist_ok=True); ps = [sp.Popen([STOCK, str(HERE / "vbench.py"), m["prompts"], "--only-prompts", "--", *json.loads(j)], env=base_env(""), cwd="/") for j in sorted(jobs)]
    return max(p.wait() for p in ps)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("machine"); ap.add_argument("out"); ap.add_argument("--blocks", default=",".join(BLOCKS)); ap.add_argument("--prompts-only", action="store_true", help="build the prompts of vLLM's tool and stop")
    ap.add_argument("--deadline", type=float, default=0); ap.add_argument("--dry", action="store_true"); ap.add_argument("--configs", default="", help="only these setups of a block, and any that ends in +g"); ap.add_argument("--reps", type=int, default=0)
    a = ap.parse_args(); m = json.load(open(a.machine)); m.setdefault("port", 8600); m.setdefault("prompts", str(Path(a.machine).resolve().parent / "prompts")); out = Path(a.out); (out / "logs").mkdir(parents=True, exist_ok=True); (out / "raw").mkdir(exist_ok=True)
    if a.prompts_only: return prompts_only(m, a)
    plan_f, res_f = out / "plan.json", out / "results.jsonl"
    global GATE; GATE = not m.get("rehearsal")
    if GATE and not a.dry and (bad := fairness.check_env()): print("UNFAIR", *bad, sep="\n  "); return 1
    if not GATE: (out / "REHEARSAL").touch()
    plan = json.loads(plan_f.read_text()) if plan_f.exists() else {}
    lines = [json.loads(x) for x in res_f.read_text().splitlines()] if res_f.exists() else []
    done = {tuple(r["key"]) for r in lines if not r["failed"]}

    def say(*x): print(time.strftime("%F %T"), *x, flush=True)
    def save(key, r):
        with open(res_f, "a") as f: f.write(json.dumps({"key": key, "t": round(time.time()), **r}) + "\n"); f.flush(); os.fsync(f.fileno())

    for b in a.blocks.split(","):
        models, configs, cells, window, reps = BLOCKS[b]; window, reps = m.get("window_s", window), a.reps or m.get("reps", reps); configs = [x for x in configs if not a.configs or x in a.configs.split(",")] + [x for x in a.configs.split(",") if x.endswith("+g")]
        for model in models:
            if model not in m["models"]: say("no", model, "on this machine, block", b, "skipped"); continue
            mdl = m["models"][model]; gpus = mdl.get("gpus", m["gpus"]).split(",")[0] if b in ONE_GPU else mdl.get("gpus", m["gpus"]); m["tokenizer"] = mdl["path"]
            for rep in range(reps):
                order = configs[::-1] if rep % 2 else configs  # balanced: every config runs early and late
                for name in order:
                    todo = [x for x in cells if (b, model, name, rep, x) not in done]
                    if not todo: continue
                    if a.deadline and time.time() > a.deadline: say("deadline reached, stopping"); return 3
                    if a.dry: say(b, model, name, rep, todo, " ".join(serve_cmd(name, mdl, gpus, m["port"], m["server_cores"])[0]) if b != "B6" else ""); continue
                    tag = f"{b}.{model}.{name.replace(' ', '')}.r{rep}"
                    if b == "B6":
                        env = base_env(gpus.split(",")[0]) | {"VLLM_ENABLE_V1_MULTIPROCESSING": str(int(name == "LLM2"))}
                        with open(out / "logs" / f"{tag}.log", "w") as f:
                            r = sp.run(["taskset", "-c", m["server_cores"], STOCK, str(HERE / "offline.py"), json.dumps({**mdl, "window_s": window, "plan": str(plan_f), "model": model})], stdout=sp.PIPE, stderr=f, text=True, env=env, cwd="/")
                        plan = json.loads(plan_f.read_text()) if plan_f.exists() else plan
                        rows = [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]
                        for x in rows: save((b, model, name, rep, x["cell"]), {"failed": 0, **x})
                        if r.returncode or not rows: say("FAILED", tag, "exit", r.returncode); return 1
                        save((b, model, name, rep, "offline"), {"failed": 0, "cell": "offline"}); say(tag, [(x["cell"], x["req_s"]) for x in rows]); continue
                    try: srv = Server(name, mdl, gpus, m["port"], m["server_cores"], out / "logs" / f"{tag}.log")
                    except RuntimeError as e: say("FAILED", e); return 1
                    say(tag, f"up in {srv.start_s} s")
                    other = out / "logs" / f"{b}.{model}.{'FT' + name[1:] if name[0] == 'P' else 'P' + name[2:]}.r{rep}.log"
                    if GATE and other.exists() and (bad := fairness.check_pair(name, srv.log, "its pair", other)): srv.stop(); say("UNFAIR", *bad); return 1
                    try:
                        for x in todo:
                            c = cells[x] | mdl.get("cell", {}); k = f"{b}|{model}|{x}"; i = list(cells).index(x)
                            up = lambda n: -(-n // c.get("turns", 1)) * c.get("turns", 1)  # whole conversations only
                            if c.get("tool"): plan[k], warm = c["prompts"], {"failed": 0}  # the tool warms up itself
                            few = up(max(c["c"], 2 * m["client_procs"]))
                            if not c.get("tool"): warm = client(m, srv, c, few, 900 + i, "warm")  # untimed: compiles kernels, fills the prefix cache
                            if k not in plan:
                                w = client(m, srv, c, few * (2 if c["out"] > 500 or c.get("turns", 1) > 1 else 4), 800 + i, "size")
                                if w["failed"]: say("FAILED", tag, x, w["error"][:300], "see", srv.log); return 1
                                rate = (w.get("steady") or w)["req_s"] / c["batch"]
                                plan[k] = up(max(c["c"] * (4 if c["out"] >= 1000 else 10), round(rate * (m.get("window_s") or c.get("window", window))))); plan_f.write_text(json.dumps(plan, indent=1))
                            r = client(m, srv, c, plan[k], 10 * rep + i, tag, out / "raw" / f"{tag}.{i}.json.gz")
                            if p := srv.problems(): r["log_problems"] = p
                            save((b, model, name, rep, x), {"warm_failed": warm["failed"], "start_s": srv.start_s, **r})
                            say(f"  {x}: {r.get('req_s')} req/s in {r.get('duration_s')} s, first token {(r.get('ttft_ms') or {}).get('p50')} ms, hit {r.get('hit_rate')}, failed {r['failed']} {r['error'][:120]} {r.get('log_problems', '')}")
                            if r["failed"]: return 1
                    except RuntimeError as e: say("FAILED", e); return 1
                    finally: srv.stop()
    if GATE and not a.dry:
        bad, n, k = fairness.check_run(out); (out / "fairness.txt").write_text("\n".join(bad) if bad else f"FAIR: {n} server logs and {k} timed runs\n")
        if bad: say("UNFAIR", *bad); return 1
        say(f"fairness check passed: {n} server logs, {k} timed runs")
    say("ALL_DONE"); return 0


if __name__ == "__main__": sys.exit(main())
