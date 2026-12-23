"""vLLM's own benchmark, `vllm bench serve`, for both sides, always run from stock's environment.

vbench.py CACHE_DIR [--only-prompts] -- <arguments of vllm bench serve>
The tool is not changed. Its prompts are kept in CACHE_DIR, because building one of 100,000 tokens takes most of a second, and so every setup gets the same ones.
run() is what runner.py calls. By default the tool opens all connections at once and keeps them, like any closed-loop load test."""
import collections, hashlib, json, os, pickle, re, statistics as st, subprocess as sp, sys, tempfile, threading, time
from pathlib import Path

HERE, HZ = Path(__file__).resolve().parent, os.sysconf("SC_CLK_TCK")


def arguments(c, model, port, prompts, seed):
    a = ["--model", model, "--served-model-name", "m", "--host", "127.0.0.1", "--port", str(port), "--seed", str(seed), "--num-prompts", str(prompts), "--max-concurrency", str(c["c"]), "--temperature", "0",
         "--random-input-len", str(c["new"]), "--random-output-len", str(c["out"]), "--random-range-ratio", str(c["ratio"]), "--num-warmups", str(c.get("warm", 2 * c["c"])),
         "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99", "--disable-tqdm"]
    if c["prefix"]: a += ["--random-prefix-len", str(c["prefix"])]
    if c.get("logprobs"): a += ["--logprobs", str(c["logprobs"])]
    if not c.get("images"): return a + ["--dataset-name", "random"]
    w, h = map(int, c["image_size"].split("x"))
    return a + ["--dataset-name", "random-mm", "--backend", "openai-chat", "--endpoint", "/v1/chat/completions", "--random-mm-base-items-per-request", str(c["images"]),
                "--random-mm-limit-mm-per-prompt", json.dumps({"image": c["images"], "video": 0}), "--random-mm-bucket-config", f"{{({h}, {w}, 1): 1.0}}"]


def usage(pgid):
    out = {}
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            f = open(f"/proc/{p}/stat").read(); r = f[f.rindex(")") + 2:].split()
            if int(r[2]) == pgid: out[p] = [open(f"/proc/{p}/cmdline").read().replace("\0", " ").strip()[:60], (int(r[11]) + int(r[12])) / HZ, int(r[17]), int(r[21]) * os.sysconf("SC_PAGE_SIZE") / 2**20]
        except (OSError, ValueError): pass
    return out


def connections(pgid, port):
    """Open connections per server process, the busiest first. Processes without one are not listed."""
    ino, n = set(), collections.Counter()
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        for w in map(str.split, open(f).readlines()[1:]):
            if w[1].endswith(f":{port:04X}") and w[3] == "01": ino.add(f"socket:[{w[9]}]")
    for p in usage(pgid):
        try: n[p] = sum(os.readlink(x.path) in ino for x in os.scandir(f"/proc/{p}/fd"))
        except OSError: pass
    return sorted((k for k in n.values() if k), reverse=True)


def run(m, srv, c, prompts, seed, tag, cores, py, env, raw=""):
    d = Path(m["prompts"]); d.mkdir(parents=True, exist_ok=True); tmp = Path(tempfile.mkdtemp())
    cmd = ["taskset", "-c", cores, py, str(HERE / "vbench.py"), str(d), "--", *arguments(c, m["tokenizer"], m["port"], prompts, seed), "--save-result", "--save-detailed", "--result-dir", str(tmp), "--result-filename", "r.json"]
    p = sp.Popen(cmd, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, env=env, cwd="/"); text, u0, t0, gpu, stop, seen = [], None, 0, [], threading.Event(), {}
    cpu = lambda: sum(map(int, open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split()[11:13])) / HZ

    def watch():
        time.sleep(4); seen["conns"] = connections(srv.pgid, m["port"])
        while not stop.wait(1):
            q = sp.run(["nvidia-smi", "-i", srv.gpus, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
            if q and not stop.is_set(): gpu.append(list(map(int, q)))
    for l in p.stdout:
        text.append(l)
        if "Starting main benchmark run" in l: u0, t0, c0 = usage(srv.pgid), time.time(), cpu(); th = threading.Thread(target=watch, daemon=True); th.start()
        if "Serving Benchmark Result" in l and u0: u1, n, c1 = usage(srv.pgid), time.time() - t0, cpu(); stop.set()
    if p.wait() or not (tmp / "r.json").exists() or not u0: raise RuntimeError(f"{tag}: vllm bench serve failed: {''.join(text)[-1500:]}")
    r = json.loads((tmp / "r.json").read_text()); g = lambda k: dict(p50=round(r[f"p50_{k}_ms"], 3), p90=round(r[f"p90_{k}_ms"], 3), p99=round(r[f"p99_{k}_ms"], 3), mean=round(r[f"mean_{k}_ms"], 3))
    use = sorted(((round((v[1] - u0.get(k, v)[1]) / n, 3), v[0]) for k, v in u1.items()), reverse=True); err = [e for e in r.get("errors", []) if e]
    if raw: __import__("gzip").open(raw, "wt").write(json.dumps({k: r[k] for k in ("input_lens", "output_lens", "ttfts", "itls", "start_times") if k in r}))
    for f in tmp.iterdir(): f.unlink()
    tmp.rmdir()
    return dict(tag=tag, tool="vllm bench serve", **{k: c.get(k) for k in ("prefix", "new", "out", "c", "batch", "range", "images", "image_size", "logprobs", "ratio")}, inject_rate=0, prompts=prompts, seed=seed, arrive=0, text=True,
                failed=prompts - r["completed"], error=err[0][:300] if err else "", duration_s=round(r["duration"], 3), req_s=round(r["request_throughput"], 3), out_tok_s=round(r["output_throughput"], 1), total_tok_s=round(r["total_token_throughput"], 1),
                ttft_ms=g("ttft"), tpot_ms=g("tpot"), itl_ms=g("itl"), e2e_ms=g("e2el"), prompt_tokens=[min(r["input_lens"]), max(r["input_lens"])], hit_rate=None, conns=seen.get("conns"),
                server=dict(cores=round(sum(x for x, _ in use), 2), procs=len(u1), threads=sum(v[2] for v in u1.values()), rss_mib=round(sum(v[3] for v in u1.values())), by_proc=[x for x in use if x[0] > .02][:12]),
                gpu_util=[round(st.mean(x)) for x in zip(*gpu)] or None, client=dict(cores=[round((c1 - c0) / n, 2)], busy=False, limited=(c1 - c0) / n > .85))


if __name__ == "__main__":
    import argparse, asyncio
    from vllm.benchmarks import serve
    sys.stdout.reconfigure(line_buffering=True)  # run() times the server from the line that announces the main run
    i = sys.argv.index("--"); cache, only = Path(sys.argv[1]), "--only-prompts" in sys.argv[:i]; ap = argparse.ArgumentParser(); serve.add_cli_args(ap); args = ap.parse_args(sys.argv[i + 1:]); make = serve.get_samples

    def get_samples(args, tokenizer):
        key = {k: str(v) for k, v in sorted(vars(args).items()) if re.match(r"random_|num_prompts|seed|dataset|model$|backend|input_len|output_len", k)}
        f = cache / (hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20] + ".pkl")
        if not f.exists():
            t = time.time(); x = make(args, tokenizer); g = f.with_suffix(f".{os.getpid()}"); g.write_bytes(pickle.dumps(x)); g.rename(f); print(f"built {len(x)} prompts in {time.time() - t:.0f} s", flush=True)
        return pickle.loads(f.read_bytes())
    if only:
        from vllm.tokenizers import get_tokenizer
        import numpy as np, random
        random.seed(args.seed); np.random.seed(args.seed); args.ignore_eos = True; get_samples(args, get_tokenizer(args.model))
    else: serve.get_samples = get_samples; serve.main(args)
