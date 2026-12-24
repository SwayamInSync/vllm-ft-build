"""Write machine.json for this machine: which CPU cores serve and which send requests, KV cache sizes, and the official models.

mkmachine.py OUT.json --models 0.6B,VL8B [--gpus 0,1] [--kv-gb 60] [--max-len 8192] [--download]
Models are official Hugging Face repositories at pinned revisions. --download fetches the ones that are missing."""
import argparse, json, os, subprocess, sys
from collections import defaultdict
from pathlib import Path
from paths import FT_PY, HF_HOME

MODELS = {  # name: repository, revision, longest context used
    "0.6B": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", 40960),
    "VL8B": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", 32768),
    "7B-1M": ("Qwen/Qwen2.5-7B-Instruct-1M", "e28526f7bb80e2a9c8af03b831a9af3812f18fba", 131072),
    "E0.6B": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", 8192),
    "360M": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951", 8192),  # for small GPUs
}
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("out"); ap.add_argument("--models", default="0.6B,VL8B,7B-1M", help="of " + ", ".join(MODELS)); ap.add_argument("--gpus", default="")
ap.add_argument("--kv-gb", type=float, default=60, help="KV cache per GPU, the same for both sides"); ap.add_argument("--max-len", type=int, default=0, help="a shorter context, for small GPUs")
ap.add_argument("--download", action="store_true"); a = ap.parse_args()
gpus = a.gpus or ",".join(subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.split())


def snapshot(repo, rev):
    p = Path(HF_HOME) / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    if a.download: subprocess.run([FT_PY, "-c", "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja'])", repo, rev], check=True, env=os.environ | {"HF_HOME": HF_HOME, "PYTHON_GIL": "0"})
    if not (p / "config.json").exists(): sys.exit(f"{repo} is not in {HF_HOME}. Run again with --download")
    return p


def without_dual_chunk(src):
    """The official files, linked, without dual_chunk_attention_config: vLLM 0.22.1, stock and fork alike, cannot start with it on
    FlashAttention ("unexpected keyword argument 'layer_idx'"). It only matters for prompts above 262,144 tokens."""
    dst = Path(HF_HOME) / "no-dual-chunk" / src.parents[1].name; dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name not in ("config.json", "sparse_attention_config.json") and not os.path.lexists(dst / f.name): (dst / f.name).symlink_to(f.resolve())
    c = json.loads((src / "config.json").read_text()); c.pop("dual_chunk_attention_config"); (dst / "config.json").write_text(json.dumps(c, indent=2)); return dst


def model(name):
    repo, rev, longest = MODELS[name]; p = snapshot(repo, rev)
    return {"path": str(without_dual_chunk(p) if name == "7B-1M" else p), "repo": repo, "revision": rev, "kv_bytes": int(a.kv_gb * 1e9), "max_len": min(longest, a.max_len or longest)}


rows = [list(map(int, l.split(","))) for l in subprocess.run(["lscpu", "-p=CPU,CORE,NODE"], capture_output=True, text=True).stdout.splitlines() if l[0] != "#"]
core = defaultdict(list); [core[node, c].append(cpu) for cpu, c, node in rows]
cores = [sorted(v) for _, v in sorted(core.items())]; n = len(cores); k = max(4, round(n * .27)); join = lambda xs: ",".join(str(c) for x in xs for c in x)
server, client = cores[:n - k], cores[n - k:]; half = len(server) // 2; g = gpus.split(",")
models = {m: model(m) for m in a.models.split(",")}
configs = [json.loads((Path(x["path"]) / "config.json").read_text()) for x in models.values()]
vocab = min([150000] + [c.get("vocab_size") or c["text_config"]["vocab_size"] for c in configs])  # random prompts use token ids below this
Path(a.out).write_text(json.dumps({
    "gpus": gpus, "server_cores": join(server), "client_cores": join(client), "client_procs": min(8, k), "vocab": vocab, "forbid_backends": ["TRITON_ATTN"],
    "split": [[g[0], join(server[:half])], [g[-1], join(server[half:])]], "models": models}, indent=1))
print(f"{n} physical cores: {n - k} for the server, {k} for the client; GPUs {gpus}")
