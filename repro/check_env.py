"""Is this environment vllm-ft as documented? Run with the fork's own Python; build_ft.sh does it at the end.

Checks the interpreter, every package version against stock's list, the installed fork against its source commit,
and which modules of the server would turn the GIL on. PYTHON_GIL=0 stops them, so the server needs it. Only the known ones may."""
import filecmp, importlib.metadata as md, os, re, subprocess as sp, sys, sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent; FT = Path(os.environ.get("FT_DIR", HERE.parent / "env/ft")); bad = []
DIFFERENT = {"tokenizers": "0.23.1", "tilelang": "0.1.9", "triton": "3.6.0", "vllm": "0.22.1"}  # the first is newer than stock's (0.22.2 is not thread-safe), the others only carry a local label
BUILD_ONLY = {"cmake", "semantic-version", "setuptools-rust", "setuptools-scm", "vcs-versioning", "wheel"}
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()

if sys.version_info[:3] != (3, 14, 6) or not sysconfig.get_config_var("Py_GIL_DISABLED"): bad.append(f"Python is {sys.version}")
want = dict(l.strip().split("==") for l in (HERE / "packages.txt").read_text().splitlines()); want = {norm(k): v for k, v in want.items()}
have = {norm(d.metadata["Name"]): d.version for d in md.distributions()}
for k in sorted(want.keys() | have.keys()):
    if k in BUILD_ONLY and k not in want: continue
    exp, got = DIFFERENT.get(k, want.get(k)), have.get(k)
    if exp is None: bad.append(f"extra package {k}=={got}")
    elif got is None: bad.append(f"missing package {k}=={exp}")
    elif (got.split("+")[0] if k in DIFFERENT else got) != exp and not (k == "vllm" and got.startswith("0.1.dev")): bad.append(f"{k} is {got}, expected {exp}")

COMPILED = ["_C", "_C_stable_libtorch", "_moe_C", "cumem_allocator", "spinloop", "vllm_flash_attn._vllm_fa2_C"]  # what declares that it does not need the GIL
git = lambda *a: sp.run(["git", "-C", str(FT / "vllm"), *a], capture_output=True, text=True).stdout.strip()
# These do not declare that they work without the GIL. vLLM uses OpenCV for videos and for some picture models, each call with
# data of its own, gRPC to send traces, from one thread, and fastsafetensors only to load weights, if asked to. FlashInfer loads
# the other two for Blackwell GPUs.
KNOWN = {"cv2", "grpc", "fastsafetensors", "cudnn", "cutlass"}
probe = """import sys
for name in sys.argv[1:]: sys.modules[name] = None  # leave it out, to see what else turns the GIL on
import vllm, vllm.entrypoints.cli.main, vllm.entrypoints.openai.api_server, vllm.v1.worker.gpu_worker, vllm.v1.worker.gpu_model_runner
import importlib, torch, triton, tokenizers, openai_harmony, xgrammar, tiktoken, vllm.v1.threaded.server
for name in %r: importlib.import_module("vllm." + name)
print(vllm.__file__, sys._is_gil_enabled(), torch.__version__, torch.version.cuda, sep="|")""" % COMPILED
env = {k: v for k, v in os.environ.items() if k not in ("PYTHON_GIL", "PYTHONPATH", "PYTHONWARNINGS")} | {"VLLM_USE_DEEP_GEMM": "0"}
found = set()
while True:
    r = sp.run([sys.executable, "-c", probe, *sorted(found)], capture_output=True, text=True, cwd="/", env=env)
    m = re.search(r"load module '([^'.]+)", r.stderr); name = m and m[1]
    if r.returncode or name not in KNOWN - found: break
    found.add(name)
if r.returncode: bad.append("the server's modules do not import:\n" + r.stderr[-1500:])
else:
    where, gil, torch, cuda = r.stdout.strip().splitlines()[-1].split("|"); where = Path(where).parent
    if gil != "False": bad.append(f"a module turns the GIL on that is not on the list of known ones: {name}")
    src = FT / "vllm/vllm"
    if where.resolve() != src.resolve():
        files = [f for f in git("ls-files", "vllm").splitlines() if f.endswith(".py")]
        changed = [f for f in files if not (where.parent / f).exists() or not filecmp.cmp(where.parent / f, FT / "vllm" / f, shallow=False)]
        if not files or changed: bad.append(f"{len(changed)} of {len(files)} installed Python files differ from the source: {changed[:3]}")
    if (commit := os.environ.get("FORK_COMMIT")) and git("rev-parse", "HEAD") != commit: bad.append(f"the source is at {git('rev-parse', '--short', 'HEAD')}, not at {commit[:10]}")
    if dirty := git("status", "--porcelain", "--untracked-files=no"): bad.append("the fork's source has local changes:\n" + dirty)
print("\n".join(["PROBLEMS:", *bad]) if bad else f"OK: CPython {sys.version.split()[0]} without the GIL, {len(want)} packages at stock's versions except tokenizers {have['tokenizers']}, "
      f"start it with PYTHON_GIL=0 because of {', '.join(sorted(found)) or 'nothing'}, "
      f"torch {torch}, fork at {git('rev-parse', '--short', 'HEAD')} installed as a {'source folder' if where.resolve() == src.resolve() else 'package'}")
sys.exit(bool(bad))
