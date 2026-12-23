"""Is this environment vllm-ft as documented? Run with the fork's own Python; build_ft.sh does it at the end.

Checks the interpreter, every package version against stock's list, the installed fork against its source commit,
and that the GIL stays off with PYTHON_GIL unset while everything the server imports is loaded."""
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

git = lambda *a: sp.run(["git", "-C", str(FT / "vllm"), *a], capture_output=True, text=True).stdout.strip()
probe = """import sys, vllm, vllm.entrypoints.cli.main, vllm.entrypoints.openai.api_server, vllm.v1.worker.gpu_worker, vllm.v1.worker.gpu_model_runner
import torch, triton, tokenizers, openai_harmony, xgrammar, tiktoken, vllm._C, vllm.vllm_flash_attn._vllm_fa2_C
print(vllm.__file__, sys._is_gil_enabled(), torch.__version__, torch.version.cuda, sep="|")"""
env = {k: v for k, v in os.environ.items() if k not in ("PYTHON_GIL", "PYTHONPATH")} | {"VLLM_USE_DEEP_GEMM": "0"}
r = sp.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd="/", env=env)
if r.returncode: bad.append("the server's modules do not import:\n" + r.stderr[-1500:])
else:
    where, gil, torch, cuda = r.stdout.strip().splitlines()[-1].split("|"); where = Path(where).parent
    if gil != "False": bad.append("a module turned the GIL on: " + "; ".join(re.findall(r"load module '([^']+)'", r.stderr)))
    src = FT / "vllm/vllm"
    if where.resolve() != src.resolve():
        files = [f for f in git("ls-files", "vllm").splitlines() if f.endswith(".py")]
        changed = [f for f in files if not (where.parent / f).exists() or not filecmp.cmp(where.parent / f, FT / "vllm" / f, shallow=False)]
        if not files or changed: bad.append(f"{len(changed)} of {len(files)} installed Python files differ from the source: {changed[:3]}")
    if dirty := git("status", "--porcelain", "--untracked-files=no"): bad.append("the fork's source has local changes:\n" + dirty)
print("\n".join(["PROBLEMS:", *bad]) if bad else f"OK: CPython {sys.version.split()[0]} without the GIL, {len(want)} packages at stock's versions except tokenizers {have['tokenizers']}, "
      f"torch {torch}, fork at {git('rev-parse', '--short', 'HEAD')} installed as a {'source folder' if where.resolve() == src.resolve() else 'package'}")
sys.exit(bool(bad))
