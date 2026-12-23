"""Fails if PATCH_LOG.md misses a changed file, a fork option or a patch, or if patches and commits do not match. Run it after every change to the fork."""
import re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE, TREE, PATCHES = "0decac0d96", REPO / "env/ft/vllm", REPO / "patches"; log = (Path(__file__).parent / "PATCH_LOG.md").read_text(); bad = []
git = lambda *a: subprocess.run(["git", "-C", str(TREE), *a], capture_output=True, text=True, check=True).stdout.splitlines()
if git("status", "--porcelain"): bad.append("the fork has uncommitted changes")
files = set(git("diff", "--name-only", BASE)) | set(git("ls-files", "--others", "--exclude-standard"))
for f in sorted(files):  # a file counts as covered by its name, or by its last two parts when the name is common
    p = Path(f); names = [str(Path(*p.parts[-2:]))] if p.name in ("__init__.py", "serving.py") else [p.name]
    if not any(n in log for n in names): bad.append(f"changed file not in the log: {f}")
opts = set(re.findall(r"VLLM_FT_[A-Z_]+[A-Z]|VLLM_TRACE_OUTPUT_STAGES", "\n".join(git("grep", "-hoE", r"VLLM_FT_[A-Z_]+|VLLM_TRACE_OUTPUT_STAGES", "--", "vllm"))))
if extra := {o for o in opts if o not in log}: bad.append(f"options not in the log: {sorted(extra)}")
for d in (x for x in PATCHES.iterdir() if x.is_dir() and x.name not in ("vllm", "triton")):  # dependencies; patches/triton belongs to the Docker build
    row = next((l for l in log.splitlines() if f"patches/{d.name}/`" in l), ""); n = len(list(d.glob("*.patch")))
    if not row or f"{n:04d}" not in row: bad.append(f"the {n} patches in patches/{d.name} are not in the log")
subjects, stored = git("log", "--reverse", "--format=%s", f"{BASE}..HEAD"), sorted((PATCHES / "vllm").glob("*.patch"))
if len(subjects) != len(stored): bad.append(f"{len(subjects)} commits but {len(stored)} patch files: run make_patches.sh")
for i, (s, f) in enumerate(zip(subjects, stored), 1):
    title = re.search(r"^Subject: \[PATCH[^\]]*\] (.*(?:\n .*)*)", f.read_text(), re.M)[1].replace("\n", "")
    if f"{i:04d}" != f.name[:4] or title != s: bad.append(f"patch {f.name} is not commit {i}: {s}")
    if f"{i:04d}" not in log: bad.append(f"patch {i:04d} is not in the log: {s}")
print("\n".join(bad) if bad else f"PATCH_LOG.md covers {len(files)} changed files, {len(opts)} options and {len(stored)} patches, each equal to its commit"); sys.exit(bool(bad))
