"""Fails if PATCH_LOG.md misses a changed file, a fork option or a commit, if a commit's title does not name its patch, or if stored files and commits do not match. Run it after every change to the fork."""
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
table = re.split(r"^## The \w+ patches$", log, flags=re.M)[1].split("\n## ")[0]  # patch number -> its commits
major = {int(c[1]): {int(x) for x in re.findall(r"\d+", c[4])} for l in table.splitlines() if re.match(r"\| \d+ \|", l) for c in [l.split("|")]}
named = {int(x) for m in re.findall(r"commits? ((?:\d+(?:, | and )?)+)", log) for x in re.findall(r"\d+", m)}
subjects, stored = git("log", "--reverse", "--format=%s", f"{BASE}..HEAD"), sorted((PATCHES / "vllm").glob("*.patch"))
if len(subjects) != len(stored): bad.append(f"{len(subjects)} commits but {len(stored)} files: run make_patches.sh")
for i, (s, f) in enumerate(zip(subjects, stored), 1):
    title = re.search(r"^Subject: \[PATCH[^\]]*\] (.*(?:\n .*)*)", f.read_text(), re.M)[1].replace("\n", "")
    if f"{i:04d}" != f.name[:4] or title != s: bad.append(f"file {f.name} is not commit {i}: {s}")
    kind = re.match(r"(Patch \d+|Profiling|Experiment|Cleanup): ", s); n = kind and re.search(r"\d+", kind[1])
    if not kind and i not in (1, 2, 4, 5): bad.append(f"commit {i} does not say which patch it belongs to: {s}")
    if n and i not in major.get(int(n[0]), ()): bad.append(f"commit {i} is not listed under patch {n[0]}: {s}")
    if not n and i not in named: bad.append(f"commit {i} is not in the log: {s}")
print("\n".join(bad) if bad else f"PATCH_LOG.md covers {len(files)} changed files, {len(opts)} options and {len(stored)} commits, each equal to its file, in {len(major)} patches"); sys.exit(bool(bad))
