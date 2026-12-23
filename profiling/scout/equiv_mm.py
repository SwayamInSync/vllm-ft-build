"""Do pictures give stock's answers? Greedy chat requests, one at a time, then 8 at once. Runs before any picture workload is timed.

equiv_mm.py MACHINE.json MODEL OUTDIR [--configs P2,P2,FT2,FT2-other]     TEXT ONLY: --text-only, for models without pictures
A second P2 shows how far stock is from itself. FT2-other runs another copy of the fork's Python files, from the folder in FT_OTHER_DIR, for example an older commit.
One at a time, request i goes to GPU i % 2 on every server, so the caches of all servers are in the same state. Where two answers split, the margin is how
much more likely the first server found its own token than the other's: near 0 is a coin toss that rounding can flip, a large one is a real difference.
Fails on a split with a margin above 0.25, or above twice the largest one between two stock starts, on a failed request, a GIL warning or another prompt length."""
import argparse, concurrent.futures as cf, json, os, random, sys, urllib.request as u
from pathlib import Path
import runner

ap = argparse.ArgumentParser(); ap.add_argument("machine"); ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--configs", default="P2,P2,FT2"); ap.add_argument("--text-only", action="store_true"); a = ap.parse_args()
m = json.load(open(a.machine)); runner.GATE = not m.get("rehearsal"); mdl = m["models"][a.model]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); port = m.get("port", 8600) + 7; gpus = mdl.get("gpus", m["gpus"])
sys.argv = ["lcclient.py", "--port", "1", "--model", "m", "--text", mdl["path"], "--images", "1", "--image-size", mdl.get("cell", {}).get("image_size", "mix"), "--c", "1", "--prompts", "1"]
import lcclient  # noqa: E402  the same pictures as the benchmark

W = ["Describe the colours in this picture.", "What do you see?", "Is it bright or dark, and why?", "Name the main colour.", "Write one sentence about the mood."]
T = ["Explain how a bicycle stays upright.", "List three uses of copper.", "Write a haiku about rain.", "What is 17 times 23? Show the steps.", "Summarise the water cycle.", "Name four planets and one fact about each."]
r = random.Random(5); say = lambda t: '{"role":"user","content":[' + t + "]}"; text = lambda t: '{"type":"text","text":' + json.dumps(t) + "}"
if a.text_only: Q = [say(text(t)) for t in T] + [say(text(f"{t} Answer for a {w}.")) for t in T for w in ("child", "teacher")]
else:
    lcclient.photos(); P = [lcclient.picture("eq", i) for i in range(12)]
    Q = [say(P[i] + "," + text(r.choice(W))) for i in range(8)] + [say(P[8] + "," + P[9] + "," + text("Compare the two pictures."))]
    Q += [say(P[i % 3] + "," + text(W[0])) + ',{"role":"assistant","content":"It is mixed."},' + say(text(t)) for i, t in enumerate(W * 2)] + [say(text(t)) for t in T[:3]]  # seen pictures, later turns, plain text


def ask(port, q, rank=None):
    b = ('{"model":"m","max_tokens":64,"temperature":0,"logprobs":true,"top_logprobs":8,"messages":[' + q + "]}").encode(); h = {"Content-Type": "application/json"} | ({} if rank is None else {"X-data-parallel-rank": str(rank)})
    d = json.load(u.urlopen(u.Request(f"http://127.0.0.1:{port}/v1/chat/completions", b, h), timeout=300)); c = d["choices"][0]["logprobs"]["content"]
    return [[x["token"] for x in c], [x["logprob"] for x in c], d["usage"]["prompt_tokens"], [{t["token"]: t["logprob"] for t in x["top_logprobs"]} for x in c]]


def splits(x, y):
    """[(request, token, margin)] for every pair of answers that split."""
    o = []
    for i, (p, q) in enumerate(zip(x, y)):
        k = next((k for k, (s, t) in enumerate(zip(p[0], q[0])) if s != t), None)
        if k is not None: o.append((i, k, round(p[1][k] - p[3][k].get(q[0][k], -99), 3)))
    return o


def side(k, name):
    base = runner.config; runner.config = lambda x: base(x.split("-")[0]) if "-" not in x else (lambda t: (t[0], t[1] | {"PYTHONPATH": os.environ["FT_OTHER_DIR"]}, t[2]))(base(x.split("-")[0]))
    try:
        s = runner.Server(name, mdl, gpus, port, m["server_cores"], out / f"mm.{a.model}.{k}.{name}.log")
        try:
            n = len(gpus.split(",")); one = [ask(port, q, i % n if n > 1 else None) for i, q in enumerate(Q)]
            with cf.ThreadPoolExecutor(8) as ex: many = list(ex.map(lambda q: ask(port, q), Q * 2))
            return one, many, s.problems()
        finally: s.stop()
    finally: runner.config = base


names = a.configs.split(","); GAP = .25; R = [side(k, n) for k, n in enumerate(names)]; ref = R[0]; bad = []
same = lambda x, y: sum(p[0] == q[0] for p, q in zip(x, y)); far = lambda x, y: max((abs(i - j) for p, q in zip(x, y) if p[0] == q[0] for i, j in zip(p[1], q[1])), default=0)
(out / f"mm.{a.model}.answers.json").write_text(json.dumps(dict(zip([f"{k} {n}" for k, n in enumerate(names)], R))))
own = max((x[2] for x in splits(ref[0], R[1][0]) + splits(ref[1], R[1][1])), default=0) if len(R) > 1 and names[1] == names[0] else 0; limit = max(GAP, 2 * own)
for k, (n, x) in enumerate(zip(names, R)):
    if not k: continue
    print(f"{a.model} {n}{' again' if n == names[0] else ''} against {names[0]}: one at a time {same(ref[0], x[0])}/{len(Q)}, 8 at once {same(ref[1], x[1])}/{2 * len(Q)}, largest logprob difference {far(ref[0], x[0]):.4f}\n    splits one at a time (request, token, margin): {splits(ref[0], x[0])}\n    margins of the splits 8 at once: {sorted((z[2] for z in splits(ref[1], x[1])), reverse=True)}")
    if n != names[0] and (w := [z for z in splits(ref[0], x[0]) + splits(ref[1], x[1]) if z[2] > limit]): bad.append(f"{n} gives other answers: {w}")
    if [p[2] for p in x[0]] != [p[2] for p in ref[0]]: bad.append(f"{n} counts other prompt lengths")
bad += [f"{n}: {x[2]}" for n, x in zip(names, R) if x[2]]
print(a.model, "FAILED " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
