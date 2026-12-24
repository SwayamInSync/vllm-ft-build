"""gc_diag.py MACHINE.json OUTDIR: how often the collector runs inside the servers and for how long. A callback is loaded into every process through PYTHONPATH, so these runs are not benchmarks and no speed is quoted from them."""
import glob, json, os, sys, time
from pathlib import Path
import runner
from runner import BLOCKS, client
m = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); runner.GATE = False; m.setdefault("port", 8600); base = runner.serve_cmd; D = ""
def serve(*a): c, e = base(*a); return c, e | {"PYTHONPATH": str(Path(__file__).resolve().parent / "gc_site"), "GC_TIME": D}
runner.serve_cmd = serve; W = m.get("window_s", 45)
for block in ("G4", "GE"):
    models, configs, cells, *_ = BLOCKS[block]; model = models[0]
    if model not in m["models"]: continue
    m["tokenizer"] = m["models"][model]["path"]; plan = {}
    for name in configs:
        D = str(out / f"{block}.{name.replace(' ', '')}"); os.makedirs(D, exist_ok=True); [os.unlink(f) for f in glob.glob(D + "/*.gc")]
        s = runner.Server(name, m["models"][model], m["gpus"], m["port"], m["server_cores"], D + "/server.log")
        try:
            for cell, c in cells.items():
                if cell == "32 > 1, c256": continue
                w = client(m, s, c, max(64, 4 * c["c"]), 700, "warm")
                n = plan.setdefault(cell, max(10 * c["c"], round((w.get("steady") or w)["req_s"] / c["batch"] * W * (1.7 if c.get("embed") else 1))))
                t0 = time.time(); x = client(m, s, c, n, 5, "diag"); t1 = time.time(); ev = {f: [tuple(map(float, l.split())) for l in open(f)] for f in glob.glob(D + "/*.gc")}; ev = {f: [q for q in e if t0 <= q[0] <= t1] for f, e in ev.items()}
                allq = [q for e in ev.values() for q in e]; worst = max((sum(q[1] for q in e) for e in ev.values()), default=0)
                print(f"{block} {name:7} {cell:48} collections {len(allq):5} | longest {max((q[1] for q in allq), default=0):7.0f} ms | busiest process {worst / (t1 - t0) / 10:5.1f}% of the time | freed {sum(q[3] for q in allq):10,.0f} | slowest request {x['e2e_ms']['max']:7.0f} ms | failed {x['failed']}", flush=True)
        finally: s.stop()
