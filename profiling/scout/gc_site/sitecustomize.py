# every collection of this process, with its time, its length in ms, its generation and what it freed
import os
T = os.environ.get("GC_TIME")
if T:
    import gc, os, time
    st = [0.0]
    def cb(phase, info):
        if phase == "start": st[0] = time.time()
        else:
            with open(f"{T}/{os.getpid()}.gc", "a") as f: f.write(f"{st[0]:.4f} {(time.time() - st[0]) * 1e3:.2f} {info['generation']} {info['collected']}\n")
    gc.callbacks.append(cb)
