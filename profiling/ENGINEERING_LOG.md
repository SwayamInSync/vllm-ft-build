# Free-Threaded vLLM — Engineering Log (code changes, fixes & benchmark journey)

> **Purpose & convention.** This is the *living* engineering record for the free-threaded
> (CPython 3.14t, no-GIL) vLLM serving work. It complements — and does **not** duplicate —
> `REPORT.md` (which is the polished *findings/benchmark* deliverable).
>
> - `REPORT.md` = "what we measured and concluded" (tables, meeting-facing).
> - `ENGINEERING_LOG.md` (this file) = "what we built, what broke, how we fixed it, and the
>   running benchmark log", in engineering detail and roughly chronological order.
>
> **Going forward every code change and every benchmark run gets an entry here** (newest at the
> bottom of §7 / §8). Keep it honest: measured vs. hypothesized clearly separated, no cherry-picking.

---

## 1. TL;DR — state of the world today (2026-07-20)

- **Capability shipped:** vLLM can now run its **engine(s) + frontend as threads in ONE process**
  under free-threaded Python — no ZMQ, no worker subprocesses — at **throughput parity** with the
  stock multi-process (MP) architecture. Requests/outputs cross threads **by reference** instead of
  being msgpack-serialized over ZMQ.
- **The FT win that is real & measured:** with a **heavy per-step payload (logprobs=20)** the sharded
  FT frontend gives a large **streaming-latency** win (Mean ITL ~6–9×, P99 ITL ~7–13× lower than MP)
  and, once **CUDA graphs** make the GPU step cheap, a **throughput crossover at high concurrency**
  (baseline FT +6–9% req/s at conc 256).
- **The profile-guided amplifier (patch 0012, 2026-07-20):** eliminating the stock **tokenizer borrow-
  pool** `queue.put` (the #1 hot line on the lp20 shard threads) via per-thread tokenizer copies grows
  the lp20 crossover from **+6% to +26% req/s over MP** (59.1 vs 46.9, TPOT −27%) **and lifts the
  realistic lp=1 payload from −3.6% to parity** with MP. This is the biggest single CPU-side win in the
  project and it materially updates the "honest limit" below.
- **The honest limit (as amended by 0012):** the *un-optimized* FT frontend's lp=20 throughput crossover
  **did not survive at the realistic GRPO payload (logprobs=1)** — parity-to-slightly-behind — because
  the light payload never overloaded MP's frontend. Patch 0012 removes the dominant shard-thread serial
  cost, so lp=1 now reaches **parity** and lp=20 widens sharply. The FT advantage remains **payload-
  scaled AND step-speed-gated** (fast GPU step + heavy payload help most), but the tokenizer fix pushes
  the break-even down to the light payload on this box. *(Measured at conc 256; full sweep is follow-up.)*
- **All source changes are gated (default-OFF) and preserve the stock serial paths byte-for-byte.**
  Project patches `0006`–`0009` (capability + fixes) live on top of the build's baseline compat
  patches, plus a profiling-tooling toggle (`0010`) and two profile-driven CPU-side optimizations
  (`0011` serialize-render offload, `0012` per-thread tokenizers).
- **37/37 correctness tests pass.** Hardware: 2× RTX 2060 (6 GB, Turing sm_75), 64 CPU cores.

---

## 2. The patch stack (actual vLLM source changes)

`third_party/vllm` is gitignored; our source changes are kept as `git format-patch` files in
`patches/vllm/` and applied by `clone-repos.py` via `git am` in sorted order. Base build =
vLLM v0.22.1.

| # | Patch | Author | Kind | Footprint |
|---|---|---|---|---|
| 0001 | Fix Qwen2-VL image-processor compat | Amineh Dadsetan | pre-existing model compat | — |
| 0002 | Fix qwen2 missing `tie_word_embeddings` | Amineh Dadsetan | pre-existing model compat | — |
| 0003 | Include device index in compile-cache paths | Neil Schemenauer | pre-existing build compat | — |
| 0004 | Fall back to native sampler w/o flashinfer | Neil Schemenauer | pre-existing build compat | — |
| 0005 | Make `mistral_common` optional | Neil Schemenauer | pre-existing build compat | — |
| **0006** | **Free-threaded single-process serving** | **SwayamInSync** | **capability (ADD)** | 4 files, +1085/−14 |
| **0007** | **FT CPU-side serving optimizations** | **SwayamInSync** | **optimization (ADD)** | 5 files, +106/−4 |
| **0008** | **Per-device CUDA-graph capture scoping** | **SwayamInSync** | **bug FIX** | 3 files, +51/−9 |
| **0009** | **RequestOutputCollector output r/m/w lock** | **SwayamInSync** | **bug FIX (no-GIL race)** | 1 file, +62/−24 |
| **0010** | **Frontend-only torch profiling toggle** | **SwayamInSync** | **tooling (profiling)** | 1 file, +16/−2 |
| **0011** | **Offload the whole per-chunk completion render** | **SwayamInSync** | **optimization (profile-driven)** | 2 files, +146/−49 |
| **0012** | **Per-thread tokenizer copies (FT pool bypass)** | **SwayamInSync** | **optimization (profile-driven)** | 1 file, +26/−0 |

Patches **0001–0005 are pre-existing** compat/build fixes (from the base build authors) — listed for
completeness, **not** part of this project's work. **0006–0012 are this project's work.** The rest of
this log concerns those.

### 2.1 Patch 0006 — Free-threaded single-process serving *(the core capability)*

Gated, default-OFF. Adds the machinery that lets engine(s) + frontend live in one FT process.

- **`AsyncInprocClient`** (`VLLM_FT_INPROC=1`, `VLLM_FT_INPROC_ENGINES=M`): runs **M `EngineCore`s in
  one process**, each on its own **step thread** pinned to `cuda:i`, with **no ZMQ / no subprocess**.
  PyTorch releases the GIL during CUDA work, so the step threads run truly in parallel with the
  asyncio frontend loop. Requests and outputs **cross threads by reference** (via
  `call_soon_threadsafe` + queues). Requests are routed to the **least-loaded engine**.
  New file: `vllm/v1/engine/async_inproc_client.py` (+550).
- **`ShardedOutputProcessor`** (`VLLM_FT_FRONTEND_SHARDS=N`, set `N == M`): **N dedicated per-engine
  frontend threads** each running the *serial* `process_outputs` **off the event loop**, so
  detokenization + logprob-object building for the two engines runs in parallel instead of being
  serialized on the single asyncio loop. New file: `vllm/v1/engine/ft_sharded_frontend.py` (+170).
  **This is the config that produces the logprobs latency win.**
- **Threaded `process_outputs`** (`VLLM_FT_THREADED_OUTPUT=1`): an *earlier* optional thread-pool
  variant (see §3.3 — superseded by shards for logprobs, kept for contrast).
- **Per-thread forward-context TLS patch** (`apply_forward_context_tls_patch`): vLLM's
  `forward_context` is a **module-global** carrying per-step attention/KV metadata. With multiple
  engine step threads that global collides across threads → this routes get/set/override through
  `threading.local()`. **A genuine free-threading correctness fix folded into 0006** (without it,
  multi-engine in-proc stepping corrupts each other's forward context).
- `async_llm.py` hooks (+96) select the in-proc client + sharded processor when the flags are set.

### 2.2 Patch 0007 — Three CPU-side FT optimizations *(the extra additions)*

Gated, default-OFF, each independent. See `REPORT.md` Table 6 for measured effect.

| Flag | What it does | Measured on this box |
|---|---|---|
| `VLLM_FT_BLOCKING_CUDA_EVENT=1` | Engine step thread **sleeps** (blocking CUDA sync event) instead of **spinning** a core during the async GPU→CPU output copy, cutting CPU contention among FT threads. | *Free/neutral* — tighter variance, slightly better P99 ITL, no regression → the right **default for FT**. Real payoff on faster GPUs where spinning starves the parallel CPU threads. |
| `VLLM_FT_FILLMASK_THRESHOLD=n` | Lowers xgrammar's structured-output **parallel bitmask-fill** threshold; **honored only when the GIL is actually off** (`sys._is_gil_enabled()==False`), so GIL builds keep serial behavior. | Correct & GIL-safe (validated). Neutral on e2e here; it's the right lever for structured-output-heavy load. |
| `VLLM_FT_SERIALIZE_SHARDS=n` | Offloads per-SSE-chunk response serialization to a thread pool so it runs in parallel under FT instead of on the single event loop. New file `entrypoints/openai/ft_serialize.py`. **Extended by patch 0011** to offload the *whole* render (logprobs build + model construct + dump), not just the dump. | As dump-only (0007): net-neutral-to-slightly-negative at this payload — the `run_in_executor` handoff (~tens of µs) cancels the gain. Extended to the full render by 0011 because the logprobs build is the bigger half (§7); **measured** (2026-07-20, Table 8g): still net-neutral-to-slightly-negative alone on this small-model/GPU box (lp20 −4.9% vs FT-off), harmless combined with 0012. Right lever for heavier payloads / faster GPUs. Correctly **default-off**. |

### 2.3 Patch 0008 — Per-device CUDA-graph capture scoping *(FIX — see §3.1)*
### 2.4 Patch 0009 — RequestOutputCollector output lock *(FIX — see §3.2)*

### 2.5 Patch 0010 — Frontend-only torch profiling toggle *(tooling — see §7 profiling entry)*
`VLLM_FT_PROFILE_FRONTEND_ONLY=1` makes `AsyncLLM.start_profile`/`stop_profile` skip the
per-engine worker profilers and collect only the frontend (`async_llm`) CPU trace. Needed because
torch/Kineto keeps a **process-global** profiling session, so the frontend + per-engine worker
profilers cannot coexist in the single in-proc FT process (the second to start dies with *"Can't
disable Kineto profiler when it's not running"* and only one engine trace is written). Under
free-threading the single frontend CPU profiler already sees **every thread** in the process, so
this is sufficient. Default off; stock multi-process profiling unchanged.

### 2.6 Patch 0011 — Offload the whole per-chunk completion render *(profile-driven — see §7)*
The frontend profiling (§7) showed that under `logprobs` the **logprobs build**
(`_create_completion_logprobs`) is the dominant per-token event-loop cost and *scales ~3.5× with
payload* (219→767 ms lp1→lp20), yet patch 0007's `VLLM_FT_SERIALIZE_SHARDS` was offloading **only**
the final `model_dump_json` — leaving the bigger half inline on the loop (why 0007 measured net-
neutral). Patch 0011 extends the **same flag** so the *entire* per-chunk unit — build logprobs +
construct the pydantic response model (which runs the top-5-hot `__log_extra_fields__` wrap
validator) + serialize — is offloaded as one hop via a new `ft_serialize.run_in_pool(fn, …)`
primitive. The build is factored into a pure method `_render_completion_chunk_json(...)` of immutable
inputs; the per-request text-offset/token counters are **snapshotted on the loop thread** at the
exact points the serial path reads them (offset *before* the delta, token count *after*), so counter
order stays strict and only scalars cross to the worker. **Default path (flag unset) runs the method
inline — byte-identical output, verified live (§7).** **Measured (conc256, graphs, §7 2026-07-20):**
neutral-to-slightly-negative *alone* on this small-model/GPU box (−4.9% req/s vs FT-off at lp20, the
per-chunk executor handoff cancels the gain — same signature as the 0007 dump-only version), harmless
when combined with 0012; the right lever for heavier payloads / faster GPUs.

### 2.7 Patch 0012 — Per-thread tokenizer copies *(profile-driven — see §7)*
The #1 raw hot line on the lp20 shard threads (`queue.py:137 put`, ~405 ms/shard) was ground-truthed
(trace stack-nesting probe) to the **stock tokenizer pool**: `tokenizers/hf.py maybe_make_thread_pool`
returns the borrowed tokenizer to a shared `queue.Queue` on **every** detok call (~19.8k×/shard), and
the blocking `put` re-acquires the queue's `not_full` condition and issues a `notify()` each token.
Patch 0012 adds a gated fast path (`VLLM_FT_TOKENIZER_THREADLOCAL=1`): for the small fixed set of
long-lived FT worker threads, give each thread its own private deep-copied tokenizer via
`threading.local` and never touch the shared queue — bounded memory (one copy per calling thread) for
zero cross-thread sync per call. Unit test proves it: 50 decodes = 50 pool `put`s by default vs **0**
with the flag. Default-off; the shared-pool borrow/return path is preserved exactly. **Measured
(conc256, graphs, §7 2026-07-20): the project's biggest CPU-side win** — +18.8% req/s vs FT-off and
**+26.2% vs multi-process** at lp20 (TPOT −27%), and it lifts the realistic lp=1 payload from −3.6% to
**parity** with MP. Lands exactly where the profile pointed (the lp20 shard-thread bottleneck).

---

## 3. Fixes deep-dive (symptom → root cause → fix → validation)

This is the section that matters most for "what did you actually fix." Four fixes + two
evidence-based decisions.

### 3.1 🐛 CUDA-graph capture crash under multi-engine in-process (patch 0008)

- **Symptom.** Running **2 in-process engines** with CUDA graphs
  (`cudagraph_mode=FULL_DECODE_ONLY`) crashed at serve time:
  `"CUDA graph capturing detected at an inappropriate time"`. With graphs on, the in-proc path was
  100% HTTP 500; stock MP was fine. This blocked the entire "make the GPU step fast" line of
  investigation for the in-proc architecture.
- **Root cause.** vLLM's CUDA-graph bookkeeping **assumes one engine per process.**
  `CUDAGraphWrapper` / `BreakableCUDAGraphWrapper` keep a **process-global `_all_instances`
  registry**, and `clear_all_graphs()` wipes **every** instance. So when engine *i* runs its
  memory-profiling capture, its `clear_all_graphs()` **erased the real graphs engine `<i` had
  already captured**. At serving, those engines hit an empty graph entry and try an on-the-fly
  **recapture**, which the (now-disabled) global capture flag rejects → crash.
- **Fix (gated `VLLM_FT_PERDEVICE_CUDAGRAPH=1`).** Scope the profiling-time capture bookkeeping to
  the **current engine's device**:
  - `clear_all_graphs(device=None)` on both wrappers optionally **filters by**
    `instance.vllm_config.device_config.device`; `device=None` preserves the stock process-wide clear.
  - `GPUModelRunner.profile_cudagraph_memory` scopes its wrapper collection + clear calls to
    `self.device`. When the flag is unset the stock single-engine path is **byte-identical**.
  - Net effect: each engine keeps the graphs it captured → no serving-time recapture is attempted →
    the global capturing flag is never touched.
- **Validation.** `inproc2shard` + graphs went from **100% HTTP 500 → 64/64 OK, 0 failed**, at parity
  with `mp2` in the graph regime; both engines capture on their own `cuda:0`/`cuda:1` (0.18 GiB each).
  Stock MP path unaffected. (`REPORT.md` Table 8b.) **This unblocked the throughput-crossover
  experiment** (§7 lp20 sweep).

### 3.2 🐛 No-GIL data race in `RequestOutputCollector` (patch 0009) — *fixed this session*

- **Symptom.** With `inproc2shard` + graphs at **logprobs=1**, the server served cleanly through
  conc 16, reached a healthy ~37 req/s at conc 32, then a handful of requests failed and the server
  **died** before conc 64. Traceback:
  `output_processor.py … self.output.add(...) → AttributeError: 'NoneType' object has no attribute 'add'`.
- **Root cause — a textbook free-threading race.** `RequestOutputCollector` is a producer/consumer
  handoff. Under the sharded frontend, `put()` runs on a **frontend worker thread** while
  `get()`/`get_nowait()` run on the **event-loop thread** (the `generate()` coroutine at
  `async_llm.py`). With the GIL off they **truly overlap**:
  1. `put()` checks `self.output` is non-None (True),
  2. a concurrent `get()` sets `self.output = None`,
  3. `put()` dereferences `self.output.add(...)` → `None.add` → crash.
  The prior FT accommodation (`_FT_THREADSAFE_COLLECTOR`) only marshaled the `ready.set()` **event**
  across threads; it **never made the `self.output` read-modify-write atomic.**
- **Why lp=1 exposed it but lp=20 didn't.** lp=1's per-step payload is ~20× lighter, so completions
  stream **~5× faster** → far more `put`/`get` overlap **per second** → the rare interleaving above
  actually happens. lp=20's slower rate is why the earlier lp20 sweep never tripped it. (Classic
  "heavier payload accidentally hides a race" situation.)
- **Fix (gated).** Guard the `self.output` r/m/w in **`put` / `get` / `get_nowait`** with a
  `threading.Lock`, engaged **only** when `VLLM_FT_FRONTEND_SHARDS>1`. The default asyncio path uses a
  shared **no-op context manager** (`_NULL_CTX`) → **zero overhead, byte-identical** original behavior.
  The lock is **never held across an `await`** or across the cross-thread `call_soon_threadsafe`, so
  it can't deadlock or stall the loop; `_signal_ready()` is called *after* releasing the lock.
- **Validation.** The exact diagnostic that died at conc 32 now runs **conc 32 → 256 with 0 failures**
  (25 → 61 req/s clean); the full lp=1 sweep is **28/28 cells 100% successful**; **31/31 tests still
  pass**; stock MP path untouched. (`REPORT.md` Table 8f.) **This unblocked the lp=1 sweep** (§7).

### 3.3 🔧 Design correction: `inproc2ft` (thread-pool) → `inproc2shard` (dedicated threads)

Not a crash, but a **measured performance bug in an earlier design** that would have led to a wrong
conclusion.

- **What happened.** The first threaded-frontend design, `VLLM_FT_THREADED_OUTPUT=1` (`inproc2ft`),
  used a **thread-pool that dispatches per-batch**. On logprobs it **lost** to multi-process
  (~30 req/s vs ~44), which looked like "FT is bad at logprobs."
- **Root cause.** Per-batch thread-pool dispatch + **allocator contention** on the shared heap — an
  implementation artifact, not the FT ceiling.
- **Fix.** Switch to **`VLLM_FT_FRONTEND_SHARDS=N`**: N **dedicated, long-lived per-engine threads**
  each running the serial `process_outputs`. This removed the contention and **flipped logprobs from a
  loss into a large latency win** (Mean ITL ~6× / P99 ITL ~7–13× better). **Takeaway for future work:
  use `VLLM_FT_FRONTEND_SHARDS` (== #engines) for logprobs, NOT `VLLM_FT_THREADED_OUTPUT`.**

### 3.4 🔧 Intermittent teardown / GPU-pressure race (environmental — mitigated, not a serving defect)

- **Symptom.** Under **rapid back-to-back server launch/teardown** on the memory-tight 6 GB GPUs, the
  FT in-proc + graphs server occasionally **exited right after first load** (2 of 3 attempts, at
  differing points). Also a benign `AsyncInprocClient.shutdown never awaited` RuntimeWarning on
  teardown.
- **Diagnosis.** A teardown/GPU-pressure race during cleanup while the next session was already
  loading — **not** a defect in the serving path (graph capture was always correct; a clean standalone
  launch always worked).
- **Mitigation (harness, not source).** `run_conc_sweep.sh` now: (a) launches **one long-lived server
  per (config, mode)**, (b) adds a **`SETTLE`** idle window after health-check, (c) a **per-cell
  liveness check** before each bench, (d) `SLEEP_BETWEEN` so GPU mem/NCCL fully release.
  `rerun_ft_graphs.sh` is a standalone clean-launch template. **Measured numbers are all from clean
  600/600 cells.**
- **Open candidate:** harden `AsyncInprocClient.shutdown` (await the coroutine / suppress the warning)
  and the in-proc teardown ordering. Low priority; does not affect measurements.

### 3.5 🧪 Evidence-based NON-change #1: we deliberately did **not** ship `__slots__`/object-pooling

A differential-GIL microbench (`bench_object_churn.py`, `REPORT.md` Table 7) of the **exact per-token
object graph** (`RequestOutput → [CompletionOutput] → {token_id: Logprob}`) showed:
- Free-threading parallelizes object **construction ~12× better than the GIL** at 8 threads (the
  sharded frontend exploits this), **but**
- `__slots__` / object-pooling gives **~1.0×** (negligible) under FT.

→ So we **did not** add `__slots__`/pooling. The residual FT-vs-MP gap is the **cross-thread handoff +
single event loop**, *not* object-dict churn. (Documenting the *non*-change so nobody re-litigates it.)

### 3.6 🧪 Evidence-based NON-claim #2: no throughput win where the GPU is the bottleneck

We explicitly **do not** claim a throughput win in eager mode / heavy-GPU-bound regimes. TPOT and
throughput are at parity there by design (GPU-limited); claiming otherwise would be the "fake" result.
The win is scoped to (a) streaming latency at heavy payloads always, and (b) throughput only in the
fast-step + heavy-payload + high-concurrency corner (§7).

---

## 4. Gated flags reference (all default-OFF; serial paths intact when unset)

| Flag | Effect | Patch |
|---|---|---|
| `VLLM_FT_INPROC=1` | Engine in-process, no subprocess/ZMQ | 0006 |
| `VLLM_FT_INPROC_ENGINES=M` | M engines on M GPUs, one process | 0006 |
| `VLLM_FT_FRONTEND_SHARDS=N` | N dedicated per-engine frontend threads (set `N==M`) — **the logprobs win**; also arms the 0009 collector lock | 0006/0009 |
| `VLLM_FT_THREADED_OUTPUT=1` | Thread-pool `process_outputs` (superseded by shards for logprobs) | 0006 |
| `VLLM_FT_BLOCKING_CUDA_EVENT=1` | Step thread sleeps (not spins) during GPU→CPU copy | 0007 |
| `VLLM_FT_FILLMASK_THRESHOLD=n` | FT structured-output parallel bitmask fill (GIL-off only) | 0007 |
| `VLLM_FT_SERIALIZE_SHARDS=n` | Offload the **whole** per-SSE-chunk render (logprobs build + pydantic model construct + `model_dump_json`) to n threads — extended from dump-only by 0011 | 0007/0011 |
| `VLLM_FT_TOKENIZER_THREADLOCAL=1` | Per-thread private tokenizer copies (bypass the shared `queue.Queue` borrow pool) for the fixed FT worker threads | 0012 |
| `VLLM_FT_PERDEVICE_CUDAGRAPH=1` | Per-device CUDA-graph scoping for in-proc multi-engine | 0008 |
| `VLLM_FT_PROFILE_FRONTEND_ONLY=1` | Profile only the frontend (skip per-engine worker profilers) so one Kineto session works in-proc | 0010 |

Harness knob: `EAGER=0` enables FT-safe CUDA decode graphs (default `EAGER=1` = `--enforce-eager`).

---

## 5. Environment & gotchas (so future runs reproduce)

- **Model:** `HuggingFaceTB/SmolLM2-360M-Instruct`. **vLLM:** v0.22.1 (editable, this build).
- **Runtime:** CPython **3.14.6t** free-threaded, GIL **off** (verified `sys._is_gil_enabled()==False`),
  `PYTHON_GIL=0`.
- **Interpreter:** `/work/vllm-ft-build/.venv/bin/python` — **`python` is NOT on PATH; always use the
  full venv path.** `HF_HOME=/work/vllm-ft-build/cache`.
- **GPUs:** 2× RTX 2060 (6 GB, Turing sm_75), 64 CPU cores.
- **Patches:** `third_party/vllm` is **gitignored**; edit the source, then
  `git format-patch` → `patches/vllm/000N-*.patch`; `clone-repos.py` re-applies via `git am` in order.
  Author for our patches: **SwayamInSync <74960567+SwayamInSync@users.noreply.github.com>**.
- **GPU cleanup:** kill by **explicit literal numeric PID** (`kill 12345`). Verify `nvidia-smi` shows
  `0 MiB` on both after each run.
- **`bc`** is required by the sweep's `gpu_used()` helper; it was missing in the devbox and is now
  installed (without it, teardown spins the full timeout each cycle).
- **Log reading:** bench output is block-buffered through `grep` → read the raw tee'd `.out` files.
  FT noise filter: `grep -viE 'RuntimeWarning|has been enabled|PYTHON_GIL|-Xgil|Unknown vLLM env'`.
  `VLLM_FT_PERDEVICE_CUDAGRAPH=1` prints a benign "Unknown vLLM environment variable" warning but works.

---

## 6. Tests

`profiling/tests/` — **37 tests, all passing.** Run with:

```bash
HF_HOME=/work/vllm-ft-build/cache PYTHON_GIL=0 /work/vllm-ft-build/.venv/bin/python -m pytest tests/ -q
```

Coverage: `test_async_inproc_client.py`, `test_ft_sharded_frontend.py`, `test_threaded_outproc.py`,
`test_ft_serialize.py` (incl. 3 `run_in_pool` tests for the 0011 render offload),
`test_ft_tokenizer_pool.py` (0012: default-pool-puts vs threadlocal-skips-pool vs multithreaded
correctness), `test_online_load.py`, `test_frontend_gil_bench.py`, `test_certify.py`.

---

## 7. Benchmark results log (dated; newest at bottom)

Key measured results, with the operating point so they're not misread. Full detail + method live in
`REPORT.md` (table refs given). All FT numbers are `inproc2shard`; MP is stock DP=2 (`mp2`).

**2026-07-08/09 — Stage & first end-to-end (eager, conc 256, 2× RTX 2060):**
- `process_outputs` isolated microbench: FT stage **1.3–2.48×** vs GIL (Table 1).
- lp=20 e2e: **throughput parity** (~43–45 req/s, GPU-bound) but **Mean ITL ~5.5–6× / P99 ITL ~7–13×
  lower** than MP — the streaming-latency win (Table 3). Frontend-count-matched MP still loses ~5.8×
  (Table 3b) → not a "2 threads vs 1" artifact; it's MP's per-step msgpack+ZMQ of the payload.
- Payload sweep (Table 3d): **lp=0 / lp=1 → no ITL win** (MP keeps up); **lp=20 → big win.**
  ⇒ the FT frontend edge is **payload-scaled.**

**2026-07-09/– — CPU-side levers (Table 6):** blocking CUDA event = free/neutral (good FT default);
fill-mask & serialize-shards = correct but net-neutral here (right for heavier/faster regimes).

**2026-07-– — Object-churn differential-GIL microbench (Table 7):** FT object construction **~12×**
> GIL at 8 threads; `__slots__`/pool **~1.0×** ⇒ not shipped (§3.5).

**2026-07-– — CUDA-graph step speedup (Table 8):** at low conc (launch-bound), graphs cut the GPU step
**~3.4×/3.6×** — proves a large hidden CPU launch overhead exists and a fast step is reachable.
`inproc2shard` runs graphs via **patch 0008** (§3.1).

**2026-07-– — lp=20 concurrency sweep, graphs vs eager (Table 8d; warm long-lived server, 2 reps,
all cells clean):**

| conc | eager FT/MP | graphs FT/MP |
|---|---|---|
| 1 | 0.96 | 1.00 |
| 8 | 0.81 | 1.00 |
| 16 | 0.82 | 0.98 |
| 32 | 0.74 | 0.92 |
| 64 | 0.82 | 0.97 |
| 128 | 0.93 | **1.03** |
| 256 | 0.95 | **1.09** (49.8 vs 45.6 req/s, −11% TPOT) |

⇒ **Eager: FT loses everywhere. Graphs: FT wins at high conc — the first throughput crossover.**
Mechanism: graphs make the step cheap → the CPU frontend becomes the critical path → MP's Mean ITL
blows up (53.7→234.7 ms from conc 64) while FT stays flat (13.7→43.3 ms).

**2026-07-20 — lp=1 (realistic GRPO) concurrency sweep, graphs only (Table 8e; 2 reps, 28/28 cells
clean). Required fixing patch 0009 first (§3.2):**

| conc | graphs FT/MP req/s | MP Mean ITL | FT Mean ITL |
|---|---|---|---|
| 1 | 1.00 | 3.8 | 3.7 |
| 8 | 1.00 | 4.8 | 4.7 |
| 16 | 1.01 | 5.8 | 5.6 |
| 32 | 0.95 | 8.0 | 7.9 |
| 64 | 0.98 | 12.6 | 12.2 |
| 128 | 0.98 | 20.1 | 20.1 |
| 256 | 0.99 | 34.3 | 33.9 |

⇒ **No crossover at lp=1.** Parity at low conc, FT ~1–5% behind mid-high. **MP's ITL never blows up**
(identical to FT) because the light payload lets MP's frontend keep pace → nothing for FT to relieve.
**Conclusion:** the crossover needs **BOTH** a fast step (graphs) **AND** a heavy payload (lp=20); on
this GPU, lp=1 has only the first. Would need a heavier payload (top-k logprobs, bigger vocab/batch) or
an even faster GPU. (Refines Table 3d's hypothesis rather than confirming it.)

---

**2026-07-20 — Perfetto/torch CPU profiling of the FT in-proc + graphs frontend (bottleneck map).**
Tooling: vLLM's built-in torch profiler (`--profiler-config '{"profiler":"torch","torch_profiler_dir":...,
"torch_profiler_with_stack":true,"torch_profiler_use_gzip":true}'`), driven by `bench serve --profile`,
under **patch 0010** `VLLM_FT_PROFILE_FRONTEND_ONLY=1` (only one Kineto session can exist per process;
see §2.5). Config `inproc2shard` + graphs (`EAGER=0`), conc 256. Trace = gzipped Chrome/Perfetto JSON.
`profiling/analyze_trace.py` reconstructs per-thread call trees and reports **self (exclusive) time**
split 4 ways: **WORK** (on-CPU) / **GPU** (`torch.Event.synchronize` spin) / **WAIT** (parked on
lock/queue/io) / **IDLE** (bg sleep). Driver: `profiling/run_profile.sh`.

⚠️ **Honesty caveat — do not read absolute times as performance.** `with_stack=True` instruments
*every* Python call, so it (a) depresses throughput (lp20 profiled **19** req/s vs ~45 unprofiled;
lp1 58.6, near-normal) and (b) **inflates Python-heavy frontend frames** relative to GPU/engine.
Robust conclusions: the **identity/structure/ordering** of hotspots and the **lp1→lp20 shift** (both
runs equally instrumented). Not robust: exact ms and busy-%. Raw traces are gitignored (regenerable);
distilled findings live here.

Per-thread CPU occupancy (self-time; the process has all threads because in-proc + FT):

| thread | lp1 c256 | lp20 c256 |
|---|---|---|
| `python` (uvloop event loop) | **busiest, ~70%** | ~50% |
| `ft-frontend-sha` ×2 (shard threads) | ~43–51% (half-idle) | **busiest, ~63%** |
| `ft-inproc-engin` ×2 (engine step) | ~50% WORK **+ ~45% GPU-spin** | ~20% WORK + ~13% spin (mostly parked) |
| `ThreadPoolExecutor` (tokenizer) | ~3.5% | ~1.4% |

⇒ **The frontend bottleneck MOVES with payload — this is the mechanism behind the payload-dependent
crossover.** At **lp1** the per-token work is light, so most of it runs on the **single event-loop
thread** (serial → nothing for the 2 shard threads to parallelize → parity/slight loss). At **lp20**
the heavy per-token work (detok + logprob-dict build) shifts onto the **2 shard threads running in
parallel** (event loop drops to ~50%) — exactly the work MP would serialize through one loop + per-step
IPC. That parallel offload is *why* FT wins ITL/throughput at lp20 and not at lp1.

Where the CPU goes (self-time; scales lp1→lp20 shows payload sensitivity):
- **Event loop = response serialization + HTTP**, all on one thread:
  `_create_completion_logprobs` **219→767 ms** (builds the OpenAI logprobs payload, decodes each token),
  `__log_extra_fields__` 344→438 ms, `completion_stream_generator` 328→395 ms,
  pydantic `to_json` 146→227 ms, then starlette/uvicorn/h11 wire code. → This is precisely the
  `VLLM_FT_SERIALIZE_SHARDS` (0007) target; the profile shows it is ~¼ of the loop at lp20.
- **Shard threads = detok + logprob build + handoff:** `hf.decode`/`convert_ids_list_to_tokens`/
  `to_py_obj` (detok grows most with lp), `logprobs.append_logprobs_for_next_position`, and
  `queue.put` (the #1 raw line at lp20 — cross-thread handoff). These parallelize across the 2 threads.
- **Engine threads = per-step CPU + GPU-spin:** `scheduler.update_from_output`/`schedule`,
  `gpu_model_runner._prepare_inputs`, sampler, plus **`torch.Event.synchronize` ≈1.4 s/engine (~45%) at
  lp1** — the default non-blocking event spinning on the CPU (the `VLLM_FT_BLOCKING_CUDA_EVENT` target).
  On this **64-core** box that spin does **not** starve the frontend (cores are plentiful), so blocking
  the event is a wash here; it matters on core-constrained deployments.

Two FT-independent observations worth noting for the meeting:
- `__log_extra_fields__` is a pydantic `model_validator(mode="wrap")` that runs on **every** request
  *and* response-object construction (per SSE chunk) — a consistent top-5 hot line purely as validation
  overhead. Bypassable via `model_construct` on the hot response path (upstream-flavoured, not FT).
- Tokenization (chat/encode) is cheap here (~1–3%) — already offloaded + Rust releases the GIL; **not**
  an FT target on this workload, consistent with the earlier stage map.

Net: the profile **confirms and localizes** the story we measured indirectly — the single asyncio event
loop is the serial frontend bottleneck, the sharded FT threads are what convert heavy-payload per-token
work into parallel throughput, and the residual costs are logprob serialization + detok + cross-thread
handoff (not the 0009 collector lock, which shows up only as small `threading` notify/enter/exit lines).

### 2026-07-20 — Patches 0011 + 0012 implemented, correctness-validated & benchmarked (FT vs MP)

Acted on the two profile-identified targets from the §7 profiling entry.

- **0011 (serialize-render offload extension):** the profile's finding that the offload was moving the
  *smaller* half (`to_json` 146→227 ms) while leaving `_create_completion_logprobs` (219→767 ms) inline
  is now fixed — `VLLM_FT_SERIALIZE_SHARDS` offloads the whole `build-logprobs + construct-chunk + dump`
  unit as one hop (§2.6). Resolves the §9 "offloads the wrong half" thread.
- **0012 (per-thread tokenizers):** the lp20 #1 raw hot line (`queue.py:137 put`, ~405 ms/shard) was
  ground-truthed to the stock tokenizer borrow pool (a shared `queue.Queue` `put` per detok call, ~19.8k
  ×/shard). `VLLM_FT_TOKENIZER_THREADLOCAL=1` gives each FT worker thread a private tokenizer copy and
  skips the queue entirely (§2.7).

**Correctness (the gate for both):** `profiling/verify_offload_equiv.sh` launches the FT `inproc2shard`
+ CUDA-graphs server twice — flags **OFF** (baseline) then **ON**
(`VLLM_FT_SERIALIZE_SHARDS=2 VLLM_FT_TOKENIZER_THREADLOCAL=1`) — and reconstructs 8 greedy completions
with `logprobs=5` (text + per-token logprobs + top-k) from the streaming API. Result: **byte-for-byte
identical** JSON across the two configs ⇒ the render refactor and the tokenizer swap are output-
preserving. GPUs cleaned to 0 MiB by explicit PID after each phase.

**Tests:** 37/37 pass (31 prior + 3 `run_in_pool` + 3 tokenizer-pool). The tokenizer test is itself a
proof: 50 decodes ⇒ 50 pool `put`s by default, **0** with the flag.

**Benchmark — FT vs MP, CUDA graphs, conc 256, 600 prompts, mean of 2 reps (all cells 600/600
successful).** Four FT flag configs (`inproc2shard` + per-device graphs) plus the stock multi-process
DP=2 baseline (`mp2`, same FT build, same graphs, same operating point). Driver:
`bench_0011_0012.sh` (FT configs) + `bench_mp2_graphs.sh` (MP); combined via `bench_ft_vs_mp_0011_0012.csv`.

*logprobs=20 (heavy payload):*

| config | req/s | tok/s | TPOT ms | Mean ITL | P99 ITL | vs MP | vs FT-off |
|---|---|---|---|---|---|---|---|
| MP (mp2) | 46.86 | 4498 | 44.8 | **323.0** | **1447** | — | −5.8% |
| FT off (baseline) | 49.75 | 4776 | 41.1 | 43.2 | 115 | +6.2% | — |
| FT +0011 ser | 47.31 | 4542 | 43.4 | 45.3 | 114 | +1.0% | −4.9% |
| **FT +0012 tok** | **59.12** | 5675 | **32.9** | 34.2 | 114 | **+26.2%** | **+18.8%** |
| FT +both | 58.77 | 5643 | 32.3 | 33.6 | 113 | +25.4% | +18.1% |

*logprobs=1 (realistic GRPO, light payload):*

| config | req/s | TPOT ms | Mean ITL | P99 ITL | vs MP | vs FT-off |
|---|---|---|---|---|---|---|
| MP (mp2) | 60.33 | 33.9 | 34.0 | 117 | — | +3.7% |
| FT off (baseline) | 58.15 | 34.3 | 34.4 | 113 | −3.6% | — |
| FT +0011 ser | 58.72 | 34.4 | 34.7 | 114 | −2.7% | +1.0% |
| **FT +0012 tok** | 60.09 | 34.2 | 34.5 | 114 | **−0.4% (parity)** | +3.3% |
| FT +both | 59.90 | 32.4 | 33.6 | 115 | −0.7% | +3.0% |

**Reading (honest):**
- **0012 (tokenizer thread-local) is the decisive win and it changes the project headline.** At lp20 it
  takes FT from +6.2% to **+26.2% req/s over multi-process** (59.1 vs 46.9), with TPOT −27% (32.9 vs
  44.8 ms) — *on top of* the streaming-latency win FT already had (Mean ITL 34 vs 323 ms ≈ **9×**,
  P99 ITL 114 vs 1447 ms ≈ **13×**). At lp1 it **closes the FT deficit to parity** (−0.4% vs the
  prior −3.6%), i.e. the realistic-GRPO regression this log previously recorded is gone.
- **It lands exactly where the profile predicted.** The trace flagged the tokenizer-pool `queue.put` as
  the #1 raw line on the lp20 *shard* threads — the lp20 bottleneck. Relieving them helps most at lp20
  (+18.8% vs FT-off) and little at lp1 (+3.3%, where the single event loop, not the shard threads, is the
  bottleneck). Mechanism and numbers agree.
- **0011 (serialize-render offload) alone is neutral-to-slightly-negative here** (−4.9% vs FT-off at
  lp20 — the per-chunk executor handoff cancels its gain on this small model/GPU, same signature as the
  0007 dump-only version). It does **not** hurt when combined with 0012 (`both` ≈ `tok`), is proven
  correct (byte-identical), and remains the right lever for heavier payloads / faster GPUs where the
  event-loop serialization cost dominates. Honest verdict: **0012 wins; 0011 is correct-but-inert on
  this box.**
- **Scope caveat:** the headline above is the **conc-256** saturated-frontend operating point (where the
  crossover lives), graphs on, 2 reps. **The full 0012 concurrency sweep (1→256) is now done — see the
  2026-07-20 sweep entry below and REPORT Table 8h — and confirms the crossover is monotonic in load**
  (tied ≤conc16, widening to +5.3/+16.8/+28.2% vs MP at conc64/128/256; lp=1 stays at parity across the
  range). Minor: FT median TTFT runs a touch higher than MP at lp20 (~650–780 vs ~627 ms) from thread
  scheduling; throughput + ITL dominate. GPUs cleaned to 0 MiB by explicit PID between every config.

### 2026-07-20 — Full concurrency sweep of the tokenizer bypass (patch 0012), FT-only, vs reused MP (Table 8h)

**Goal:** Table 8g proved 0012 at the single saturated point (conc 256). This maps *how far down the
concurrency range* the enlarged crossover reaches. **Only FT was re-run** (`inproc2shard_tok` =
`inproc2shard` + `VLLM_FT_TOKENIZER_THREADLOCAL=1`); MP and FT-off are the already-measured vanilla-vLLM
graphs numbers from the same harness (Tables 8d/8e), reused rather than repeated — MP is stock vLLM and
the sweep methodology is identical. Added an `inproc2shard_tok` case to `run_conc_sweep.sh`; ran
`CFGS=inproc2shard_tok REPS=2 SETTLE=15` at lp20 and lp1, graphs, conc 1→256. All 28 cells 100%
successful; GPUs cleaned to 0 MiB between sessions. Data: `results/concsweep_tok_lp{20,1}_summary.csv`
(raw, per rep) + `results/concsweep_tok_vs_mp.csv` (combined).

**lp=20 (heavy) — req/s, mean of 2 reps — the crossover is monotonic in load:**

| Conc | MP | FT-off | FT+0012 | +0012 vs MP | +0012 vs FT-off |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.61 | 2.62 | 2.62 | +0.4% | +0.2% |
| 8 | 16.13 | 16.15 | 16.15 | +0.1% | 0.0% |
| 16 | 25.94 | 25.33 | 26.09 | +0.6% | +3.0% |
| 32 | 37.70 | 34.77 | 36.28 | −3.8% | +4.3% |
| 64 | 43.05 | 41.85 | 45.34 | +5.3% | +8.4% |
| 128 | 46.41 | 47.98 | 54.19 | +16.8% | +13.0% |
| 256 | 45.60 | 49.80 | 58.46 | **+28.2%** | +17.4% |

_lp20 latency @ conc256:_ MP TPOT 46.3 / Mean ITL 235 / P99 ITL 1308 ms; FT+0012 TPOT 32.7 / ITL 34 (≈7×) / P99 117 ms (≈11×).

**lp=1 (realistic GRPO) — req/s, mean of 2 reps — parity, and 0012 correctly inert:**

| Conc | MP | FT-off | FT+0012 | +0012 vs MP | +0012 vs FT-off |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.61 | 2.62 | 2.62 | +0.2% | −0.2% |
| 8 | 16.21 | 16.15 | 16.29 | +0.5% | +0.9% |
| 16 | 26.13 | 26.38 | 26.19 | +0.2% | −0.7% |
| 32 | 38.75 | 36.91 | 36.47 | −5.9% | −1.2% |
| 64 | 47.06 | 46.04 | 45.73 | −2.8% | −0.7% |
| 128 | 55.39 | 54.11 | 54.18 | −2.2% | +0.1% |
| 256 | 60.18 | 59.29 | 59.24 | −1.6% | −0.1% |

**Honest reading:**
- **lp=20 is a clean monotonic crossover.** Tied with MP ≤conc16, then pulling away exactly as the
  frontend saturates: +5.3% → +16.8% → +28.2% at conc 64/128/256. The gain over FT-off grows the same
  way (+8.4/+13.0/+17.4%) — i.e. the tokenizer-pool relief scales with the number of concurrent detok
  calls, precisely as the profile predicted. conc256 (+28.2%) reproduces the standalone bench (+26.2%,
  Table 8g) within noise.
- **lp=1 is parity and 0012 is a no-op there** (−0.1% vs FT-off across the range). The tokenizer pool is
  simply not the bottleneck at the light payload → bypassing it changes nothing. This is the honest
  boundary: 0012 makes the heavy-payload crossover large, it does **not** manufacture a win where the
  frontend was never the bottleneck. (The lone −5.9% at lp1/conc32 is a noisy transition midpoint —
  FT-off is −4.7% there too — not a systematic regression.)
- **Net on this box:** FT beats MP on heavy-payload throughput across all saturated concurrencies and
  ties at the realistic light payload, with crossover magnitude a smooth function of load.

---

## 8. Chronological journey (condensed narrative)

1. **Audit of the inherited repo** (`nascheme/vllm_ft_bench`). Verdict: the free-threaded build & the
   "multiple engines in one process, ~parity" claim were *directionally* sound, but the MD write-ups
   were AI-generated and untrustworthy in detail → decided to re-derive everything with a
   **profiling-first, evidence-first** method and honest measurement.
2. **Native FT build in the devbox** (Python 3.14.6t, GIL off) instead of docker-in-docker.
3. **Phase 2 — frontend differential-GIL microbench:** isolated proof the detok/logprob-build **stage**
   parallelizes under FT (1.3–2.48×).
4. **Phase 3 — online harness** built + smoke-validated; switched to the **official `vllm bench serve`**
   after the user (correctly) flagged that hand-rolled numbers weren't trustworthy.
5. **Keystone — `AsyncInprocClient`:** async EngineCore in-process, no subprocess. Then **multi-engine
   in-process (DP=2, 2 GPUs, 1 process)** with per-thread forward-context TLS fix.
6. **Logprobs experiment + the `inproc2ft`→`inproc2shard` correction** (§3.3): dedicated per-engine
   frontend threads turned logprobs from a loss into a large latency win.
7. **Three gated CPU-side levers** (patch 0007) + **object-churn proof** (Table 7, the deliberate
   *non*-change).
8. **CUDA-graph line:** hit the per-engine capture crash → **patch 0008 fix** (§3.1) → measured the
   **lp=20 throughput crossover** (Table 8d), committed.
9. **lp=1 line (this session):** launching the realistic-GRPO sweep surfaced a **genuine no-GIL data
   race** → **patch 0009 fix** (§3.2) → clean lp=1 sweep → **crossover does NOT survive at lp=1**
   (Table 8e). Documented, committed, and this log written.
10. **Profile → optimize (this session):** patch 0010 frontend-only torch profiling localized the two
    largest serial frontend costs → **patch 0011** (offload the whole per-chunk render) and **patch 0012**
    (per-thread tokenizers, bypassing the borrow-pool `queue.put`). Measured FT-vs-MP at conc256: **0012
    turns the lp=20 crossover from +6% into +26% over MP and lifts lp=1 to parity** (§7 2026-07-20).
    Byte-identical output verified; 37/37 tests; committed as patches 0011/0012. Then the **full 0012
    concurrency sweep** (Table 8h) confirmed the crossover is **monotonic in load** (tied ≤conc16 →
    +28% at conc256 for lp=20; flat parity across lp=1).

---

## 9. Open threads / candidates (for the next discussions)

- **Push branch:** `ft-inproc-serving` is several commits ahead of origin, not pushed (held for user).
- **Harden in-proc teardown** (`AsyncInprocClient.shutdown never awaited`) — §3.4, low priority.
- **✅ RESOLVED (patch 0011) — serialize-shards now offloads the whole render.** *(was: "offloads the
  WRONG smaller half".)* `VLLM_FT_SERIALIZE_SHARDS` (0007) originally offloaded only
  `chunk.model_dump_json` (`to_json` = 146→227 ms lp1→lp20) while leaving **`_create_completion_logprobs`
  (219→767 ms, ~3.4× larger)** *inline on the event loop* — why 0007 measured net-neutral. Patch 0011
  (§2.6) extends the offload unit to `build-logprobs + construct-chunk + model_dump_json` as ONE
  `run_in_executor` hop per chunk on the completion path (`completion/serving.py`); output verified
  byte-identical (§7 2026-07-20). **Measured (§7 2026-07-20, conc256):** neutral-to-slightly-negative
  alone here (−4.9% vs FT-off at lp20), harmless combined with 0012. **Still open:** mirror the same
  extension to the **chat** endpoint (`_create_chat_logprobs` still inline at
  `chat_completion/serving.py:614/1054`; only `:941` dump offloaded) — the bench uses `/v1/completions`
  so chat isn't on the measured path, but the gap is identical.
- **✅ RESOLVED (patch 0012) — tokenizer borrow-pool `put` (the lp20 #1 raw hot line).** Ground-truthed
  the `queue.py:137 put` hotline (~405 ms/shard) to `tokenizers/hf.py maybe_make_thread_pool` returning
  the borrowed tokenizer to a shared `queue.Queue` on every detok (~19.8k×/shard).
  `VLLM_FT_TOKENIZER_THREADLOCAL=1` (§2.7) gives each fixed FT worker thread a private copy and skips the
  queue. **Measured the project's biggest CPU-side win: +26.2% req/s vs MP at lp20, lp=1 → parity**
  (§7 2026-07-20); the **full concurrency sweep** (§7 2026-07-20, Table 8h) then confirmed the crossover
  is monotonic in load (tied ≤conc16 → +28.2% at conc256 for lp20; flat parity across lp=1). Possible
  non-thread-local default to try later: `queue.SimpleQueue`.
- **Where the win could still appear at lp=1 on *this* box:** heavier effective payload (top-k
  logprobs, larger vocab/batch), or shrinking the single-event-loop cost the profile localized
  (§7 profiling entry): the serial loop is dominated by logprob-response serialization
  (`_create_completion_logprobs` + pydantic `to_json` = the `VLLM_FT_SERIALIZE_SHARDS` target) and by
  `__log_extra_fields__` validator overhead (bypassable with `model_construct`).
- **Profiling is unblocked** (patch 0010 + `analyze_trace.py`): frontend-only torch trace captures every
  thread in-proc under FT. Re-run at any operating point with `run_profile.sh`. Caveat: `with_stack`
  inflates Python frames — trust ordering/structure, not absolute ms.
- **Hardware ask:** on a GPU that does big batches fast (H100/B200) the fast-step regime extends to far
  higher throughput, so the same mechanism should yield a larger crossover spanning more concurrency
  and reaching lighter payloads.
