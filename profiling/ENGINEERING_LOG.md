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

> **2026-07-30 audit warning.** The old MP controls used the direct
> `vllm.entrypoints.openai.api_server` module. Although that parser accepted
> `--api-server-count`, the module's `__main__` always called the single-worker
> `run_server()` path. Consequently the reported `mp2api2`/`mp2api4` controls
> still had one API frontend, and the old FT-over-MP crossover and +26% headline
> are not valid comparisons with current stock DP=2 (`vllm serve`, two API
> processes). Preserve the entries below as chronology, not as presentation
> conclusions; corrected replications supersede them.

---

## 1. TL;DR — audited state (2026-07-31)

- **Capability shipped:** vLLM can now run its **engine(s) + frontend as threads in ONE process**
  under free-threaded Python, with requests/outputs passed by reference instead of over ZMQ/msgpack.
  It is a research prototype, not complete vLLM compatibility.
- **CUDA-graph work is valid:** patch 0008 prevents sequential construction of engine 1 from clearing
  engine 0's captured graphs. Both in-process engines capture and serve successfully. Graphs improve
  FT over FT-eager, but corrected stock DP=2 remains about 27% faster than FT at c128/c256.
- **Patch 0012 is a real profile-guided win:** at LP20 c256 it improves FT by **23.63%**
  (+19.64% to +27.62%). It also improves the legacy one-frontend MP control by 14%, proving that the
  common tokenizer-wrapper optimization is not FT-specific.
- **Intended product comparison:** optimized FT is **59.96 req/s** versus unmodified stock
  two-frontend MP at **59.33 req/s**. The paired +1.22% interval spans -4.54% to +6.98%, so this is
  unresolved and does not establish equivalence, a win, or a loss. As a portability diagnostic,
  enabling the common 0012 flag on stock produces 61.36 req/s and leaves FT 2.28% behind. The old
  +26% result is reproduced only against untreated legacy one-frontend MP.
- **Payload boundary:** at LP1, 0012 has no resolved throughput effect; FT+0012 is 3.2% behind stock
  +0012 with an interval including parity, and ITL is essentially identical.
- **Performance features are gated and default-off; comparisons use stock topology on the patched
  tree, not a byte-for-byte pristine upstream checkout.** Project patches `0006`–`0009` live on top
  of the build's baseline compat
  patches, plus a profiling-tooling toggle (`0010`), two profile-driven CPU-side optimizations
  (`0011` serialize-render offload, `0012` per-thread tokenizers), and the unsupported-topology
  guard (`0013`). Patch `0014` adds complete thread-owned frontends sharing one engine pool.
  Patches `0015`–`0016` are profiling-only instrumentation and clock-alignment
  support; they do not alter serving behavior unless explicitly enabled.
- **Complete frontend threads now work:** without output shards, 1→2 loop-local frontends
  scale **55.03→61.08 req/s**; four loops reach 60.36 and add no resolved throughput.
  With the existing two shards, one loop already reaches **60.56 req/s**, and replicating
  sharded bundles also adds no resolved throughput.
- **A narrow no-IPC benefit is now resolved:** with one frontend and one inline output lane
  on each side, no-logprobs one-token generation favors FT by **4.37%** at 8 input tokens
  and **2.84%** at 32; the gain shrinks to **0.74%** at 128. Production-stage profiling
  and this input-length trend are consistent with fixed request-admission/IPC overhead,
  but do not isolate transport as the sole cause.
- **Cross-process Perfetto now confirms the overlap mechanism:** in stock
  DP2/API1 8→1, selected foreground IPC-path operations cover 13.4% of the
  internal service window and 5.6% occurs while both GPUs are idle. In stock
  DP2/API2 8→128, 93.1% of the selected-operation union coincides with at
  least one active GPU and only 0.4% of service is selected IPC work during
  global GPU idle. This is descriptive temporal coverage, not removable
  critical-path time.
- **Long LP0 decode does not extend that gain:** a 288-cell
  8/32/128-input × 128/256/512/1024-output sweep finds no resolved throughput
  difference for one-loop inline FT versus stock API1 in any cell. At
  512/1024 output tokens, all six stock/FT topologies are within a 0.39%
  point-estimate spread. Ordinary recurrent output IPC is not the bottleneck
  on this workload/hardware.
- **Safety/completeness caveat:** installed Triton 3.6 has not declared no-GIL safety, so the
  benchmark forces the GIL off at CPython's explicit “at your own risk” warning. Metrics/load
  tracking and broad multimodal/stateful/elastic modes remain outside patch 0014's research scope.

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
| **0013** | **Reject unsupported FT multi-frontend launch** | **SwayamInSync** | **safety guard** | 2 files, +30/−0 |
| **0014** | **Thread-owned API frontends sharing one engine pool** | **SwayamInSync** | **capability + lifecycle fixes** | 7 files, +689/−239 |
| **0015** | **Cross-process IPC Perfetto spans** | **SwayamInSync** | **profiling tooling** | 7 files, +770/−105 |
| **0016** | **IPC/Kineto clock synchronization** | **SwayamInSync** | **profiling correctness fix** | 1 file, +17/−1 |
| **0017** | **FT process-wide CUDA and request-correlated handoff spans** | **SwayamInSync** | **profiling tooling + correctness** | 4 files, +201/−89 |
| **0018** | **Equivalent scheduler-admission endpoints** | **SwayamInSync** | **profiling correctness fix** | 2 files, +10/−2 |

Patches **0001–0005 are pre-existing** compat/build fixes (from the base build authors) — listed for
completeness, **not** part of this project's work. **0006–0018 are this project's work.** The rest of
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
returns the borrowed tokenizer to a shared `queue.Queue` on every wrapped tokenizer call
(**137,074 / 134,629 `put` events** on the two lp20 shard threads; ~19.8k/shard was the lp1 trace).
The queue is unbounded, so `put` cannot block on capacity, but it still acquires the queue mutex and
issues a condition `notify()`.
Patch 0012 adds a gated fast path (`VLLM_FT_TOKENIZER_THREADLOCAL=1`): for the small fixed set of
long-lived FT worker threads, give each thread its own private deep-copied tokenizer via
`threading.local` and never touch the shared queue. This retains a copy per calling thread in addition
to the original pool copies; the measured fixed worker set keeps the count small, but it is not
globally capped. Unit test proves it: 50 decodes = 50 pool `put`s by default vs **0**
with the flag. Default-off; the shared-pool borrow/return path is preserved exactly. **Measured
(conc256, graphs, §7 2026-07-20): the project's biggest CPU-side win** — +18.8% req/s vs FT-off and
**+26.2% vs multi-process** at lp20 (TPOT −27%), and it lifts the realistic lp=1 payload from −3.6% to
**parity** with MP. Lands exactly where the profile pointed (the lp20 shard-thread bottleneck).

### 2.8 Patch 0014 — Thread-owned complete API frontends

Gated by `VLLM_FT_API_THREADS=N` and restricted to the two-engine FT research
mode. Each OS thread owns a uvloop, Uvicorn/FastAPI app, `AsyncLLM`, renderer,
input/output processors, collectors, and HTTP/SSE state. One process-wide pool
owns both EngineCores and performs global least-inflight routing.

Ownership uses vLLM's native `EngineCoreRequest.client_index`; the scheduler's
native `dict[client_index, EngineCoreOutputs]` partition is delivered intact to
the matching loop. No asyncio object enters the shared pool. Patch 0014 also
adds:

- native finished-only output accounting and engine load reclamation;
- same-owner/same-engine streaming-input continuation routing;
- eager plus ordered abort delivery;
- one-time shared engine cache reset and per-renderer cache reset;
- all-Uvicorn readiness gating and startup-failure propagation;
- nonblocking external-shutdown polling that cannot stall executor teardown;
- per-shard mutation serialization, stop-string abort forwarding, and
  finished-route cleanup;
- manager-owned, exactly-once pool shutdown; and
- strict rejection of process-client addresses, unsafe admin mutation,
  log stats/load tracking, non-two-engine mode, and unsupported process
  frontend topologies.

### 2.9 Patches 0015–0016 — Cross-process IPC/Perfetto profiling

Patch 0015 adds default-off spans around API/Core ZMQ, Core/Worker
shared-memory queues, scheduling, Worker RPC execution, Core/API output
delivery, and frontend processing. A shared one-byte mmap control starts and
stops all participating processes; process-ready/active files provide an exact
topology barrier. Each process buffers spans and flushes one gzip Chrome trace.

Patch 0016 records a midpoint `CLOCK_REALTIME`/`CLOCK_MONOTONIC` snapshot in
each manual trace. The merger combines this with Kineto's
`baseTimeNanoseconds` so Worker CPU/CUDA events are converted into the manual
clock domain. It also reads the shared control byte under the same condition
lock as local transition state, closing a stale-read race found during final
review. Both patches are measurement tooling, not FT optimizations.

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
| `VLLM_FT_API_THREADS=N` | N complete thread-owned uvloop/API/AsyncLLM frontends sharing the in-process engine pool | 0014 |

Harness knob: `EAGER=0` enables FT-safe CUDA decode graphs (default `EAGER=1` = `--enforce-eager`).

---

## 5. Environment & gotchas (so future runs reproduce)

- **Model:** `HuggingFaceTB/SmolLM2-360M-Instruct`. **vLLM:** v0.22.1 (editable, this build).
- **Runtime:** CPython **3.14.6t** free-threaded, GIL **off** (verified `sys._is_gil_enabled()==False`),
  `PYTHON_GIL=0`.
- **Interpreter:** `.venv/bin/python` — **`python` is NOT on PATH; always use the
  full venv path.** `HF_HOME=cache`.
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

`profiling/tests/` — **65 tests, all passing.** Run with:

```bash
HF_HOME=cache PYTHON_GIL=0 .venv/bin/python -m pytest tests/ -q
```

Coverage: `test_async_inproc_client.py`, `test_ft_sharded_frontend.py`, `test_threaded_outproc.py`,
`test_ft_serialize.py` (incl. 3 `run_in_pool` tests for the 0011 render offload),
`test_ft_tokenizer_pool.py` (0012: default-pool-puts vs threadlocal-skips-pool vs multithreaded
correctness), `test_online_load.py`, `test_frontend_gil_bench.py`, `test_certify.py`.
`test_ft_api_scaling.py` covers the patch-0013 launch guards and patch-0014
thread-count validation; `test_async_inproc_client.py` additionally covers
native owner isolation, finished-only outputs, dual abort routing, independent
loops, and streaming continuation routes;
`test_scaling_analyzers.py` covers complete/duplicate matrix validation and
protocol identity.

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

⇒ **SUPERSEDED CONTROL:** eager FT lost everywhere; graphs appeared to cross
the legacy one-frontend MP control at high concurrency. Correct two-frontend
stock later disproved this as a stock-vLLM crossover (§10). The old ITL rows
still demonstrate backpressure in that constrained frontend.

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
  ground-truthed to the stock tokenizer borrow pool (a shared `queue.Queue` `put` per wrapped
  tokenizer call, **137,074 / 134,629 events** on the two lp20 shards; ~19.8k/shard was lp1).
  `VLLM_FT_TOKENIZER_THREADLOCAL=1` gives each calling thread a private tokenizer copy and skips the
  queue synchronization (§2.7).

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
    Byte-identical output verified; 37/37 tests at that checkpoint (48/48 current); committed as
    patches 0011/0012. Then the **full 0012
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
  the borrowed tokenizer to a shared `queue.Queue` on every wrapped tokenizer call
  (**137,074 / 134,629 events** on the two lp20 shard threads; ~19.8k/shard was lp1).
  `VLLM_FT_TOKENIZER_THREADLOCAL=1` (§2.7) gives each calling thread a private copy and skips the
  queue. The corrected paired A/B measures **+23.63% for FT itself at LP20 c256**, but best-versus-best
  FT+0012 remains 2.28% behind stock+0012. The old +26–28% comparison used untreated legacy MP.
  Possible non-thread-local default to try later: `queue.SimpleQueue`.
- **LP1 has no measured FT throughput win on this box.** Heavier effective payload (top-k
  logprobs, larger vocab/batch), or shrinking the single-event-loop cost the profile localized,
  remain hypotheses
  (§7 profiling entry): the serial loop is dominated by logprob-response serialization
  (`_create_completion_logprobs` + pydantic `to_json` = the `VLLM_FT_SERIALIZE_SHARDS` target) and by
  `__log_extra_fields__` validator overhead (bypassable with `model_construct`).
- **Profiling is unblocked** (patch 0010 + `analyze_trace.py`): frontend-only torch trace captures every
  thread in-proc under FT. Re-run at any operating point with `run_profile.sh`. Caveat: `with_stack`
  inflates Python frames — trust ordering/structure, not absolute ms.
- **Faster-GPU hypothesis:** H100/B200 could move the bottleneck, but the current data do not establish
  either the direction or magnitude. Measure it before making a crossover claim.

---

## 10. 2026-07-30 — Presentation audit and corrected replication

### Baseline error found

Historical `mp2`, `mp2api2`, and `mp2api4` used:

```text
python -m vllm.entrypoints.openai.api_server ... --api-server-count N
```

That module parses the count but unconditionally calls the single-worker
`run_server()`. Multi-frontend startup exists in the `vllm serve` CLI
subcommand. The old api2/api4 logs each contain one APIServer PID and no
`Started N API server processes` marker. Therefore Tables 3b/8d/8g/8h compared
FT with a legacy one-frontend control, not current stock DP=2.

### Corrected graph matrix

Protocol: LP20, eager/graphs, stock CLI DP=2 with two API processes versus FT,
c1–c256, 3 repetitions, prefix cache off, unique seeds, `temperature=0`,
alternating order. All 84 cells succeeded with exact token counts.

- c128 graphs: stock **56.57 ± 0.44**, FT **44.68 ± 1.10** req/s.
- c256 graphs: stock **61.33 ± 0.72**, FT **48.34 ± 0.58**.
- FT/stock is 0.790/0.788: the old crossover reverses to a ~21% FT deficit.
- Graphs still improve FT over eager by 7.2% at c256 and much more at low
  concurrency. Both FT devices captured graphs in every repetition.

### Corrected tokenizer matrix

Protocol: LP20 graphs; legacy MP, stock two-frontend MP, and FT; 0012 off/on for
each; c128/c256; 6 paired, order-reversed repetitions with exact-concurrency
warmups. All 72 cells succeeded with exact token counts.

- FT 0012 on/off at c256: **+23.63%** (+19.64% to +27.62%).
- Legacy MP on/off: **+14.08%** (+13.25% to +14.91%).
- Stock MP on/off: +3.57% (-1.64% to +8.79%), unresolved.
- FT+0012 / untreated legacy MP: **+27.64%**. This reproduces the old headline.
- FT+0012 / stock+0012: **-2.28%** (-4.29% to -0.27%):
  **59.96 versus 61.36 req/s**.

At c256, FT+0012 has 4.9% lower TPOT and 29.4% lower mean streamed-chunk ITL
than stock+0012, but 48.3% worse median TTFT. P99 ITL's paired interval includes
parity. This is a latency tradeoff, not an across-the-board win.

LP1 was repeated for stock/FT off/on, 4 repetitions. 0012 has no resolved
effect; stock+0012 is 62.01 ± 0.42 and FT+0012 is 59.99 ± 1.17 req/s, with
equivalent ITL and slower FT TTFT.

### Profile correction and runtime caveat

The LP20 trace has 137,074 / 134,629 tokenizer-pool `queue.put` events on the
two shard threads, not ~19.8k/shard (that was LP1). The unbounded queue cannot
block on capacity; measured self time is mutex/condition-notify overhead.

Installed Triton 3.6 has not declared no-GIL safety. Without `PYTHON_GIL=0`,
CPython emits an “at your own risk” warning and re-enables the GIL on import.
The results therefore validate this forced experimental configuration, not
production-safe free-threaded compatibility.

Artifacts:

- `profiling/logs/presentation_graph_matrix_20260730/`
- `profiling/logs/presentation_tok_matrix_lp20_20260730/`
- `profiling/logs/presentation_tok_matrix_lp1_20260730/`
- `profiling/logs/presentation_stock_gil_lp20_20260730/`

---

## 11. 2026-07-30 — FT scaling and `api_server_count` follow-up

### Why stock scales from one to two API processes

The six-repetition LP20 c256 matrix isolates the topology:

- stock, one API process: **46.97 ± 0.46 req/s**;
- stock, two API processes: **59.33 ± 2.28**;
- FT baseline, one API process plus two output shards: **48.52 ± 1.45**;
- FT+0012, same one-process topology: **59.96 ± 1.16**.

The two FT shards duplicate only `OutputProcessor` work. OpenAI logprob-payload
construction, response validation/JSON serialization, Starlette/h11 handling,
and socket sends still run through one uvloop thread. Stock's two API processes
duplicate that entire frontend stack.

The stock request payload is not broadcast and does not gain an extra data
hop. Each API child has dedicated ZMQ endpoints and a `client_index`; it selects
either DP engine from published load, stamps the request with its owner index,
and the selected engine sends normal output only to that owner's output socket.
The APIs have soft rank affinity on equal load but are not permanently paired
to DP ranks. Two processes add connections and small coordinator traffic, not
twice the per-request payload.

### Proven FT contention and residual work

The original LP20 trace's largest exclusive Python line was the shared
tokenizer pool's mutex/condition-notify `queue.put` path: 823.3 ms aggregate.
The production A/B shows that removing this path with 0012 raises FT by 23.63%.

A new FT+0012 frontend trace at
`profiling/traces/ft_graphs_tok_lp20_c256_20260730/` removes `queue.put` from
the global and per-shard top-25 lists. Actual tokenizer decode/conversion now
dominates the shard threads. The one uvloop thread is still led by OpenAI
logprob construction, response-model validation, stream generation, JSON
serialization, and socket delivery. Absolute profile throughput is not used:
stack profiling perturbs execution, and the old/new windows have different
request counts. The trace is mechanism evidence; the six-repetition unprofiled
A/B supplies the magnitude.

Additional FT synchronization remains but is not established as the dominant
residual bottleneck: every shard-to-stream handoff takes a per-request
`RequestOutputCollector` lock and schedules `ready.set` through
`loop.call_soon_threadsafe`. Patch 0011 attempted to parallelize the remaining
per-chunk render, but executor handoff overhead made it slightly negative on
this small-model setup.

### What `--api-server-count` means for FT

The historical direct-module entrypoint parses the option but always invokes
single-worker `run_server()`. There it is a null operation: one API process,
two in-process engine threads, and two output-shard threads.

The real `vllm serve --api-server-count 2` path is not a valid FT scaling knob.
It starts two API children, and each child inherits the FT environment and
constructs its own two local engines instead of attaching to the
parent-managed stock engine endpoints. Before patch 0013,
`AsyncInprocClient` accepted but ignored the multi-API `client_addresses`,
`client_count`, and `client_index` contract; it now rejects that contract.

A managed live probe is recorded at
`profiling/logs/ft_api_count_probe_20260730/server.log`. Both API children
started another engine on `cuda:0`, exhausted the configured KV-cache budget,
and exited; the parent then failed because neither child reported its expected
ZMQ addresses. More GPU memory would leave the wrong four-engine topology and
the same missing shared-engine handshake.

For the present one-process FT design, keep one API process and scale
`VLLM_FT_FRONTEND_SHARDS`. Supporting multiple API processes would require
partitioning engine ownership between processes or attaching them to a shared
engine service; the latter restores IPC and abandons the one-process premise.

---

## 12. 2026-07-30 — Full-frontend thread-scaling decision

Two independent GPT-5.6 Sol code audits rejected the tempting shortcut of
starting multiple uvloops around the same `AsyncLLM`. The existing client owns
one loop/queue, collectors contain loop-bound `asyncio.Event`s, request state is
mutated without the locks needed for concurrent API callers, and startup,
abort, parallel-sampling, collector wakeup, and shutdown paths already contain
single-loop races. A correct implementation requires a shared engine pool plus
per-loop client/renderer/output state and explicit request-owner mailboxes.

Patch 0013 adds the immediate safety fix:

- `vllm serve` rejects multi-API, multi-port, and Rust-frontend modes when
  `VLLM_FT_INPROC=1`;
- `AsyncInprocClient` defensively rejects a multi-client address/count/index
  contract; and
- five focused tests cover allowed and rejected launch modes.

The tracked benchmark tools now include:

- `bench_api_server_scaling.sh` and `analyze_api_scaling.py` for stock API
  process counts; and
- `bench_ft_render_scaling.sh` and `analyze_ft_render_scaling.py` for the
  current safe per-chunk render-worker mechanism.

An exploratory two-repetition stock sweep reached 46.43/61.98/62.06/62.18
req/s at 1/2/4/8 API processes. It indicates that throughput saturates at two
frontends for two DP engines, while median TTFT continues improving through
four. This is not a formal paired result: the first harness version varied its
deterministic corpus with API count. The corrected scripts now pair seeds, explicitly clear ambient FT flags,
persist and validate protocol metadata, reject duplicate/incomplete resumed
matrices, and record process/thread/RSS snapshots. Process cleanup is scoped
to the launched server group and never terminates unrelated GPU workloads.

At this checkpoint the corrected rerun could not complete because CUDA context
creation wedged at the host-driver level after the launch series; a minimal
one-tensor PyTorch smoke test and direct `libcuda.so.1` `cuInit(0)` both timed
out on otherwise idle GPUs. Restarting only a container could not reset that
host-kernel state. An administrator rebooted the host on 2026-07-31 and both
formal matrices then completed; §13 supersedes this temporary blocker. Failed
attempts remain separated from the measured artifacts.

The existing patch-0011 A/B showed no throughput gain from two render workers:
with 0012 enabled, 59.12 became 58.77 req/s; without 0012, 49.75 became 47.31.
The formal §13 sweep confirms no throughput gain but adds a real nuance:
exactly two workers improve mean/median TTFT while worsening TPOT and P99 E2E.
This is targeted render/logprob work, not a second HTTP event loop.

Presentation conclusion: adding stock frontends beyond the DP count increases
connections, coordinator subscribers, CPU/RSS, and scheduling work but does not
broadcast normal request payloads. It plateaus rather than scaling throughput
indefinitely. A fully threaded FT equivalent is architecturally possible, but
it needs the shared-pool/per-loop-client redesign and should follow correction
of the existing ownership/lifecycle races. On these GPUs, optimized FT is
already around the same ~60 req/s ceiling, so the evidence supports possible
TTFT/headroom benefits—not an additional throughput claim.

---

## 13. 2026-07-31 — Corrected stock and FT scaling matrices

An administrator rebooted the host, after which direct PyTorch allocations
succeeded on both GPUs. The formal matrices then completed with four
alternating-order repetitions, a discarded 600-request exact-concurrency
warmup per cell, 600 measured requests, paired deterministic corpora, prefix
cache disabled, and exact 128-input/96-output-token checks.

Artifacts:

- `profiling/logs/presentation_api_scaling_corrected_20260731/`
- `profiling/logs/presentation_ft_render_scaling_corrected_20260731/`

### Stock API process count

| APIs | req/s mean ± SD | median TTFT ms | mean ITL ms | P99 ITL ms |
|---:|---:|---:|---:|---:|
| 1 | 46.59 ± 1.33 | 632.94 | 285.12 | 1600.62 |
| 2 | 60.84 ± 1.57 | 474.47 | 52.17 | 278.35 |
| 4 | 61.94 ± 0.64 | 370.36 | 46.75 | 172.70 |
| 8 | 62.39 ± 0.56 | 332.06 | 34.35 | 115.47 |

Paired throughput ratios:

- 2/1: +30.66%, 95% interval +21.98% to +39.34%;
- 4/2: +1.86%, -2.38% to +6.09%;
- 8/4: +0.74%, -2.29% to +3.77%; and
- 8/2: +2.61%, -2.41% to +7.63%.

This formally confirms the exploratory shape. The second API removes a real
frontend bottleneck. Throughput beyond two APIs is unresolved, although
observed TTFT/chunk cadence continues improving. The cost is substantial:
2→8 APIs raises measured process count 9→15, thread count 1030→2206, lifetime
aggregate CPU 402%→544%, and summed RSS 10.21→17.28 GiB. Summed RSS includes
shared-page double counting and is not unique physical memory.

The normal request/output payload is still not broadcast. It traverses one
selected engine/owner path. Additional APIs add runtimes, caches, connections,
coordinator subscribers, scheduling, and memory rather than multiplying every
request body by API count.

### Optimized FT render-worker count

The FT topology stayed fixed at one uvloop, two in-process engines, two output
shards, and patch 0012. Only patch 0011's complete render-worker count varied:

| workers | req/s mean ± SD | median TTFT ms | mean TPOT ms | mean ITL ms |
|---:|---:|---:|---:|---:|
| 0 | 60.68 ± 0.24 | 643.18 | 32.14 | 33.64 |
| 1 | 60.91 ± 0.35 | 529.76 | 32.82 | 33.34 |
| 2 | 60.99 ± 0.41 | 448.94 | 33.57 | 33.73 |
| 4 | 60.87 ± 0.69 | 673.67 | 31.81 | 32.79 |
| 8 | 60.94 ± 0.88 | 636.61 | 32.06 | 33.15 |

Two versus zero workers:

- throughput +0.51%, interval -0.84% to +1.85%: neither a gain nor regression
  is resolved;
- mean TTFT -23.56%, interval -29.36% to -17.76%;
- median TTFT -29.91%, interval -43.20% to -16.62%;
- mean TPOT +4.44%, interval +3.20% to +5.67%; and
- P99 E2E +3.12%, interval +2.47% to +3.77%.

Thus two workers move admission earlier but make post-first-token production
slower and worsen the E2E tail. No throughput change is statistically resolved.
Process count and summed RSS remain flat around 2 and 2.58 GiB; two workers add
two threads and raise observed aggregate lifetime CPU from 181% to 195%. This
is a useful latency/resource tradeoff, not a threaded equivalent of stock's
complete frontend duplication.

### Cross-topology result

The two matrices ran sequentially but used identical per-repetition
measurement seeds:

- FT worker0 / stock API2 throughput: -0.20%, interval -4.75% to +4.36%;
- FT worker2 / stock API2: +0.31%, -4.44% to +5.06%;
- FT worker2 / stock API4: -1.52%, -2.58% to -0.46%; and
- FT worker2 / stock API8: -2.23%, -4.37% to -0.09%.

Two-worker FT has close but unresolved mean/median TTFT point estimates versus
stock API2, and 4.01% worse P99 TTFT (+0.30% to +7.72%). Against API8 it is
20.68% worse on mean TTFT and 36.25% worse on median TTFT. Because the
cross-matrix runs were not fully interleaved, these n=4 seed-matched intervals
do not control temporal drift. They agree with the prior interleaved n=6
comparison: optimized FT versus normal two-API stock is unresolved, not a
proven win or equivalence. Stock 4/8 shows a small measured edge and lower
admission latency with much larger host-resource use.

Final design decision remains unchanged. Sharing the current `AsyncLLM`
directly between uvloops is unsafe. A proper threaded full-frontend
implementation needs one engine pool and independently loop-owned clients,
renderers, request state, metrics, and HTTP stacks, with owner-indexed output
mailboxes and serialized lifecycle operations. On this hardware the observed
plateau is already about 61–62 req/s, so that redesign is motivated by
TTFT/headroom/resource-efficiency research, not by evidence of another
throughput win; this experiment does not prove the engine is the plateau's
sole cause.

## 14. 2026-07-31 — Patch 0014 implementation and final threaded-frontend matrices

### Implementation

Patch 0014 implements the design from section 12:

```text
main thread
  bind/listen once; duplicate descriptor per frontend
  own signals, readiness/failure coordination, and final pool shutdown

frontend thread i
  uvloop + Uvicorn/FastAPI + AsyncLLM
  renderer/input processor/output processor/collectors
  OpenAI model construction + JSON/SSE + socket writes

shared InprocEnginePool
  two EngineCores + two step threads
  global least-inflight route
  native client_index ownership and owner-specific output delivery
```

The implementation does not share an `AsyncLLM` or any loop-bound asyncio
primitive. `EngineCoreRequest.client_index` is stamped at submission, and
EngineCore's existing per-client output map is used directly rather than
reconstructing batches from request IDs.

An independent GPT-5.6 Sol code review caught and drove fixes for:

- Uvicorn startup tasks that could complete before `server.started`;
- streaming-input continuations reusing the same request ID;
- aborts that could leave stale routes/inflight counts;
- skipped multimodal cache cleanup; and
- shutdown signals during the readiness phase;
- a blocking external-shutdown waiter that could delay loop teardown;
- concurrent shard add/abort/output mutation under free-threading; and
- discarded stop-string aborts and finished-only shard cleanup.

The final code enables scheduler finished sets, steps finished-only work,
delivers aborts to both eager and ordered queues, reuses a continuation's
owner/engine route, resets shared caches once, serializes every shard's mutable
state, forwards output-triggered aborts to the engine, and aborts startup
barriers on shutdown. A final focused review found no remaining supported-path
issue. Process-global log stats and load tracking are rejected.

### Formal protocol

Both final matrices used four alternating-order repetitions, graphs, LP20,
c256, a discarded 600-request warmup, 600 measured requests, paired seeds,
prefix caching off, and exact 128-input/96-output token assertions. Every one
of the 24 measured cells completed 600/600 requests with zero failures. Server
logs contain no route mismatch, unknown owner, engine-loop, shard-handler, or
frontend-thread failure. Checksums verify and both GPUs return to 0 MiB.
Both matrices were regenerated after the final shutdown-polling and shard-race
fixes, so the performance and resource rows describe the exact patch source.

Artifacts:

- `logs/presentation_ft_full_frontend_scaling_corrected_20260731/`
  (`OUTPUT_SHARDS_PER_FRONTEND=0`);
- `logs/presentation_ft_api_thread_scaling_corrected_20260731/`
  (`OUTPUT_SHARDS_PER_FRONTEND=2`).

### Plain complete frontends: one loop-local OutputProcessor each

| loops | req/s ± SD | median TTFT | TPOT | chunk ITL | P99 E2E | threads | RSS GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 55.03 ± 0.73 | 586.47 | 37.00 | 151.44 | 4643.86 | 271 | 2.43 |
| 2 | 61.08 ± 1.00 | 500.58 | 33.51 | 50.24 | 4338.97 | 274 | 2.66 |
| 4 | 60.36 ± 1.49 | 468.04 | 34.41 | 59.97 | 4481.74 | 279 | 3.03 |

Paired 2/1 throughput is +10.99% (+9.63% to +12.35%); 4/1 is
+9.69% (+5.40% to +13.99%). Two loops also improve median TTFT 14.50%,
TPOT 9.44%, mean E2E 10.17%, and P99 E2E 6.56%. Four versus two throughput
is -1.17% (-4.99% to +2.66%), unresolved; mean TTFT improves another
4.70% (-7.46% to -1.94%).

This proves complete loop-local frontend scaling matters when output
processing remains on the loops. The single loop is backpressured: mean chunk
ITL is 151.44 ms while TPOT is 37.00 ms, indicating merged SSE delivery. Two
loops bring chunk ITL to 50.24 ms and throughput to the 60–61 req/s plateau;
four add no resolved throughput.

### Complete frontends retaining two output shards each

| loops | total shards | req/s ± SD | median TTFT | TPOT | P99 E2E | threads | RSS GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 60.56 ± 0.41 | 639.30 | 32.16 | 4281.79 | 273 | 2.57 |
| 2 | 4 | 61.01 ± 1.31 | 562.98 | 32.28 | 4402.21 | 278 | 2.88 |
| 4 | 8 | 61.47 ± 0.57 | 432.84 | 33.38 | 4467.20 | 287 | 3.45 |

Four versus one throughput is +1.51% (-0.79% to +3.81%), unresolved. Mean
TTFT improves 25.66%, but TPOT worsens 3.79%; the P99 E2E change of +4.31%
(-0.66% to +9.29%) is unresolved. The original two shards already reach the
service plateau; stacking more complete frontends shifts admission earlier
without a resolved throughput gain.

### Causal conclusion and recommendation

Current one-loop/two-shard FT reaches the same observed throughput band as
stock API2 (60.56 versus 60.84 req/s; paired -0.41%, -4.27% to +3.44%).
That is unresolved, not proof of equivalence. The result comes from a
combination, not one magic mechanism:

1. in-process by-reference handoff removes ZMQ/msgpack work;
2. two dedicated shards parallelize detokenization and `RequestOutput`
   construction;
3. patch 0012 removes the shards' measured tokenizer-pool mutex/condition
   hotspot and supplies the quantified +23.63% step; and
4. after those changes, one uvloop has enough capacity for the remaining
   OpenAI/JSON/SSE/socket work at this machine's 61–62 req/s plateau.

SSE chunk ITL is a backpressure symptom, not token-production speed. The plain
one-loop result merges several tokens per received chunk; sharding or multiple
loops lets the consumer keep up. TPOT and request throughput remain the
production metrics.

Two plain FT loops versus stock API2 are +0.47% throughput
(-5.17% to +6.11%); versus stock API4 they are -1.36%
(-5.45% to +2.74%). Both are unresolved, not equivalence. Two plain FT loops
use two process-group entries, 274 threads, and 2.66 GiB, versus stock API2's
9/1030/10.21 GiB and stock API4's 11/1421/12.58 GiB.

Recommended operating points:

- one loop + two shards for simplest maximum-throughput serving on this box;
- two plain complete frontends for lower admission latency and stock-like loop
  ownership with far lower process/RSS duplication than stock; and
- at LP20, do not use four loops or two shards under every frontend: neither
  adds resolved throughput. Section 15 supersedes that recommendation for
  LP50/LP100.

## 15. 2026-08-02 — Topology-matched LP1/20/50/100 frontend sweep

### Question and protocol

The follow-up separated the topology question into two supported FT cells:

- `ft2_inline`: `VLLM_FT_API_THREADS=2`,
  `VLLM_FT_FRONTEND_SHARDS=0`; two uvloops and one inline output processor
  per loop;
- `ft2_shard2`: `VLLM_FT_API_THREADS=2`,
  `VLLM_FT_FRONTEND_SHARDS=2`; two uvloops and two output threads per loop.

A literal detached shard count of one is unsupported: detached sharding is
enabled only above one and must match the two-engine pool. The inline
`OutputProcessor` is therefore the correct one-output-lane-per-loop cell.

The formal matrix used LP1/20/50/100, four alternating config orders and
balanced LP orders, graphs, c256, 600 discarded warmup plus 600 measured
requests, paired seeds, exact 128→96 tokens, prefix caching off, and one server
per config/repetition. It reused the preceding day's corrected stock DP2/API2
and one-loop/two-shard FT rows with an identical protocol. Those comparisons
are seed-matched but not temporally interleaved.

A 64-request LP1/LP100 smoke matrix completed first. The first formal launch
then exposed a benchmark-harness race: a health request could succeed just
before the parent emitted its “Started 2 FT API frontend threads” marker, and
the immediate strict grep initiated teardown while the readiness barrier was
still unwinding. It produced no measurements. The harness now waits for the
parent-ready marker before health; the preserved failed launch is excluded.

Formal artifacts are in the persistent session directory
`ft2_logprob_sweep_final_20260802/`: raw outputs, server logs, resources,
protocol, summary, aggregate statistics, three paired-ratio files, and
checksums.

### Aggregate results

| LP | stock API2 req/s | ft2 inline req/s | ft2 shard2 req/s | median TTFT ms, stock/inline/shard2 |
|---:|---:|---:|---:|---:|
| 1 | 61.85 ± 0.64 | 59.63 ± 1.19 | 60.36 ± 1.05 | 381.72 / 435.46 / 508.18 |
| 20 | 60.33 ± 2.13 | 60.06 ± 1.60 | 61.48 ± 0.53 | 468.81 / 503.54 / 452.78 |
| 50 | 37.17 ± 6.05 | 41.38 ± 5.12 | 51.67 ± 3.15 | 531.11 / 545.83 / 689.95 |
| 100 | 22.03 ± 2.46 | 22.48 ± 1.60 | 30.41 ± 3.97 | 596.78 / 580.10 / 1045.81 |

| LP | TPOT ms, stock/inline/shard2 | chunk ITL ms, stock/inline/shard2 | P99 E2E ms, stock/inline/shard2 |
|---:|---:|---:|---:|
| 1 | 34.23 / 33.81 / 33.50 | 34.25 / 33.82 / 33.96 | 4634 / 4544 / 4554 |
| 20 | 35.39 / 34.06 / 33.51 | 78.54 / 58.67 / 33.72 | 4584 / 4370 / 4550 |
| 50 | 61.68 / 56.97 / 38.08 | 438.06 / 524.39 / 46.44 | 8601 / 7616 / 6336 |
| 100 | 99.73 / 98.61 / 55.24 | 1174.66 / 1275.09 / 74.58 | 14140 / 13764 / 12033 |

### Paired effects

Two-loop inline FT versus stock throughput is -3.58%
(-8.19% to +1.04%), -0.38% (-6.00% to +5.24%), +12.31%
(-9.86% to +34.48%), and +3.14% (-19.87% to +26.15%) at
LP1/20/50/100. None resolves. This topology already removes engine IPC but
does not preserve the high-LP advantage, so IPC avoidance alone is not the
cause.

Two-loop shard2 FT versus stock:

- LP1 throughput -2.41% (-6.32% to +1.51%), unresolved;
- LP20 throughput +2.00% (-3.64% to +7.64%), unresolved, while chunk ITL is
  55.14% lower (38.15% to 72.12%);
- LP50 throughput **+41.38%** (+8.10% to +74.65%), TPOT 37.74% lower
  (27.20% to 48.28%), and chunk ITL 88.81% lower (84.00% to 93.61%);
- LP100 throughput +39.63% (-3.88% to +83.14%), unresolved, while TPOT is
  44.21% lower (28.14% to 60.27%) and chunk ITL 93.38% lower
  (90.20% to 96.57%). Median TTFT is 77.93% worse
  (+20.79% to +135.06%).

Shard2 versus inline on the same two-loop FT architecture:

- LP50 throughput +26.63% (-5.67% to +58.92%), unresolved; TPOT -32.84%
  (-38.47% to -27.20%) and chunk ITL -91.10%
  (-93.02% to -89.18%);
- LP100 throughput +36.23% (-2.04% to +74.50%), unresolved; TPOT -43.65%
  (-60.53% to -26.76%) and chunk ITL -94.04%
  (-96.02% to -92.07%). Median TTFT is +81.08%
  (+50.63% to +111.52%).

Against the prior one-loop/two-shard FT baseline, the replicated sharded bundle
changes throughput by -0.69% at LP1, +2.23% (+0.70% to +3.75%) at LP20,
**+19.93%** (+3.72% to +36.14%) at LP50, and **+29.86%**
(+1.32% to +58.40%) at LP100. Because this moves from one loop/two total
shards to two loops/four total shards, it proves combined bundle scaling, not
an isolated uvloop effect.

### Validation and conclusion

All 32 measured outputs and 32 warmups completed 600/600 with zero failures
and exact 76,800 input plus 57,600 output tokens per measurement. Eight server
logs each contain one two-frontend-ready marker, two graph-capture markers,
and a final owner distribution summing to 4,800 requests. Both owners handled
requests in every run; the most imbalanced split was 59.8%/40.2%. Checksums
pass and both GPUs returned to 0 MiB.

Mean resources were:

| topology | process-group entries | threads | summed RSS GiB |
|---|---:|---:|---:|
| stock API2 | 9 | 1030 | 10.33 |
| FT2 inline | 2 | 275 | 2.77 |
| FT2 shard2 | 2 | 279 | 2.95 |

The dominant measured heavy-logprob lever is parallel output processing, not
uvloop replication or IPC removal in isolation. At LP1/LP20, one loop plus two
shards already keeps up. At LP50/LP100, replicating the complete sharded bundle
adds resolved throughput over the one-loop FT baseline, but the experiment
couples a second loop with two more output threads and cannot attribute their
individual shares. The faster post-first-token path also trades against TTFT,
most clearly at LP100.

## 16. 2026-08-02 — Isolating an IPC-sensitive user workload

### Question and source trace

The topology-matched high-logprob sweep invalidated the simple hypothesis that
larger output payloads must expose a large no-IPC benefit. Two-loop inline FT
already removed engine IPC but tracked stock at LP50/LP100; output shards were
the measured lever. The next question was therefore:

1. why can msgpack/ZMQ keep up with by-reference delivery; and
2. which user-facing workload exposes a fixed process-IPC cost?

The traced stock path is intentionally compact:

- API request admission encodes one `EngineCoreRequest` and sends one ZMQ
  message per request;
- dedicated engine input threads receive, type-decode, and preprocess requests;
- scheduler output is a compact array-like `EngineCoreOutputs` batch;
- logprobs remain NumPy `int32`/`float32` arrays during transport;
- dedicated output threads use `MsgpackEncoder.encode_into` with a reusable
  bytearray and `send_multipart(copy=False)`;
- the API side receives/decode asynchronously; and
- expensive token decoding, Python `Logprob` objects, Pydantic models, and JSON
  are constructed after transport in both stock and FT.

The by-reference path removes serialization and the process boundary, but
still pays queues, locks, least-inflight routing, owner/route checks,
cross-thread reference traffic, and `call_soon_threadsafe`. Its current
output dispatch also runs synchronously on engine-step threads, unlike stock's
dedicated output thread.

### Correcting the repository probes

`ipc_serialization_bench.py` previously used Python lists rather than the
production NumPy-backed `LogprobsLists`, omitted the sampled-token `+1`
logprob column, allocated with `encode` instead of using the production
`encode_into` reusable-buffer path, and did not report multipart frames.
It now models the production shape, performs typed decode, and reports frame
count, byte count, and threshold behavior.

`ipc_transport_bench.py` was added to measure an actual cross-process
`ipc://` ZMQ PAIR roundtrip. Each iteration encodes a realistic output batch,
sends with `copy=False`, type-decodes in a spawned process, and acknowledges
completion. This is deliberately conservative: production sends/receives
asynchronously and pipelines output with engine work.

Final probe results:

| payload, batch 256 | frames | bytes | codec ms | synchronous roundtrip ms |
|---|---:|---:|---:|---:|
| LP0 | 1 | 6,930 | 0.0803 | 0.2015 |
| LP50 | 1 | 120,591 | 2.4198 | 4.6858 |
| LP100 | 513 | 222,613 | 2.2888 | 7.4539 |

At the default 256-byte zero-copy threshold, LP50's two 204-byte arrays per
request remain inline, but LP100's 404-byte arrays become two auxiliary frames
per request. Raising the LP100 threshold to 512 reduces batch-256 to one frame
and 4.8675 ms. Lowering LP50's threshold to 128 creates 513 frames and
7.7521 ms. Multipart overhead is real, but still small relative to measured
LP50/LP100 TPOT and is normally overlapped.

Artifacts:
`ipc_codec_transport_final_20260802/`.

### Workload screen

`bench_ipc_workload_screen.sh`, `nonstream_completion_bench.py`, and
`analyze_ipc_workload_screen.py` were added for matched stock/FT screening.
The comparison deliberately uses one API frontend and one inline
`OutputProcessor` on both sides:

- stock: DP=2, API server count 1;
- FT: two in-process engines, one API uvloop;
- both: `FULL_DECODE_ONLY` graphs, thread-local tokenizer enabled, prefix cache
  off, access logs off, identical seeds, and no detached output shards.

The two-repetition exploratory screen did **not** find a general FT gain:

| workload | FT/stock throughput point estimate |
|---|---:|
| non-streaming 32→32 decode | -5.00% |
| non-streaming 1536→1 prefill | +0.41% |
| non-streaming 128→16, LP50 | -2.57% |
| non-streaming 512→1, prompt-LP20 | -4.95% |
| non-streaming 32→1 | -2.95% |
| streaming-completion 32→1 | +4.13% |

These two-repetition rows are screening evidence, not formal intervals.
Streaming is not claimed as the cause: with one generated token there is no
multi-token chunk stream, and the endpoint/client/output paths differ.

### Temporary production-stage profile

Instrumentation was added temporarily to stock request encode/send, engine
input decode, engine output encode/send, API output decode, FT submission and
dispatch, and `OutputProcessor`. It was removed completely after the profile;
`core.py` and `core_client.py` were verified byte-clean against their
pre-instrumentation state, no `IPC_PROFILE` fields remain in FT source, and
the focused in-process-client tests passed.

The clean 8→1 profile used 6,000 warmup plus 6,000 measured requests:

| cumulative path over 12,000 requests/outputs | measured total |
|---|---:|
| stock API input encode | 34.668 ms |
| stock API send-call return | 248.827 ms |
| stock API admission total | 283.495 ms = 23.625 µs/request |
| stock engine input decode, DP0 + DP1 | 106.884 + 107.759 ms = 17.887 µs/request |
| FT by-reference submission | 60.151 ms = 5.013 µs/request |
| stock API output decode | 14.838 ms / 979 messages / 12,000 outputs |
| FT dispatch | 15.753 ms / 581 messages / 12,000 outputs |
| FT loop-wakeup call return | 4.096 ms |
| `OutputProcessor`, stock / FT | 193.076 / 205.949 ms |

The important asymmetry is placement and batching. API→engine admission is one
message per request and puts about 18.6 µs/request more measured work on the
stock API loop than FT submission. Engine→API outputs are batched
(12,000 outputs in 979 stock messages), and stock output encoding runs on
dedicated engine output threads. The profile therefore points to fixed
**request admission**, not expanded output payload, as the most promising
place to expose no-IPC delivery.

Artifact:
`ipc_profile_stream_in8_clean_20260802/`.

### Formal 8/32/128→1 input-length sweep

**Later policy correction (section 21):** this sweep enabled the common
thread-local tokenizer on stock as well as FT. Retain it as a
common-implementation amortization control, not a vanilla-stock product
comparison. The product-policy 8→1 rerun is recorded in section 21.

Each input length used six alternating-order repetitions, c256, no logprobs,
6,000 discarded warmup plus 6,000 measured requests, exact one-token output,
and the matched one-frontend/one-output-lane topology above.

| input→output | stock req/s | FT req/s | paired throughput change | stock / FT mean TTFT ms | paired mean-TTFT change |
|---:|---:|---:|---:|---:|---:|
| 8→1 | 1296.74 | 1353.35 | **+4.37%** [+3.46%, +5.29%] | 191.32 / 181.76 | **-4.99%** [-5.92%, -4.06%] |
| 32→1 | 1229.40 | 1263.82 | **+2.84%** [+0.25%, +5.43%] | 202.04 / 196.26 | **-2.82%** [-5.25%, -0.39%] |
| 128→1 | 318.41 | 320.78 | **+0.74%** [+0.54%, +0.95%] | 779.93 / 780.62 | +0.09% [-0.08%, +0.26%] |

Intervals are nominal paired two-sided 95% Student-t intervals over six
repetitions. The throughput effect shrinks monotonically and mean TTFT
converges to parity as prefill grows. The reciprocal-throughput difference is
approximately fixed at 22–32 µs/request. This is the expected amortization
signature of fixed per-request overhead and agrees with the stage profile.

P99 was not a general benefit. FT/stock changes were +3.54%
[-1.38%, +8.47%] at 8 tokens and +2.80% [-4.08%, +9.68%] at 32, both
unresolved; at 128 tokens it was -6.41% [-8.40%, -4.42%].

The 8→1 workload averaged 7 process-group entries, 705 threads, and 7.84 GiB
summed RSS for stock versus 2/271/2.31 GiB for FT. Other lengths were nearly
identical. Summed RSS double-counts shared pages and is not unique memory.

All 36 measurements and 36 warmups completed 6,000/6,000 requests, zero
failures, and exact token counts. A whitespace-sensitive one-off shell check
initially printed a false `failures=24` because valid benchmark rows contain
spaces after the zero. The authoritative validation was rerun with anchored,
trailing-whitespace-tolerant parsing and recorded `status=pass` for every
artifact. Checksums were regenerated and verified; both GPUs returned to
0 MiB.

Artifacts:

- `ipc_stream_in8_formal_20260802/`;
- `ipc_stream_in32_formal_20260802/`;
- `ipc_stream_in128_formal_20260802/`; and
- `ipc_input_length_formal_summary_20260802/`.

### Statistical correction and claim boundary

An independent GPT-5.6 Sol review caught that the first version of
`analyze_ipc_workload_screen.py` had Student-t critical values only through
three degrees of freedom and silently fell back to 1.96 for six-pair runs.
The analyzer now includes the full 1–29 degree-of-freedom table, has a focused
six-repetition regression test, and all formal CSVs/checksums were regenerated.
The point estimates did not change. The corrected intervals are the ones above;
all three throughput effects still resolve, while the 32-token interval widens
materially.

The safe conclusion is:

> Under the matched one-frontend/two-engine protocol, FT improved no-logprobs
> one-token streaming-completion throughput by 4.37% at 8 input tokens and
> 2.84% at 32 tokens. At 128 tokens, the gain narrowed to 0.74% and mean TTFT
> was unchanged. The result and production-stage profile are consistent with
> fixed request-admission/IPC overhead being amortized as prompt work grows,
> but do not isolate transport as the cause.

This is a selected high-QPS label-generation workload, relevant to compact
classification or routing decisions expressed through the completion API. It
does not prove gains for pooling/classification endpoints, moderation
services generally, next-token/logprob scoring, or multi-token generation.
Stock and FT also differ in process/thread scheduling, memory layout,
preprocessing placement, pool routing, and synchronization. A strict causal
claim requires a same-topology intervention that changes only
transport/representation; merely injecting a codec into FT would not fully
recreate stock's process boundary, ZMQ queues, or scheduling.

## 17. 2026-08-02 — Formal decode-length sweep

### Question and design

The one-token input-length sweep exposed a narrow fixed admission-path
advantage. The next question was whether recurrent engine→frontend output
delivery would make by-reference FT pull away as decode length increased.

The implemented tooling is:

- `bench_decode_length_sweep.sh`: six topology launch paths, balanced
  forward/reverse/half-rotated ordering, paired seeds, one warm server per
  config/repetition, exact token checks, timeouts, resources, checksums, and
  robust process-group cleanup;
- `analyze_decode_length_sweep.py`: complete-matrix validation, per-cell
  aggregates, paired Student-t ratios, and exactly one requested table per
  input length; and
- `tests/test_decode_length_sweep.py`: complete/missing/corrupt matrix and
  table/CSV regression tests.

Formal matrix:

- stock DP2/API1 and DP2/API2;
- optimized FT with one/two inline uvloops;
- optimized FT with one uvloop + two total output shards;
- optimized FT with two uvloops + two shards per loop (four total);
- input lengths 8, 32, 128;
- output lengths 128, 256, 512, 1024;
- four repetitions, c256, 256 measured requests per cell;
- one exact-c256 32→128 warmup per server;
- `FULL_DECODE_ONLY`, prefix cache/access logs/logprobs off;
- pinned SmolLM2 snapshot `a10cc151...`, max model length 2048; and
- FT thread-local tokenizer on versus stock off, explicitly labeled
  “FT-opt” as an optimized-stack rather than transport-only comparison.

Logprobs were intentionally not added. They change recurrent payload size and
also trigger token decoding, `Logprob` object construction, response-model
work, JSON rendering, and the output-shard mechanism already isolated in §15.
The decode sweep instead tests whether *ordinary* per-token output transport
accumulates into an IPC bottleneck.

### Harness hardening and smoke runs

Multiple GPT-5.6 Sol reviews were run before the formal launch. They caught:

- resume paths that could overwrite or mix results without source/model
  provenance;
- ambiguous labels hiding the FT-only tokenizer optimization and four total
  shards in `ft2_shard2`;
- stock API2 readiness that initially proved only process creation plus one
  successful health request;
- a six-hour benchmark-client timeout with no tighter harness deadline;
- `REP_START` not validating skipped repetitions;
- an analyzer hash that omitted imported Student-t/protocol code;
- resume acceptance of a completed FT2 matrix where only one frontend might
  have served traffic; and
- an editable vLLM tree hash recorded only at startup even though each config
  launches a fresh interpreter.

The final harness pins and hashes the model, vLLM source/build tree, harness,
analyzer bundle, and interpreter; rechecks vLLM before every launch; refuses
existing files unless explicitly overridden; validates skipped repetitions;
writes each benchmark output through a temporary file; applies 900/1800 s
warmup/cell deadlines; requires all frontend startup events; counts actual
`ft-frontend-sha` OS threads (2 or 4); and requires both FT2 owner indices to
serve requests.

The first smoke stopped before GPU work because forcing an exact HF revision
through `snapshot_download` made the intentionally partial offline cache fail
completeness checks. The harness now uses the exact local snapshot path and a
served-model alias. A full six-topology 128→1024 smoke then completed exact
16×1024 outputs. Its only failure was post-processing: schema was bumped to 2
while the common parser supports schema 1. Extra provenance fields are
backward-compatible, so schema 1 was restored and the completed measurements
were analyzed. A focused shard smoke then proved the live 2/4-thread
assertions and both-loop participation checks.

### Formal result

The run lasted about 3 h 35 min and completed:

- 288/288 measured cells;
- 24/24 exact-c256 warmups;
- zero failed requests and exact input/output token totals;
- 24 server logs/resources with correct frontend and graph counts;
- both FT frontend owners active in every FT2 run;
- valid checksums; and
- both GPUs back at 0 MiB.

The requested three full tables are in `REPORT.md` and the artifact's
`tables.md`. The paired output-throughput conclusions are:

- one-loop inline FT versus stock API1: point estimates -0.41% to +0.15%;
  all 12 nominal 95% intervals include zero;
- two-loop inline FT versus stock API2: no resolved FT win; the only resolved
  cell is FT -0.64% [-1.00%, -0.28%] at 128→128;
- one-loop shard2 versus one-loop inline FT: no gain, with point estimates
  -1.43% to +0.03%;
- two-loop shard2 versus two-loop inline FT: no gain, with point estimates
  -1.73% to +0.08%; and
- full six-topology point-estimate spread is 1.97–2.67% at output 128,
  0.77–1.07% at 256, at most 0.39% at 512, and at most 0.37% at 1024.

Stock API2 versus API1 resolves only a +1.41% throughput change at 128→128;
the other 11 cells include zero. Two frontends often reduce TTFT, but do not
raise long-decode aggregate throughput. The FT loop-count effects similarly
shrink toward zero as output length grows. Detached output shards are useful
for heavy logprobs, but add only overhead or noise when each token carries the
ordinary LP0 payload.

### Code-grounded interpretation

This sweep performs genuine iterative decode. In
`config/compilation.py`, `FULL_DECODE_ONLY` maps decode to `FULL` and mixed
prefill to `NONE`; `cudagraph_dispatcher.py` selects captured full graphs for
uniform decode batches. The 128–1024 output cells therefore exercise the
recurrent path 127–1023 times after the first token.

Stock's recurrent transport is deliberately cheap:

- the scheduler groups compact `EngineCoreOutput` structs by `client_index`;
- `EngineCoreProc.process_output_sockets` runs on a dedicated output thread,
  reuses a `bytearray`, calls `MsgpackEncoder.encode_into`, and sends ZMQ
  multipart frames with `copy=False`; and
- `AsyncMPClient` receives and typed-decodes asynchronously before its normal
  `OutputProcessor`.

This work can overlap the next engine step. The LP0 batch-256 production-shape
probe was only 6.9 KiB, 0.080 ms codec, and 0.202 ms conservative synchronous
cross-process roundtrip.

FT avoids those bytes but still has recurrent synchronization.
`InprocEnginePool._dispatch_outputs` executes on the engine-step thread,
acquires client/route locks, constructs output/finished ID sets, validates
owner/engine routes, updates inflight maps, and calls `AsyncInprocClient`
delivery. Inline delivery uses `loop.call_soon_threadsafe`; sharded delivery
uses per-engine thread-safe queues. Reference passing is therefore cheaper in
representation but not free, and stock has moved its compact transport off
the engine critical path more aggressively.

The remaining cost is engine/GPU/KV work. Server logs report 44,768/44,880
KV-cache tokens per GPU and about 21.9x concurrency at the full 2048-token
length. With 256 requests, the long cells run in scheduler waves, and each
later decode token attends over a longer context. Output throughput falls
from about 12.1k tok/s at 8→128 to 2.91k at 8→1024 for every topology. A
sub-millisecond compact transport change cannot move an observed 18–81 ms
per-request TPOT dominated by those shared costs.

The one-loop sharded 1024-token cells sometimes have higher mean TPOT despite
unchanged aggregate output throughput. This is not contradictory:
`benchmarks/serve.py` computes TPOT per request as
`(latency - TTFT) / (output_len - 1)` and then averages requests. Queue/shard
completion order can change average request lifetime without changing total
tokens divided by the last completion time.

Safe conclusion:

> The earlier 8/32→1 FT benefit is a once-per-request admission effect on this
> selected workload. It is amortized over long decode. Ordinary recurrent
> output IPC does not produce a growing stock penalty here because stock
> batches a compact representation and overlaps encode/send/decode on
> dedicated/asynchronous paths. Heavy logprobs remain a separate
> output-processing experiment; their FT gain requires shards and cannot be
> attributed to IPC removal alone.

Artifact:
`decode_length_sweep_formal_20260802/` with protocol, raw outputs, server logs,
resources, `summary.csv`, `aggregate.csv`, `paired_comparisons.csv`,
`tables.md`, and verified checksums.

## 18. 2026-08-03 — Cross-process IPC/GPU Perfetto captures

### Objective and instrumentation

The remaining presentation question was not whether serialization exists, but
whether stock's IPC is actually on an exposed serial path for a user-relevant
workload and whether continuous batching hides it during ordinary decode.
Throughput ratios alone could not answer that causal-timing question.

Patch 0015 and the repository tools implement one merged timeline:

- `vllm/profiler/ipc_trace.py`: default-off per-process Chrome spans with a
  shared control byte, expected-process activation barrier, thread-local
  buffers, stop-time truncation of blocking spans, and process/parent metadata;
- instrumented API/Core ZMQ, Core/Worker shared-memory, scheduling, Worker RPC,
  Core/API output, and frontend processing call sites;
- `merge_ipc_perfetto.py`: streaming Kineto/manual merge, per-source GPU PID
  remapping, flow-ID namespacing, and Worker ownership metadata;
- `analyze_ipc_perfetto.py`: service-window cropping, global and rank-local GPU
  overlap, payload/duration summaries, topology checks, and boundary-clipped
  counts; and
- `run_ipc_perfetto.sh`: strict stock DP2 launch, explicit profile POST
  failures, exact API/Core/Worker/Torch trace counts, benchmark token checks,
  merged output, analysis, and checksums.

The frontend Torch profiler is intentionally disabled: with API2,
`/start_profile` and `/stop_profile` can land on different frontend children.
Only the Workers need Kineto CUDA activity; all APIs and EngineCores use the
manual tracer.

Eight initial tests grew to 11 final tests covering disabled behavior,
concurrent buffers, stop truncation, pre-start waits, six-process control,
operation timing versus metadata bookkeeping, deterministic watcher locking,
Kineto clock conversion, GPU PID/flow remapping, service-window cropping, and
rank-local overlap. The targeted suite passes 11/11; three existing
shared-memory queue tests also pass.

### Zero-GPU anomaly and clock correction

The first two formal captures generated tens of thousands of CUDA kernels per
Worker, but analysis reported zero GPU activity. The raw clocks exposed the
bug:

- manual events used `CLOCK_MONOTONIC` around 3.538×10^12 µs;
- Kineto events used a different relative origin around 2.779×10^12 µs; and
- Kineto's top-level `baseTimeNanoseconds` maps that relative origin to
  realtime.

The merger had treated both numeric `ts` fields as the same domain. Patch 0016
now records near-simultaneous realtime and monotonic values in every manual
trace and applies:

```text
manual_ts_us =
  kineto_ts_us
  + (baseTimeNanoseconds - (realtime_ns - monotonic_ns)) / 1000
```

The subtraction is performed in integer nanoseconds before conversion to
avoid floating-point cancellation. Strict analysis requires valid clock
metadata and service-window GPU activity from **each** Worker. Captured
snapshot uncertainty is 2.20–3.15 µs and process-offset spread is
0.50–0.75 µs.

An independent GPT-5.6 Sol audit found no artifact-invalidating issue, then
caught four publication/tooling weaknesses that were fixed:

- strict validation previously required only one globally overlapping GPU
  event rather than activity from both Workers;
- the foreground union was incorrectly called “non-wait,” although shared-ring
  acquisition and ZMQ sends can wait;
- window-clipped wait instances were not separately counted; and
- the control watcher sampled the mmap byte outside the lock protecting local
  transition state.

The final wording is “selected foreground IPC-path operation wall-clock union,
excluding explicit wait wrappers.” It is not pure transport cost, CPU
occupancy, or removable critical-path time. The global overlap number means
coincidence with **any** GPU; detailed Core/Worker rows retain rank-local
overlap.

### Formal captures

The analysis window begins at the first API request encode and ends after the
last `OutputProcessor.process_outputs`. It excludes about eight seconds of
benchmark-client Python startup that occurred after profiling began, and it
clips spans crossing either boundary.

| Capture | Topology/workload | Internal service | Any-GPU active | Selected IPC-path union | Coincident with any GPU | Selected IPC while both GPUs idle |
|---|---|---:|---:|---:|---:|---:|
| admission-sensitive | stock DP2/API1, 8→1, c256, n6000 | 4,694.049 ms | 53.5% | 628.327 ms (13.4%) | 58.2% | **262.577 ms (5.6%)** |
| latency-exposed | stock DP2/API2, 8→8, c2, n32 | 889.505 ms | 61.3% | 72.595 ms (8.2%) | 72.1% | 20.227 ms (2.3%) |
| batched-decode | stock DP2/API2, 8→128, c128, n128 | 1,648.764 ms | **97.5%** | 100.926 ms (6.1%) | **93.1%** | **6.969 ms (0.4%)** |

All requests succeeded with exact tokens:

- admission: 6,000/6,000, 1,261.69 req/s while profiled;
- latency-exposed: 32/32, 35.71 req/s and 285.68 output tok/s; and
- batched decode: 128/128, 76.71 req/s and 9,818.40 output tok/s.

The profiler changes timing, so those single diagnostic rates are not used as
comparative performance results.

Message amortization is directly visible:

| Capture | API request messages/token | Core→API bundles/token | Core→Worker RPCs/token | SHM transfers/token |
|---|---:|---:|---:|---:|
| admission-sensitive | 1.000 | 0.0597 | 0.144 | 0.288 |
| latency-exposed | 0.125 | 1.000 | 2.246 | 4.492 |
| batched-decode | 0.00781 | 0.0325 | 0.0338 | 0.0676 |

In admission-sensitive 8→1, all 6,000 requests cross API→Core separately.
API encode/send-call return averages 4.88/22.09 µs per request; Core
receive/decode averages 39.69/16.71 µs. By contrast, Core→API emits only 358
batched output messages and the EngineCores issue 864 batched Worker RPCs.
The exposed fixed boundary is request admission, not recurrent output.

In 8→128, one input message is amortized over 128 generated tokens,
Core→API bundles average 30.8 generated tokens, and each Worker RPC carries a
continuous batch. Rank-local Core output encode/send is about 94–96% overlapped
with that rank's GPU activity. The system has at least one active GPU for
97.5% of service.

The c2 capture visually exposes request admission before GPU launch, but it is
not honestly “IPC-critical”: selected foreground IPC-path work during global
GPU idle covers only 2.3% of service. Its artifact filename remains
`critical` for provenance; reports relabel it “latency-exposed.”

### Conclusion and artifacts

The admission trace establishes visible synchronous IPC-path work during
global GPU-idle periods for the same 8→1 workload class where the separate
both-tokenizer-on control measured FT +4.37% [+3.46%, +5.29%]. Section 21's
product-policy rerun measures +4.86% [+3.57%, +6.16%]. The magnitudes are in
the same single-digit range, but this is **not causal equality**: the trace is
stock-only, the denominators differ, profiling perturbs timing, and FT changes
more than transport.

The batched-decode trace explains why the gain does not transfer to long
decode: 93.1% of the selected-operation union coincides with at least one GPU,
only 0.4% of service contains selected IPC work while both GPUs are idle, and
messages are heavily amortized per token. This is global temporal overlap, not
proof that every operation is hidden from its own rank.

Final merged-trace checksums:

- admission:
  `f2a73ed57a61cbaa6eca4e15907e9765b94619362ecb480392a1e082e64d1cc7`;
- latency-exposed:
  `75c8f0ae2cf676c7a673d7b8d47683cb4b37df06690c5d39a305f616d475ed4a`;
- batched decode:
  `ff372ea90d8baafa34f1bfcef35b0866f580a7a3f3a9d4e510e242fde5db7a58`.

Artifacts:

- `ipc_perfetto_admission_20260803/admission/`;
- `ipc_perfetto_formal_20260803_v2/critical/`; and
- `ipc_perfetto_formal_20260803_v2/hidden/`.

Each contains the merged Perfetto gzip, raw manual and Worker traces,
benchmark/server logs, `analysis.md`, `analysis.json`, protocol, and checksum.
Both GPUs returned to 0 MiB after every capture.

## 19. 2026-08-04 — Superseded matched FT admission analysis

**Status: invalid scheduler-latency comparison, retained as an audit trail.**
The stock endpoint below was the input-thread enqueue into
`EngineCore.input_queue`; the FT endpoint was after `scheduler.add_request()`.
The table and 94x/52.9x interpretations therefore omitted stock's main-Core
queue wait and must not be used. Section 20 records the corrected experiment.

### Why the stock-only interpretation was insufficient

The stock admission trace showed synchronous IPC-path operations during
all-GPU-idle periods, but it could not answer whether FT removed an admission
gap. Operation-duration unions omit asynchronous transport/queue intervals,
and stock and FT do not execute equivalent primitives. The matched follow-up
therefore added request IDs to the API submit, Core decode/preprocess, and
Core-ready spans and measured each request from frontend submission to
Core-ready admission.

Patch 0017 instruments:

- FT frontend submit, route lock, input-queue put, engine-thread preprocess/add,
  output routing, and loop delivery;
- stock request enqueue, Core decode/preprocess, and decoded-request enqueue
  with the same request ID; and
- one AsyncLLM-owned process-wide CPU+CUDA Kineto session for FT, while
  suppressing the two conflicting in-process Worker sessions.

The merger already supported one Torch source with multiple GPU PIDs. The
analyzer now validates one manual/Torch process, both engine indices, exactly
two active GPU tracks, complete API-submit-to-Core-ready correlations,
architecture-specific operation unions, request latency decomposition, and
overlap sensitivity under every +/-clock-uncertainty source shift.

### Rejected capture and profiler ownership fix

The first FT formal capture contained kernels from both GPUs but logged:

```text
External init callback must run in same thread as registerClient
```

`AsyncLLM` constructed the profiler on the API loop thread but
`start_profile()` used `asyncio.to_thread`. That capture was rejected.
Process-wide mode now constructs, starts, and stops Kineto on the API loop
thread. A 32-request smoke capture and the replacement 6,000-request formal
capture contain both GPU devices and no affinity error.

### Final matched protocol

Both sides use the exact formal IPC-sensitive setup:

- 8 input tokens, 1 output token, c256, 6,000 measured requests;
- a 6,000-request warmup;
- two GPUs, one API loop, and one inline output lane;
- full-decode-only graphs, prefix cache/logprobs off; and
- `VLLM_FT_TOKENIZER_THREADLOCAL=1` on both sides.

Stock is DP2/API1. FT is one process with two in-process engines and no output
shards. Every request succeeded with exact token counts. Each trace has 6,000
complete API-submit-to-Core-ready correlations, two GPU tracks, both
ranks/engines, and no truncated admission span.

| Metric | Stock DP2/API1 | FT inproc2/API1 inline |
|---|---:|---:|
| Internal service | 4,704.536 ms | 4,696.363 ms |
| Profiled diagnostic rate | 1,258.92 req/s | 1,259.56 req/s |
| Any-GPU active | 56.4% | 46.8% |
| Selected full-path union | 677.708 ms (14.4%) | 165.144 ms (3.5%) |
| Selected operations during all-GPU idle | 298.769 ms (6.35%) | 74.729 ms (1.59%) |
| Admission-operation union | 533.894 ms (11.35%) | 154.043 ms (3.28%) |
| Admission operations during all-GPU idle | 219.562 ms (4.67%) | 69.028 ms (1.47%) |
| Submit-to-Core-ready p50 / p95 | 238.62 / 396.10 µs | 12.63 / 23.14 ms |
| Frontend submit p50 | 34.07 µs | 18.69 µs |
| Post-submit handoff gap p50 | 133.97 µs | 12.59 ms |
| Core processing p50 | 66.49 µs | 16.73 µs |
| Positive handoff-gap GPU coincidence | 57.6% | 69.4% |
| Model submissions / output bundles | 532 / 395 | 405 / 281 |

Clock sensitivity is negligible relative to the result. Shifting each source
through its complete snapshot uncertainty gives 219.530–219.748 ms stock and
68.999–69.086 ms FT admission-operation coverage during all-GPU idle.

### Interpretation

FT cuts the instrumented admission-operation union by 71.1%: there is no
msgpack/ZMQ, and frontend submit/Core processing p50 both shrink. But the
request-level admission gap is not removed. Stock's dedicated
`process_input_sockets` thread can decode and preprocess while the Core/Worker
pipeline is busy. FT `_run_engine_loop` drains `input_q`, runs blocking
`step_fn()`, and cannot drain again until that step returns. Requests wait a
GPU-step-scale 12.59 ms p50 after submit—94x stock's handoff gap.

That wait is more frequently coincident with GPU work, and FT performs 24%
fewer model submissions plus 29% fewer output bundles for the same requests.
This is consistent with larger batches and explains how worse per-request
admission latency can coexist with competitive throughput. It also matches
the earlier observation that one-loop FT trades worse TTFT for smoother
post-first-token cadence.

The profiler scopes differ (two stock Worker sessions versus one FT
process-wide session), so the single profiled rates and GPU-duty percentages
are diagnostic only. At this point the independent six-repetition
both-tokenizer-on FT +4.37% result was the throughput measurement; section 21
supersedes it with a vanilla-stock/optimized-FT +4.86% rerun. Neither trace
attributes that result to lower admission latency or IPC alone.

Artifact:
`profiling/traces/admission_stock_ft_matched_v2_20260804/`, including clear
presentation filenames, raw traces, analyses, protocols, screenshot ranges,
provenance, and complete checksums.

## 20. 2026-08-04 — Equivalent scheduler endpoint and rejected overlap prototype

### Endpoint audit

Reinspection showed that stock request processing has two Core-side stages:

1. `process_input_sockets` receives, decodes, preprocesses, and enqueues into
   `EngineCore.input_queue`;
2. the main Core owner later drains that queue and calls
   `scheduler.add_request()`.

The legacy stock span ended after stage 1. The FT span ended after stage 2.
Patch 0018 adds request-correlated
`Core admit request to scheduler` spans around the owner-thread call on both
architectures and adds request IDs to the FT queue-put span. The analyzer now
reports API→owner-queue time, owner-queue wait, owner-thread scheduler
processing, and total API→scheduler-admission latency. Legacy stock traces are
explicitly labeled with an `input-queue` endpoint.

### Endpoint-corrected both-tokenizer-on control

The protocol remains 8→1, c256, 6,000 warmup and 6,000 measured requests,
two GPUs, one API loop/output processor, full-decode-only graphs, prefix
cache/logprobs off, and the thread-local tokenizer enabled on both sides.
Every request completed with exact token counts and a complete correlation.
Section 21 supersedes this pair for the vanilla-stock product comparison.

| Metric | Stock DP2/API1 | FT inproc2/API1 inline |
|---|---:|---:|
| Internal service | 4,922.069 ms | 4,737.722 ms |
| Any-GPU active | 55.1% | 43.3% |
| Selected operation union | 654.179 ms (13.3%) | 167.211 ms (3.5%) |
| Admission-operation union | 516.754 ms (10.5%) | 156.813 ms (3.3%) |
| API submit→scheduler admission p50 / p95 | 11.315 / 21.950 ms | 13.088 / 23.566 ms |
| API→engine-owner queue p50 | 212.13 us | 15.13 us |
| Engine-owner queue wait p50 | 11.101 ms | 13.052 ms |
| Model submissions / output bundles | 566 / 401 | 408 / 267 |

The corrected comparison overturns the alleged 52.9x FT defect. Both
architectures spend roughly half a GPU step waiting for their Core owner to
admit queued requests. FT avoids stock transport/decode before that queue, but
neither Core owner continuously mutates the scheduler during an engine step.
The single-profile 1.77 ms p50 difference is diagnostic, not a significance
estimate.

Artifact:
`profiling/traces/admission_scheduler_baseline_v3_20260804/`.

### Worker-owner-thread prototype

The remaining real asymmetry was that stock Core submits Worker RPCs in about
100 us while FT `UniProcExecutor.collective_rpc(non_block=True)` executes the
Worker call synchronously on the engine thread. A default-off prototype put
each FT Worker on one FIFO device-owned thread, routed Worker RPCs through it,
and returned proxy Futures. It preserved execute→sample order and delayed
`AsyncModelRunnerOutput.get_output()` until the engine owner requested the
result.

The two-GPU CUDA-graph smoke and full trace succeeded. `Core submit
execute_model` p50 fell from 21.421 ms to 29.97 us. However,
scheduler-admission p50 moved only 13.088→12.154 ms because the two-slot batch
queue still blocks for the oldest result. Model submissions rose 408→488 and
output bundles 267→336, indicating smaller batches.

Six paired alternating unprofiled repetitions decisively rejected the
candidate:

| Metric | Baseline | Worker thread | Paired change (95% CI) |
|---|---:|---:|---:|
| Request throughput | 1354.85 req/s | 1319.32 req/s | −2.62% [−3.88%, −1.36%] |
| Mean TTFT | 182.03 ms | 188.04 ms | +3.31% [+1.97%, +4.64%] |
| Median TTFT | 180.15 ms | 185.57 ms | +3.01% [+2.04%, +3.97%] |
| P99 TTFT | 313.83 ms | 308.59 ms | −1.56% [−4.97%, +1.85%] |

The live implementation was removed. Its exact diff is archived only for
reproducibility; it also had unresolved shutdown/admin-order/bootstrap cleanup
risks and should not be merged.

Artifact:
`profiling/traces/ft_admission_worker_thread_ab_20260804/`.

## 21. 2026-08-04 — Vanilla-stock admission recapture and graph/gap audit

The intended product policy is now explicit: do not enable FT improvements on
stock. Stock keeps `VLLM_FT_TOKENIZER_THREADLOCAL` absent/off; optimized FT
enables it. Section 20's endpoint-corrected both-on pair remains a useful
common-optimization control, but is superseded for presentation comparisons.

### Product-policy scheduler trace

The fresh pair keeps the 8→1, c256, 6,000-warmup/6,000-measured protocol and
the equivalent scheduler-admission endpoint:

| Metric | Vanilla stock DP2/API1 | Optimized FT inproc2/API1 |
|---|---:|---:|
| Internal service | 4,759.550 ms | 4,669.075 ms |
| Profiled request throughput | 1,245.75 req/s | 1,269.01 req/s |
| Admission-operation union | 532.561 ms (11.2%) | 159.954 ms (3.4%) |
| Admission operations during global GPU idle | 220.745 ms (4.6%) | 73.630 ms (1.6%) |
| API submit→scheduler p50 / p95 | 11.944 / 21.344 ms | 13.411 / 24.330 ms |
| API→owner queue p50 | 223.70 us | 15.23 us |
| Owner-queue wait p50 | 11.708 ms | 13.372 ms |

FT cuts the pre-owner p50 by 93.2% and the architecture-specific admission
union by 70.0%, including 66.6% less such coverage during global GPU idle.
The total request-level endpoint is still 1.47 ms slower at p50 because FT's
owner queue waits longer. This supports “FT removes most measured transport
before the owner queue,” not “FT removes admission's step cadence.”

### Unprofiled product result

The earlier +4.37% input sweep also enabled the tokenizer optimization on
stock. The 8→1 cell was rerun as six alternating vanilla-stock/optimized-FT
pairs, each with 6,000 warmup plus 6,000 measured exact-token requests:

| Metric | Vanilla stock | Optimized FT | Paired change (95% CI) |
|---|---:|---:|---:|
| Request throughput | 1,282.85 req/s | 1,345.21 req/s | +4.86% [+3.57%, +6.16%] |
| Mean TTFT | 193.81 ms | 183.35 ms | −5.40% [−6.55%, −4.24%] |
| Median TTFT | 191.10 ms | 180.96 ms | −5.30% [−6.44%, −4.16%] |
| P99 TTFT | 313.86 ms | 328.74 ms | +4.74% [+1.01%, +8.47%] |

The narrow throughput result survives the correct product policy, with a
resolved tail-latency regression. The old 32→1 and 128→1 cells remain
both-tokenizer-on controls rather than vanilla-stock product results.

### Graph replay and visible gaps

Both 8→1 traces successfully capture 35 `FULL_DECODE_ONLY` graphs per GPU but
contain zero `cudaGraphLaunch` calls. That workload samples its only output
from prefill and has no recurrent decode step. A dedicated FT 8→8/c2/32 trace
records exactly 224 graph launches, one for each of 32×7 decode steps. Stock
and FT have identical counts: 224 graph launches, 7,520 `cudaLaunchKernel`,
4,096 `cuLaunchKernel`, 2,304 `cuLaunchKernelEx`, 93,440 GPU kernels, and
2,816 memcopies. The FT graph path is working.

FT nevertheless has 21 internal global-idle gaps ≥25 ms (14 ≥50 ms), versus
stock's one/one. FT submits 384 versus 506 model batches and emits 248 versus
408 output bundles; its bundles average 24.19 versus 14.71 outputs. Both GPUs
are active together for 23.7% of FT service versus 14.7% stock. The trace
therefore shows a batching/synchronization tradeoff: fewer, larger,
simultaneous bursts followed by closed-loop refill gaps.

One 95.34 ms steady FT gap delivers 130 outputs in four frontend spans, then
spends 79 ms after output processing before the next API submissions. The
current manual scopes do not divide response rendering, socket delivery, and
client replenishment. The FT Kineto session also contains no engine-thread
`cpu_op` events, while stock has 860,718; it captures both GPUs' CUDA runtime
events but cannot support a CPU-lane-density comparison. JIT warnings precede
profile start by 4–6 seconds and do not explain measured gaps.

Artifacts:

- `profiling/traces/admission_scheduler_fair_v4_20260804/`;
- `profiling/logs/ipc_workload_screen_product_v2_20260804/`.

## 22. 2026-08-04 — Fresh 8-to-8 presentation pair and FT refill audit

### Presentation capture

`run_ft_admission_perfetto.sh` now accepts `FRONTEND_SHARDS=0|2` and records a
caller-provided workload label. The harness still unsets non-selected FT
feature gates, requires both GPU tracks and complete request correlations, and
rejects missing/manual-profiler topology data.

The fresh matched pair uses 8 input and 8 output tokens, c2, 32 requests,
temperature zero, ignore EOS, seed 100001, full-decode-only graphs, and no
prefix cache or logprobs:

- vanilla stock: DP2/API2, stock tokenizer behavior, normal ZMQ/msgpack and
  shared-memory process paths;
- optimized FT: inproc2/API1, thread-local tokenizer, per-device graph
  protection, by-reference handoff, and two per-engine output shards.

The FT topology is the measured one-loop/two-shard product recommendation.
Experimental no-op/tradeoff flags were not stacked merely to call the run
"all optimizations": two additional API loops add no resolved throughput once
shards are present, render offload has no resolved throughput gain, blocking
CUDA events were a wash, and the old thread-pool output mode is an alternative
to shards.

| Metric | Vanilla stock | Optimized FT |
|---|---:|---:|
| Request-service window | 892.774 ms | 902.105 ms |
| `cudaGraphLaunch` | 224 | 224 |
| `cudaLaunchKernel` | 7,520 | 7,520 |
| `cuLaunchKernel` / `cuLaunchKernelEx` | 4,096 / 2,304 | 4,096 / 2,304 |
| GPU kernels / memcopies | 93,440 / 2,816 | 93,440 / 2,816 |
| Selected foreground transport/handoff union | 74.522 ms | 7.464 ms |
| Selected union during all-GPU idle | 21.358 ms | 2.195 ms |
| API submit→scheduler p50 | 466.43 us | 109.88 us |
| API→owner queue p50 | 435.47 us | 38.60 us |

The exact GPU work proves FT graph replay. FT's architecture-specific selected
union is 90.0% smaller, but 70-71% of selected work in each system coincides
with some GPU activity and FT's one profiled service window is 1.0% longer.
This is a readable architecture/graph contrast, not an IPC-bound workload or
a throughput result.

Artifact:
`profiling/traces/presentation_8to8_stock_ft_20260804/`, including two
presentation-named traces, raw traces/logs/protocols, analyses, exact
equal-scale screenshot ranges, and checksums.

### Independent FT refill-gap audit

The high-concurrency FT admission trace's gaps were re-audited independently.
In the representative 95.34 ms gap, both engine threads repeatedly wait for
input references after routing 130 terminal outputs. Frontend processing ends
79.36 ms before the next submission, proving engine starvation rather than
hidden model work.

All 248 route/processing bundles match in sequence and output count. Engine
route→frontend processing is 5.87 ms p50 / 20.18 ms p95 / 33.63 ms maximum.
Across 20 steady macro-gaps, frontend-processing end→next submission is
39.15 ms p50 / 77.97 ms p95 / 79.36 ms maximum. Output processing spans are
too short to account for these intervals.

The benchmark holds its closed-loop semaphore through response EOF, so the
untraced interval can include ASGI response sends, client parsing/EOF,
semaphore release, the next POST, prompt work, and coroutine scheduling.
Instrumentation at those boundaries is required before assigning percentages.

Ranked causal experiments are: two complete inline FT API loops; a gated
500 us post-idle input linger; coalesced terminal SSE body writes; and an
output-processing chunk size of 32. Each requires alternating unprofiled
pairs, strict TTFT/P99 guardrails, and a trace only after a measured win.

Artifact:
`profiling/traces/admission_scheduler_fair_v4_20260804/FT_GAP_AUDIT.md`.

## 23. 2026-08-04 — Default-workload refill-linger experiment

The main-benchmark policy now follows vLLM bench's native random-dataset token
shape: **1024 input tokens and 128 output tokens**. This archived matrix keeps
the established explicit c256 cap; the harness now defaults to the literal
uncapped CLI behavior for future runs. Short 8→1 traces remain diagnostics,
not headline throughput benchmarks.

### Candidate implementation

A temporary default-off `VLLM_FT_POST_IDLE_LINGER_US` gate made an empty
engine wait once after its first new request, then drain all immediately
queued requests without another wait. Active schedulers, abort-only wakeups,
and shutdown sentinels did not linger. Invalid, negative, and values above
10 ms were rejected. The intended first causal value was 500 us because the
admission trace often showed the third global request arriving within that
interval after a synchronized refill.

The parser and queue mechanics were validated before the experiment. The
exact candidate diff is archived with the benchmark and applies after patches
0001–0018.

### Formal matrix

Six balanced repetitions compared:

- vanilla stock DP2/API2, tokenizer optimization off;
- baseline optimized FT: inproc2, two API threads, two output shards per
  frontend, thread-local tokenizer, and device-scoped graphs;
- the identical FT stack plus a 500 us post-idle linger.

Each server ran LP20/50/100 in balanced order. Every cell used the native
1024→128 random workload, c256, 200 warmup plus 1,000 measured requests,
temperature zero, ignore EOS, prefix cache off, and `FULL_DECODE_ONLY` graphs.
All 54 measured cells completed with exact 1,024,000 input and 128,000 output
tokens and zero failures.

| LP | FT base req/s | FT linger req/s | Linger throughput change (95% CI) | Decision |
|---:|---:|---:|---:|---|
| 20 | 6.28 | 6.28 | +0.00% [-0.15%, +0.15%] | reject |
| 50 | 6.28 | 6.28 | +0.03% [-0.17%, +0.22%] | reject |
| 100 | 6.26 | 6.26 | +0.03% [-0.10%, +0.15%] | reject |

Median/P99 TTFT, TPOT, ITL, and E2E changes are also unresolved. The tight
throughput intervals would have detected the predeclared 1.5% target.

The mechanistic reason for the null is scope: at c256/request-rate infinity,
mean TTFT is about 25 seconds and the engine schedulers remain continuously
supplied. The idle→refill transition that arms the linger is essentially absent
from steady-state service. The candidate is rejected for the main saturated
workload and was removed rather than retained as a dormant product path. This
result does not test whether the same mechanism can improve an explicitly
bursty or low-concurrency idle/refill workload.

### Product comparison without the rejected candidate

| LP | Optimized FT vs vanilla stock throughput (95% CI) | Mean TTFT | Mean TPOT | P99 E2E |
|---:|---:|---:|---:|---:|
| 20 | +0.98% [-0.47%, +2.44%] | unresolved | unresolved | unresolved |
| 50 | +1.27% [+0.72%, +1.81%] | unresolved | unresolved | unresolved |
| 100 | +1.05% [+0.95%, +1.14%] | unresolved | unresolved | unresolved |

LP20 is unresolved. LP50/100 resolve only small throughput gains; no measured
latency metric in the table resolves a product difference. The six-repetition
ordering balances the approximately 1.2% multi-hour thermal drift, but the
small effects should still be presented conservatively.

### Literal native-concurrency confirmation

One final run per configuration omitted `--max-concurrency`, matching vLLM
bench's literal default of `None`. The workload otherwise remained
1024→128, 1,000 measured requests after 200 warmups, request rate infinity,
temperature zero, ignore EOS, and LP20/50/100.

| LP | Linger vs FT base throughput | FT base vs vanilla stock throughput |
|---:|---:|---:|
| 20 | -1.43% | -0.63% |
| 50 | -0.16% | +0.49% |
| 100 | -0.81% | +0.81% |

These are single-run point estimates and have no confidence intervals. They
confirm that uncapped admission does not expose a large linger benefit; the
six-repetition c256 result remains the stronger causal evidence.

The first attempt detected a provenance failure: the temporary candidate
source was restored at 19:31:48, after stock started and before either FT
server launched. The stock cells were unaffected and retained. Both FT
configurations were quarantined, the exact candidate was reapplied, and only
those FT cells were replaced with the same seeds. The hardened harness now
checks candidate presence immediately before every FT launch and verifies the
enabled marker before treatment measurement.

Artifact:
`profiling/logs/ft_refill_linger_default_v1_20260804/`, including raw outputs,
server logs, resources, protocol, summary/aggregate/paired CSVs, tables, and
checksums. `rejected_candidate.patch` preserves the exact treatment without
adding a losing patch 0019 to the active stack. The exact-native confirmation
is in `profiling/logs/ft_refill_linger_native_default_single_20260804/`; the
excluded first-attempt FT cells and their explanation are preserved in
`profiling/logs/ft_refill_linger_native_default_invalid_unpatched_20260804/`.

## 24. 2026-08-05 — LP100 output-sharding causal trace

The output-sharding trace uses the strongest previously identified
frontend/output-processing stressor: 128→96 tokens, LP100, c256, one FT API
loop, and two in-process engines. Inline and shard2 launches are identical
except for `VLLM_FT_FRONTEND_SHARDS=0` versus `2`. Each mode completed 600
warmup, 600 unprofiled measurement, and 600 profiled requests with exact token
counts and no failures. Ordered request manifests are byte-identical.

The unprofiled point result is 16.52 req/s inline versus 22.99 req/s shard2,
or **+39.11%**. Mean TPOT/ITL/E2E improve 63.5%/96.6%/26.8%; mean and median
TTFT regress 30.0% and 164.0%, while p95/p99 TTFT improve 21.4% and 29.6%.
The earlier repeated LP100 sweep remains the uncertainty evidence.

The presentation traces use the same 10–12 second service-relative interval.
Inline shows one output lane 99.9% occupied, 255 mean admit-to-final outstanding,
99.9%+ engine input wait, and zero GPU activity. Shard2 shows 192.0% combined
output-lane occupancy, at most 17.8% engine wait, and 82.2% any-GPU activity.
Full request-window any-GPU activity rises from 26.7% to 52.9%. This supports
the narrow claim that output processing is the constrained application stage
for this workload; it is not evidence that all host CPU cores are saturated.

Python stacks were deliberately excluded from the final traces. A 256-request
stack probe took 50 seconds, consumed roughly 140 GiB while exporting, and did
not finish; it materially changed the system being measured. The low-overhead
custom spans preserve output-lane, engine-wait, scheduler, and GPU evidence.

Artifact:
`profiling/traces/ft_output_sharding_lp100_c256_20260805_final/`.

## 25. 2026-08-05 — Vanilla stock versus FT2-shard2 presentation trace

The prior LP100 trace intentionally isolated sharding inside a one-loop FT
topology. That was not the requested presentation comparison. The corrected
pair is vanilla stock DP2/API2 versus optimized FT with two thread-owned
uvloops and two per-engine output shards under each loop.

Both modes use 128→96 tokens, LP100, c256, two GPUs, 600 warmups, 600
unprofiled measured requests, and a separate 600-request profiled run.
Graphs are `FULL_DECODE_ONLY` and prefix caching is off. Stock receives no FT
environment or thread-local tokenizer; FT2-shard2 enables its production
research optimizations. Ordered request streams are byte-identical.

Unprofiled throughput is 22.46 req/s stock versus 33.50 req/s FT2-shard2,
**+49.17%**. Mean/p50 TTFT regress 79.9%/41.7%; mean TPOT, streamed ITL, and
E2E improve 40.7%/95.2%/33.1%. This is one paired point estimate, not a
confidence interval.

At the same 10–12 second service-relative window:

- stock's two output lanes have 155.4% combined occupancy, both EngineCores
  wait 100%, and both GPUs are idle;
- FT's four output lanes have 398.9% combined occupancy, engine wait is
  negligible, and both GPUs are 98.2% active; and
- stock has 240.4 mean admit-to-final outstanding requests. This is frontend
  completion backlog, not scheduler residency.

Multi-uvloop profiling initially reproduced Kineto's thread-affinity error.
Patch 0020 adds a main-thread profiler broker: the broker constructs Kineto,
both uvloops enqueue start/stop commands, and the server main loop executes
them on the registration thread. A two-loop smoke captured four output lanes
and two GPUs without the error before the formal run.

All warmup, unprofiled, and profiled requests completed with exact token
counts. Each full trace has 600 unique admission→final correlations, two GPU
tracks, and no duplicate, unmatched, invalid, or truncated correlation.
The final audit found that the trace analyzer compared only the last streamed
token delta with the 96-token target. It now accumulates every per-request
delta before validating completion; the regenerated analyses report zero
missing or unexpected token totals.
Screenshot-ready traces and exact track instructions are in:
`profiling/traces/stock_ft2_shard2_lp100_c256_20260805_final/`.

## 26. 2026-08-05 — Replacing derived crops with full trace evidence

The first presentation files were derived 2-second crops. Most
boundary-crossing complete events were dropped, while two stock
`Core await decoded request` spans were clipped to the crop boundaries and
tagged `cropped_to_steady_window=true`. Although the summary disclosed that
behavior, a physically modified trace is inappropriate as screenshot evidence.

Those files are now quarantined under
`deprecated_derived_crops_DO_NOT_USE/`. The recommended files are
byte-identical copies of each mode's full merged capture:

- `stock_lp100_c256_full.perfetto.json.gz`;
- `ft2_shard2_lp100_c256_full.perfetto.json.gz`.

The screenshot comparison now uses a 2-second Perfetto viewport over the real
10–12 second service-relative interval. No timed slice, CUDA runtime event, or
GPU event is clipped, extended, inserted, or removed. A wait span may appear
cut at the viewport boundary because Perfetto is displaying only that range;
its underlying timestamp and duration remain complete.

The named custom slices remain legitimate runtime instrumentation: their
timestamps and durations are recorded while the serving operations execute.
The merged file clock-aligns Kineto sources, namespaces GPU/flow IDs, and
adjusts track metadata so all recorded sources can be viewed together.
Original runtime-instrumentation and Kineto files are included for audit.

## 27. 2026-08-05 — Live attribution inside frontend output processing

The broad stock trace showed both API output lanes busy while both engines and
GPUs were nearly idle, but `Frontend process outputs` alone did not identify
the enclosed CPU operation. Patch 0021 added an opt-in
`VLLM_TRACE_OUTPUT_STAGES=1` gate around the actual calls for stats,
incremental detokenization, logprob processing, `RequestOutput` construction,
collector publication, and finish bookkeeping.

The first detailed implementation still dispatched through no-op context
managers outside an active trace. Before the final recapture, the original
`_process_outputs_serial` routine was restored unchanged for ordinary
execution and a separate `_process_outputs_serial_traced` routine was added.
Only an active detailed trace selects the latter; patch 0022 persists this
separation. The complete profiling test suite passes 107/107.

The corrected stock DP2/API2 versus FT2-shard2 pair repeated the exact 128→96,
LP100, c256, two-GPU, 600-warmup/600-measured/600-profiled protocol and
byte-identical request stream. All four runs completed 600/600 with exact
token counts. The full traces contain complete scheduler-admission
correlations and two GPU tracks per mode.

The initially configured 10–12 second viewport did not show stock's frontend
drain phase in the corrected capture, so it was not presented. Selection is
now explicit and reproducible: starting at service time zero, scan matched
2-second windows forward in 250 ms increments and choose the first satisfying:

- stock output ≥100%, logprob processing ≥80%, engine wait ≥150%, and
  any-GPU activity ≤10%; and
- FT output ≥250%, engine wait ≤50%, and any-GPU activity ≥50%.

The first match is the 57th candidate, 14–16 seconds after each first
submission. In that interval:

- stock output/logprob lane-time is 183.8%/175.0%; logprobs are 95.2% of
  measured parent time;
- stock decoded-output wait is only 15.9%, Core sender wait is 199.7% across
  two threads, engine input wait is 100.0%/96.0%, and GPU activity is
  3.9%/0.0%;
- FT output/logprob lane-time is 321.2%/294.5%, with 3.22x mean and 4x peak
  output parallelism; and
- FT engine wait is 5.8%/11.5%, GPU activity is 64.6%/74.6%, and any-GPU
  activity is 83.0%.

This closes the causal-location gap. A `Core await...` slice alone identifies
only a wait. Here the live synchronous `Frontend process logprobs` spans show
the actual work while API output handlers are mostly not waiting, Core sender
queues have drained, engine owners wait for refill, and GPUs are nearly idle.
At LP100 the stage converts arrays to Python lists, decodes/verifies the sampled
token and top-100 alternatives, and constructs Python `Logprob` objects. FT
does the same work across four shard threads rather than two API lanes.

The selected interval is diagnostic, not a throughput estimator. Across each
full traced service window, any-GPU activity is 40.0% stock and 66.1% FT. The
unprofiled point is 24.13 versus 28.98 req/s (+20.09%); it is not a confidence
interval. The full uncropped traces, original sources, exact labels,
first-match selection record, screenshot navigation, and checksums are in
`profiling/traces/stock_ft2_shard2_lp100_c256_detailed_v2_20260805_final/`.
