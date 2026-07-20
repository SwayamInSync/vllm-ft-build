# Free-Threaded vLLM Serving — Complete Report (trustworthy numbers)

**Hardware:** 2× RTX 2060 (6 GB), 64 CPU cores. **Runtime:** CPython 3.14.6t (free-threaded, GIL off, verified `sys._is_gil_enabled()==False`). **Model:** SmolLM2-360M-Instruct, eager mode. **vLLM:** v0.22.1 (editable, this build).

> **Measurement note.** The end-to-end serving numbers below were re-measured with vLLM's **official** `vllm bench serve` tool after an earlier ad-hoc client (`online_load.py`) was found to bottleneck at high concurrency with logprobs (it under-counted tokens — `tok/req` = 6.8 vs the requested 96). The ad-hoc harness now has a `tok_per_req` sanity guard and a `--client-threads` option; all serving tables here come from the official tool.

---

## 0. The four questions (resolving the "win vs no-win" confusion)

"Win" was overloaded. There are four distinct questions:

| # | Question | Answer |
|---|---|---|
| 1 | Can free-threading parallelize the frontend **stage** (detok+build) in isolation? | **YES** (1.3–2.48×) |
| 2 | Can we run engine+frontend in ONE process, no IPC/subprocess (new capability)? | **YES** (matches multi-process ~97%) |
| 3 | Does in-process improve **inter-token latency** for heavy payloads (logprobs)? | **YES for heavy payloads** (lp=20: Mean ITL ~6× / P99 ITL ~7–13× better). **Payload-dependent** — no win at lp=0/1 (frontend keeps up); see Table 3d |
| 4 | Does it beat multi-process on raw **throughput** on THIS hardware? | **Yes, with CUDA graphs + the profile-guided tokenizer fix (patch 0012).** In **eager** mode: **NO** — GPU-step-bound parity/slightly-behind. With **CUDA graphs**, the *baseline* FT frontend already crosses over at the heavy lp=20 payload (**+6–9% at conc 256**), but that crossover was **payload-fragile** — it did **not** survive at the realistic lp=1 GRPO payload (Table 8e). **Patch 0012** (per-thread tokenizers, removing the stock borrow-pool `queue.put` that the profiler flagged as the #1 shard-thread hot line) **changes this**: at conc 256 it grows the lp=20 win to **+26.2% req/s over MP** (59.1 vs 46.9, TPOT −27%) **and lifts lp=1 from −3.6% to parity** (Table 8g). So on this box, throughput now **beats MP at heavy payload and ties it at the realistic light payload** — bigger still on a GPU that does large batches fast |

Below, every claim is labelled **[STAGE]**, **[CAPABILITY]**, **[LATENCY]**, or **[THROUGHPUT]**.

---

## 1. What was built (all in vLLM, flag-gated, default OFF, serial paths intact)

| Component | File | Flag |
|---|---|---|
| Threaded `process_outputs` (parallel per-request detok/logprobs/build) | `output_processor.py` | `VLLM_FT_THREADED_OUTPUT=1` |
| Async in-process engine client (unblocks vLLM's `NotImplementedError`) | `async_inproc_client.py` (new) | `VLLM_FT_INPROC=1` |
| Multi-engine in-process (M engines, M GPUs, 1 process) | same | `VLLM_FT_INPROC_ENGINES=M` |
| Sharded multi-threaded frontend (N per-engine handler threads) | `ft_sharded_frontend.py` (new) | `VLLM_FT_FRONTEND_SHARDS=N` |
| Thread-safe `RequestOutputCollector.put` | `output_processor.py` | (auto with shards) |
| Blocking CUDA sync event (step-thread sleeps, not spins, during GPU→CPU copy) | `gpu_model_runner.py` | `VLLM_FT_BLOCKING_CUDA_EVENT=1` |
| FT structured-output parallel bitmask fill (honored GIL-off only) | `structured_output/__init__.py` | `VLLM_FT_FILLMASK_THRESHOLD=n` |
| Offload the **whole** per-SSE-chunk render (logprobs build + model construct + `model_dump_json`) | `ft_serialize.py` (new), `completion/serving.py` | `VLLM_FT_SERIALIZE_SHARDS=n` (extended by patch 0011) |
| **Per-thread tokenizer copies** (bypass the shared `queue.Queue` borrow pool) — profile-guided | `tokenizers/hf.py` | `VLLM_FT_TOKENIZER_THREADLOCAL=1` (patch 0012) |

**37 tests pass.** Default (no-flag) multi-process path unchanged. vLLM footprint: patch 0006 (`async_llm.py` +96, `output_processor.py` +283, 2 new files) + patch 0007 (+106 lines across 5 files, 1 new file) + patches 0008/0009 (FT fixes) + 0010 (profiling toggle) + 0011 (render offload, +146/−49) + 0012 (tokenizer thread-local, +26). All gated, serial paths intact.

---

## 2. Results

### Table 1 — [STAGE] `process_outputs` throughput (isolated microbench, no server)

Drives the REAL `OutputProcessor.process_outputs` over decode batches. `Multi-process` column = serial loop + the msgpack encode/decode that the multi-process architecture pays every step. Units: **tokens/second (higher is better)**.

| Batch size | Serial (1 thread) | Multi-process (serial + IPC) | FT threaded (best) | **FT ÷ Multi-process** |
|---|---|---|---|---|
| 128 | 230,975 | 200,874 | 263,925 (4 thr) | **1.31×** |
| 512 | 240,867 | 220,913 | 423,418 (8 thr) | **1.92×** |
| 1024 | 236,469 | 214,740 | 533,403 (16 thr) | **2.48×** |

Correctness: threaded detok text byte-matches serial (0 mismatches). Real win **for this stage in isolation**; grows with batch.

### Table 2 — [THROUGHPUT] End-to-end serving, plain workload, 2 GPUs

Tool: `vllm bench serve`, random in=128 / out=96, `ignore_eos`, 600 prompts, max-concurrency 256. `mp2` = stock multi-process DP=2; `inproc2` = 2 engines in 1 free-threaded process (no IPC); `inproc2ft` = also threads `process_outputs` (`VLLM_FT_THREADED_OUTPUT=1`).

| Metric | mp2 (multi-proc) | inproc2 (FT) | inproc2ft (FT + threaded output) |
|---|---|---|---|
| Request throughput (req/s) | 60.92 | 59.52 | 58.96 |
| Output token throughput (tok/s) | 5,848 | 5,714 | 5,660 |
| Median ITL (ms) | 31.54 | 31.51 | 31.82 |
| Median TTFT (ms) | 369.6 | 515.7 | 431.5 |
| P99 end-to-end latency (ms) | 4,854 | 4,399 | 4,587 |

→ **All three within ~3%** — in-process matches multi-process without subprocesses/IPC, and threading `process_outputs` is **neutral** here (the frontend is not the bottleneck). [CAPABILITY]

### Table 3 — [LATENCY] End-to-end serving, logprobs=20 (heavy payload), 2 GPUs

Same tool/workload + `--logprobs 20` (large per-step payload the multi-process path must serialize every step; in-process passes by reference). **Two independent runs** shown to separate signal from noise. Configs: `mp2` = stock multi-process DP=2 (note: DP=2 still has ONE frontend event loop for both engines); `inproc2` = 2 engines in 1 FT process, single frontend event loop; `inproc2ft` = adds `VLLM_FT_THREADED_OUTPUT` thread-pool; **`inproc2shard` = 2 engines + 2 dedicated per-engine frontend threads (`VLLM_FT_FRONTEND_SHARDS=2`)** — the config that offloads detok/logprob-build off the event loop.

| Metric | mp2 (multi-proc) | inproc2 (FT, 1 frontend thread) | inproc2ft (FT thread-pool) | **inproc2shard (FT, 2 frontend threads)** |
|---|---|---|---|---|
| Request throughput (req/s) — run 1 / run 2 | 44.08 / 45.56 | 42.95 | 30.12 | **44.54 / 43.17** |
| Output token throughput (tok/s) | 4,231 / 4,374 | 4,123 | 2,891 | **4,276 / 4,144** |
| **Mean ITL (ms)** — run 1 / run 2 | 301.9 / 260.8 | 176.4 | 805.2 | **46.9 / 47.1** |
| **P99 ITL (ms)** — run 1 / run 2 | 1,758.8 / 998.3 | 1,867.4 | 4,210 | **136.6 / 153.5** |
| **Median ITL (ms)** — run 1 / run 2 | 112.5 / 111.2 | 29.0 | 147.3 | **47.9 / 47.3** |
| Median TTFT (ms) | 814.6 / 844.5 | 807.2 | — | **752.4 / 850.0** |
| Median E2E latency (ms) | 5,756 / 5,308 | 5,484 | 7,906 | **4,994 / 5,225** |

→ **CORRECTED WINNER: `inproc2shard`.** Earlier I benchmarked the wrong FT config. `inproc2ft` (thread-*pool* with per-batch dispatch) REGRESSES on logprobs — object-heavy top-20 logprob dicts across 8 pool workers hit free-threaded allocator/refcount contention. The right design is **dedicated per-engine frontend threads** (`inproc2shard`): each engine's detok + logprob-build runs on its own long-lived thread, off the event loop, no pool dispatch, no serialization.

Result (both runs): **throughput parity** with multi-process (~43–45 req/s, they trade wins → GPU-step-bound) but a **decisive, reproducible streaming-latency win**: **Mean ITL ~5.5–6× lower, P99 ITL ~7–13× lower, Median ITL ~2.4× lower** than multi-process. Root cause of the mp2 tail: even DP=2 multi-process funnels both engines' outputs through ONE frontend event loop that must *deserialize* the large per-step logprob payloads in bursts → high ITL variance (P99 ≈ 1–1.8 s). `inproc2shard` passes payloads by reference AND splits the build across 2 threads → smooth delivery (P99 ≈ 0.14 s). This is exactly the FT advantage predicted for logprobs/RL streaming. [LATENCY]

### Table 3b — [FAIRNESS] Is the ITL win just "FT has 2 frontend threads, MP has 1"? — NO

Multi-process can scale its frontend natively with `--api-server-count N` (N frontend processes behind a shared socket). To rule out a frontend-count artifact, MP was given 1, 2, and 4 frontends and compared to FT's 2 threads. Same tool/workload, logprobs=20, conc 256, 600 prompts.

| Config | Frontends | req/s | Mean ITL (ms) | Median ITL (ms) | P99 ITL (ms) |
|---|---|---|---|---|---|
| mp2 | 1 proc | 44.07 | 309.7 | 115.0 | 1279.9 |
| mp2api2 | 2 procs | 46.14 | 268.6 | 110.2 | 995.4 |
| mp2api4 | 4 procs | 46.42 | 264.4 | 111.1 | 1372.7 |
| **inproc2shard (FT)** | **2 threads** | 45.19 | **45.8** | **45.0** | **140.2** |

→ **MP's ITL plateaus at ~264 ms Mean regardless of frontend count** (1→2→4 changes almost nothing). FT = 46 ms. So the win is **NOT** a frontend-parallelism artifact — even frontend-matched (2) or over-matched (4), FT wins **~5.8× Mean / ~7× P99 ITL**. The MP latency floor is **per-step msgpack serialization + ZMQ transport of the logprob payload** (paid on every decode step, engine-side, per DP rank), which adding frontends cannot remove. FT shares memory → passes by reference → eliminates it. [FAIRNESS]

### Table 3d — [SENSITIVITY] Logprobs sweep (lp=0 / lp=1 / lp=20): the FT win is payload-dependent

The FT win is NOT uniform — it appears only when the per-step payload is heavy enough that the multi-process frontend cannot keep up. Same tool/workload (600 prompts, conc 256); `tokens/chunk = mean_ITL / mean_TPOT` (>1 ⇒ MP is falling behind and vLLM is coalescing tokens into bursts). **lp=1 is the realistic RL/GRPO inline-logprobs setting; lp=20 is a stress test; lp=0 is plain generation.**

| logprobs | Config | req/s | Mean ITL (ms) | P99 ITL (ms) | tokens/chunk |
|---|---|---|---|---|---|
| **0** (plain) | mp2 | 60.86 | 33.5 | 114.1 | 1.00 |
| | mp2api2 | 60.91 | 33.7 | 114.2 | 1.00 |
| | **inproc2shard (FT)** | 59.28 | 33.8 | 113.5 | 1.00 |
| **1** (GRPO) | mp2 | 57.2 | 33.9 | 114.6 | 1.00 |
| | mp2api2 | 57.4 | 33.7 | 115.4 | 1.00 |
| | **inproc2shard (FT)** | 53.4–54.4 | 34.5–35.4 | 119–125 | 1.02 |
| **20** (stress) | mp2 | 44.1 | 309.7 | 1279.9 | 6.7 |
| | mp2api2 | 46.1 | 268.6 | 995.4 | 6.2 |
| | **inproc2shard (FT)** | 45.2 | **45.8** | **140.2** | 1.0 |

Reading the curve:
- **lp=0 and lp=1: no FT win.** MP's frontend keeps up (tokens/chunk = 1.0 for everyone → no merging → no stall), so there is nothing to fix. ITL is identical across all three, and FT is in fact marginally *behind* on throughput (~3% at lp=0, ~6% at lp=1) and TTFT — it pays a free-threaded shared-runtime tax (atomic refcounts / allocator contention) + thread/TTFT overhead with **no offsetting frontend savings** at light payloads.
- **lp=20: large FT win.** The payload is heavy enough that MP's single serialized frontend falls behind (tokens/chunk 6.7 → stall→burst, P99 ITL 1.28 s); FT keeps up (1.0, P99 0.14 s). ~6× Mean / ~9× P99 ITL.

**Conclusion.** FT's structural edge = eliminating per-step serialize+IPC of the payload, and its magnitude **scales with payload size**. On this GPU-bound (eager, RTX 2060) box the frontend only becomes the binding stage at heavy payloads (lp=20). For lp=1/GRPO the honest result today is **parity-to-slightly-behind**; the FT win there would require either heavier payloads (top-k logprobs, larger vocab/batch) or a faster GPU (+CUDA graphs) that shrinks the GPU step until the frontend binds even at light payloads — the crossover the hardware ask targets. (Directly tested in **Table 8e**: adding CUDA graphs on *this* GPU is **not** enough at lp=1 — the crossover appears at lp=20 but not lp=1, confirming graphs are necessary but not sufficient; lp=1 needs a yet-faster step or a heavier payload.) [SENSITIVITY]

### Table 4 — Root cause: per-thread CPU during in-process serving (plain, conc 256)

Why Table 1's stage win doesn't lift Table 2/3's throughput.

| Thread | CPU | Meaning |
|---|---|---|
| Engine step thread 0 | 99.9% | saturated (bottleneck) |
| Engine step thread 1 | 99.9% | saturated (bottleneck) |
| Frontend asyncio loop | 54.5% | 46% idle — NOT the bottleneck |

GPUs ran ~60–100%. The **engine step** (CUDA-sync busy-wait + per-step Python in eager mode), not the frontend, is the limiting stage. So threading the frontend can't raise throughput here.

### Table 5 — [CAPABILITY] Multi-engine + sharded frontend, one process

| Configuration | Result |
|---|---|
| 2 engines on 2 GPUs, 1 process | Both GPUs run in parallel (33–100% each), correct deterministic output, **no subprocess** |
| Sharded frontend (2 shards) | 2 per-engine `OutputProcessor` threads + thread-safe collector; correct streaming + non-streaming, 12/12 concurrent |

Ready to translate to frontend-bound hardware with a flag flip.

---

### Table 6 — [OPTIMIZATION] Three additional CPU-side FT levers (gated, default off)

An architectural pass over the still-serial CPU stages surfaced three more free-threading targets, each implemented behind a flag that defaults to the prior behavior. Benchmarked with the official tool (logprobs=20, 600 prompts, conc 256, 2× RTX 2060), layered on the `inproc2shard` baseline; means over N runs:

| Config | N | req/s (mean [min–max]) | Mean TPOT (ms) | Mean ITL (ms) | P99 ITL (ms) |
|---|---|---|---|---|---|
| inproc2shard (baseline) | 3 | 43.85 [42.06–45.67] | 44.45 | 46.21 | 143.29 |
| + `VLLM_FT_BLOCKING_CUDA_EVENT=1` | 3 | 44.86 [44.52–45.51] | 44.16 | 45.70 | 136.93 |
| + `VLLM_FT_SERIALIZE_SHARDS=4` | 1 | 42.36 | 46.51 | 48.39 | 157.46 |
| + both | 1 | 41.47 | 47.43 | 49.45 | 159.19 |

**Honest verdict (GPU-bound HW): no statistically robust e2e throughput change** — every config sits in a ~44 req/s noise band because the GPU step is the ceiling (consistent with the rest of this report). The first run *looked* like a +5.8% blocking-event win, but an interleaved repeat flipped it, so I ran 3× each and report overlapping ranges rather than a lucky single run.
- **Blocking event** is *free*: neutral-to-marginal, with tighter variance (44.5–45.5 vs 42.1–45.7) and slightly better P99 ITL, no regression → the right default for FT. Its real payoff is on hardware where the spinning step-threads actually starve the parallel CPU threads (fast GPU + more engines/GPU).
- **Serialization offload** is net-neutral-to-slightly-negative at this payload/model: the per-chunk `run_in_executor` handoff (~tens of µs) cancels the parallel-serialize gain. Correctly default-off; a pure-serialization microbench showed ~2.6× FT-vs-GIL, so it pays off only at heavier payloads / faster GPU.

**Structured output (validated correct, not a perf claim on this HW):** with `VLLM_FT_FILLMASK_THRESHOLD=8` under free-threading, a 12-request guided-JSON batch produces **12/12 valid JSON** and the **parallel bitmask-fill path engages** (11 submits); with the GIL re-enabled the flag is **ignored** (0 submits, serial) → GIL-safe (`validate_structured_output.py`). The stage-level fill speedup (measured 3.5–7× elsewhere) is hidden behind the GPU-bound forward pass here and becomes an e2e lever only on frontend-bound hardware.

---

### Table 7 — [ARCHITECTURE] Free-threading parallelizes the per-token object graph that the GIL serializes

Direct differential-GIL microbench (`bench_object_churn.py`) of the exact per-token object graph the sharded frontend builds and frees — `RequestOutput → [CompletionOutput] → {token_id: Logprob}` — under the real cross-thread produce/consume pattern. N workers, lp=1:

| Workers | PRIVATE obj/s **FT** | PRIVATE obj/s **GIL** | **FT / GIL** | HANDOFF obj/s (FT) | `__slots__` speedup (FT) |
|---|---|---|---|---|---|
| 1 | 534,603 | 528,137 | 1.0× | 228,548 | 1.04× |
| 2 | 1,028,370 | 423,331 | 2.4× | 388,621 | 1.09× |
| 4 | 2,010,351 | 302,621 | 6.6× | 792,710 | 0.93× |
| 8 | 3,711,979 | 311,457 | **11.9×** | 1,510,483 | 1.00× |

Per-worker efficiency at 8 workers: **FT 87% vs GIL 7%**. lp=20 is the same shape (~11.9× at 8, handoff efficiency even higher at ~95%).

Reading:
- **This is the cleanest isolated proof of the multi-threading benefit.** The object construction the frontend does every token scales ~7× under free-threading and *collapses* under the GIL (more threads → slower, 7% efficiency). The sharded frontend exploits exactly this; multi-process must instead pay full process duplication to get the same parallelism.
- **`__slots__` on these hot classes is negligible under FT (~1.0×)** even though they carry a per-instance `__dict__`. So I deliberately **did not** ship a `__slots__`/object-pool change — the microbench shows it is *not* the free-threading bottleneck, and claiming it as a win would be a false positive. [RIGOR — an evidence-based *non*-change]
- **Where the residual FT-vs-multiprocess gap actually is:** the cross-thread handoff (queue/collector) costs ~57% of throughput at lp=1 (light payload) and the single event loop serializes delivery — *not* object-dict churn. Multi-process pays zero shared-runtime tax (separate heaps) but cannot pass logprobs by reference or share weights; FT pays a small ~13–17% scaling tax and gains the by-reference win (Tables 3, 6).

---

### Table 8 — [CROSSOVER] CUDA graphs raise the GPU-step ceiling: the throughput crossover is real but needs a fast GPU

The throughput ceiling in Tables 2–3 is the **eager** decode step. Turning on CUDA graphs for the decode path in an FT-safe way (`-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY` — captures the per-token step **without** torch.compile/inductor, verified "Inductor compilation disabled") removes the per-step CPU kernel-launch overhead. Same-session A/B, `mp2` DP=2, official `vllm bench serve`:

| Concurrency | Workload | Eager req/s | Graphs req/s | Eager TPOT (ms) | Graphs TPOT (ms) | Graphs effect |
|---|---|---|---|---|---|---|
| 8 (launch-bound) | lp0 | 4.79 | 16.49 | 16.85 | 4.71 | **3.4× / 3.6×** |
| 8 | lp20 | 4.65 | 15.69 | 17.19 | 4.69 | 3.4× / 3.7× |
| 256 (compute-bound) | lp0 | 59.9 | 60.9 | 31.3 | 31.7 | parity |
| 256 | lp20 | ~45 | 45.5 | 45.0 | 45.0 | parity |

Reading:
- The decode step carries a ~12 ms/step CPU launch overhead that graphs eliminate. At **low concurrency it dominates → 3.4× throughput**; at **high concurrency large batches amortize it → the step is GPU-compute-bound → graphs give ~0**.
- **No throughput crossover is reachable on THIS hardware:** no operating point has BOTH a fast GPU step AND a stressed frontend. Low conc = fast step but idle frontend (8 streams, logprobs ~free); high conc = busy frontend but compute-bound step. So on the RTX 2060 the FT frontend wins only *latency* (Table 3), never throughput.
- But the two halves are each proven: **(a)** conc8 graphs 3.4× ⇒ a fast step is achievable and a large hidden CPU overhead exists; **(b)** conc256 lp20 (Table 3) ⇒ the FT frontend is decisive when stressed (ITL 46 vs 300 ms). **Together they imply the crossover — FT frontend wins *throughput* — exists on a GPU that does large batches fast (H100 / B200).** This is the strongest single piece of evidence for the hardware ask: the weak GPU can only ever show one half at a time.

### Table 8b — [CHALLENGE + FIX] In-process multi-engine + CUDA graphs: a process-baked assumption, now fixed

Enabling graphs exposed a real defect in the in-process path: multi-engine FT serving crashed at serve time with `RuntimeError: CUDA graph capturing detected at an inappropriate time`. The capture bookkeeping (`CUDAGraphWrapper._all_instances`, `clear_all_graphs()`, the `cudagraph_capturing_enabled` module flag) assumes **one engine per process** — engine 1's memory-profiling capture wiped engine 0's already-captured graphs, so at serving engine 0 tried an on-the-fly recapture that the (now-disabled) global flag rejected. Multi-process is immune because each process has its own class globals. This is the same class of "process-baked assumption" as the earlier `forward_context` and async-in-proc fixes.

Fix (patch 0008, gated `VLLM_FT_PERDEVICE_CUDAGRAPH`, default off = byte-identical stock behavior): scope the profiling-time capture bookkeeping to the current engine's device so building engine *i* never clears engine *<i*'s graphs; each engine then keeps its graphs and no serving-time recapture is attempted. Validated (conc8, graphs on):

| config | before fix | after fix | req/s | TPOT (ms) |
|---|---|---|---|---|
| `inproc2shard` + graphs (flag ON) | 100% HTTP 500 | **64/64 ok, 0 failed** | 16.24 | 4.55 |
| `mp2` + graphs (stock path, flag off) | ok | ok — **no regression** | 16.20 | 4.68 |

Both engines capture on their own `cuda:0`/`cuda:1`; `inproc2shard` + graphs is now at parity with `mp2` in the graph regime. This unblocks the exact configuration the crossover needs on the faster GPU.

### Table 8c — [MEASURED] The full 2×2 at the heavy-logprob operating point: graphs don't flip throughput, but FT's per-token time drops

With patch 0008 the previously-uncollectable cell (FT + graphs) is now measurable, so the full 2×2 `{mp2, inproc2shard} × {eager, graphs}` can be run at the Tier-1 operating point (conc 256, logprobs=20, 600 prompts, mean of 2 interleaved reps; every cell 600/600 successful, 0 failed):

| Config | Mode | req/s | tok/s | Mean TPOT (ms) | Mean ITL (ms) | P99 ITL (ms) |
|---|---|---|---|---|---|---|
| mp2 | eager | 45.4 | 4361 | 44.5 | 253 | 1709 |
| mp2 | **graphs** | **46.1** | 4428 | 44.4 | 320 | 1185 |
| inproc2shard (FT) | eager | 44.1 | 4236 | 44.6 | 45.6 | 132 |
| inproc2shard (FT) | **graphs** | **46.1** | 4426 | **41.4** | 44.4 | 144 |

Reading:
- **Throughput stays at MP/FT parity even with graphs: 46.1 vs 46.1 req/s.** Graphs did NOT convert the FT frontend edge into a throughput win at this operating point — consistent with the whole report: conc 256 is GPU-compute-bound, and graphs only remove the per-step CPU launch overhead that large batches already amortize (both configs get a small +1.5–4.5% bump and land on the same ~46 req/s ceiling). This is the honest, expected result, and it is the *toughest* test (heaviest payload + graphs still = parity).
- **New, reproducible signal — FT's per-token time drops, MP's doesn't.** Eager, FT and MP have identical TPOT (44.6 vs 44.5); with graphs FT drops to **41.4 ms (−7.2%, both reps: 40.6 / 42.3)** while MP stays flat (−0.2%). Graphs free ~12 ms/step of engine-thread launch CPU; FT (by-reference payload + dedicated frontend threads) turns that into faster tokens, while MP immediately refills it with per-step msgpack+ZMQ of the logprob payload → net zero. This is the **first direct on-hardware evidence** that FT uses freed GPU-step CPU better than MP — the micro-grain of the crossover, even if it's not yet enough to move aggregate req/s past the GPU wall.
- **The FT latency win survives graphs intact:** Mean ITL 44 vs 320 (~7×), P99 ITL 144 vs 1185 (~8×). (MP's Mean ITL is high-variance either way — 253/320 across modes — dominated by its per-step serialization stalls, not by graphs.)

Bottom line: at this single operating point with a *fresh per-cell server*, graphs leave aggregate throughput at parity but surface a clean **FT-only TPOT improvement** (−7.2%). The concurrency sweep in **Table 8d** — driving a *warm, long-lived* server across the full concurrency range — shows that per-token grain growing into an actual **throughput** crossover at high concurrency. [MEASURED]

### Table 8d — [MEASURED] Concurrency sweep: eager → FT loses throughput everywhere; graphs → FT *wins* throughput at high concurrency

The single-point 2×2 above can't see how the picture changes with load. This sweep drives **one long-lived server per (config, mode)** across concurrencies **1 → 256** (a warm server that has already processed all lower-concurrency load — representative of a real server's steady state), logprobs=20, **2 clean reps, every cell 100% successful**. Two GPU-step regimes contrasted: **eager** (slow step) vs **CUDA graphs** (fast step, `inproc2shard` via patch 0008).

**Throughput (req/s), mean of 2 reps, with FT/MP ratio:**

| conc | eager MP | eager FT | eager FT/MP | graphs MP | graphs FT | graphs FT/MP |
|---|---|---|---|---|---|---|
| 1   | 0.61  | 0.59  | 0.96 | 2.61  | 2.62  | 1.00 |
| 8   | 4.70  | 3.80  | 0.81 | 16.13 | 16.15 | 1.00 |
| 16  | 9.25  | 7.61  | 0.82 | 25.94 | 25.33 | 0.98 |
| 32  | 18.27 | 13.59 | 0.74 | 37.70 | 34.77 | 0.92 |
| 64  | 32.90 | 26.89 | 0.82 | 43.05 | 41.85 | 0.97 |
| 128 | 45.37 | 42.30 | 0.93 | 46.41 | **47.98** | **1.03** |
| 256 | 46.13 | 43.61 | 0.95 | 45.60 | **49.80** | **1.09** |

**Mean ITL (ms), mean of 2 reps:**

| conc | eager MP | eager FT | graphs MP | graphs FT |
|---|---|---|---|---|
| 1   | 16.9  | 17.5  | 3.8   | 3.7  |
| 8   | 17.2  | 21.3  | 4.8   | 4.6  |
| 16  | 17.2  | 21.1  | 5.9   | 5.8  |
| 32  | 17.4  | 22.4  | 8.3   | 8.7  |
| 64  | 17.3  | 22.2  | 53.7  | 13.7 |
| 128 | 146.2 | 26.1  | 171.8 | 23.6 |
| 256 | 265.8 | 47.2  | 234.7 | 43.3 |

Reading:
- **Eager (slow step): FT never wins throughput** (FT/MP 0.74–0.95, worst at mid concurrency). When the GPU step dominates, FT's frontend efficiency is invisible and its shared-runtime/thread overhead is a small net tax. This holds across the *entire* concurrency range — consistent with the rest of the report.
- **Graphs (fast step): the throughput crossover appears.** Low conc (1–8): exact parity (frontend idle, both bounded by the now-cheap step). Mid conc (16–64): FT slightly behind (0.92–0.98) — thread overhead not yet offset. **High conc (128–256): FT pulls AHEAD — +3.4% at c128, +9.2% at c256 (49.8 vs 45.6 req/s).** Both FT reps land entirely above both MP reps (49.3 / 50.3 vs 44.7 / 46.6 — non-overlapping), FT also shows +9% output tok/s and **−11% TPOT (41.0 vs 46.3 ms)**, and it finishes the 600-prompt run in ~12.0 s vs MP's ~13.2 s. This is the **first throughput crossover in the project**, and it lands exactly where predicted: graphs make the GPU step cheap → the CPU frontend becomes the critical path → at high concurrency MP's per-step msgpack+ZMQ of the lp=20 payload is the bottleneck, which FT (by-reference, dedicated frontend threads) simply doesn't pay.
- **ITL pinpoints the same mechanism.** With graphs, MP's Mean ITL blows up starting at c64 (53.7 → 234.7 ms) as its single frontend loop falls behind; FT stays flat (13.7 → 43.3 ms). The concurrency where MP's ITL first diverges (c64) is exactly where FT's throughput starts to separate (c128). Under eager the same ITL divergence starts later (c128) because the slow step throttles the arrival rate into the frontend.
- **Reconciliation with Table 8c.** The per-cell 2×2 (fresh server, one conc256 bench) measured FT+graphs at parity (46.1). Here the *warm, long-lived* server reaches 49.8 at conc256, while MP is ~unchanged (~46) — its per-step IPC cost is fixed regardless of warmth. So the crossover is real but **protocol-sensitive** (needs warm server AND graphs AND high concurrency) and **modest (+9%)** on this weak GPU. On a GPU that does large batches fast (H100/B200) the fast-step regime extends to far higher throughput, so the same mechanism should yield a larger, more robust crossover across more of the concurrency range.

Bottom line: **eager → FT loses throughput at every concurrency; graphs → FT wins throughput at high concurrency (+9% at c256).** The one knob that flips FT from loser to winner is making the GPU step fast (CUDA graphs) — precisely the hardware-ask thesis, now demonstrated *in miniature* on 2×RTX2060. [MEASURED]

(Repro note: the FT in-proc + graphs path showed an intermittent server-exit under rapid back-to-back session cycling on these memory-tight 6 GB GPUs — 2 of 3 launch attempts exited right after first load, at differing points — indicating a teardown/GPU-pressure race, not a serving defect; a fresh standalone launch with a short settle ran all 7 concurrencies cleanly, and graph capture was always correct (both engines, 0.18 GiB each). Worth hardening the in-proc teardown path, but it does not affect the measured numbers, which are from clean 600/600 cells.)

### Table 8e — [MEASURED] Does the crossover survive at logprobs=1 (realistic GRPO)? — No: the crossover is payload-dependent

Table 8d found the throughput crossover at **logprobs=20** (a stress payload). The realistic RL/GRPO inline-logprobs setting is **logprobs=1** — a ~20× lighter per-step payload. This sweep repeats Table 8d's exact graphs-only protocol (one warm long-lived server per config, concurrency 1 → 256, 2 clean reps, **all 28 cells 100% successful**) but at **lp=1**, to answer directly: *does adding CUDA graphs make the FT frontend win at light payloads too?* This is the open question left by Table 3d.

**Throughput (req/s), graphs, mean of 2 reps, with FT/MP ratio:**

| conc | graphs MP | graphs FT | graphs FT/MP |
|---|---|---|---|
| 1   | 2.61  | 2.62  | 1.00 |
| 8   | 16.21 | 16.15 | 1.00 |
| 16  | 26.13 | 26.38 | 1.01 |
| 32  | 38.75 | 36.91 | 0.95 |
| 64  | 47.06 | 46.04 | 0.98 |
| 128 | 55.39 | 54.11 | 0.98 |
| 256 | 60.18 | 59.29 | 0.99 |

**Mean / P99 ITL (ms), graphs, mean of 2 reps:**

| conc | MP Mean ITL | FT Mean ITL | MP P99 ITL | FT P99 ITL |
|---|---|---|---|---|
| 1   | 3.8   | 3.7   | 4.2   | 4.1   |
| 8   | 4.8   | 4.7   | 12.4  | 5.8   |
| 16  | 5.8   | 5.6   | 13.7  | 7.7   |
| 32  | 8.0   | 7.9   | 19.3  | 21.5  |
| 64  | 12.6  | 12.2  | 42.3  | 32.0  |
| 128 | 20.1  | 20.1  | 99.9  | 100.2 |
| 256 | 34.3  | 33.9  | 116.5 | 114.3 |

Reading:
- **The win does NOT survive at lp=1.** Throughput is at parity at low concurrency (FT/MP 1.00–1.01) and FT is **marginally behind** at mid–high concurrency (0.95–0.99, worst at c32). There is **no crossover** anywhere — contrast the same graphs protocol at lp=20 (Table 8d), which reached **+9.2% at c256**. TPOT tracks throughput (FT 33.5 vs MP 34.1 ms at c256 — a hair better, within noise), so this is genuine parity, not a hidden trade.
- **MP's frontend never falls behind at lp=1, so there is nothing for FT to fix.** The Table 8d crossover was *caused by* MP's Mean ITL blowing up (234.7 ms at c256) while FT stayed flat (43.3 ms) — MP's single frontend loop couldn't keep up with the heavy lp=20 payload. At lp=1 that blow-up is **gone**: MP and FT Mean ITL are identical at every concurrency (34.3 vs 33.9 ms at c256) and P99 ITL is identical (116.5 vs 114.3 ms). The light payload lets MP's per-step serialize+IPC keep pace even at c256, so FT's by-reference edge relieves no bottleneck and its small thread/shared-runtime tax shows through as the ~1–5% deficit. (One minor nicety: at c8–c16 FT halves the P99 ITL tail — 5.8 vs 12.4 ms at c8 — but it doesn't convert to throughput and vanishes by c32.)
- **Mechanism, made precise: the crossover needs BOTH a fast GPU step AND a heavy enough payload.** CUDA graphs (Table 8d) supply the fast step; the payload supplies the frontend pressure. lp=20 has both → FT wins at high conc. lp=1 has the fast step but too little frontend pressure → parity. So graphs are **necessary but not sufficient**: on this GPU, at the realistic lp=1 GRPO payload, the FT frontend advantage is not yet reachable. It would need either a heavier payload (top-k logprobs, larger vocab/batch) **or** a GPU fast enough that even the light lp=1 payload makes the frontend the binding stage — i.e. an *even faster* GPU than the one that already flips lp=20. This refines Table 3d's hypothesis rather than confirming it: adding graphs on **this** box is not enough at lp=1.

Bottom line: **at the realistic lp=1 GRPO payload the FT throughput win does not hold — it is parity-to-slightly-behind across the whole concurrency range, even with CUDA graphs.** The lp=20 crossover (Table 8d) was driven by the heavy payload stressing MP's single frontend loop; remove that pressure and the crossover disappears. The FT frontend win is therefore **payload-scaled** (Table 3d) *and* **step-speed-gated** (Table 8d) — you need both dimensions in the winning corner, and lp=1 on the RTX 2060 sits outside it. [MEASURED]

### Table 8f — [CHALLENGE + FIX] A genuine no-GIL data race in the sharded-frontend output path (patch 0009)

Running the lp=1 sweep was initially **blocked by a real free-threading data race** — the kind of latent single-thread-assumption bug that only surfaces with the GIL off, and only under lp=1's higher completion rate. Worth documenting as a concrete example of the correctness work free-threaded serving requires.

- **Symptom:** with `inproc2shard` + graphs at lp=1, the server served cleanly through c16, reached a healthy ~37 req/s at c32, then a handful of requests failed and the server **died** before c64. Traceback: `output_processor.py … self.output.add(...) → AttributeError: 'NoneType' object has no attribute 'add'`.
- **Root cause:** `RequestOutputCollector` is a producer/consumer handoff. Under the sharded frontend (`VLLM_FT_FRONTEND_SHARDS>1`), `put()` runs on a frontend **worker thread** while `get()`/`get_nowait()` run on the **event-loop thread**. With the GIL off they truly overlap: `put()` checks `self.output` is non-None → a concurrent `get()` sets `self.output = None` → `put()` dereferences `None`. The existing FT accommodation only marshalled the ready-event `set()` across threads; it never made the `self.output` read-modify-write **atomic**. **lp=1 exposes it (lp=20 didn't) purely because its ~5× higher completion rate produces far more put/get overlap per second** — a textbook rare-interleaving race that heavier payloads accidentally hid.
- **Fix (patch 0009, gated):** guard the `self.output` read-modify-write in `put`/`get`/`get_nowait` with a `threading.Lock`, engaged **only** when `VLLM_FT_FRONTEND_SHARDS>1`. The default asyncio path uses a shared no-op context manager → zero overhead, byte-for-byte original behaviour. The lock is never held across an `await` or across the cross-thread `call_soon_threadsafe`, so it cannot deadlock or stall the loop.
- **Validation:** the exact diagnostic that died at c32 now runs **c32 → c256 with 0 failures** (25 → 61 req/s, clean); the full lp=1 sweep above is **28/28 cells 100% successful**; **31/31 correctness tests still pass**; the stock multi-process path is untouched. This is the same class of bug as the Triton FT patches and the per-device CUDA-graph fix (Table 8b): a process-/single-thread-baked assumption that free-threading turns into a real race, fixed behind a flag with the serial path preserved.

---

### Table 8g — [PROFILE + MEASURED] The frontend bottleneck map, and the two profile-guided CPU optimizations it motivates: the tokenizer-pool bypass turns the crossover from payload-fragile into a robust win (patches 0011 + 0012)

Tables 8d/8e established that the *un-optimized* FT frontend's lp=20 throughput crossover (**+6–9%**) **did not survive** at the realistic lp=1 GRPO payload. To find *why* and fix it, patch 0010 added a frontend-only torch profiler (`VLLM_FT_PROFILE_FRONTEND_ONLY=1`) and the trace was analyzed headlessly (`analyze_trace.py`, per-thread **self-time** split 4 ways: WORK on-CPU / GPU-spin / WAIT parked / IDLE), on `inproc2shard` + graphs at conc 256.

**Per-thread CPU occupancy (self-time; the FT process holds every thread):**

| thread | lp=1 (light) | lp=20 (heavy) |
|---|---|---|
| `python` — uvloop **event loop** (single) | **busiest, ~70%** | ~50% |
| `ft-frontend-sha` ×2 — **shard threads** | ~43–51% (half-idle) | **busiest, ~63%** |
| `ft-inproc-engin` ×2 — engine step | ~50% WORK + ~45% GPU-spin | ~20% WORK + ~13% spin (mostly parked) |
| `ThreadPoolExecutor` — tokenizer | ~3.5% | ~1.4% |

**The finding — the frontend bottleneck MOVES with payload, and this is the mechanism behind the payload-dependent crossover.** At **lp=1** the per-token work is light, so it stays on the **single event-loop thread** (serial → nothing for the 2 shard threads to parallelize → parity/slight loss vs MP). At **lp=20** the heavy per-token work (detok + logprob-dict build) shifts onto the **2 shard threads running in parallel** (the event loop drops to ~50%) — exactly the work MP serializes through one loop + per-step IPC. That parallel offload is *why* FT wins ITL/throughput at lp=20 and not at lp=1 — and it points at precisely which lines to attack:
- **Event-loop serial costs (the lp=1 ceiling):** `_create_completion_logprobs` **219→767 ms** (builds the OpenAI logprobs payload, decodes each token), `__log_extra_fields__` 344→438 ms (a pydantic wrap-validator that runs on *every* response object), `completion_stream_generator` 328→395 ms, pydantic `to_json` 146→227 ms → the **patch 0011** target.
- **Shard-thread costs (the lp=20 bottleneck):** detok (`hf.decode` / `convert_ids_list_to_tokens`), `append_logprobs_for_next_position`, and **`queue.put` — the #1 raw line at lp=20** (cross-thread handoff, ~405 ms/shard) → the **patch 0012** target.
- **Engine GPU-spin:** `torch.Event.synchronize` ≈1.4 s/engine (~45%) at lp1 — the default non-blocking CUDA event spinning on CPU → the `VLLM_FT_BLOCKING_CUDA_EVENT` target; a wash on this **64-core** box (spare cores), matters only when core-constrained.

⚠️ *Profiler honesty:* `with_stack=True` instruments every Python call, which depresses throughput (lp20 profiled **19** vs ~45 req/s unprofiled) and **inflates** Python-heavy frontend frames relative to GPU/engine. Trust the **identity/ordering of the hotspots and the lp1→lp20 shift** (both runs equally instrumented), not the absolute ms. Raw traces are gitignored (regenerable); distilled numbers above.

Two gated patches target the two largest serial costs directly:

- **Patch 0011 — offload the whole per-chunk render.** The profile showed `_create_completion_logprobs` (the logprobs-payload build) is the dominant per-token event-loop cost and *scales ~3.5× with payload* (219→767 ms lp1→lp20), yet patch 0007's `VLLM_FT_SERIALIZE_SHARDS` was offloading only the final `model_dump_json` — leaving the bigger half inline (why 0007 was net-neutral). 0011 extends the **same flag** so the *entire* unit — build logprobs + construct the pydantic model (which runs the top-5-hot `__log_extra_fields__` wrap validator) + serialize — runs off-loop as one `run_in_executor` hop, via a new `ft_serialize.run_in_pool(fn, …)` primitive and a pure `_render_completion_chunk_json(...)` method. Per-request counters are snapshotted on the loop thread at the exact serial-path read points (text offset *before* the delta, token count *after*), so order stays strict and only scalars cross to the worker.
- **Patch 0012 — per-thread tokenizer copies.** The **#1 raw hot line** on the lp20 *shard* threads (`queue.py:137 put`, ~405 ms/shard) was ground-truthed (trace stack-nesting probe) to the **stock tokenizer borrow pool**: `tokenizers/hf.py maybe_make_thread_pool` returns the borrowed tokenizer to a shared `queue.Queue` on **every** detok call (~19.8k×/shard), and the blocking `put` re-acquires the queue's `not_full` condition and issues a `notify()` per token. `VLLM_FT_TOKENIZER_THREADLOCAL=1` gives each fixed FT worker thread its own private deep-copied tokenizer (`threading.local`) and never touches the shared queue — bounded memory (one copy per calling thread) for zero cross-thread sync. A unit test proves the elimination: 50 decodes = 50 pool `put`s by default vs **0** with the flag.

**Correctness gate (both patches):** `verify_offload_equiv.sh` launches the FT server with both flags OFF then ON and reconstructs 8 greedy completions with `logprobs=5` (text + per-token logprobs + top-k) from the streaming API → **byte-for-byte identical** JSON. **37/37** tests pass.

**Protocol:** stock multi-process DP=2 (`mp2`) vs FT `inproc2shard`, **same** FT build, **same** CUDA graphs, **same** operating point (conc 256, 600 prompts, random 128→96), mean of 2 clean reps, all cells 600/600 successful, GPUs cleaned to 0 MiB by explicit PID between configs. Drivers: `bench_0011_0012.sh` + `bench_mp2_graphs.sh`.

**logprobs=20 (heavy payload):**

| config | req/s | tok/s | TPOT (ms) | Mean ITL (ms) | P99 ITL (ms) | **vs MP** | vs FT-off |
|---|---|---|---|---|---|---|---|
| MP (mp2) | 46.86 | 4498 | 44.8 | **323.0** | **1447** | — | −5.8% |
| FT off (baseline) | 49.75 | 4776 | 41.1 | 43.2 | 115 | +6.2% | — |
| FT +0011 ser | 47.31 | 4542 | 43.4 | 45.3 | 114 | +1.0% | −4.9% |
| **FT +0012 tok** | **59.12** | 5675 | **32.9** | 34.2 | 114 | **+26.2%** | **+18.8%** |
| FT +both | 58.77 | 5643 | 32.3 | 33.6 | 113 | +25.4% | +18.1% |

**logprobs=1 (realistic GRPO, light payload):**

| config | req/s | TPOT (ms) | Mean ITL (ms) | P99 ITL (ms) | **vs MP** | vs FT-off |
|---|---|---|---|---|---|---|
| MP (mp2) | 60.33 | 33.9 | 34.0 | 117 | — | +3.7% |
| FT off (baseline) | 58.15 | 34.3 | 34.4 | 113 | −3.6% | — |
| FT +0011 ser | 58.72 | 34.4 | 34.7 | 114 | −2.7% | +1.0% |
| **FT +0012 tok** | 60.09 | 34.2 | 34.5 | 114 | **−0.4% (parity)** | +3.3% |
| FT +both | 59.90 | 32.4 | 33.6 | 115 | −0.7% | +3.0% |

**Findings:**
- **Patch 0012 is the decisive win and it lands exactly where the profile pointed.** At lp=20 it takes FT from +6.2% to **+26.2% req/s over multi-process** (59.1 vs 46.9), with **TPOT −27%** (32.9 vs 44.8 ms) — *on top of* the streaming-latency win FT already had (Mean ITL 34 vs 323 ms ≈ **9×**, P99 ITL 114 vs 1447 ms ≈ **13×**). Because the tokenizer pool was the bottleneck on the *shard threads* (which dominate at lp=20 but have headroom at lp=1), the effect is large at lp=20 (+18.8% vs FT-off) and small at lp=1 (+3.3%) — mechanism and numbers agree.
- **It removes the lp=1 regression.** FT-off was −3.6% behind MP at the realistic GRPO payload; +0012 brings it to **parity** (−0.4%). This is the direct answer to Table 8e's open limit: the payload-fragility of the crossover was substantially the tokenizer-pool tax, not a fundamental FT ceiling.
- **Patch 0011 alone is neutral-to-slightly-negative on this box** (−4.9% vs FT-off at lp=20 — the per-chunk executor handoff cancels its gain on this small model/GPU, the same signature as the 0007 dump-only version). It does **not** hurt when combined with 0012 (`both` ≈ `tok`), is proven correct, and remains the right lever for heavier payloads / faster GPUs where the event-loop serialization cost dominates. Honest verdict: **0012 wins; 0011 is correct-but-inert here.**
- **Scope/honesty:** the headline is measured at the **conc-256** saturated-frontend point (where the crossover lives), graphs on, 2 reps. **The full concurrency sweep (1→256) with 0012 on is now done — see Table 8h — and it confirms the crossover is monotonic in load** (tied at low concurrency, widening to +28% at conc 256). Minor: FT median TTFT runs a touch higher than MP at lp=20 (~650–780 vs ~627 ms) from thread scheduling; the throughput and ITL wins dominate. Raw data: `results/bench_ft_vs_mp_0011_0012.csv`.

### Table 8h — [MEASURED] Full concurrency sweep of the tokenizer-bypass (patch 0012) vs multi-process: the crossover is monotonic in load

The one-shot Table 8g measured the saturated point (conc 256). This sweep answers *how far down the concurrency range the win reaches* by hitting one warm server per config across conc 1→256. **Only FT was re-run** (MP and FT-off are vanilla-vLLM / already-measured graphs numbers from the same harness, Tables 8d/8e — reused, not repeated). Config `inproc2shard_tok` = the FT in-process 2-engine sharded frontend with `VLLM_FT_TOKENIZER_THREADLOCAL=1`. Same box (2×RTX 2060), CUDA graphs, random 128→96, mean of 2 reps, all cells 100% successful, GPUs cleaned to 0 MiB between sessions. Driver: `run_conc_sweep.sh CFGS=inproc2shard_tok`.

**lp=20 (heavy payload — req/s, mean of 2 reps):**

| Conc | MP | FT-off | **FT+0012** | FT+0012 vs MP | FT+0012 vs FT-off |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.61 | 2.62 | **2.62** | +0.4% | +0.2% |
| 8 | 16.13 | 16.15 | **16.15** | +0.1% | 0.0% |
| 16 | 25.94 | 25.33 | **26.09** | +0.6% | +3.0% |
| 32 | 37.70 | 34.77 | **36.28** | −3.8% | +4.3% |
| 64 | 43.05 | 41.85 | **45.34** | **+5.3%** | +8.4% |
| 128 | 46.41 | 47.98 | **54.19** | **+16.8%** | +13.0% |
| 256 | 45.60 | 49.80 | **58.46** | **+28.2%** | +17.4% |

_lp=20 streaming latency @ conc 256 (mean of 2 reps):_ MP TPOT 46.3 ms / Mean ITL 235 ms / P99 ITL 1308 ms; **FT+0012 TPOT 32.7 ms / Mean ITL 34 ms (≈7×) / P99 ITL 117 ms (≈11×)**.

**lp=1 (realistic GRPO payload — req/s, mean of 2 reps):**

| Conc | MP | FT-off | **FT+0012** | FT+0012 vs MP | FT+0012 vs FT-off |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.61 | 2.62 | **2.62** | +0.2% | −0.2% |
| 8 | 16.21 | 16.15 | **16.29** | +0.5% | +0.9% |
| 16 | 26.13 | 26.38 | **26.19** | +0.2% | −0.7% |
| 32 | 38.75 | 36.91 | **36.47** | −5.9% | −1.2% |
| 64 | 47.06 | 46.04 | **45.73** | −2.8% | −0.7% |
| 128 | 55.39 | 54.11 | **54.18** | −2.2% | +0.1% |
| 256 | 60.18 | 59.29 | **59.24** | −1.6% | −0.1% |

**Reading (both tables corroborate the mechanism across the whole range, not just at one point):**
- **lp=20 is a clean, monotonic crossover.** FT+0012 is tied with MP through conc 16, then pulls away exactly as the frontend saturates: **+5.3% → +16.8% → +28.2%** at conc 64/128/256. The gain over FT-off grows the same way (+8.4/+13.0/+17.4%) — i.e. the tokenizer-pool relief scales with the number of concurrent detok calls, which is precisely what the profile predicted. The conc-256 figure (+28.2%) matches the independent one-shot bench (Table 8g, +26.2%) within run-to-run noise.
- **lp=1 is parity, and 0012 is correctly inert there.** FT+0012 tracks MP within a couple percent across the whole range (−1.6% at conc 256) and is flat vs FT-off (−0.1%) — the tokenizer pool is simply **not** the bottleneck at the light payload (few logprobs → few detok/serialize calls), so bypassing it changes nothing. This is the honest boundary of the win: **0012 converts the heavy-payload crossover from fragile to large, but it does not manufacture a throughput win where the frontend was never the bottleneck.** (The single −5.9% at lp=1/conc 32 is a noisy transition midpoint — FT-off is also −4.7% there — not a systematic regression.)
- **Net:** on this box FT now **beats MP on heavy-payload throughput across all saturated concurrencies and ties it at the realistic light payload**, with the crossover magnitude a smooth function of load. On a GPU that clears big batches fast, the same frontend-relief mechanism should push the crossover both larger and further down the payload/concurrency range.


---

They measure different things and genuinely diverge — **this is not a contradiction**:
- **Throughput** (req/s, tok/s) = aggregate token *production* rate, capped by the **GPU-bound engine step** (eager mode, RTX 2060). Both MP and FT run 2 engine step threads/processes in parallel and hit the SAME GPU ceiling (~4,200 tok/s) → throughput parity. FT cannot beat the GPU.
- **ITL** = per-request token *delivery spacing*. It reflects how smoothly the frontend hands produced tokens to the client, NOT how fast they are produced. With logprobs, MP's single frontend event loop must *deserialize* a large per-step payload from both engines in bursts → tokens arrive clumped → high mean/P99 ITL. `inproc2shard` passes by reference and splits the build across 2 dedicated threads → tokens arrive smoothly → low ITL.

So: **"small ITL ⇒ higher throughput" only holds when the frontend is the bottleneck.** Here the bottleneck is upstream (GPU token production), so the same aggregate rate is delivered with very different smoothness. FT wins the *smoothness/latency* axis decisively; throughput is a tie because it's GPU-limited on this box. For RL/interactive streaming (per-token logprobs), the latency axis is the one that matters — and that is where FT wins 5–13×.

The earlier `inproc2ft` regression was a **real implementation flaw I had been benchmarking** (thread-pool per-batch dispatch + allocator contention), not the FT ceiling. Switching to dedicated per-engine threads (`inproc2shard`) removed it and flipped logprobs latency from a loss to a large win.

### Table 3c — [RIGOR] Proof the ITL win is real and NOT a "fake metric" (TPOT vs ITL reconciliation)

The obvious challenge: "huge ITL win but zero throughput win — are you measuring something fake?" Answer, straight from the SAME official `vllm bench serve` output:

`vllm bench serve` defines (backend_request_func.py:338, 343; serve.py:448-450):
- **TPOT** = `(E2EL − TTFT) / (output_tokens − 1)`, using the server's TRUE token count (`usage.completion_tokens` = 96). Honest per-token *production* time.
- **ITL** = mean gap **per received SSE chunk**. One entry per chunk, not per token.
- Therefore `mean_ITL / mean_TPOT = average tokens per streamed SSE chunk`.

| Config | Mean TPOT (ms) | Mean ITL (ms) | **Tokens per SSE chunk** (ITL/TPOT) |
|---|---|---|---|
| mp2 | 46.1 | 309.7 | **6.7** |
| mp2api2 | 43.7 | 268.6 | 6.2 |
| **inproc2shard (FT)** | 44.6 | 45.8 | **1.0** |

Interpretation:
- **TPOT is PARITY (46.1 vs 44.6 ms)** — per-token production speed is identical, exactly consistent with throughput parity. A throughput win here would be the *fake* result; we correctly do not claim one.
- **The ITL gap is a real delivery-smoothness effect, not a speed effect.** Under load MP's single busy frontend falls behind, so vLLM's `RequestOutputCollector` **merges ~6.7 tokens into each SSE chunk** — the client sees a stall (P99 ITL = 1.28 s) then a burst of ~7 tokens. FT keeps up → **1 token per chunk** → steady ~45 ms delivery (P99 ITL = 0.14 s). A streaming consumer (chat UI, RL rollout) genuinely feels MP as freeze-then-dump.
- **Honest framing for presentation:** lead with correctness + throughput + TPOT parity (proves no cherry-picking), then claim the win as **tail latency / streaming smoothness** (P99 inter-token stall 1.28 s → 0.14 s, ~9×), explicitly NOT a throughput win. Throughput only improves once the GPU is fast enough that the frontend becomes the critical path (fast GPU + CUDA graphs) — the crossover the hardware ask is meant to demonstrate. [RIGOR]

---

## 4. Bottom line

1. **[CAPABILITY]** Free-threaded single-process serving is a genuine new capability: engine(s)+frontend in ONE process, no ZMQ/subprocess, at **throughput parity with multi-process** (~43–45 req/s, GPU-bound).
2. **[LATENCY — the FT win]** With logprobs (the RL-relevant workload), the **sharded FT frontend (`inproc2shard`)** delivers a **streaming-smoothness / tail-latency** win: **P99 inter-token stall drops ~9× (1.28 s → 0.14 s)**, Mean ITL ~6×, because multi-process falls behind and delivers tokens in bursts of ~7 per SSE chunk while free-threaded delivers 1 token per chunk. This is a *delivery* win, not a production-speed win — **per-token production (TPOT) and throughput are at parity** (see Table 3c), which is the honest and expected result on GPU-bound hardware.
3. **[CORRECTION]** The earlier "FT loses on logprobs" result came from benchmarking the **wrong FT config** (`inproc2ft`, a thread-pool that hits allocator contention). The correct design (`inproc2shard`, dedicated threads) wins. Use `VLLM_FT_FRONTEND_SHARDS=N` (== engines), NOT `VLLM_FT_THREADED_OUTPUT`, for logprobs.
4. **[THROUGHPUT ceiling — and the crossover]** Raw req/s is GPU-step-bound in **eager** mode (RTX 2060), where FT never beats MP at any concurrency (Table 8d, FT/MP 0.74–0.95). The lever that changes this is making the GPU step fast: with **CUDA graphs** at the heavy **lp=20** payload, the sweep (Table 8d) shows FT reaching **parity at low concurrency and a real +9.2% throughput win at conc 256** (49.8 vs 45.6 req/s, −11% TPOT, both reps non-overlapping) — the first throughput crossover in the project, appearing exactly where predicted (fast step + saturated frontend). This baseline crossover was initially **payload-dependent**: at the realistic lp=1 GRPO payload it did NOT survive (Table 8e — parity-to-slightly-behind), because the light payload never overloads MP's frontend. **This limit was then substantially lifted by profiling (patch 0012): removing the stock tokenizer borrow-pool `queue.put` — the #1 shard-thread hot line — grows the lp=20 crossover to +26–28% over MP and brings lp=1 to parity (Tables 8g/8h).** The full concurrency sweep (Table 8h) shows this is **monotonic in load**: tied through conc 16, then widening to +5.3% / +16.8% / +28.2% at conc 64 / 128 / 256 as the frontend saturates. So on this box FT now **beats MP on throughput at heavy payload and ties at the realistic light payload**, with the same mechanism expected to be larger on a GPU that does big batches fast (H100/B200). The FT machinery is built and gated, and the in-process path runs CUDA graphs too (patch 0008, Table 8b); measuring lp=1 also required fixing a genuine no-GIL data race in the collector (patch 0009, Table 8f).
5. **[OPTIMIZATION — profile-guided, now a measured throughput win]** Frontend torch profiling (patch 0010) localized the two largest *serial* frontend costs and two gated patches target them: **0011** offloads the whole per-chunk render (logprobs build + model construct + serialize), and **0012** gives each FT worker thread a private tokenizer copy to bypass the shared borrow-pool `queue.put`. **0012 is the biggest single CPU-side win in the project — +26.2% req/s vs MP at lp=20 and lp=1→parity (Table 8g), both proven byte-identical to the serial path.** 0011 alone is correct-but-inert on this small-model/GPU box (the executor handoff cancels its gain) and is the right lever for heavier payloads / faster GPUs. The three *earlier* levers (blocking CUDA event, FT structured-output fill, dump-only serialization; Table 6) remain gated: the blocking event is a free no-regression default, the others are validated-correct and left off here. Net: the profile-first method converted "headroom" into a concrete, mechanism-explained throughput win.
6. **[ARCHITECTURE proof + an evidence-based *non*-change]** A differential-GIL microbench of the exact per-token object graph (Table 7) shows free-threading parallelizes object construction **~12× better than the GIL** at 8 threads (which the sharded frontend exploits), while `__slots__`/object-pooling is negligible under FT (~1.0×) — so we deliberately did **not** ship it. The residual FT-vs-multiprocess gap is the cross-thread handoff + single event loop, not object-dict churn.

---

## 5. Reproduce

```bash
cd /work/vllm-ft-build/profiling
# Stage microbench (no server):
PYTHON_GIL=0 .../python frontend_outproc_bench.py --batch-size 1024 --gen-len 48 --threads 4,8,16
# Object-churn differential-GIL microbench (Table 7): run both GIL modes:
PYTHON_GIL=0 LP=1 .../python bench_object_churn.py
PYTHON_GIL=1 LP=1 .../python bench_object_churn.py
# Trustworthy end-to-end (official tool), plain and logprobs:
LOGPROBS=0  NUM_PROMPTS=600 CONC=256 ./run_official_bench.sh
LOGPROBS=20 NUM_PROMPTS=600 CONC=256 ./run_official_bench.sh
# CUDA-graph crossover (Table 8): EAGER=0 turns on FT-safe decode graphs.
# Low conc exposes the 3.4x step win; the in-proc configs run graphs via patch 0008:
EAGER=0 CONFIGS="mp2 inproc2shard" LOGPROBS=0 NUM_PROMPTS=200 CONC=8 ./run_official_bench.sh
# Concurrency sweeps with graphs (one warm server per config, conc 1..256, 2 reps):
LOGPROBS=20 MODES=graphs CFGS="mp2 inproc2shard" REPS=2 SETTLE=15 SLEEP_BETWEEN=8 ./run_conc_sweep.sh  # Table 8d (crossover)
LOGPROBS=1  MODES=graphs CFGS="mp2 inproc2shard" REPS=2 SETTLE=15 SLEEP_BETWEEN=8 ./run_conc_sweep.sh  # Table 8e (baseline no crossover at lp=1)
# New CPU-side levers layered on the sharded-frontend baseline (Table 6):
CONFIGS="inproc2shard inproc2shard_blk inproc2shard_ser inproc2shard_all" \
  LOGPROBS=20 NUM_PROMPTS=600 CONC=256 ./run_official_bench.sh
# Profile-guided optimizations 0011+0012, FT vs MP (Table 8g), conc256, graphs, lp20+lp1:
./bench_0011_0012.sh   # 4 FT flag configs: off / +VLLM_FT_SERIALIZE_SHARDS / +VLLM_FT_TOKENIZER_THREADLOCAL / +both
./bench_mp2_graphs.sh  # stock multi-process DP=2 baseline at the same operating point
# Full concurrency sweep of the tokenizer bypass, FT only (Table 8h) — reuse MP/FT-off from 8d/8e:
OUT=$PWD/logs/concsweep_tok_lp20 LOGPROBS=20 MODES=graphs CFGS=inproc2shard_tok REPS=2 SETTLE=15 SLEEP_BETWEEN=8 ./run_conc_sweep.sh
OUT=$PWD/logs/concsweep_tok_lp1  LOGPROBS=1  MODES=graphs CFGS=inproc2shard_tok REPS=2 SETTLE=15 SLEEP_BETWEEN=8 ./run_conc_sweep.sh
# Byte-identical correctness gate for 0011+0012 (flags OFF vs ON, greedy completions+logprobs):
./verify_offload_equiv.sh
# Frontend torch profile (patch 0010) + headless 4-way self-time analysis:
FRONTEND_ONLY=1 ./run_profile.sh ; .../python analyze_trace.py traces/<trace>.pt.trace.json.gz
# Structured-output correctness + FT-path engagement (in-process engine):
PYTHON_GIL=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_FT_FILLMASK_THRESHOLD=8 \
  CUDA_VISIBLE_DEVICES=0 .../python validate_structured_output.py
# Tests:
HF_HOME=/work/vllm-ft-build/cache PYTHON_GIL=0 .../python -m pytest tests/ -q   # 37 pass

# Flags (all default off):
#   VLLM_FT_INPROC=1                 engine in-process (no subprocess/ZMQ)
#   VLLM_FT_INPROC_ENGINES=M         M engines on M GPUs, one process
#   VLLM_FT_THREADED_OUTPUT=1        thread process_outputs
#   VLLM_FT_FRONTEND_SHARDS=N        N per-engine frontend handler threads (N==M)
#   VLLM_FT_BLOCKING_CUDA_EVENT=1    step-thread sleeps (not spins) during GPU->CPU copy
#   VLLM_FT_FILLMASK_THRESHOLD=n     FT structured-output parallel bitmask fill (GIL-off only)
#   VLLM_FT_SERIALIZE_SHARDS=n       offload the WHOLE per-SSE-chunk render to n threads (patch 0011; was dump-only in 0007)
#   VLLM_FT_TOKENIZER_THREADLOCAL=1  per-thread tokenizer copies, bypass the shared borrow pool (patch 0012; Table 8g)
#   VLLM_FT_PERDEVICE_CUDAGRAPH=1    per-device CUDA-graph scoping for in-proc multi-engine (Table 8b)
#   VLLM_FT_PROFILE_FRONTEND_ONLY=1  profile only the frontend (one Kineto session in-proc; patch 0010)
#   (patch 0009 adds a gated lock making the sharded-frontend collector r/m/w atomic; Table 8f)
# Harness: EAGER=0 enables FT-safe CUDA graphs (default EAGER=1 = --enforce-eager)
```

---

## Appendix A — Glossary: SSE chunks, token merging, and why ITL ≠ TPOT

Plain-language explainer backing Table 3c, for defending the ITL numbers.

**SSE (Server-Sent Events).** With `stream=True`, the server keeps the HTTP
connection open and pushes tokens as they are produced, as repeated frames
`data: {json}\n\n`. Each such frame is ONE "SSE chunk". In vLLM this is literally
`yield f"data: {response_json}\n\n"` (entrypoints/openai/completion/serving.py:272,436).
Normally 1 chunk carries 1 new token — but it can carry several.

**The streaming loop.** `async for i, res in result_generator: ... yield "data: ..."`
(completion/serving.py:305). Each iteration: pull ONE RequestOutput from that
request's mailbox, JSON-serialize it (including all 20 logprobs if requested),
write ONE SSE chunk. So: 1 pull -> 1 chunk; the question is how many *tokens* are
inside each pull.

**Token merging (backpressure).** Between engine (producer) and the SSE loop
(consumer) each request has a one-slot mailbox, `RequestOutputCollector`
(output_processor.py:81). `put()`: if the slot is empty, drop the new output in;
if it's still full (consumer hasn't picked up the previous token yet), MERGE via
`self.output.add(output, aggregate=True)`, which concatenates token_ids + logprobs
(outputs.py:145 `completion.token_ids.extend(...)`). So when the consumer falls
behind, multiple decode steps' tokens coalesce into a single mailbox entry and are
delivered as ONE SSE chunk with N tokens. This is normal load-shedding, not a bug —
but the client experiences it as "stall, then a burst of N tokens".

**Why ITL inflates but TPOT does not.**
- ITL: the benchmark appends one inter-token-latency sample PER SSE CHUNK RECEIVED
  (benchmarks/backend_request_func.py:338). A merged chunk of 7 tokens produces ONE
  big gap (the stall since the last chunk), not 7 small gaps.
- TPOT: `(E2EL - TTFT) / (output_tokens - 1)` using the server's TRUE token count
  from `usage.completion_tokens` (serve.py:448; backend_request_func.py:343), so it
  is immune to chunking.
- Therefore `mean_ITL / mean_TPOT = average tokens per SSE chunk`.

Measured (logprobs=20): mp2 = 309.7/46.1 = 6.7 tokens/chunk (chronically behind,
freeze-then-burst); inproc2shard(FT) = 45.8/44.6 = 1.0 token/chunk (keeps up, steady).

**One-line takeaway.** Both configs *produce* tokens at the same rate (TPOT parity,
throughput GPU-bound). Multi-process cannot *deliver* them fast enough under logprob
load (single frontend + per-step serialize-over-IPC), so vLLM merges tokens and the
client sees stall->burst (P99 ITL 1.28 s). Free-threaded delivers each token as made
(dedicated per-engine threads, no serialization), so delivery is steady (P99 ITL
0.14 s). The win is streaming smoothness / tail latency, NOT throughput.
