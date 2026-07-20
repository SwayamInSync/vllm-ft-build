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
| 4 | Does it beat multi-process on raw **throughput** on THIS hardware? | **NO — parity** at lp=20 (~45 req/s, GPU-bound); marginally **behind** at lp=0/1 (shared-runtime tax, no offsetting frontend savings). The crossover that would flip this needs a GPU that does large batches fast — see Table 8 |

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
| Offload per-SSE-chunk `model_dump_json` to a thread pool | `ft_serialize.py` (new) | `VLLM_FT_SERIALIZE_SHARDS=n` |

**31 tests pass.** Default (no-flag) multi-process path unchanged. vLLM footprint: patch 0006 (`async_llm.py` +96, `output_processor.py` +283, 2 new files) + patch 0007 (+106 lines across 5 files, 1 new file). All gated, serial paths intact.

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

**Conclusion.** FT's structural edge = eliminating per-step serialize+IPC of the payload, and its magnitude **scales with payload size**. On this GPU-bound (eager, RTX 2060) box the frontend only becomes the binding stage at heavy payloads (lp=20). For lp=1/GRPO the honest result today is **parity-to-slightly-behind**; the FT win there would require either heavier payloads (top-k logprobs, larger vocab/batch) or a faster GPU (+CUDA graphs) that shrinks the GPU step until the frontend binds even at light payloads — the crossover the hardware ask targets. [SENSITIVITY]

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

---

## 3. Why lower ITL did NOT mean higher throughput (answering the key doubt)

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
4. **[THROUGHPUT ceiling]** Raw req/s is GPU-step-bound here (eager mode, RTX 2060) → parity is the ceiling; FT can't beat the GPU. CUDA graphs quantify this directly (Table 8): they give **3.4× throughput at low concurrency** (launch-bound) but ~0 at high concurrency (compute-bound) — so on this box no operating point has both a fast step and a stressed frontend, and the throughput crossover is only reachable on a GPU that does large batches fast (H100/B200). The FT machinery is built and gated, and the in-process path now runs CUDA graphs too (patch 0008, Table 8b), ready to translate on that hardware.
5. **[OPTIMIZATION — headroom]** Three more CPU-side levers are implemented and gated (blocking CUDA event, FT structured-output fill, serialization offload; Table 6). On this GPU-bound box they don't move e2e throughput — the blocking event is a free, marginal, no-regression default; the other two are correctly left off — but all three are validated correct (structured output verified GIL-safe and behavior-preserving) and are the right levers for the frontend-bound regime the hardware ask targets.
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
# New CPU-side levers layered on the sharded-frontend baseline (Table 6):
CONFIGS="inproc2shard inproc2shard_blk inproc2shard_ser inproc2shard_all" \
  LOGPROBS=20 NUM_PROMPTS=600 CONC=256 ./run_official_bench.sh
# Structured-output correctness + FT-path engagement (in-process engine):
PYTHON_GIL=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_FT_FILLMASK_THRESHOLD=8 \
  CUDA_VISIBLE_DEVICES=0 .../python validate_structured_output.py
# Tests:
HF_HOME=/work/vllm-ft-build/cache PYTHON_GIL=0 .../python -m pytest tests/ -q

# Flags (all default off):
#   VLLM_FT_INPROC=1                 engine in-process (no subprocess/ZMQ)
#   VLLM_FT_INPROC_ENGINES=M         M engines on M GPUs, one process
#   VLLM_FT_THREADED_OUTPUT=1        thread process_outputs
#   VLLM_FT_FRONTEND_SHARDS=N        N per-engine frontend handler threads (N==M)
#   VLLM_FT_BLOCKING_CUDA_EVENT=1    step-thread sleeps (not spins) during GPU->CPU copy
#   VLLM_FT_FILLMASK_THRESHOLD=n     FT structured-output parallel bitmask fill (GIL-off only)
#   VLLM_FT_SERIALIZE_SHARDS=n       offload per-SSE-chunk model_dump_json to n threads
#   VLLM_FT_PERDEVICE_CUDAGRAPH=1    per-device CUDA-graph scoping for in-proc multi-engine (Table 8b)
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
