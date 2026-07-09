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
| 3 | Does in-process improve **inter-token latency** for heavy payloads (logprobs)? | **YES, decisively** (sharded frontend: Mean ITL ~6× / P99 ITL ~7–13× better than multi-process) |
| 4 | Does it beat multi-process on raw **throughput** on THIS hardware? | **NO — parity** (~43–45 req/s both; GPU-step-bound, FT can't beat the GPU) |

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

**28 tests pass.** Default (no-flag) multi-process path unchanged. vLLM footprint: `async_llm.py` +96, `output_processor.py` +283, plus 2 new files.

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

## 3. Why lower ITL did NOT mean higher throughput (answering the key doubt)

They measure different things and genuinely diverge — **this is not a contradiction**:
- **Throughput** (req/s, tok/s) = aggregate token *production* rate, capped by the **GPU-bound engine step** (eager mode, RTX 2060). Both MP and FT run 2 engine step threads/processes in parallel and hit the SAME GPU ceiling (~4,200 tok/s) → throughput parity. FT cannot beat the GPU.
- **ITL** = per-request token *delivery spacing*. It reflects how smoothly the frontend hands produced tokens to the client, NOT how fast they are produced. With logprobs, MP's single frontend event loop must *deserialize* a large per-step payload from both engines in bursts → tokens arrive clumped → high mean/P99 ITL. `inproc2shard` passes by reference and splits the build across 2 dedicated threads → tokens arrive smoothly → low ITL.

So: **"small ITL ⇒ higher throughput" only holds when the frontend is the bottleneck.** Here the bottleneck is upstream (GPU token production), so the same aggregate rate is delivered with very different smoothness. FT wins the *smoothness/latency* axis decisively; throughput is a tie because it's GPU-limited on this box. For RL/interactive streaming (per-token logprobs), the latency axis is the one that matters — and that is where FT wins 5–13×.

The earlier `inproc2ft` regression was a **real implementation flaw I had been benchmarking** (thread-pool per-batch dispatch + allocator contention), not the FT ceiling. Switching to dedicated per-engine threads (`inproc2shard`) removed it and flipped logprobs latency from a loss to a large win.

---

## 4. Bottom line

1. **[CAPABILITY]** Free-threaded single-process serving is a genuine new capability: engine(s)+frontend in ONE process, no ZMQ/subprocess, at **throughput parity with multi-process** (~43–45 req/s, GPU-bound).
2. **[LATENCY — the FT win]** With logprobs (the RL-relevant workload), the **sharded FT frontend (`inproc2shard`)** delivers **Mean ITL ~5.5–6× lower, P99 ITL ~7–13× lower, Median ITL ~2.4× lower** than multi-process, reproducibly across two runs — by eliminating per-step payload serialization AND splitting detok/logprob-build across dedicated per-engine threads off the event loop.
3. **[CORRECTION]** The earlier "FT loses on logprobs" result came from benchmarking the **wrong FT config** (`inproc2ft`, a thread-pool that hits allocator contention). The correct design (`inproc2shard`, dedicated threads) wins. Use `VLLM_FT_FRONTEND_SHARDS=N` (== engines), NOT `VLLM_FT_THREADED_OUTPUT`, for logprobs.
4. **[THROUGHPUT ceiling]** Raw req/s is GPU-step-bound here (eager mode, RTX 2060) → parity is the ceiling; FT can't beat the GPU. CUDA graphs / `torch.compile` / more engines-per-GPU would raise it, and only then does threaded/sharded frontend also become a throughput lever. The machinery is built and gated, ready to translate.

---

## 5. Reproduce

```bash
cd /work/vllm-ft-build/profiling
# Stage microbench (no server):
PYTHON_GIL=0 .../python frontend_outproc_bench.py --batch-size 1024 --gen-len 48 --threads 4,8,16
# Trustworthy end-to-end (official tool), plain and logprobs:
LOGPROBS=0  NUM_PROMPTS=600 CONC=256 ./run_official_bench.sh
LOGPROBS=20 NUM_PROMPTS=600 CONC=256 ./run_official_bench.sh
# Tests:
HF_HOME=/work/vllm-ft-build/cache PYTHON_GIL=0 .../python -m pytest tests/ -q

# Flags (all default off):
#   VLLM_FT_INPROC=1                 engine in-process (no subprocess/ZMQ)
#   VLLM_FT_INPROC_ENGINES=M         M engines on M GPUs, one process
#   VLLM_FT_THREADED_OUTPUT=1        thread process_outputs
#   VLLM_FT_FRONTEND_SHARDS=N        N per-engine frontend handler threads (N==M)
```
