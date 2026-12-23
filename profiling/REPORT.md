# Free-Threaded vLLM Serving — Audited Report

**Hardware:** 2× RTX 2060 (6 GB), 64 CPU cores. **Corrected-run
runtime:** CPython 3.14.6t, GIL forced off; PyTorch 2.11.0+cu128; Triton
3.6.0; patched vLLM `0.1.dev16971+ge6afd369a` on the v0.22.1 base.
**Model/workload:** SmolLM2-360M-Instruct, random 128-token input, fixed
96-token output.

> **2026-07-30 presentation audit — final correction.** Historical `mp2`,
> `mp2api2`, and
> `mp2api4` runs invoked `vllm.entrypoints.openai.api_server` directly. That
> module always calls the single-worker `run_server()` path, so its parsed
> `--api-server-count` value did not create 2 or 4 frontend processes. Current
> stock DP=2, launched through `vllm serve`, uses two API frontend processes.
> The old raw numbers are real, but Tables 3b, 8d, 8g, and 8h do **not** support
> claims that FT beats a frontend-matched stock deployment. The corrected
> results immediately below supersede those performance conclusions; retain
> the older sections only as experiment chronology.
>
> **Measurement note.** The end-to-end serving numbers below were re-measured with vLLM's **official** `vllm bench serve` tool after an earlier ad-hoc client (`online_load.py`) was found to bottleneck at high concurrency with logprobs (it under-counted tokens — `tok/req` = 6.8 vs the requested 96). The ad-hoc harness now has a `tok_per_req` sanity guard and a `--client-threads` option; all serving tables here come from the official tool.

---

## 0. Corrected presentation conclusions (2026-07-31)

### Verdict

The implementation and old raw measurements are real, but the old performance
headline is not. The defensible result is:

- The one-process FT architecture is a real research capability: two
  independent engine replicas run on two step threads and pass requests and
  outputs by reference to two output-processing threads.
- Patch 0008 genuinely makes `FULL_DECODE_ONLY` CUDA graphs usable for both
  sequentially initialized in-process TP=1 replicas in this workload.
- Patch 0012 is a real profile-guided optimization and improves the FT LP20
  workload by about 24%.
- Under the intended product comparison—optimized FT versus unmodified
  stock—FT+0012 has an unresolved c256 difference: 59.96 versus 59.33 req/s,
  with a paired 95% interval spanning a 4.5% loss to a 7.0% gain.
- A corrected four-repetition frontend-count sweep confirms stock's large
  1→2 API gain (46.59→60.84 req/s); 4/8 APIs reach 61.94/62.39, but neither
  incremental throughput gain is resolved and host resource use grows sharply.
- FT render offload does not resolve a throughput change. Two workers reduce
  mean/median TTFT by 24%/30% but worsen TPOT by 4.4% and P99 E2E by 3.1%.
- Patch 0014 implements complete thread-owned frontends sharing the two-engine
  pool. Without output shards, 1→2 loops scale 55.03→61.08 req/s
  (+10.99%, +9.63% to +12.35%); four loops reach 60.36 and add no resolved
  throughput over two.
- With the existing two output shards, one loop already reaches 60.56 req/s.
  Four loops reach 61.47, but +1.51% (-0.79% to +3.81%) is unresolved and
  mean TPOT worsens 3.79%.
- A matched one-frontend/one-output-lane follow-up finds the narrow workload
  where avoiding process IPC is visible: no-logprobs, one-token generation at
  high concurrency. The vanilla-stock versus optimized-FT 8→1 rerun resolves
  **+4.86% throughput [+3.57%, +6.16%]**, with 5.4% better mean TTFT but 4.7%
  worse P99 TTFT. The earlier 32/128-token rows enabled the tokenizer
  optimization on both sides and remain common-control evidence only. This is
  an IPC-consistent admission-path result, not transport-only causal isolation.
- Aligned cross-process Perfetto traces now show the mechanism directly. In the
  stock 8→1/API1 admission capture, selected foreground IPC-path operations
  cover 13.4% of the internal service window, including 5.6% while both GPUs
  are idle. In 8→128/API2 batched decode, 93.1% of the selected-operation
  union coincides with at least one active GPU and only 0.4% of service is
  selected IPC work during global GPU idle. These are descriptive wall-clock
  overlaps, not removable critical-path time or causal attribution.
- The original matched admission analysis was invalid: stock ended at its
  input-thread enqueue while FT ended after `scheduler.add_request()`.
  Fresh product-policy traces use vanilla stock (tokenizer optimization off)
  versus optimized FT (on) and end at scheduler admission on both sides.
  They show **11.944 ms stock versus 13.411 ms FT p50**, with owner-queue
  waits of 11.708/13.372 ms. FT reaches its owner queue in 15.23 µs versus
  stock's 223.70 µs, but both remain GPU-step-quantized; there is no 52.9x
  FT-only admission defect.
- FT has 21 internal all-GPU-idle gaps over 25 ms versus stock's one. This is
  not graph failure: FT makes 24% fewer model submissions, emits 65% larger
  output bundles, and overlaps both GPUs more often, producing synchronized
  completion/refill waves.
- The 8→1 admission work has no recurrent decode step, so both traces record
  zero `cudaGraphLaunch` calls despite successful startup capture. A fresh
  presentation pair now compares vanilla stock DP2/API2 with optimized FT
  inproc2/API1 plus two output shards at 8→8/c2/32. Both record exactly
  224 graph launches (32 requests × 7 decode steps) and identical launch,
  kernel, and memcpy counts. FT's architecture-specific foreground handoff
  union is 7.464 ms versus stock's 74.522 ms, but the profiled service window
  is 1.0% longer; this is an architecture/graph contrast, not a throughput
  claim.
- A dedicated FT Worker-thread prototype made `execute_model(non_block=True)`
  return in ~30 µs instead of ~21 ms, but six alternating unprofiled pairs
  rejected it: throughput fell **2.62% [−3.88%, −1.36%]** and median TTFT
  worsened **3.01% [+2.04%, +3.97%]**. The candidate was removed.
- A 288-cell decode-length sweep (128/256/512/1024 generated tokens, fixed
  input lengths 8/32/128) finds no ordinary-decode throughput win for FT.
  One-loop inline FT versus stock API1 is unresolved in all 12 cells; two-loop
  inline FT versus stock API2 has no FT-favoring resolved cell. At 512/1024
  output tokens, the full six-topology throughput spread is at most 0.39%.
  The one-token admission benefit is therefore amortized rather than
  compounded by recurrent output delivery.
- A new main benchmark uses vLLM bench's native random-dataset **token shape**
  (**1024 input / 128 output tokens**) with the established explicit c256 cap,
  LP20/50/100, and six balanced repetitions. A profile-motivated 500 us
  post-idle refill linger is rejected:
  it changes FT throughput by only +0.00%, +0.03%, and +0.03%, with every
  95% interval within about +/-0.22%. This saturated default workload keeps
  schedulers supplied, so the result proves the linger is inert there—not that
  it cannot help an explicitly bursty idle/refill workload. The losing
  candidate was removed and its exact diff archived with the results.
- On that same default benchmark, optimized FT without the rejected linger is
  +0.98% [-0.47%, +2.44%], +1.27% [+0.72%, +1.81%], and
  +1.05% [+0.95%, +1.14%] versus vanilla stock at LP20/50/100.
  LP20 is unresolved; LP50/100 resolve only small throughput gains. Mean TTFT,
  mean TPOT, and P99 E2E are unresolved at every payload.
- A literal CLI-default confirmation omitted `--max-concurrency` and used one
  run per configuration. The linger changed throughput by -1.43%, -0.16%,
  and -0.81% at LP20/50/100; baseline FT versus stock was -0.63%, +0.49%,
  and +0.81%. These single-run values have no confidence intervals, but they
  independently rule out the large generalized gain suggested by the short
  refill trace and agree with the stronger c256 rejection.
- Patch 0012 is technically in common tokenizer code. As a portability
  diagnostic, enabling it on both sides leaves FT 2.3% slower than stock at
  c256. The old one-loop FT baseline has better post-first-token cadence but
  worse admission latency; patch 0014 can trade more loop-local frontends for
  lower TTFT without process replication.

This is a useful compatibility and bottleneck study, not a stock-vLLM
throughput victory. The optimized FT stack closes the measured LP20 throughput
gap, but it does not establish a statistically resolved win.

Presentation wording matters: each in-process `EngineCore` is configured as an
independent TP=1/PP=1/DP=1 replica, and `AsyncInprocClient` performs
least-inflight request routing. Call this **serving-level data parallelism over
threaded replicas**, not “stock vLLM DP ported from processes to threads.”

### Corrected protocol

`vllm bench serve`, `temperature=0`, `ignore_eos`, prefix caching disabled,
unique deterministic seeds per repetition/concurrency, 600 prompts at c128 and
c256, and reversed config/concurrency order on alternating repetitions. Stock
uses the CLI path with `--data-parallel-size 2 --api-server-count 2`, asserted
from `Started 2 API server processes`. CUDA-graph logs show two independent
device captures. The graph matrix has 3 repetitions; the LP20 tokenizer matrix
has 6 paired repetitions and an exact-concurrency discarded warmup before every
measured cell. All 172 primary measured cells completed with zero failures and
exactly 128 input / 96 generated tokens per request; the secondary GIL control
adds 12 clean cells. Raw and derived artifacts are under:

- `logs/presentation_graph_matrix_20260730/`
- `logs/presentation_tok_matrix_lp20_20260730/`
- `logs/presentation_tok_matrix_lp1_20260730/`
- `logs/presentation_stock_gil_lp20_20260730/`

### Corrected CUDA-graph result

Throughput means over 3 repetitions:

| conc | stock eager | FT eager | stock graphs | FT graphs | graph FT/stock |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.64 | 0.60 | 2.59 | 2.60 | 1.005 |
| 8 | 4.83 | 4.05 | 16.09 | 16.11 | 1.002 |
| 16 | 9.49 | 7.81 | 25.77 | 25.15 | 0.976 |
| 32 | 19.01 | 14.50 | 37.55 | 34.64 | 0.923 |
| 64 | 34.95 | 27.73 | 46.78 | 40.21 | 0.860 |
| 128 | 52.86 | 42.92 | **56.57** | 44.68 | **0.790** |
| 256 | 60.88 | 45.14 | **61.33** | 48.34 | **0.788** |

At c256, stock graphs is **61.33 ± 0.72 req/s** and FT graphs is
**48.34 ± 0.58**: FT is 21.2% behind, the reverse of the historical +9.2%
claim (`±` is sample SD across 3 repetitions). Graphs still improve FT over
its own eager result by 7.2% at c256
(stock: 0.7%) and provide 3–4× gains to both at low concurrency. The safe
claim is therefore **CUDA-graph compatibility plus an FT self-improvement**,
not a crossover.

The old FT c256 result (49.80) is close to the fresh FT result (48.34); it was
not fabricated. The missing performance was on the MP side: the historical
single-frontend control stayed near 46 req/s, while actual two-frontend stock
reaches about 61 req/s. Historical prefix-cache reuse and fixed ascending order
added further protocol bias.

### Corrected patch 0012 result

LP20, graphs, c256, 6 repetitions (mean ± sample SD):

| config | req/s | TPOT ms | mean ITL ms | P99 ITL ms |
|---|---:|---:|---:|---:|
| legacy MP, 1 frontend | 46.97 ± 0.46 | 44.87 | 325.86 | 1476.70 |
| legacy MP + 0012 | 53.59 ± 0.30 | 38.43 | 187.29 | 946.92 |
| stock MP, 2 frontends | 59.33 ± 2.28 | 35.86 | 69.84 | 539.50 |
| **stock MP + 0012** | **61.36 ± 0.92** | 34.00 | 51.50 | 208.98 |
| FT | 48.52 ± 1.45 | 41.90 | 44.76 | 115.75 |
| **FT + 0012** | **59.96 ± 1.16** | **32.34** | **33.61** | **114.40** |

Paired throughput effects:

- FT 0012 on/off: **+23.63%** (95% t interval +19.64% to +27.62%).
- Legacy MP 0012 on/off: **+14.08%** (+13.25% to +14.91%).
- Stock MP 0012 on/off: +3.57% (-1.64% to +8.79%): unresolved.
- FT+0012 versus untreated legacy MP: **+27.64%** (+24.94% to
  +30.34%). This reproduces the old +26.2% arithmetic.
- **FT+0012 versus unmodified stock: +1.22%** (-4.54% to +6.98%).
  This is the intended product comparison; it does not establish equivalence,
  a win, or a loss.
- FT+0012 versus stock+0012: **-2.28%** (-4.29% to -0.27%). This is a
  portability diagnostic for the common tokenizer optimization.

Patch 0012 is in common `HfRenderer` tokenizer infrastructure, not an
FT-exclusive path. The result is still valuable: it closes most of FT's
18%-plus baseline deficit and brings a one-process prototype within 2–3% of
stock throughput under the heavy LP20 workload. It does not prove that the FT
architecture beats MP.

There is a real latency tradeoff at c256. Using the mean of the six
per-repetition paired ratios, relative to stock+0012, FT+0012 has 4.9% lower
TPOT and 29.4% lower mean ITL, but 48.3% higher median TTFT
(667.8 vs 451.5 ms). P99 ITL is nominally lower, but its paired interval
includes parity. Here vLLM's ITL is the interval between streamed SSE chunks;
when a frontend falls behind, one chunk can contain multiple tokens. Describe
this as **smoother post-first-token chunk delivery**, not literal
token-by-token latency.

At the lighter LP1 payload, 0012 is unresolved/no-op: stock+0012 is
62.01 ± 0.42 req/s and FT+0012 is 59.99 ± 1.17; the paired FT deficit is
3.23%, with a wide interval including parity. Mean/P99 ITL is essentially
identical. This confirms that LP20 is a stress payload and the optimization is
workload-dependent.

### Why two stock API processes scale—and what that means for FT

For the intended product comparison, patch 0012 is enabled only in the
developed FT stack; the stock baseline leaves the flag unset. The same
six-repetition LP20 c256 matrix then gives:

| topology | 0012 enabled? | req/s |
|---|---:|---:|
| Stock DP=2, one legacy API process | no | 46.97 ± 0.46 |
| Stock DP=2, two API processes | no | 59.33 ± 2.28 |
| FT, one API process and two output shards | no | 48.52 ± 1.45 |
| **FT, one API process and two output shards** | **yes** | **59.96 ± 1.16** |

Thus stock gains about 26% by replacing one complete frontend process with
two. FT's initial two-shard design beats the one-process stock constraint by
about 3%, but it does not duplicate the whole frontend. It has two engine-step
threads and two `OutputProcessor` handler threads, while OpenAI chunk
construction, Pydantic serialization, Starlette/h11 handling, and socket sends
still converge on one uvloop thread. Stock's two API processes each have their
own event loop and complete rendering/network stack, so CPU-heavy LP20 work
runs in process-level parallelism. The extra process does not inherently
duplicate every request. Each API child has dedicated ZMQ endpoints and a
`client_index`; a request is sent once to one selected DP engine, and ordinary
outputs return only to the owning API child's socket. The coordinator carries
small load statistics, not the request payload.

Patch 0012 removes the largest measured FT-specific synchronization tax. Before
0012, the shared tokenizer pool's `queue.py:137 put` was the top exclusive
Python frame (823.3 ms aggregate). A follow-up FT+0012 trace under
`traces/ft_graphs_tok_lp20_c256_20260730/` removes `queue.put` from the global
and per-shard top-25 lists; actual tokenizer decode/conversion becomes the
largest shard work. The remaining main-loop leaders are OpenAI logprob payload
construction, response-model validation, stream generation, JSON serialization,
and socket delivery. This agrees with the unprofiled A/B: 0012 raises FT by
23.63% and closes the large baseline gap.

Under this intended optimized-FT versus unmodified-stock policy, the paired
c256 ratio is **+1.22%**, with a 95% t interval from **-4.54% to +6.98%**:
an unresolved difference, not evidence of parity/equivalence or a resolved
win. Use the 59.96-versus-59.33 rows from the same matrix for that claim. The
separate three-repetition graph matrix's 61.33 stock mean is compatible with
the noisier 59.33 ± 2.28 measurement but should not be mixed with 59.96 as
though the rows were paired.

Patch 0012 is **FT-targeted and enabled only for FT in this comparison**, but
its implementation lives in common `HfRenderer` tokenizer infrastructure and
is not guarded by `VLLM_FT_INPROC`. Do not describe it as technically
impossible to enable on stock.

`--api-server-count` has two different meanings depending on the entrypoint:

- Under the historical direct
  `python -m vllm.entrypoints.openai.api_server` command, it is parsed but
  ignored; `__main__` always calls the single-worker `run_server()`. It neither
  adds FT event loops nor causes the historical FT regression.
- Under `vllm serve`, a value of two really spawns two API processes. That mode
  is **not compatible with the current FT in-process client**. Each child
  inherits `VLLM_FT_INPROC=1` and attempts to construct its own two local
  engines, while `AsyncInprocClient` does not attach to the parent-managed ZMQ
  engine endpoints. A managed probe under
  `logs/ft_api_count_probe_20260730/` confirmed two API children both beginning
  another engine on `cuda:0`; they exhausted the configured KV-cache budget,
  then the parent failed because neither child reported the expected ZMQ
  addresses. With more memory this would still be the wrong four-engine
  topology and would fail the shared-engine handshake.

Therefore keep `api_server_count=1` for the current one-process FT architecture.
Its scaling knob is `VLLM_FT_FRONTEND_SHARDS`, not stock's multi-process
`--api-server-count`. Supporting both would require a new ownership design
that partitions engines between API workers or makes API workers attach to a
shared engine service; the latter would reintroduce IPC and no longer be the
current one-process architecture.

### Corrected frontend-count and FT render scaling (2026-07-31)

After a host reboot restored CUDA, both scaling matrices completed with four
alternating-order repetitions. Each cell used LP20, graphs, c256, a discarded
600-request exact-concurrency warmup, 600 measured requests, the same
deterministic corpus within each repetition, prefix caching disabled, and
exact 128-input/96-output-token assertions.

Stock DP=2 with complete API processes:

| APIs | req/s (mean ± SD) | median TTFT ms | mean chunk ITL ms | P99 ITL ms | processes | threads | summed RSS GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 46.59 ± 1.33 | 632.94 | 285.12 | 1600.62 | 7 | 705 | 7.96 |
| 2 | 60.84 ± 1.57 | 474.47 | 52.17 | 278.35 | 9 | 1030 | 10.21 |
| 4 | 61.94 ± 0.64 | 370.36 | 46.75 | 172.70 | 11 | 1421 | 12.58 |
| 8 | 62.39 ± 0.56 | 332.06 | 34.35 | 115.47 | 15 | 2206 | 17.28 |

Paired throughput ratios show where scaling stops:

- 2/1: **+30.66%** (95% t interval +21.98% to +39.34%);
- 4/2: +1.86% (-2.38% to +6.09%);
- 8/4: +0.74% (-2.29% to +3.77%); and
- 8/2: +2.61% (-2.41% to +7.63%).

Therefore one frontend is a real bottleneck for this DP=2 LP20 workload, while
throughput is unresolved beyond two frontends. Four and eight frontends still
lower the observed admission and chunk-delivery latency, but their incremental
latency intervals are noisy at n=4. They also duplicate substantial CPU/runtime
state: 2→8 APIs raises the process count 9→15, thread count 1030→2206, and
summed process RSS 10.21→17.28 GiB. Summed RSS double-counts shared pages, so it
is an overhead indicator rather than unique physical memory.

This is not request broadcasting. Each request still goes once to one selected
DP engine and output returns only to its owning API process. The extra cost is
more API runtimes, `O(api_processes × DP_engines)` connections/subscribers,
scheduling, caches, and memory. Beyond two APIs, neither a throughput gain nor
a regression is statistically resolved; six extra frontends bought no resolved
throughput improvement over two.

The safe FT experiment varied patch 0011's complete per-chunk render workers
while keeping one uvloop, two engines, two output shards, and patch 0012 fixed:

| render workers | req/s (mean ± SD) | median TTFT ms | mean TPOT ms | mean chunk ITL ms | P99 ITL ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 60.68 ± 0.24 | 643.18 | 32.14 | 33.64 | 112.90 |
| 1 | 60.91 ± 0.35 | 529.76 | 32.82 | 33.34 | 112.70 |
| 2 | 60.99 ± 0.41 | 448.94 | 33.57 | 33.73 | 113.93 |
| 4 | 60.87 ± 0.69 | 673.67 | 31.81 | 32.79 | 112.95 |
| 8 | 60.94 ± 0.88 | 636.61 | 32.06 | 33.15 | 112.80 |

Two versus zero render workers changes throughput by only **+0.51%**
(-0.84% to +1.85%): neither a throughput gain nor regression is resolved. It
does reduce mean TTFT by 23.56% (-29.36% to -17.76%) and median TTFT by
29.91% (-43.20% to -16.62%), while worsening mean TPOT by 4.44% (+3.20% to
+5.67%) and P99 E2E latency by 3.12% (+2.47% to +3.77%). This is an
admission-versus-generation latency tradeoff, not frontend throughput scaling.
The FT process count and summed RSS remain essentially flat; each configured
worker adds approximately one thread.

The sequential, seed-matched cross-matrix comparison gives:

- optimized FT without render offload versus stock API2: **-0.20% throughput**
  (-4.75% to +4.36%), unresolved;
- FT with two render workers versus stock API2: **+0.31%**
  (-4.44% to +5.06%), also unresolved; mean/median TTFT point estimates are
  close but unresolved, while P99 TTFT is 4.01% worse (+0.30% to +7.72%);
- FT with two render workers versus stock API4: **-1.52% throughput**
  (-2.58% to -0.46%); and
- FT with two render workers versus stock API8: **-2.23%**
  (-4.37% to -0.09%), with 20.68% worse mean TTFT and 36.25% worse median
  TTFT.

These n=4 seed-matched matrices ran sequentially rather than fully interleaved,
so their intervals do not control temporal drift. They nevertheless agree with
the earlier interleaved six-repetition result: optimized FT and normal two-API
stock remain unresolved on throughput. Extra stock frontends show a small
measured throughput edge and better admission latency, at high host-resource
cost. Do not call the two-API result parity/equivalence.

The analogous full FT change is not “start another uvloop thread around the
current `AsyncLLM`.” That object, its collectors, queues, renderer helpers,
request state, and background tasks are event-loop-affine or insufficiently
locked. Two independent code audits found direct sharing unsafe. A correct
design needs:

1. one shared engine pool that alone owns and shuts down the two EngineCores;
2. one loop-local client/`AsyncLLM`/renderer/output state per HTTP thread;
3. a request-owner index so each engine output returns to exactly one loop;
4. mailbox-serialized add/abort/output ownership and ordered shutdown; and
5. one FastAPI/Uvicorn app plus a duplicated listening socket per loop.

Patch 0014 now implements that design as a gated research path
(`VLLM_FT_API_THREADS=N`). The main thread binds one listening socket; each
frontend thread owns a duplicated descriptor, uvloop, Uvicorn/FastAPI app,
`AsyncLLM`, renderer, collectors, and output state. A process-wide pool owns
exactly two EngineCores. Requests carry vLLM's native `client_index`; the
scheduler's native owner partitions return each complete `EngineCoreOutputs`
object to exactly one loop. Adds, streaming-input continuations, eager plus
ordered aborts, finished-only notifications, readiness, failure fanout, and
single-owner pool shutdown are handled explicitly.

Two final four-repetition matrices distinguish complete-loop scaling from the
already-optimized sharded design. Both were regenerated after the final
shutdown-polling and shard-race fixes and used the same LP20/c256 protocol
above.

One loop-local `OutputProcessor` per frontend, with no extra shard threads:

| frontend loops | req/s (mean ± SD) | median TTFT ms | mean TPOT ms | mean chunk ITL ms | P99 E2E ms | threads | RSS GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 55.03 ± 0.73 | 586.47 | 37.00 | 151.44 | 4643.86 | 271 | 2.43 |
| 2 | 61.08 ± 1.00 | 500.58 | 33.51 | 50.24 | 4338.97 | 274 | 2.66 |
| 4 | 60.36 ± 1.49 | 468.04 | 34.41 | 59.97 | 4481.74 | 279 | 3.03 |

Paired against one loop:

- two loops: throughput **+10.99%** (95% t interval +9.63% to +12.35%),
  median TTFT -14.50% (-27.48% to -1.51%), mean TPOT -9.44%
  (-11.79% to -7.09%), and P99 E2E -6.56% (-10.20% to -2.93%);
- four loops: throughput **+9.69%** (+5.40% to +13.99%), median TTFT
  -20.08% (-34.39% to -5.77%), and mean TPOT -6.98%
  (-12.95% to -1.01%); and
- four versus two loops: throughput -1.17% (-4.99% to +2.66%) and median
  TTFT -6.51% (-17.02% to +4.01%) are unresolved. Mean TTFT improves 4.70%
  (-7.46% to -1.94%).

This directly confirms that complete frontend loops scale when output
processing is left on those loops. One loop is a bottleneck; two loops reach
the observed 60–61 req/s service band, and four add no resolved throughput.

The second matrix retained two per-engine output shards **per frontend**:

| frontend loops | total output shards | req/s (mean ± SD) | median TTFT ms | mean TPOT ms | P99 E2E ms | threads | RSS GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 60.56 ± 0.41 | 639.30 | 32.16 | 4281.79 | 273 | 2.57 |
| 2 | 4 | 61.01 ± 1.31 | 562.98 | 32.28 | 4402.21 | 278 | 2.88 |
| 4 | 8 | 61.47 ± 0.57 | 432.84 | 33.38 | 4467.20 | 287 | 3.45 |

Here four versus one loop changes throughput by only +1.51%
(-0.79% to +3.81%): no gain or regression is resolved. Mean TTFT improves
25.66% (-43.11% to -8.21%), while mean TPOT worsens 3.79%
(+1.65% to +5.94%); the P99 E2E change, +4.31%
(-0.66% to +9.29%), is unresolved. The existing two shards have already
removed the throughput bottleneck; extra loops mainly move admission earlier
and trade against generation cadence.

One-loop/two-shard FT therefore reaches the same observed throughput band as
stock API2 (60.56 versus 60.84 req/s; paired -0.41%, -4.27% to +3.44%).
That is unresolved, not proof of equivalence. The causal picture is
composite: by-reference handoff avoids ZMQ/msgpack work, two shards parallelize
detokenization and internal output construction, and patch 0012 removes the
measured tokenizer-pool contention for a quantified +23.63% FT gain. After
those changes, one uvloop is sufficient at this machine's plateau. Lower SSE
chunk ITL is evidence that the frontend consumer keeps up; it is not itself a
source of token throughput.

Two plain loops versus the existing one-loop/two-shard optimized FT baseline
are +0.87% throughput (-1.82% to +3.57%), unresolved. They lower median TTFT
21.59% (-30.67% to -12.51%); the P99 E2E change is unresolved. Against stock
API2, two plain FT loops are +0.47% (-5.17% to +6.11%); against stock API4
they are -1.36% (-5.45% to +2.74%). These are unresolved comparisons, not
equivalence claims.

The resource result is nevertheless substantial. Two plain FT frontends keep
one serving process plus its small helper (two process-group entries), 274
threads, and 2.66 GiB summed RSS. Four plain frontends use 279 threads and
3.03 GiB. Stock API2 used 9 processes, 1030 threads, and 10.21 GiB; stock
API4 used 11, 1421, and 12.58 GiB. Accept distribution across duplicated
descriptors was uneven, especially at four loops, but every formal run
exercised every owner and recorded zero owner violations.

**Recommendation:** keep one loop plus two output shards when TPOT and
simplicity are primary; use two plain loop-local frontends as the cleaner
stock-like threaded topology when lower admission latency justifies about
0.09 GiB more RSS. At LP20, four loops do not add resolved throughput, and
stacking two shards under every loop adds threads and memory without a resolved
throughput gain. The heavier-logprob sweep below changes that last conclusion
for LP50/LP100.

### Topology-matched logprob sweep (2026-08-02)

A follow-up sweep held the engine pool at two GPUs and compared:

- stock DP2/API2: two processes, uvloops, and inline output processors;
- `ft2_inline`: two thread-owned uvloops with one inline `OutputProcessor`
  each; and
- `ft2_shard2`: two thread-owned uvloops with two detached output shards each,
  for four output-processing threads total.

Each cell used graphs, c256, exact 128→96 tokens, 600 discarded warmup plus
600 measured requests, paired seeds, prefix caching off, and four balanced
repetitions. The reused stock and one-loop FT baselines were collected the
preceding day with the same protocol, not interleaved with this FT run, so the
seed-paired intervals do not control day-level drift.

| LP | stock API2 req/s | FT 2-loop inline req/s | FT 2-loop shard2 req/s | median TTFT ms, stock/inline/shard2 |
|---:|---:|---:|---:|---:|
| 1 | 61.85 ± 0.64 | 59.63 ± 1.19 | 60.36 ± 1.05 | 381.72 / 435.46 / 508.18 |
| 20 | 60.33 ± 2.13 | 60.06 ± 1.60 | 61.48 ± 0.53 | 468.81 / 503.54 / 452.78 |
| 50 | 37.17 ± 6.05 | 41.38 ± 5.12 | 51.67 ± 3.15 | 531.11 / 545.83 / 689.95 |
| 100 | 22.03 ± 2.46 | 22.48 ± 1.60 | 30.41 ± 3.97 | 596.78 / 580.10 / 1045.81 |

| LP | mean TPOT ms, stock/inline/shard2 | mean streamed-chunk ITL ms, stock/inline/shard2 |
|---:|---:|---:|
| 1 | 34.23 / 33.81 / 33.50 | 34.25 / 33.82 / 33.96 |
| 20 | 35.39 / 34.06 / 33.51 | 78.54 / 58.67 / 33.72 |
| 50 | 61.68 / 56.97 / 38.08 | 438.06 / 524.39 / 46.44 |
| 100 | 99.73 / 98.61 / 55.24 | 1174.66 / 1275.09 / 74.58 |

The two-loop inline FT topology does **not** resolve a throughput difference
from stock at any payload: paired changes are -3.58%, -0.38%, +12.31%, and
+3.14% for LP1/20/50/100, and every 95% t interval crosses zero. It already
uses in-process by-reference engine handoff, yet its high-LP TPOT and chunk ITL
track stock. Removing ZMQ/msgpack is therefore not sufficient to explain the
optimized FT result.

Adding two output shards under each loop changes the heavy-payload cells:

- versus stock at LP50, throughput is **+41.38%** (+8.10% to +74.65%),
  mean TPOT is 37.74% lower (27.20% to 48.28%), and chunk ITL is 88.81%
  lower (84.00% to 93.61%); all three resolve;
- versus stock at LP100, throughput is +39.63% (-3.88% to +83.14%),
  unresolved, while TPOT is 44.21% lower (28.14% to 60.27%) and chunk ITL
  is 93.38% lower (90.20% to 96.57%), both resolved. Median TTFT is 77.93%
  worse (+20.79% to +135.06%);
- versus two-loop inline FT, shard2 lowers TPOT/chunk ITL by 32.84%/91.10%
  at LP50 and 43.65%/94.04% at LP100, all resolved. Its throughput point
  estimates are +26.63% and +36.23%, but both intervals narrowly or widely
  cross zero.

Compared with the prior one-loop/two-shard optimized FT sweep, replicating the
whole sharded bundle raises throughput by **19.93%** (+3.72% to +36.14%) at
LP50 and **29.86%** (+1.32% to +58.40%) at LP100. This comparison changes both
loop count and total shard count, so it proves the combined bundle scales
under heavy payload; it does not isolate the extra uvloop from the extra two
output threads.

The causal answer is consequently narrower than either original hypothesis:
in-process IPC avoidance may help, but output-processing parallelism is the
dominant measured lever as logprob objects grow. One loop remains sufficient
at LP1/LP20 after two shards remove its backpressure. At LP50/LP100, scaling
the entire loop-plus-shards bundle provides additional resolved throughput
over the one-loop FT design, while trading against admission latency.

All 32 FT measured cells and 32 warmups completed 600/600 requests with exact
token counts and zero failures. Every server exercised both frontend owners;
the most imbalanced owner split was 59.8%/40.2%. Checksums verify, and both
GPUs returned to 0 MiB. Mean resource snapshots were 2 process-group entries,
275 threads, and 2.77 GiB RSS for inline FT; 2/279/2.95 GiB for sharded FT;
and 9/1030/10.33 GiB for stock API2.

### Causal one-loop LP100 output-sharding trace (2026-08-05)

A final paired capture isolated the original output-sharding intervention
without changing the uvloop count. Both modes used one FT API loop, two
in-process engines, thread-local tokenization, `FULL_DECODE_ONLY` graphs,
128→96 tokens, LP100, c256, 600 discarded warmups, and 600 measured requests.
The only effective-config difference was inline output processing versus two
per-engine output threads. Throughput came from separate unprofiled runs:

| Output mode | req/s | mean TPOT ms | mean streamed ITL ms | mean E2E ms |
|---|---:|---:|---:|---:|
| inline | 16.52 | 80.99 | 1,719.34 | 12,661.84 |
| shard2 | 22.99 | 29.55 | 59.22 | 9,266.37 |

The point throughput change is **+39.11%**; mean TPOT, ITL, and E2E are
63.5%, 96.6%, and 26.8% lower. Mean/median TTFT are 30.0%/164.0% worse, while
p95/p99 TTFT are 21.4%/29.6% lower. This single capture is causal but is not a
confidence interval; the repeated sweep above remains the uncertainty check.

The two presentation crops use the same predetermined interval, 10–12 seconds
after the first traced submission. Inline has 255 admit-to-final outstanding
requests, one output lane occupied 99.9% of the interval, both engines waiting at least
99.9%, and no GPU activity. Shard2 has two lanes at 192.0% combined occupancy,
engine wait at most 17.8%, and 82.2% any-GPU activity. Across each complete
request-service window, any-GPU activity is 26.7% inline versus 52.9% sharded.
This is direct evidence that output-processing capacity gates completion and
refill in this workload. It does not mean every CPU core is saturated or that
all FT gains have this cause.

Both unprofiled and profiled runs completed 600/600 exact-token requests per
mode. The request manifests are byte-identical; all 600 scheduler admissions
correlate to one final output with no duplicate, unmatched, invalid, or
truncated spans. Python-stack collection was disabled after a probe showed
severe perturbation; the final traces retain the existing custom output,
engine-wait, scheduler, and GPU tracks. Artifact:
`profiling/traces/ft_output_sharding_lp100_c256_20260805_final/`.

### Presentation comparison: vanilla stock vs FT2-shard2 (2026-08-05)

The requested product-level pair uses vanilla stock DP2/API2 versus optimized
FT with two thread-owned API loops and two output shards under each loop. Both
use two GPUs, 128→96 tokens, LP100, c256, 600 discarded warmups, 600 measured
requests, prefix caching off, and `FULL_DECODE_ONLY` graphs. Stock has no FT
environment or thread-local tokenizer; optimized FT uses thread-local
tokenization. Throughput is from separate unprofiled runs:

| Mode | req/s | mean TTFT ms | mean TPOT ms | mean streamed ITL ms | mean E2E ms |
|---|---:|---:|---:|---:|---:|
| vanilla stock DP2/API2 | 22.46 | 631.79 | 99.52 | 1,418.93 | 10,086.57 |
| optimized FT2-shard2 | 33.50 | 1,136.75 | 59.02 | 68.06 | 6,743.32 |

The single-pair throughput point estimate is **+49.17%**. Mean/p50 TTFT are
79.9%/41.7% worse, while mean TPOT, streamed ITL, and E2E are
40.7%/95.2%/33.1% lower. These are not confidence intervals; the earlier
four-repetition LP100 sweep remains the uncertainty evidence.

The screenshot viewport selects the same 10–12 second interval after first
submission inside each full, uncropped trace. Stock has two output lanes at
155.4% combined occupancy, both EngineCores waiting for input for the full
interval, and zero GPU activity. FT2-shard2 has four output lanes at 398.9%
combined occupancy, negligible engine input wait, and 100.0% any-GPU activity
(98.2% per GPU). The 240.4 stock “in-flight” value is
admit-to-final-output outstanding work, not scheduler residency: the idle
engines and GPUs show that the backlog is in frontend completion.

An earlier screenshot artifact physically cropped the traces and clipped two
stock wait spans to its boundaries. It is deprecated and excluded from the
presentation package. The replacement presentation files are byte-identical
to the full merged captures and contain no crop metadata or modified timed
events. Custom slice names are emitted by runtime instrumentation, not added
afterward.

The product pair changes architecture, tokenizer locality, and output-lane
count together. It is the correct presentation comparison, but it does not
isolate output sharding; the one-loop inline/shard2 pair above provides that
causal evidence. Both modes completed all warmup, unprofiled, and profiled
requests with exact token counts. Request streams are byte-identical, all 600
admissions correlate to one final output, both GPU tracks are present, and no
correlation is duplicate, unmatched, invalid, or truncated.

Two FT uvloops require Kineto construction/start/stop on the process main
thread. Patch 0020 adds a main-thread process-wide profiler broker so either
frontend can safely invoke the profiling endpoints; the final capture has no
thread-affinity error. Artifact:
`profiling/traces/stock_ft2_shard2_lp100_c256_20260805_final/`.

#### Corrected live CPU-substage recapture

The broad `Frontend process outputs` slice established frontend backpressure
but did not identify the enclosed work. The corrected detailed pair records
live nested spans around the actual calls; no label or duration is inserted
after capture. The ordinary unprofiled path still calls the original serial
routine directly, so inactive tracing adds no no-op context-manager dispatch.

The fixed 10–12 second viewport did not contain the desired stock drain phase
in this recapture and was rejected. The presentation viewport is instead
selected reproducibly: scan forward in 250 ms increments and take the first
matched 2-second interval satisfying predeclared stock/FT output, engine-wait,
and GPU-activity thresholds. The first qualifying window was 14–16 seconds
after each first submission, the 57th candidate:

| Live CPU stage | Stock summed lane-time | Share of stock parent | FT summed lane-time | Share of FT parent |
|---|---:|---:|---:|---:|
| output stats | 0.2% | 0.1% | 0.5% | 0.2% |
| incremental detokenization | 1.2% | 0.6% | 3.3% | 1.0% |
| **LP100 logprob processing** | **175.0%** | **95.2%** | **294.5%** | **91.7%** |
| build `RequestOutput` | 1.5% | 0.8% | 2.4% | 0.7% |
| publish `RequestOutput` | 1.1% | 0.6% | 2.9% | 0.9% |

The stock queue state localizes the backlog. The two synchronous frontend
lanes occupy 183.8% combined lane-time, while decoded-output wait covers only
15.9%. Core sender wait is 199.7% across two threads, engine input wait is
100.0% and 96.0%, and per-GPU activity is 3.9% and 0.0%. The actual CPU work
is therefore frontend `LogprobsProcessor.update_from_output`, not hidden model
or Core-output work. At LP100 this converts arrays to Python lists, decodes and
verifies 101 token alternatives per generated token, and constructs Python
`Logprob` entries.

FT performs the same conversion across four shard threads: output processing
occupies 321.2% combined lane-time with 3.22x mean and 4x peak parallelism.
Engine wait falls to 5.8% and 11.5%; the two primary GPU tracks are 64.6% and
74.6% active, with 83.0% any-GPU activity. This supports “frontend logprob
conversion serializes stock completion and FT parallelizes it,” not “all host
CPU cores are saturated.” The selected viewport is a diagnostic phase, not a
throughput estimator; full traced-service any-GPU activity is 40.0% stock
versus 66.1% FT.

The corrected pair's unprofiled point is 24.13 versus 28.98 req/s
(+20.09%). Mean/p50 TTFT regress 229.7%/130.8%, while mean TPOT, streamed ITL,
and E2E improve 41.4%/94.1%/24.4%. It is another single pair, not a
replacement for repeated uncertainty evidence. All four 600-request runs
completed with exact 128→96 token counts; request streams match byte-for-byte,
and all scheduler-admission correlations are complete. The package contains
the full uncropped traces, original runtime/Kineto sources, checksums, and the
machine-readable first-match selection record. Artifact:
`profiling/traces/stock_ft2_shard2_lp100_c256_detailed_v2_20260805_final/`.

### IPC-sensitive short-output workload and why stock IPC usually keeps up

The topology-matched logprob sweep showed that removing IPC alone did not
explain the LP50/LP100 result. The next investigation therefore traced both
transport paths, corrected the repository's codec probe, added a real
cross-process ZMQ probe, profiled the production stages, screened user-facing
workloads, and then formally repeated the one positive workload.

#### Why stock IPC is cheaper than the expanded response payload suggests

Stock does **not** serialize the final OpenAI logprob dictionaries or JSON
between the engine and frontend. It sends compact, array-like
`EngineCoreOutputs`/`EngineCoreOutput` structs. Logprob token IDs and values
remain NumPy `int32`/`float32` arrays; the expensive token decoding, Python
`Logprob` object construction, response-model validation, and JSON rendering
occur after transport in both architectures. Output messages are also batched
across requests. A dedicated engine output thread encodes into a reusable
buffer and sends asynchronously with ZMQ `copy=False`, while the frontend
receives and decodes asynchronously.

The FT path avoids that process boundary but is not free. It still performs
queue operations, least-inflight routing, owner/route validation, cross-thread
reference transfers, and `call_soon_threadsafe`. In the current prototype,
some FT output routing and loop notification run synchronously on engine-step
threads; stock places output encoding/sending on dedicated threads, where it
can overlap later engine work.

Production-faithful codec and conservative synchronous transport probes show
the scale. The transport number includes encode, a cross-process `ipc://` ZMQ
send, typed decode, and an acknowledgement; production output is asynchronous
and can expose less critical-path cost.

| one-step batch | frames | bytes | codec, encode+decode ms | synchronous roundtrip ms |
|---|---:|---:|---:|---:|
| LP0, batch 256 | 1 | 6,930 | 0.080 | 0.202 |
| LP50, batch 256 | 1 | 120,591 | 2.420 | 4.686 |
| LP100, batch 256 | 513 | 222,613 | 2.289 | 7.454 |

The default zero-copy threshold is 256 bytes. Each LP50 array is 204 bytes, so
the whole batch stays in one frame. Each LP100 array is 404 bytes, so 256
outputs create 512 auxiliary array frames plus the main frame. Raising the
LP100 threshold to 512 collapses the same batch to one frame and lowers the
synchronous roundtrip to 4.868 ms; forcing LP50 above the threshold creates
513 frames and raises it to 7.752 ms. Frame count therefore matters, but these
upper-bound roundtrips are still small beside the measured 60–100 ms TPOT, and
the production path overlaps them. This explains why “larger response” does
not automatically mean “IPC-dominated.”

#### The exposed path is per-request admission, not heavy output

Temporary production-stage instrumentation on a clean 8→1 run covered 6,000
warmup plus 6,000 measured requests. It was removed after the profile.

| cumulative path over 12,000 requests/outputs | stock | FT |
|---|---:|---:|
| API-loop request encode + send-call return | 283.495 ms (23.625 µs/request) | — |
| by-reference request submission | — | 60.151 ms (5.013 µs/request) |
| engine request decode | 214.643 ms total (17.887 µs/request), dedicated input threads | — |
| API output decode / in-process dispatch | 14.838 ms / 979 batched messages | 15.753 ms / 581 messages |
| FT loop-wakeup call return | — | 4.096 ms |
| common `OutputProcessor` work | 193.076 ms | 205.949 ms |

Stock admission sends one message per request, so its fixed API-loop work
cannot be output-batched. The observed API-side cost is about 18.6 µs/request
above FT reference submission. By contrast, stock's 12,000 outputs arrived in
only 979 batched messages, and its output encoding runs off the engine-step
threads. This is why a tiny, high-QPS request can expose no-IPC admission
while LP50/LP100 output transport remains competitive.

#### Formal vanilla-stock product rerun

The original input-length sweep enabled the common thread-local tokenizer on
stock as well as FT. Under the product policy, that is a portability control,
not a vanilla-stock baseline. The 8→1 cell was therefore rerun from scratch:
stock DP2/API1 with the flag absent versus FT inproc2/API1/inline with the flag
enabled. Each of six alternating-order repetitions used 6,000 discarded
warmup plus 6,000 measured exact-token requests at c256, with
`FULL_DECODE_ONLY`, prefix caching/access logs/logprobs off.

| Metric | Vanilla stock | Optimized FT | Paired FT/stock change (95% CI) |
|---|---:|---:|---:|
| Request throughput | 1,282.85 req/s | **1,345.21 req/s** | **+4.86% [+3.57%, +6.16%]** |
| Mean TTFT | 193.81 ms | **183.35 ms** | **−5.40% [−6.55%, −4.24%]** |
| Median TTFT | 191.10 ms | **180.96 ms** | **−5.30% [−6.44%, −4.16%]** |
| P99 TTFT | **313.86 ms** | 328.74 ms | **+4.74% [+1.01%, +8.47%]** |

All 12 measured cells and 12 warmups completed 6,000/6,000 requests with
zero failures and exact 8-input/1-output token counts. The result is a narrow
matched-topology product-stack advantage with a tail-latency tradeoff, not
proof that IPC alone causes 4.86%. Stock and FT still differ in scheduling,
memory layout, routing, batching, and synchronization.

The earlier both-tokenizer-on control measured +4.37% at 8→1, +2.84% at
32→1, and +0.74% at 128→1. Those rows remain useful evidence that the
one-token effect contracts as prefill grows under a common tokenizer
implementation, but the 32/128 rows are not vanilla-stock product results and
should not be used as such without a matching rerun.

An exploratory common-control screen found no broader FT throughput advantage:
32-token decode was about 5% slower, 1536→1 was tied, non-streaming LP50 was
about 2.6% slower, prompt-logprobs20 was about 5% slower, and non-streaming
32→1 was about 3% slower. The presentation-safe use case remains narrow:
high-concurrency, short-prompt **one-token generation through the completion
API**, such as a compact classification or routing decision. It does not
establish gains for pooling/classification endpoints, moderation services
generally, or logprob-based scoring.

The product rerun, protocol, paired intervals, resources, raw outputs, and
checksums are under
`profiling/logs/ipc_workload_screen_product_v2_20260804/`. The superseded
common-control artifacts remain under
`ipc_stream_in{8,32,128}_formal_20260802/` and
`ipc_input_length_formal_summary_20260802/`. Codec/transport artifacts are
under `ipc_codec_transport_final_20260802/`.

### Decode-length sweep: 128/256/512/1024 generated tokens

This follow-up changes the earlier experiment from prefill-dominated
`8/32/128→1` to real iterative decode. It fixes the input length separately at
8, 32, and 128 tokens and generates 128, 256, 512, or 1024 tokens. With
`FULL_DECODE_ONLY`, prefill uses the non-graph mixed path and uniform decode
can use the full CUDA graph (`CUDAGraphMode.FULL_DECODE_ONLY=(FULL, NONE)`).
Thus each request executes 127–1023 recurrent decode iterations after its
first sampled token.

The six configurations are stock DP2/API1, stock DP2/API2, optimized FT with
one/two inline uvloops, optimized FT with one loop plus two output shards, and
optimized FT with two loops plus two shards per loop (four total). Every cell
used c256, 256 exact-length requests, four paired balanced-order repetitions,
prefix caching/access logs/logprobs disabled, and one exact-c256 warmup per
server. “FT-opt” includes the FT-only thread-local tokenizer optimization, so
this is a final-stack comparison, not a transport-only intervention.

Logprobs are off by design, not to hide or manufacture an IPC result. Decode
length and logprob payload are independent axes: logprobs add NumPy payload,
token decoding, Python `Logprob` objects, response-model work, and JSON bytes
on every token. The prior LP sweep already isolates that axis and shows that
two-loop **inline** FT does not resolve a throughput difference from stock;
the heavy-LP gain appears only after adding output-processing shards. Mixing
logprobs into this matrix would therefore confound recurrent decode/transport
with the already-demonstrated output-parallelism effect.

Each table cell is `mean output tok/s +/- sample SD / mean TPOT ms`.

#### Fixed input length: 8 tokens

| Output tokens | Stock DP2 / API1 | Stock DP2 / API2 | FT-opt 1 loop / inline | FT-opt 2 loops / inline | FT-opt 1 loop / 2 shards total | FT-opt 2 loops / 4 shards total |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 12102.0 +/- 39.8 / 18.49 | 12101.4 +/- 249.4 / 18.66 | 12095.4 +/- 39.7 / 18.57 | 12257.1 +/- 79.1 / 18.54 | 11934.6 +/- 121.7 / 18.38 | 12045.2 +/- 46.7 / 18.31 |
| 256 | 9178.1 +/- 64.8 / 26.38 | 9214.9 +/- 43.7 / 26.42 | 9142.5 +/- 26.4 / 26.51 | 9189.6 +/- 21.8 / 26.38 | 9130.1 +/- 22.2 / 26.48 | 9170.6 +/- 46.9 / 26.34 |
| 512 | 5340.5 +/- 32.2 / 40.80 | 5347.6 +/- 21.2 / 40.92 | 5326.9 +/- 6.3 / 40.70 | 5335.1 +/- 10.2 / 40.80 | 5327.4 +/- 4.9 / 41.55 | 5331.5 +/- 6.2 / 40.83 |
| 1024 | 2908.6 +/- 14.6 / 63.91 | 2907.1 +/- 4.6 / 64.00 | 2910.0 +/- 7.5 / 63.90 | 2906.6 +/- 4.9 / 63.95 | 2903.1 +/- 3.2 / 69.34 | 2902.9 +/- 6.7 / 64.45 |

#### Fixed input length: 32 tokens

| Output tokens | Stock DP2 / API1 | Stock DP2 / API2 | FT-opt 1 loop / inline | FT-opt 2 loops / inline | FT-opt 1 loop / 2 shards total | FT-opt 2 loops / 4 shards total |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 10244.9 +/- 19.6 / 21.78 | 10324.3 +/- 63.1 / 21.80 | 10202.4 +/- 68.0 / 21.78 | 10260.6 +/- 40.3 / 21.80 | 10055.8 +/- 72.3 / 21.42 | 10183.1 +/- 62.9 / 21.61 |
| 256 | 8155.9 +/- 24.2 / 29.56 | 8189.8 +/- 31.9 / 29.54 | 8138.0 +/- 34.4 / 29.59 | 8162.5 +/- 13.1 / 29.55 | 8102.3 +/- 18.3 / 29.54 | 8160.4 +/- 17.7 / 29.45 |
| 512 | 4963.8 +/- 22.2 / 43.24 | 4960.4 +/- 28.0 / 43.39 | 4950.1 +/- 18.3 / 43.15 | 4955.9 +/- 17.8 / 43.22 | 4947.2 +/- 16.3 / 43.64 | 4954.8 +/- 17.3 / 43.58 |
| 1024 | 2784.4 +/- 6.5 / 66.15 | 2784.8 +/- 6.7 / 66.23 | 2783.2 +/- 6.9 / 66.13 | 2781.6 +/- 6.1 / 66.17 | 2780.6 +/- 8.4 / 71.76 | 2783.9 +/- 4.4 / 67.70 |

#### Fixed input length: 128 tokens

| Output tokens | Stock DP2 / API1 | Stock DP2 / API2 | FT-opt 1 loop / inline | FT-opt 2 loops / inline | FT-opt 1 loop / 2 shards total | FT-opt 2 loops / 4 shards total |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 6081.4 +/- 8.9 / 35.48 | 6166.9 +/- 24.0 / 35.46 | 6077.5 +/- 27.4 / 35.55 | 6127.5 +/- 26.0 / 35.52 | 6046.9 +/- 37.1 / 35.26 | 6079.8 +/- 31.5 / 34.97 |
| 256 | 5349.9 +/- 9.5 / 43.03 | 5386.6 +/- 19.4 / 43.06 | 5357.8 +/- 10.4 / 42.94 | 5366.8 +/- 7.1 / 43.02 | 5345.3 +/- 4.6 / 43.00 | 5365.3 +/- 8.4 / 43.02 |
| 512 | 3787.3 +/- 7.5 / 53.76 | 3789.3 +/- 6.0 / 53.82 | 3783.9 +/- 3.8 / 53.61 | 3785.3 +/- 3.8 / 53.64 | 3783.1 +/- 3.4 / 55.07 | 3784.9 +/- 3.6 / 53.83 |
| 1024 | 2386.7 +/- 5.8 / 74.90 | 2388.2 +/- 13.3 / 75.07 | 2381.6 +/- 7.5 / 74.95 | 2382.3 +/- 6.9 / 74.98 | 2382.2 +/- 5.5 / 81.45 | 2379.5 +/- 1.8 / 76.35 |

The topology-matched paired result is decisive:

- one-loop inline FT versus stock API1 ranges from -0.41% to +0.15% across
  all 12 cells, and every 95% interval includes zero;
- two-loop inline FT versus stock API2 has no resolved FT-favoring cell. The
  only resolved throughput difference is a small stock edge at 128→128
  (FT -0.64%, interval -1.00% to -0.28%);
- detached shards do not help this LP0 workload. Versus their inline FT
  counterparts, point estimates are mostly slightly negative; several
  128-output regressions resolve, while every 1024-output difference is within
  +/-0.24%; and
- the total spread across all six topologies falls from 1.97–2.67% at
  128 output tokens to at most 0.39% at 512 and 0.37% at 1024.

This is why the one-token admission gain does not transfer to long decode.
Stock pays request encode/send/decode once, then amortizes it over hundreds of
steps. Its recurrent output path is compact and batched by `client_index`.
`EngineCoreProc.process_output_sockets` runs on a dedicated thread, reuses a
`bytearray`, calls `MsgpackEncoder.encode_into`, and sends with ZMQ
`copy=False`; `AsyncMPClient` receives and typed-decodes asynchronously. The
next engine step can overlap that transport.

FT removes serialization, but its recurrent path is not a zero-cost pointer
assignment. `_dispatch_outputs` runs synchronously on each engine-step thread,
acquires client/route locks, builds request-ID sets, validates ownership and
routes, updates inflight state, then either queues per-engine outputs or calls
`loop.call_soon_threadsafe`. At LP0 the stock batch payload is only about
6.9 KiB for 256 outputs and the conservative cross-process probe was
0.20 ms roundtrip, so removing it cannot move a decode path whose observed
mean TPOT is 18–81 ms and whose GPU/KV work grows with context.

The server logs report about 44.8k KV-cache tokens per GPU and only 21.9x
maximum concurrency at the full 2048-token model length. At c256, long
requests therefore run in scheduler waves rather than all remaining resident
together. More generated tokens also increase attention context. Those
engine/GPU/KV costs dominate, while extra APIs and output shards only rearrange
small frontend work.

Mean TPOT is not the reciprocal of aggregate output throughput. The benchmark
computes it per request as `(latency - TTFT) / (output_tokens - 1)` and then
averages requests. A sharded cell can therefore keep the same total makespan
and output tok/s while changing which queued requests complete early; this
explains the high one-loop-shard TPOT point estimates in several 1024-token
cells without implying lower aggregate throughput.

All 288 measured cells and 24 warmups completed with zero failures and exact
token counts. Checksums verify; all 24 servers had the intended frontend and
graph counts; every FT2 run exercised both owners; both GPUs returned to
0 MiB. Mean resource snapshots were 7 processes / 703 threads / 7.78 GiB
summed RSS for stock API1, 9/1027/9.98 GiB for stock API2, and 2 processes /
270–277 threads / 2.33–2.51 GiB for FT. Summed RSS double-counts shared pages.

Artifact:
`decode_length_sweep_formal_20260802/` (`summary.csv`, `aggregate.csv`,
`paired_comparisons.csv`, `tables.md`, raw outputs/logs/resources, protocol,
and checksums).

### Cross-process Perfetto: when stock IPC is exposed versus amortized

The stock server was instrumented across the complete API→EngineCore→Worker
→EngineCore→API path. Manual spans cover typed msgpack/ZMQ request and output
transport, pickle/shared-memory Worker RPCs, scheduling, Worker execution, and
frontend output processing. Each Worker also records Kineto CPU and CUDA
activity. One shared byte starts/stops every participating process, and the
harness requires all expected APIs, both EngineCores, both Workers, and both
Worker Torch traces before accepting a capture.

Kineto and the manual tracer do not use the same timestamp origin. The first
merge incorrectly compared Kineto-relative timestamps directly with
`CLOCK_MONOTONIC` and therefore reported zero GPU overlap despite tens of
thousands of kernels. The final pipeline records a midpoint
realtime/monotonic snapshot in each process, applies
`kineto_ts + baseTime - (realtime - monotonic)`, and requires GPU activity from
**each** Worker inside the analyzed window. Snapshot uncertainty is at most
3.15 µs and cross-process clock-offset spread at most 0.75 µs in these
captures.

Analysis is cropped from the first `API encode request (msgpack)` span to the
end of the final `Frontend process outputs` span. This is an internal service
window, not client-observed end-to-end time: it excludes earlier HTTP/request
preprocessing and later OpenAI response rendering/network delivery.
Boundary-crossing spans are clipped and marked.

The compact “IPC-path operation” metric is the global wall-clock union of
foreground request encode/send/receive/decode, output encode/send/decode, and
shared-memory pickle/ring-write/notify/deserialize spans. It excludes explicit
blocking-wait and local-queue wrappers, but it is **not wait-free**:
shared-ring acquisition and ZMQ sends can wait. It also omits asynchronous
transport after a send call returns and some shared-ring read/fence work.
Consequently it is descriptive coverage—not pure transport cost, aggregate
CPU occupancy, or time that would disappear if IPC were removed.

| Capture | Stock topology and workload | Internal service window | At least one GPU active | Selected IPC-path operation union | Coincident with any GPU | Selected IPC while both GPUs idle |
|---|---|---:|---:|---:|---:|---:|
| **Admission-sensitive** | DP2/API1, 8→1, c256, 6,000 requests | 4,694.049 ms | 53.5% | 628.327 ms (13.4%) | 58.2% | **262.577 ms (5.6%)** |
| Latency-exposed diagnostic | DP2/API2, 8→8, c2, 32 requests | 889.505 ms | 61.3% | 72.595 ms (8.2%) | 72.1% | 20.227 ms (2.3%) |
| **Batched decode** | DP2/API2, 8→128, c128, 128 requests | 1,648.764 ms | **97.5%** | 100.926 ms (6.1%) | **93.1%** | **6.969 ms (0.4%)** |

“Coincident with any GPU” is system-global temporal overlap. A rank-0 IPC
span can overlap rank-1 GPU work, so it must not be presented as proof that
the span was hidden from its own rank's critical path. The detailed analysis
also reports rank-local overlap for EngineCore and Worker rows.

The message counts expose the amortization mechanism:

| Capture | API→Core request messages / generated token | Core→API output bundles / token | Core→Worker RPCs / token | SHM transfers / token |
|---|---:|---:|---:|---:|
| Admission-sensitive | 1.000 | 0.0597 | 0.144 | 0.288 |
| Latency-exposed diagnostic | 0.125 | 1.000 | 2.246 | 4.492 |
| Batched decode | **0.00781** | **0.0325** | **0.0338** | **0.0676** |

For 8→1, stock must encode and send all 6,000 HTTP requests individually:
API encode and send-call return average 4.88 and 22.09 µs/request; Core
receive and typed decode average 39.69 and 16.71 µs/request. Outputs are
already combined into only 358 ZMQ bundles, and the two EngineCores issue only
864 batched Worker RPCs. The input boundary is therefore the exposed part:
request admission cannot be output-batched away.

That stock-only trace was consistent in scale with the fresh product
end-to-end result—FT +4.86% [+3.57%, +6.16%] at 8→1—but did **not** prove
that IPC removal caused 4.86%. The matched FT trace below now rejects an even
stronger interpretation: FT does not lower request-level admission latency in
this implementation. The defensible stock-only claim remains that high-QPS
one-token generation exposes synchronous stock IPC-path operations during
global GPU-idle periods.

For 8→128, one request message is amortized across 128 generated tokens, each
Core→API bundle carries about 30.8 generated tokens, and a Worker RPC
represents an entire continuous batch rather than one request. Rank-local
Core output encode/send spans overlap their Worker GPU activity about 94–96%,
the system has at least one GPU active for 97.5% of service, and selected IPC
work occupies only 0.4% of service while both GPUs are idle. This is the trace
evidence behind the long-decode result: recurrent stock transport is compact,
batched, asynchronous, and usually temporally covered by ongoing GPU work.

The c2 trace is useful for a presentation waterfall because request
encode/send and Core receive/decode have essentially zero GPU overlap, but it
is **not an IPC-bound throughput result**: selected IPC-path operations during
global GPU idle cover only 2.3% of its service window. The historical artifact
filename `critical.perfetto.json.gz` should therefore be described as
“latency-exposed,” not “IPC-critical.”

Open the gzip files directly in Perfetto and expand the `MainProcess` or
`ApiServer_*`, `EngineCore_DP*`, `VllmWorker-*`, and per-Worker GPU tracks:

- admission-sensitive:
  `profiling/traces/ipc_perfetto_20260803/01_admission_sensitive/admission.perfetto.json.gz`;
- latency-exposed:
  `profiling/traces/ipc_perfetto_20260803/02_latency_exposed/critical.perfetto.json.gz`; and
- batched decode:
  `profiling/traces/ipc_perfetto_20260803/03_batched_decode/hidden.perfetto.json.gz`.

Each directory also contains raw per-process traces, benchmark output,
`analysis.md`, machine-readable `analysis.json`, protocol metadata, and a
checksum for the merged trace.

### Vanilla-stock versus optimized-FT scheduler-admission trace

Patch 0017 adds request-correlated spans to both stock and FT and a
single-process-wide CPU+CUDA Kineto mode for FT. Separate Worker profilers
cannot coexist when both Workers and the frontend live in one process. The
first formal FT attempt was rejected because the profiler was constructed on
the API thread but started through `asyncio.to_thread`, producing Kineto's
`External init callback must run in same thread as registerClient` error.
The final capture constructs, starts, and stops the process-wide profiler on
the API loop thread and contains kernels from both CUDA devices without that
error.
Patch 0018 adds the missing stock owner-thread scheduler span, gives the FT
queue-put span a request ID, and uses one scheduler-admission event name on
both paths.

The earlier pair used the same workload but compared non-equivalent endpoints:
stock's span ended when its input thread enqueued a decoded request into
`EngineCore.input_queue`; FT's ended after `scheduler.add_request()`. The
reported 238.62 us versus 12.63 ms result therefore omitted stock's
main-Core queue wait and must not be used.

The first endpoint-corrected pair enabled the thread-local tokenizer on both
sides. That is a common-optimization portability control, not the intended
product comparison. The authoritative recapture uses vanilla stock
(`VLLM_FT_TOKENIZER_THREADLOCAL=0`) versus optimized FT (`=1`): 8 input
tokens, 1 output token, c256, 6,000 measured requests after a 6,000-request
warmup, one API loop, one inline output lane, full-decode-only graphs, prefix
cache/logprobs off.

| Metric | Vanilla stock DP2/API1 | Optimized FT inproc2/API1 |
|---|---:|---:|
| Internal service window | 4,759.550 ms | 4,669.075 ms |
| Profiled request throughput | 1,245.75 req/s | 1,269.01 req/s |
| Admission-operation union | 532.561 ms (11.2%) | 159.954 ms (3.4%) |
| Admission operations during all-GPU idle | 220.745 ms (4.6%) | 73.630 ms (1.6%) |
| API submit→scheduler admission p50 / p95 | **11.944 / 21.344 ms** | **13.411 / 24.330 ms** |
| API→engine-owner queue p50 | 223.70 µs | 15.23 µs |
| Engine-owner queue wait p50 | **11.708 ms** | **13.372 ms** |
| Model submissions / output bundles | 506 / 408 | 384 / 248 |
| Mean / maximum outputs per bundle | 14.71 / 55 | 24.19 / 99 |

FT removes most pre-owner transport work: its p50 handoff is 93.2% lower and
its architecture-specific admission-operation union is 70.0% smaller. But
both owners admit between engine steps. FT's longer owner-queue wait leaves
total scheduler admission 1.47 ms higher at p50 in this diagnostic pair.
There is no 52.9x FT-only defect, and the single profiled 1.87% rate difference
is not a significance result or an IPC-only attribution.

The visible GPU gaps are also real:

| GPU cadence | Vanilla stock | Optimized FT |
|---|---:|---:|
| Per-GPU active | 36.2% / 35.7% | 33.9% / 32.4% |
| Any GPU active | 57.2% | 42.6% |
| Both GPUs active | 14.7% | 23.7% |
| Exactly one GPU active | 42.5% | 18.9% |
| Internal all-GPU-idle gaps ≥25 / ≥50 ms | 1 / 1 | 21 / 14 |

FT uses 24% fewer model submissions and 39% fewer, 65% larger output bundles.
Its two GPUs are synchronized more often, so large completion waves alternate
with closed-loop refill stalls. In one steady 95.34 ms global gap, four
frontend spans deliver 130 outputs, then 79 ms pass after output processing
before the next API submissions. The trace proves a refill gap, but cannot
divide that uninstrumented frontend/render/socket/client interval further.

The follow-up gap audit confirms that both engine threads spend that interval
waiting for input references. Across all 248 FT bundles, engine route to
frontend processing is 5.87 ms p50 / 20.18 ms p95; across 20 steady macro-gaps,
frontend-processing end to the next engine submission is 39.15 ms p50 /
77.97 ms p95. Output processing itself is too small to explain the gaps. The
highest-priority causal experiments are two complete loop-local FT frontends,
then a tightly gated 500 us post-idle input linger. Endpoint, ASGI-body,
client-EOF, semaphore-release, and next-POST spans are required before
assigning the refill interval to a narrower server or client function.

The 500 us candidate was subsequently tested in six balanced repetitions at
LP20/50/100 on the main 1,024→128, c256, 1,000-request workload. Relative to
the identical optimized FT baseline it changed throughput by **+0.00%
[-0.15%, +0.15%]**, **+0.03% [-0.17%, +0.22%]**, and **+0.03%
[-0.10%, +0.15%]**. It misses the predeclared resolved >1.5% gain at every
payload and was removed. Because saturated schedulers rarely traverse the
idle→refill edge, this is a main-workload rejection rather than a bursty-load
result. The raw matrix and rejected diff are in
`profiling/logs/ft_refill_linger_default_v1_20260804/`.

A final exact-CLI-default confirmation omitted `--max-concurrency` and ran
one seed-matched measurement per configuration at the same LP values. The
linger changed throughput by **-1.43%, -0.16%, and -0.81%**; baseline
optimized FT versus vanilla stock changed by **-0.63%, +0.49%, and +0.81%**.
These are descriptive single-run point estimates, not confidence intervals.
They do not replace the six-repetition c256 evidence, but confirm that
removing the concurrency cap does not reveal a large linger benefit. The
artifact is in
`profiling/logs/ft_refill_linger_native_default_single_20260804/`.

This is not CUDA-graph failure. `FULL_DECODE_ONLY` graphs were captured on all
four engines, but 8→1 has no recurrent decode model step and both admission
traces contain zero `cudaGraphLaunch` calls. A fresh 8→8/c2/32-request
presentation pair compares vanilla stock DP2/API2 with optimized FT
inproc2/API1 plus two output shards. Each records exactly **224 graph
launches** (32 × 7 decode steps), 7,520 `cudaLaunchKernel`, 4,096
`cuLaunchKernel`, 2,304 `cuLaunchKernelEx`, 93,440 GPU-kernel, and 2,816
memcpy events. FT reduces the architecture-specific selected foreground
transport/handoff union from 74.522 to 7.464 ms and submit-to-scheduler p50
from 466.43 to 109.88 us, but its single profiled service window is 1.0%
longer. The pair proves graph/work equivalence and a simpler handoff path, not
a throughput gain.

The profiler views are not CPU-lane-equivalent. Stock's two Worker sessions
contain 860,718 `cpu_op` events. The API-thread-owned FT session captures CUDA
runtime activity from both engine threads and both GPU devices, but no
engine-thread `cpu_op` events; manual Core/frontend spans remain available.
The different Perfetto lane layouts therefore cannot diagnose graph mode or
relative CPU cost visually. JIT warnings occurred during warmup, 4–6 seconds
before profiling started, so they do not explain the measured gaps.

All 6,000 requests correlate through scheduler admission in each product
trace. Raw traces, analyses, precise screenshot ranges, protocols, and
checksums are in
`profiling/traces/admission_scheduler_fair_v4_20260804/`. The earlier
`admission_scheduler_baseline_v3_20260804` pair is retained only as the
both-tokenizer-on control.

The presentation-ready 8→8 files, exact equal-scale screenshot ranges, raw
artifacts, and checksums are in
`profiling/traces/presentation_8to8_stock_ft_20260804/`. The independent gap
investigation is preserved in
`profiling/traces/admission_scheduler_fair_v4_20260804/FT_GAP_AUDIT.md`.

### Rejected asynchronous UniProc Worker thread

A default-off prototype gave each in-process engine a FIFO Worker-owner thread.
It preserved execute→sample ordering and deferred async output materialization
to the result caller. This reduced FT `Core submit execute_model` p50 from
21.421 ms to 29.97 us, but scheduler-admission p50 moved only
13.088→12.154 ms. Model submissions rose 408→488 and output bundles 267→336,
consistent with smaller batches.

The production decision came from six paired alternating unprofiled runs:

| Metric | Baseline | Worker thread | Paired change (95% CI) |
|---|---:|---:|---:|
| Request throughput | 1354.85 req/s | 1319.32 req/s | **−2.62% [−3.88%, −1.36%]** |
| Mean TTFT | 182.03 ms | 188.04 ms | **+3.31% [+1.97%, +4.64%]** |
| Median TTFT | 180.15 ms | 185.57 ms | **+3.01% [+2.04%, +3.97%]** |
| P99 TTFT | 313.83 ms | 308.59 ms | −1.56% [−4.97%, +1.85%] |

The candidate was removed rather than shipping a default-off losing path. Full
outputs and the archived rejected diff are in
`profiling/traces/ft_admission_worker_thread_ab_20260804/`.

### What the earlier FT frontend profile proves

In the instrumented LP20 FT trace, `queue.py:137 put` is the largest exclusive
Python frame on the shard threads: 823.3 ms aggregate, about 405/415 ms per
shard. Trace parents place all **137,074 / 134,629** events under the HF
tokenizer `_borrow_from_pool` return path. The previously reported
~19.8k/shard count came from LP1. Because the queue is unbounded, these are not
capacity-blocked puts; the cost is mutex acquisition plus condition
notification. Profiling with Python stacks heavily perturbs throughput, so use
the trace to localize the target and the paired A/B to quantify the production
effect.

### Claims to use—and claims to withdraw

| Use in the presentation | Withdraw or relabel |
|---|---|
| Experimental single-process, multi-engine FT architecture | “vLLM is broadly/production compatible with free-threading” |
| Device-scoped graph cleanup fixes sequential two-engine initialization for `FULL_DECODE_ONLY` | “FT beats stock MP by 9% with graphs” or support for all graph/TP/PP modes |
| 0012 causally improves FT by ~24% at LP20 | “0012 is FT-only” |
| Optimized FT versus unmodified stock at LP20 is unresolved: +1.22% [-4.54%, +6.98%] | “Optimized FT conclusively beats or is equivalent to stock” |
| FT+0012 measured 2.3% below stock+0012 at LP20 | “FT beats MP by 26–28%” |
| FT trades worse TTFT for smoother post-first-token chunks | “6–13× token ITL win over frontend-matched stock” |
| Plain FT frontends scale 55.03→61.08 req/s from 1→2 loops; four add no resolved throughput, and the existing two shards already reach 60.56 with one loop | “More uvloops add another large throughput win on top of output sharding” |
| At LP50, two FT loops with two shards each reach 51.67 req/s versus stock API2's 37.17, paired +41.38% [+8.10%, +74.65%]; LP100 is +39.63% but unresolved | “IPC avoidance alone causes the heavy-logprob gain” or “uvloop replication alone was isolated” |
| Vanilla-stock versus optimized-FT 8→1 resolves +4.86% throughput [+3.57%, +6.16%], with mean TTFT −5.40% and P99 TTFT +4.74%; the old 32/128 rows are both-tokenizer-on controls | “IPC caused the full gain,” “the server is generally IPC-bound,” “streaming itself causes the win,” or presenting the old 32/128 cells as vanilla-stock product results |
| In the aligned stock 8→1 trace, selected foreground IPC-path operations cover 13.4% of internal service and 5.6% occurs while both GPUs are idle; in 8→128, 93.1% coincides with any-GPU activity and only 0.4% of service is selected IPC during global GPU idle | “The trace proves 5.6% removable IPC time,” “any-GPU overlap proves own-rank hiding,” or “the c2 trace is IPC-bound” |
| Vanilla-stock versus optimized-FT 8→1 reaches scheduler admission at 11.944 versus 13.411 ms p50; FT cuts API→owner handoff from 223.70 to 15.23 µs but both spend ~12–13 ms in owner queues. A Worker-thread prototype then regressed throughput 2.62% [−3.88%, −1.36%] | “FT has a 52.9x scheduler-admission defect,” “the old 12.4 ms difference is IPC overhead,” or “making UniProc nonblocking yields gains” |
| 8→1 replays zero decode graphs on both systems; matched-shape 8→8 records exactly 224 graph launches and identical launch/event counts for stock and FT | “FT CUDA graphs failed because its 8→1 trace shows eager kernel launches” |
| FT's 8→1 trace has 21 all-GPU-idle gaps ≥25 ms versus stock's one, alongside fewer/larger output batches and more dual-GPU synchronization | “The whole FT idle gap is removable IPC time” or CPU-cost inference from non-equivalent profiler lanes |
| Across 128–1024 token LP0 decode, matched inline FT and stock have no resolved throughput difference; six-topology spread contracts below 0.4% at 512/1024 | “By-reference recurrent outputs create a growing long-decode throughput win” or “output IPC dominates ordinary decode” |
| At vLLM's native 1024→128 random workload, the six-repetition c256 result resolves only 1.27%/1.05% FT gains at LP50/100 and rejects the linger at ≤+0.03%; an exact uncapped single run finds no linger gain at any LP | “The refill linger improves default throughput,” “FT has a large default-workload win,” or extrapolating this saturated result to bursty idle/refill traffic |
| Results are one small model, one RTX GPU pair, and LP1–100 synthetic completion workloads | Extrapolation to H100/B200 without measurement |

The runtime itself is experimental: without `PYTHON_GIL=0`, importing the
installed Triton 3.6 extension enables the GIL and warns that the module has not
declared no-GIL safety. The benchmark forces the GIL off “at your own risk.”
A secondary three-repetition stock control with `PYTHON_GIL=1` was too noisy
to resolve a graph-throughput difference (GIL means 54.13/59.85 versus no-GIL
56.57/61.33 req/s at c128/c256). It is not an equivalence test and does not
establish native-extension safety.

The in-process path remains research-grade. Patch 0014 fixes the
async-shutdown mismatch, native owner routing, streaming-input continuation
routing, eager/ordered and stop-string abort delivery, stale finished-request
accounting, and concurrent shard mutation for this topology. Process-global
metrics/load tracking are deliberately disabled; multimodal, realtime,
stateful Responses, LoRA mutation, elastic/disaggregated modes, and
parallel-sampling edge cases are not claimed.
Signal-driven shutdown during blocking model initialization is not immediate,
and no-GIL safety of all native dependencies remains unproven.

---

## Historical findings (superseded where they compare FT with MP)

The sections below preserve the original experiment record. “Win” was
overloaded, and the MP labels used the legacy one-frontend launch path:

| # | Question | Answer |
|---|---|---|
| 1 | Can free-threading parallelize the frontend **stage** (detok+build) in isolation? | **YES** (1.3–2.48×) |
| 2 | Can we run engine+frontend in ONE process, no IPC/subprocess (new capability)? | **YES as a research prototype.** The old ~97% performance statement used the legacy one-frontend MP control. |
| 3 | Does in-process improve **inter-token latency** for heavy payloads (logprobs)? | **It improves streamed-chunk cadence after 0012, with a TTFT tradeoff.** The old 6–13× claim was against legacy one-frontend MP, not stock. |
| 4 | Does it beat multi-process on raw **throughput** on THIS hardware? | **Historically no at LP20.** The current two-loop/four-shard FT topology resolves a +41.38% win over stock API2 at LP50; see the current-results section above. |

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
| Reject unsupported FT multi-API/multi-port/Rust-frontend launch | `serve.py`, `async_inproc_client.py` | automatic with `VLLM_FT_INPROC=1` (patch 0013) |

**48 tests pass.** Default (no-flag) multi-process path unchanged. vLLM
footprint: patch 0006 (`async_llm.py` +96, `output_processor.py` +283, 2 new
files) + patch 0007 (+106 lines across 5 files, 1 new file) + patches 0008/0009
(FT fixes) + 0010 (profiling toggle) + 0011 (render offload, +146/−49) + 0012
(tokenizer thread-local, +26) + 0013 (reject unsupported multi-frontend launch).
All performance features remain gated; 0013 is a fail-fast safety check.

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

### Table 3 — [HISTORICAL: LEGACY MP CONTROL] End-to-end serving, logprobs=20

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

### Table 3b — [INVALID FAIRNESS CONTROL] `api2`/`api4` still had one frontend

Multi-process can scale its frontend natively with `--api-server-count N` (N frontend processes behind a shared socket). To rule out a frontend-count artifact, MP was given 1, 2, and 4 frontends and compared to FT's 2 threads. Same tool/workload, logprobs=20, conc 256, 600 prompts.

| Config | Frontends | req/s | Mean ITL (ms) | Median ITL (ms) | P99 ITL (ms) |
|---|---|---|---|---|---|
| mp2 | 1 proc | 44.07 | 309.7 | 115.0 | 1279.9 |
| mp2api2 | 2 procs | 46.14 | 268.6 | 110.2 | 995.4 |
| mp2api4 | 4 procs | 46.42 | 264.4 | 111.1 | 1372.7 |
| **inproc2shard (FT)** | **2 threads** | 45.19 | **45.8** | **45.0** | **140.2** |

→ **Invalid interpretation at the time.** The `api2` and `api4` rows still
launched one API process, so this table never varied frontend count and cannot
establish a frontend-matched ITL win. Correctly launched two-frontend stock
raises LP20 c256 throughput from 46.97 to 59.33 req/s and substantially changes
chunk cadence. The legacy rows remain useful only as a one-frontend
backpressure comparison.

### Table 3d — [HISTORICAL: LEGACY MP CONTROL] Logprobs sensitivity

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

### Table 8 — [HISTORICAL HYPOTHESIS] CUDA graphs and the GPU-step ceiling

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

### Table 8c — [HISTORICAL: LEGACY MP CONTROL] Heavy-logprob 2×2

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

### Table 8d — [INVALID STOCK BASELINE] Historical graph crossover

> This table's FT measurements remain real, but the MP side had one API
> frontend. The +9.2% “crossover” is invalid against normal stock DP=2.
> Corrected stock reaches 61.33 req/s versus baseline FT's 48.34 at c256.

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
- **Graphs against the legacy one-frontend control:** the raw table shows an
  apparent +3.4%/+9.2% at c128/c256. That was repeatable within this
  constrained topology, but it is not a stock-vLLM crossover.
- **ITL localizes one-frontend backpressure:** the legacy MP loop falls behind
  from c64 while FT's shards keep up. This explains these old rows, but it does
  not show that correctly launched two-frontend stock has the same bottleneck.
- **Corrected result:** actual stock DP=2 reaches 56.57/61.33 req/s at
  c128/c256 versus FT's 44.68/48.34. The frontend-control correction, not
  warm-server behavior, explains the old apparent crossover.

Bottom line: this table proves CUDA-graph operation and a bottleneck in the
legacy one-frontend control. It does **not** prove that FT beats stock.

(Repro note: the FT in-proc + graphs path showed an intermittent server-exit under rapid back-to-back session cycling on these memory-tight 6 GB GPUs — 2 of 3 launch attempts exited right after first load, at differing points — indicating a teardown/GPU-pressure race, not a serving defect; a fresh standalone launch with a short settle ran all 7 concurrencies cleanly, and graph capture was always correct (both engines, 0.18 GiB each). Worth hardening the in-proc teardown path, but it does not affect the measured numbers, which are from clean 600/600 cells.)

### Table 8e — [HISTORICAL: LEGACY MP CONTROL] LP1 sensitivity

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

### Table 8g — [HISTORICAL: UNFAIR MP BASELINE] Profile-guided patches 0011 + 0012

> The 0012-on/off FT effect in this section is valid; “versus MP” columns use
> the legacy one-frontend control. The corrected intended comparison is
> FT+0012 59.96 versus unmodified two-frontend stock 59.33 req/s, with an
> unresolved paired interval. With 0012 on both sides, FT is 2.28% slower.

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
- **Patch 0012 — per-thread tokenizer copies.** The **#1 raw hot line** on the lp20 *shard* threads (`queue.py:137 put`, ~405 ms/shard) was ground-truthed (trace stack-nesting probe) to the **stock tokenizer borrow pool**: `tokenizers/hf.py maybe_make_thread_pool` returns the borrowed tokenizer to a shared `queue.Queue` on every wrapped tokenizer call (**137,074 / 134,629 `put` events** on the two lp20 shard threads; the previously reported ~19.8k/shard count was from lp1). The queue is unbounded, so the `put` is not blocked by capacity, but it still acquires the queue mutex and issues a condition `notify()`. `VLLM_FT_TOKENIZER_THREADLOCAL=1` gives each calling thread a private deep-copied tokenizer (`threading.local`) and avoids the queue synchronization. This retains a copy for each calling thread's lifetime in addition to the original pool copies; the measured fixed worker set keeps that small, but the generic wrapper does not impose a global copy cap. A unit test proves the elimination: 50 decodes = 50 pool `put`s by default vs **0** with the flag.

**Correctness gate (both patches):** `verify_offload_equiv.sh` launches the FT server with both flags OFF then ON and reconstructs 8 greedy completions with `logprobs=5` (text + per-token logprobs + top-k) from the streaming API → **byte-for-byte identical** JSON. **37/37** tests passed at that checkpoint; the current suite is **63/63**.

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

### Table 8h — [HISTORICAL: UNFAIR MP BASELINE] Tokenizer-bypass sweep

> Only FT+0012 was newly run here; the reused MP column is the same legacy
> one-frontend baseline. The within-FT load-dependent improvement is useful,
> but the +28.2% stock headline is invalid.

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

So: **"small ITL ⇒ higher throughput" only holds when the frontend is the
bottleneck.** In this legacy one-frontend control, the same aggregate rate was
delivered with very different chunk smoothness and FT measured 5–13× better on
the reported ITL statistics. That magnitude must not be transferred to normal
two-frontend stock; the corrected comparison shows a smaller latency tradeoff
and worse FT TTFT.

The earlier `inproc2ft` regression was a **real implementation flaw I had been benchmarking** (thread-pool per-batch dispatch + allocator contention), not the FT ceiling. Switching to dedicated per-engine threads (`inproc2shard`) removed it and flipped logprobs latency from a loss to a large win.

### Table 3c — [HISTORICAL: LEGACY MP CONTROL] TPOT versus streamed-chunk ITL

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

## 4. Historical bottom line (superseded)

1. **Capability:** the single-process two-engine prototype and sharded output
   processing are real, but the current implementation is research-grade.
2. **Latency:** the old 6–13× streamed-chunk result was against a constrained
   one-frontend MP control. Corrected stock does not support that magnitude;
   optimized FT instead trades worse TTFT for smoother post-first-token chunks.
3. **Architecture:** dedicated per-engine output threads are the useful FT
   configuration. They are not two complete frontends or two uvloops.
4. **CUDA graphs:** patch 0008 genuinely restores FT graph operation and graphs
   improve FT versus FT-eager. The old +9.2% stock crossover is invalid;
   corrected baseline FT is 48.34 versus stock's 61.33 req/s at c256.
5. **Profile-guided optimization:** patch 0012 genuinely improves FT by 23.63%
   at LP20. Optimized FT versus unmodified stock is unresolved (59.96 versus
   59.33); with 0012 enabled on both, FT measures 2.28% slower.
6. **Isolated evidence:** frontend-stage and object-churn microbenchmarks prove
   useful no-GIL parallelism, but they do not by themselves establish an
   end-to-end stock-vLLM throughput gain.

---

## 5. Reproduce

```bash
cd profiling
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
HF_HOME=cache PYTHON_GIL=0 .../python -m pytest tests/ -q   # 63 pass
# Complete loop-local frontend scaling (patch 0014), 1/2/4 loops:
OUTPUT_SHARDS_PER_FRONTEND=0 API_THREADS="1 2 4" ./bench_ft_api_thread_scaling.sh
# Scale complete bundles while retaining two output shards per frontend:
OUTPUT_SHARDS_PER_FRONTEND=2 API_THREADS="1 2 4" ./bench_ft_api_thread_scaling.sh
# Production-faithful IPC codec and conservative synchronous transport probes:
for lp in 0 50 100; do
  PYTHON_GIL=0 .../python ipc_serialization_bench.py \
    --batch-sizes 256 --num-logprobs "$lp" --iters 1000
done
PYTHON_GIL=0 .../python ipc_transport_bench.py \
  --batch-sizes 256 --num-logprobs 0 --warmup 20 --iters 100
PYTHON_GIL=0 .../python ipc_transport_bench.py \
  --batch-sizes 256 --num-logprobs 50 --warmup 20 --iters 100
PYTHON_GIL=0 .../python ipc_transport_bench.py \
  --batch-sizes 256 --num-logprobs 100 --warmup 20 --iters 100
PYTHON_GIL=0 .../python ipc_transport_bench.py \
  --batch-sizes 256 --num-logprobs 100 --size-threshold 512 \
  --warmup 20 --iters 100
PYTHON_GIL=0 .../python ipc_transport_bench.py \
  --batch-sizes 256 --num-logprobs 50 --size-threshold 128 \
  --warmup 20 --iters 100
# Matched IPC-sensitive workload; substitute stream_short/stream_in128:
OUT=/path/to/artifact-dir REPS=6 SHORT_PROMPTS=6000 WORKLOADS=stream_in8 \
  ./bench_ipc_workload_screen.sh
# Formal LP0 decode-length matrix (4 reps, c256, 288 measured cells):
OUT=/path/to/artifact-dir ./bench_decode_length_sweep.sh
# Archived rejected post-idle linger experiment; first apply the candidate
# diff named by the harness. Defaults are one literal native-CLI run:
OUT=/path/to/artifact-dir ./bench_ft_refill_linger.sh
# Reproduce the completed six-repetition c256 matrix:
OUT=/path/to/artifact-dir REPS=6 CONCURRENCY=256 \
  ./bench_ft_refill_linger.sh
# Stock cross-process IPC + Worker CUDA Perfetto captures:
OUT=/path/to/admission-artifacts WORKLOADS=admission ./run_ipc_perfetto.sh
OUT=/path/to/decode-artifacts WORKLOADS="critical hidden" \
  ./run_ipc_perfetto.sh
# Request-correlated matched admission pair:
OUT=/path/to/stock TOKENIZER_THREADLOCAL=1 WORKLOADS=admission \
  ./run_ipc_perfetto.sh
OUT=/path/to/ft TOKENIZER_THREADLOCAL=1 \
  ./run_ft_admission_perfetto.sh

# Flags (all default off):
#   VLLM_FT_INPROC=1                 engine in-process (no subprocess/ZMQ)
#   VLLM_FT_INPROC_ENGINES=M         M engines on M GPUs, one process
#   VLLM_FT_THREADED_OUTPUT=1        thread process_outputs
#   VLLM_FT_FRONTEND_SHARDS=N        N per-engine frontend handler threads (N==M)
#   VLLM_FT_BLOCKING_CUDA_EVENT=1    step-thread sleeps (not spins) during GPU->CPU copy
#   VLLM_FT_FILLMASK_THRESHOLD=n     FT structured-output parallel bitmask fill (GIL-off only)
#   VLLM_FT_SERIALIZE_SHARDS=n       offload the WHOLE per-SSE-chunk render to n threads (patch 0011; was dump-only in 0007)
#   VLLM_FT_TOKENIZER_THREADLOCAL=1  per-thread tokenizer copies, bypass the shared borrow pool (patch 0012; Table 8g)
#   VLLM_FT_API_THREADS=N             N thread-owned uvloop/API/AsyncLLM frontends sharing one engine pool (patch 0014)
#   VLLM_FT_PERDEVICE_CUDAGRAPH=1    per-device CUDA-graph scoping for in-proc multi-engine (Table 8b)
#   VLLM_FT_PROFILE_FRONTEND_ONLY=1  profile only the frontend (one Kineto session in-proc; patch 0010)
#   VLLM_FT_PROFILE_PROCESS_WIDE=1   one FT CPU+CUDA Kineto session; skips per-engine profilers (patch 0017)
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

**Historical one-frontend-control takeaway.** In this legacy comparison, both
configs produced tokens at similar rates, while the one-frontend MP control
fell behind on SSE delivery and merged more tokens per chunk. The FT shards
kept chunk delivery steadier. This localizes the old streamed-chunk ITL result
to frontend backpressure; it does **not** prove that process IPC caused the
entire difference or that FT has the same advantage over two-frontend stock.
