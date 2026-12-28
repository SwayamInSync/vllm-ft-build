# vllm-ft patch log until 26 December 2026

**This is history.** It describes the fork before it was rebuilt on 28 December 2026, commits 1 to 60. The fork as it is now is described in [PATCH_LOG.md](PATCH_LOG.md). The options and most files named here no longer exist.

Every change between stock vLLM 0.22.1 and our fork, in plain words. Started 22 December 2026 by reading every diff. **Update it in the same sitting as any code change**, then run `python3 patch_log_check.py`, which fails if a changed file, option or patch file is missing here.

**In short:** twelve patches. On top come code for profiling, one experiment that is switched off, and patches to five dependencies. Eight more changes were tried and taken out on 23 December 2026.

- **A patch is one major change.** It can take several commits: its first version, improvements and fixes.
- **A commit's title names its patch,** for example "Patch 10: Prepare images on up to eight threads". The other titles start with "Profiling", "Experiment" (tried, now off or taken out) or "Cleanup". Four early commits by Amineh Dadsetan and Neil Schemenauer keep their own titles, the cleanup commits undo them.
- **FT numbers** name single parts inside a patch. Until 24 December 2026 they were the titles of the commits, and older notes still use them. No new ones are given.

- **Base:** vLLM 0.22.1 (`0decac0d96`). **Source:** branch [`vllm-ft-v0.22.1`](https://github.com/SwayamInSync/vllm/tree/vllm-ft-v0.22.1), in `env/ft/vllm` after `repro/build_ft.sh`.
- **Everything is committed,** on branch `vllm-ft-v0.22.1`: 60 commits on top of the base. [`patches/vllm/`](../patches/vllm/) keeps them as files with the same number, so file 0035 is commit 35.
- **On GitHub** since 23 December 2026. How to build and test it: [`repro/README.md`](../repro/README.md).
- **New work:** a new major change gets the next patch number. A fix or an improvement is a new commit with the number of the patch it belongs to. Then run `make_patches.sh` in `patches/`, which writes the files again from the commits.
- `FT_BACKLOG.md`, `VLM_PLAN.md`, the H200 result folders and `patches/old/`, named below, are working notes that are not in this repository. The R and P numbers come from that backlog.
- **Authors:** Amineh Dadsetan (FT-01, FT-02), Neil Schemenauer (FT-03, FT-04, FT-10 and ten of the Triton patches), SwayamInSync (the rest). Credit all three in the blog.
- **Effects** come from the 2× RTX 2060 development machine unless they say H200. They show what one change does and are not benchmark results. Those from before 22 December were measured with `torch.compile` off on both sides.

## The twelve patches

| Patch | Major change | In one line | Commits | Parts |
|---|---|---|---|---|
| 1 | [**Engines and API servers in one process**](#patch-1-engines-and-api-servers-in-one-process) | The port itself: one engine thread per GPU, several API threads, requests passed by reference, started with stock's command line. Two commits of fixes from the audit and the tests are here too | 6, 15, 16, 24, 34, 36, 37, 39, 40, 51, 52, 57, 59, 60 | FT-05, FT-07, FT-08, FT-09, FT-15, FT-19, FT-33 to FT-46 |
| 2 | [**Output threads**](#patch-2-output-threads) | Tokens become text and logprobs on threads of their own, each with its own tokenizer | 9, 12, 23, 33, 49, 50, first version in 6 | FT-06, FT-13, FT-14, FT-16, FT-27 |
| 3 | [**Several GPUs in one process**](#patch-3-several-gpus-in-one-process) | Compiled code and CUDA graphs are kept per GPU | 3, 8, 31, 32 | FT-10, FT-11, FT-12 |
| 4 | [**Keep the GIL off**](#patch-4-keep-the-gil-off) | No module turns the GIL back on | 26, 27, 28 | FT-22, FT-23, FT-24 |
| 5 | [**Count token ranks without `torch.compile`**](#patch-5-count-token-ranks-without-torchcompile) | Logprobs no longer stop every thread twice per call | 25 | FT-18 |
| 6 | [**Immortal shared objects**](#patch-6-immortal-shared-objects) | Threads stop slowing each other down on shared functions | 29 | FT-17 |
| 7 | [**A thread for the model**](#patch-7-a-thread-for-the-model) | The next step is scheduled while the current one runs | 30 | FT-21 |
| 8 | [**Hash long prompts on helper threads**](#patch-8-hash-long-prompts-on-helper-threads) | The engine keeps stepping while a long prompt is hashed | 35 | FT-20 |
| 9 | [**Shared tokenizing threads**](#patch-9-shared-tokenizing-threads) | Every prompt is its own job on one pool for all API threads | 53 | FT-47 |
| 10 | [**Shared picture preparation**](#patch-10-shared-picture-preparation) | One picture processor and cache for all API threads, with up to eight threads | 54, 55 | FT-48, FT-49 |
| 11 | [**No garbage from requests with several prompts**](#patch-11-no-garbage-from-requests-with-several-prompts) | The server no longer stands still for seconds while Python collects garbage | 56 | — |
| 12 | [**Launch kernels without shared lookups**](#patch-12-launch-kernels-without-shared-lookups) | Two engines no longer wait for each other while they start GPU operations from Python | 58 | — |

## The path of one request, and which patch does what

1. The connection arrives at one of several API threads, each with its own listening socket (patch 1).
2. The thread tokenizes the prompt and prepares its pictures on threads that all API threads share (patches 9 and 10), checks the request and picks the GPU with the fewest requests, or the one the request asks for (patch 1).
3. A long prompt is hashed on a helper thread, so the engine keeps stepping (patch 8).
4. The engine thread schedules it. No copy is made, only a reference is passed (patch 1).
5. A separate model thread runs the step on the GPU (patch 7), with that GPU's own CUDA graphs and compiled code (patch 3).
6. An output thread turns tokens into text with its own tokenizer and wakes the waiting API thread safely (patch 2). Every API thread has one for each GPU.

---

## Patch 1: Engines and API servers in one process

| Part | What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|---|
| FT-05 | **Runs the engines inside the server process.** One engine thread per GPU. Requests and results are passed by reference through queues, with one shared, live count of what runs where. Per-step data that vLLM keeps in a global variable becomes per-thread | Stock sends every request and result between processes | The scout's H200 results are the effect of the whole design: up to 1.74 times stock on long cached prompts, even splits over two GPUs (15–16 requests on each, stock 13 and 18) | on | commits 6, 51, 52; `v1/engine/async_inproc_client.py`, `async_llm.py` |
| FT-07 | **Several API threads share the same engines.** Each has its own event loop and HTTP server. Any number of GPUs works | One API thread was the limit. The first version needed exactly two GPUs | One GPU, 1 → 4 threads, 8 → 1: 1,376 → 4,907 req/s | on | commits 15, 16, 36, 52; `ft_threaded_api_server.py`, `launcher.py`, `api_server.py`, `cli/serve.py` |
| FT-08 | **Starts like stock.** `--data-parallel-size` and `--api-server-count` give that many engines and API threads, with every optimization on. Falls back to processes, with a warning, for what one process cannot do: tensor or pipeline parallelism, several machines, external load balancers, gRPC, elastic expert parallelism, the Rust frontend | Options had to be set by hand | — | on. `VLLM_FT_INPROC=0` turns the whole design off | commits 37, 52; `vllm/ft_config.py` |
| FT-09 | A request can choose its GPU (`X-data-parallel-rank`), as on stock. Related scoring requests stay on one GPU | With two GPUs such requests were refused | Same answers and errors as stock | on | commit 34; `input_processor.py`, `async_inproc_client.py` |
| FT-15 | A lock per output thread, complete clean-up of finished requests, and a stop signal to the engine when a stop string is found | Adding and removing requests raced with output, and an engine kept generating after a stop string | — | on | commit 16; `ft_sharded_frontend.py`, `async_llm.py` |
| FT-19 | Each API thread listens on its own socket, so Linux spreads the connections | One thread could end up with almost all connections | The split is random, not even: of 32 connections over 4 threads the busiest gets 11 in the median case and 15 at worst (300 trials, 24 December). No clear change in throughput. FT-47 takes the tokenizing out of this | on | commit 24; `ft_threaded_api_server.py` |
| FT-33 | Picks the right picture cache when several engines share the process | With two GPUs and `--api-server-count 1`, vLLM thought there was one engine and used its "you already have this picture" shortcut. The second engine did not have it, so every picture request failed (24 of 24) and the engine died. The default start, one API thread per GPU, was not affected | — | on. Fixed 22 December: 24 of 24 answered, like stock | commits 40, 51; `multimodal/registry.py` |

### Six bugs fixed on 23 December 2026

Found by comparing every patch with stock's path. Before and after numbers are in [FT_BACKLOG.md](FT_BACKLOG.md). All in commit 51.

| Part | What it does | Fixes | Where |
|---|---|---|---|
| FT-34 | The engine hands the model thread its own copy of the grammar masks | R19 | `structured_output/__init__.py` |
| FT-35 | A request that cannot be prepared fails alone, as on stock. In one process the picture cache is no longer mirrored, so it cannot go out of step. This replaces FT-33's rule | R20 | `async_inproc_client.py`, `multimodal/registry.py` |
| FT-36 | Each API thread has its own HTTP session for fetching pictures, audio and video | R21 | `connections.py` |
| FT-37 | Requests with several answers: an abort reaches all answers on all GPUs, the last piece is queued last, and nothing is kept afterwards | R22, R23 | `ft_sharded_frontend.py`, `output_processor.py`, `parallel_sampling.py`, `async_llm.py` |
| FT-38 | Shutdown lets running requests finish within `--shutdown-timeout`, or aborts them, before any thread stops | R24 | `async_inproc_client.py`, `async_llm.py`, `ft_sharded_frontend.py` |

### Nine bugs fixed on 23 December 2026

The bugs in special setups, monitoring and administration, R25 to R33, plus what a review of the fixes found. Before and after are in [FT_BACKLOG.md](FT_BACKLOG.md). All in commit 52.

| Part | What it does | Fixes | Where |
|---|---|---|---|
| FT-39 | **Streaming input:** a session stays on its engine until the scheduler says it has ended, and the engine works on its own copy of the prompt. A chunk sent after one that failed is answered | R25 | `async_inproc_client.py`, `ft_sharded_frontend.py` |
| FT-40 | **Scratch memory, extra streams and the sleep mode allocator exist once per GPU.** Mixture-of-experts models and sleep mode now work with two GPUs in one process | R26 | `worker/workspace.py`, `torch_utils.py`, `lora/layers/utils.py`, `attention/backends/flashinfer.py`, `flashinfer_mla_sparse.py`, `mm_encoder_attention.py`, `cumem.py` |
| FT-41 | **More options fall back to processes:** expert parallelism, Ray, micro-batching, cache transfer and offloading, NUMA binding, and the torch profiler without the front end on two GPUs. LoRA, load tracking and KV events now work in one process. Loading LoRA adapters at run time is refused with several API threads, as on stock | R27 | `ft_config.py`, `ft_threaded_api_server.py`, `async_inproc_client.py` |
| FT-42 | **Statistics, `/metrics` and tracing are complete** with any number of API threads and GPUs. All API threads share one set of metrics, and a thread of its own writes them. `--disable-log-stats` is no longer forced | R28, R30 | `async_inproc_client.py`, `async_llm.py`, `ft_sharded_frontend.py`, `instrumentator/metrics.py` |
| FT-43 | A context length that vLLM shortens by itself reaches every API thread | R29 | `async_inproc_client.py` |
| FT-44 | **Administration calls** (sleep, pause, cache resets, LoRA, weight updates) run between two steps on every engine, with stock's own code. They work from any API thread. One torch profiler records the whole process, where two used to collide | R31 | `async_inproc_client.py`, `async_llm.py`, `api_server.py` |
| FT-45 | The port opens when all API threads are ready, and every thread's start-up error is logged | R32 | `launcher.py`, `ft_threaded_api_server.py` |
| FT-46 | Each output thread copies its tokenizer at start-up, not in the first large batch. Eight picture loading threads per API thread, as on stock. An engine with nothing to run waits 1 ms instead of spinning | R33 | `output_processor.py`, `ft_sharded_frontend.py`, `media/connector.py`, `async_inproc_client.py` |

These two commits also touch the output threads (FT-37, FT-46), the model thread (FT-34) and the state kept per GPU (FT-40). They are counted here because they make the one-process server behave like stock.

### One bug fixed on 25 December 2026

Commit 57, in `compilation/wrapper.py`. Only with vLLM's compile cache switched off (`VLLM_DISABLE_COMPILE_CACHE=1`, not the default): vLLM ran the compiled model by exchanging the code of the model class's `forward` for the length of the call. Two engines in one process share that class, so one could run code compiled for the other GPU. Now each engine calls its own function. Found by reading. It was not seen to fail in 727 steps, the test forces the overlap and fails on the old code.

### Two improvements on 25 December 2026

Found because chats beside batch requests were slower than on stock with a 7B model on 2× H200, although nothing in the fork was busier. Both changes are in the way requests reach the engines.

| Commit | What it does | Why | Measured effect | Where |
|---|---|---|---|---|
| 59 | **A request with several prompts is divided evenly over the engines.** Its first prompt goes to the engine with the fewest requests in flight, as before, the others take the engines in turn | The number of requests in flight falls by more than a hundred when a large step ends. Following it for every prompt sent the next prompts to the engine that had just finished one, so only 45% of the batch requests were divided about evenly (all of them with the change, and on stock). The answer waits for the larger part | see below | `async_inproc_client.py`, `api_server.py` |
| 60 | **The step thread builds waiting requests while it waits for the GPU.** Between two steps it only admits them | Two steps are in flight. If the one that runs is short, the GPU has nothing to do until the next one is ready. From the end of a step to the next start with 128 or more new prompts: 10.5 ms before, 9.0 ms now, stock 9.4 | see below | `async_inproc_client.py`, `uniproc_executor.py` |

Together on 2× H200 with Qwen2.5-7B-Instruct-1M, tokens per second for 32 chats beside batch requests of 64 prompts, three rounds (`N8` in `scout/runner.py`):

| Batch requests | Stock | Before | Now |
|---|---|---|---|
| 8 clients that wait for their answers | 709 | 648 | 670 |
| 24 per second | 3,160 | 3,147 | 3,181 |
| 36 per second | 1,452 | 1,407 | 1,447 |

The batch prompts per second are the same in all three versions. Stock's rule for all models that are not mixtures of experts is to take the engines in turn for every prompt. That was tried and is worse where requests differ in size: with a long prompt every second beside the chats it lost 12% on the development machine. Asking the GPU all the time whether a step is done slows the thread that launches kernels by 3%, so it is asked every 20 µs.

## Patch 2: Output threads

| Part | What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|---|
| FT-06 | **One output thread per GPU, for each API thread,** turns tokens into text and logprobs, instead of the event loop | One Python loop could not keep up with two GPUs. A thread pool was tried first and lost to stock's layout on logprobs, about 30 against 44 req/s (FT-27) | In July it turned that loss into a lead in token gaps. Not measured alone since | on with two or more GPUs | commits 6, 51, 52; `v1/engine/ft_sharded_frontend.py` |
| FT-13 | A lock around each request's pending output | An output thread and an API thread changed it at the same time, and the server crashed under load | — | on | commit 9; `output_processor.py` |
| FT-14 | An API thread is no longer woken for output that is already gone | It then spun at full speed until the next token and blocked every other stream on that thread | Longest stall in a small test 51.9 → 1.4 ms. First token at LP20 with 128 requests: 24% sooner | on | commit 23; `output_processor.py` |
| FT-16 | **Each output thread has its own tokenizer copy** | All threads borrowed tokenizers from one queue, once per token | +23.6% throughput at LP20, 256 requests | on | commits 12, 33; `tokenizers/hf.py` |
| FT-27 | **With one API thread, a pool of up to 8 threads per GPU turns tokens into text and logprobs** | FT-06 gives each GPU one output thread, and none with a single GPU. One thread could not keep up with logprobs | H200, 20 logprobs, one GPU: 27.7 → 39.2 requests per second, in a longer repeat 28.0 → 40.7, slowest 1% of token gaps 1,019 → 396 ms. Costs CPU: 1.9 → 5.6 cores. No change without logprobs. RTX 2060, 20 logprobs: +21% at 64, +39% at 128 and +23% at 256 requests with one GPU, +9%, +42% and +70% with two. In July it was 30% slower than without it (two GPUs, 256 requests). FT-16 and FT-17 came later | on with one API thread since 23 December. Off with several, where it doubles the CPU use for no clear gain. `VLLM_FT_THREADED_OUTPUT=0` turns it off | commits 6, 49, 50; `v1/engine/output_processor.py`, `ft_config.py` |

## Patch 3: Several GPUs in one process

Stock has one GPU per process, so vLLM and PyTorch keep some GPU state once per process.

| Part | What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|---|
| FT-10 | Compiled code is cached per GPU | One engine loaded code compiled for the other GPU: "invalid argument" | — | on. Needed for vLLM's default `torch.compile` | commit 3; `compilation/backends.py`, `compilation/decorators.py` |
| FT-11 | CUDA graphs are tracked per GPU | Starting the second engine deleted the first one's graphs, and the server crashed when serving | — | on | commits 8, 31; `compilation/cuda_graph.py`, `compilation/breakable_cudagraph.py`, `worker/gpu_model_runner.py` |
| FT-12 | Each engine captures its graphs on its own GPU stream, in the newer model runner | The second engine captured on the first GPU's stream, so Qwen3 could not start on two GPUs | — | on. Found by the H200 run | commit 32; `worker/gpu/cudagraph_utils.py` |

## Patch 4: Keep the GIL off

One library that does not declare support for running without the GIL switches it back on for the whole process.

| Part | What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|---|
| FT-22 | vLLM's own C++ modules declare that they do not need the GIL | — | — | on | commit 26; `csrc/core/registration.h` |
| FT-23 | Hides three optional libraries that would turn it on (`cutlass`, `cudnn`, `cv2`) | — | — | on. To solve properly before Blackwell and video input | commit 27; `vllm/ft_gil_guard.py`, `vllm/__init__.py` |
| FT-24 | Loads the gRPC trace exporter and `fastsafetensors` only when they are used | — | — | on | commit 28; `tracing/otel.py`, `model_loader/weight_utils.py` |

## Patch 5: Count token ranks without `torch.compile`

| Part | What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|---|
| FT-18 | **Token ranks for logprobs are counted by a small GPU kernel** instead of a `torch.compile` helper | Each call to that helper stopped every Python thread twice. A workaround for a PyTorch and CPython problem, see part 2 | LP20, 128 requests, FT ÷ stock: 1.12 → 1.26 | on | commit 25; `sample/ops/logprobs.py` |

## Patch 6: Immortal shared objects

| Part | What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|---|
| FT-17 | **Shared Python objects are made "immortal" at start-up,** about 146,000 functions and descriptors | Without the GIL, threads that touch the same object slow each other down by updating its reference count. A workaround for a CPython problem, see part 2 | +4–6% in eager mode | on | commit 29; `v1/engine/ft_immortal.py` |

## Patch 7: A thread for the model

| Part | What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|---|
| FT-21 | **A separate thread runs the model,** so the next step is scheduled while the current one runs. It stays awake for 50 ms after each step | Scheduling and running took turns on one thread. While it slept, its CPU core slowed down | 128 → 128 with a one-layer model: 451 → 708 req/s. Eager +2–4%. Staying awake: first token 24.8 → 15.1 ms | on, except with speculative decoding | commit 30; `executor/uniproc_executor.py` |

## Patch 8: Hash long prompts on helper threads

| Part | What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|---|
| FT-20 | **Long prompts are hashed on helper threads,** four per GPU, from 2,048 tokens | The engine thread hashed 100K tokens itself, about 11 ms in which nothing else ran on that GPU | 100K cached + 128 → 16: 49 → 89 req/s | on | commit 35; `async_inproc_client.py`, `core.py` |

## Patch 9: Shared tokenizing threads

| Part | What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|---|
| FT-47 | **API threads share one pool of tokenizing threads,** and every prompt is its own job | vLLM tokenizes all prompts that wait at one API server in a row and returns them together. With 100K tokens and 8 users on a server, each waits 8 × 0.33 s. Users on a crowded API thread (FT-19) waited longest | RTX 2060, 2 API threads, 32 users, 100K token text cut to 7,900: slowest 1% of first tokens 2.57 and 2.26 s → 2.00 and 1.83 s with the same 2 threads, → 0.90 and 0.89 s with the default 5, and 17 → 38 req/s. Ordinary prompts: same speed. **2× H200,** 100K shared prefix as text, 32 users, `vllm bench serve`: 4 API threads 11.6 → 40.3 req/s (stock 11.6), 8 API threads 22.2 → 41.9 (stock 14.1). With only 4 tokenizing threads 13.8, so most of the gain is 16 threads instead of 4, and 21.5 CPU cores instead of 6.9 | on | commit 53; `renderers/ft_encode_pool.py`, `renderers/base.py`, `renderers/hf.py`, `ft_config.py` |

## Patch 10: Shared picture preparation

| Part | What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|---|
| FT-48 | **API threads share one picture processor:** its cache and its threads, one for each API thread until FT-49 | Each API server prepares pictures on one thread and keeps them in a cache of its own. A question that lands on another API server prepares the same picture again, about 50 ms for 1280x720, and a busy thread is not helped by an idle one | The picture step alone, 6 questions per picture (RTX 2060 machine, no GPU work): 2 API threads 124 and 122 → 223 and 216 questions/s, 8 API threads 157 and 155 → 571 and 573. Repeat pictures found in the cache: 80% → 100% and 30% → 100%. Memory with 8 API threads 22.2 → 14.4 GB. **2× H200,** Qwen3-VL-8B: new pictures 51.9 → 51.7 and 52.1 → 52.0 req/s with 2 and 8 API threads (full GPU, no loss), 6 questions about one picture 74.4 → 78.7 and 78.4 → 79.9, about 4 screenshots 9.6 → 9.8 and 11.7 → 14.0. With 2 API threads the median first token of a new picture is 10% later, the whole request is not | on | commit 54; `multimodal/ft_shared.py`, `multimodal/cache.py`, `multimodal/processing/processor.py`, `renderers/base.py`, `utils/ft_threads.py` |
| FT-49 | **Up to 8 threads prepare pictures,** also with fewer API threads: a quarter of the CPUs the server may use, at most 8 | With one or two API threads, one or two threads prepared all pictures. On the H200 with one GPU and one API thread that thread was busy 97 to 99% of the time, and the fork did 16 new pictures/s against stock's 20 to 21 | **2× H200,** 2 API threads, 2 → 8 threads: new pictures 51.7 → 52.0 req/s, 6 questions about one picture 78.7 → 81.6, about 4 screenshots 9.8 → 13.2. RTX 2060, one API thread, 1 → 8: 59 → 148 and 195 → 250 req/s where preparing is the limit, 0.998 and 0.990 (± 0.009) where the GPU is. **Costs:** on a full GPU the median answer can come later, 602 → 723 ms to the first token of a new picture on the H200 (the whole request is not later), 282 → 298 ms for a whole repeated question on the RTX 2060. 1 to 1.5 GB more memory on the H200, up to 6 GB on the RTX 2060 at 2.5 times the speed. **One API thread is not measured on the H200 yet** | on | commit 55; `ft_config.py` |

## Patch 11: No garbage from requests with several prompts

| What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|
| **When a request holds several prompts, their answers are merged without leaving garbage behind.** The merge now looks at a finished task's error instead of raising it | vLLM merges the answers of one request in `merge_async_iterators`. When a prompt had no more answers, the error that says so was raised inside that function. The error then held the function, the function held the task, and the task held the error, so Python could not free any of them without its garbage collector: about 3.5 objects per prompt. Stock leaves the same garbage, but regular Python collects it often and in small pieces. Free-threaded Python waits until new objects are a quarter of all objects, here about 1.2 million, and then stops the server for seconds | **2× H200,** 64 prompts per request, slowest request on the fork before → after, stock in brackets: Qwen3-0.6B with 4 API threads 4.06 → 0.20 s (0.25), with 8 7.10 → 0.20 s (0.43), embeddings 1.92 → 0.66 s (0.78), Qwen2.5-7B 4.44 → 0.49 s (0.73). Chats beside such requests stood still for up to 5.20 s, now 0.07 (0.04). With 8 API threads 13,163 → 15,443 prompts/s (13,879), all of it time that is no longer lost. No cost found on loads that never froze: 1.01, 1.00 and 0.995 | on, no switch | commit 56; `utils/async_utils.py` |

**What it does not cover:** a client that leaves in the middle of an answer still leaves garbage behind, on stock too. The cause is in `anyio`, a dependency. An error in the middle of an answer does as well.

## Patch 12: Launch kernels without shared lookups

| What it does | Why | Measured effect | State | Where |
|---|---|---|---|---|
| **The engines start their GPU operations without looking anything up in a cache that all threads share.** PyTorch's launcher gets the addresses of GPU tensors instead of the tensors. And the check whether a model parameter overrides torch functions is switched off during the forward pass, if no parameter does | vLLM records GPU graphs for steps of up to 512 tokens. In a larger step, and always in eager mode, Python starts every operation itself. PyTorch then asks every argument for its attributes by name and builds the name as a new string each time, about 1,300 times per model call. Python 3.14 keeps such lookups in one cache for all threads and recognises a name by its address, so a new string never matches and replaces another entry. With two engines, each thread kept throwing out the other's strings, which only the thread that made them may free, so they waited for each other under a lock | **2× H200,** Qwen3-0.6B, before → after, stock in brackets. The model call alone, with 16 chats and 48 new prompts in every step: 12.3 → 9.8 ms (9.1), in eager mode 14.1 → 12.1 ms (11.1). Servers with 4 API servers, averages of three repeats: 32 chats beside batch requests 10.9 → 13.1 per second (13.2), with 11% more batch prompts answered at the same time. 256 parallel chats 169 → 190 (187). 256 parallel one-token requests 4,323 → 4,706 per second (4,841). Batch requests alone 11,444 → 12,209 prompts/s (11,168). 32 chats alone and 4K-token prompts do not change, nor does Qwen2.5-7B, where the GPU is the limit | on | commit 58; `compilation/kernel_launch.py`, `compilation/decorators.py` |

**What it does not cover:** the model call still takes 8 to 9% longer than on stock. That part is spread over the reference counts of tens of thousands of shared objects. Tensor classes that override torch functions, such as torchao's quantized weights, keep the check. Python 3.16 fixes the cause itself with a cache per class.

## Every option and its default

`ft_config.py` sets the defaults when the GIL is off. An environment variable that is already set wins.

| Option | Default | Belongs to |
|---|---|---|
| `VLLM_FT_INPROC` | 1 | Patch 1. 0 gives stock's process layout |
| `VLLM_FT_INPROC_ENGINES` | `--data-parallel-size` | Patch 1 |
| `VLLM_FT_API_THREADS` | `--api-server-count` | Patch 1 |
| `VLLM_FT_FRONTEND_SHARDS` | one per GPU, none with a single GPU | Patch 2 |
| `VLLM_FT_THREADED_OUTPUT` | 1 with one API thread, else 0 | Patch 2 |
| `VLLM_FT_OUTPUT_THREADS` | 8 per GPU, fewer on small machines | Patch 2 |
| `VLLM_FT_OUTPUT_MIN_BATCH` | 16. Smaller batches stay on one thread | Patch 2 |
| `VLLM_FT_TOKENIZER_THREADLOCAL` | 1 | Patch 2 |
| `VLLM_FT_ENCODE_THREADS` | a quarter of the CPUs the server may use, at most 16, at least one per API thread. 0 gives vLLM's batching | Patch 9 |
| `VLLM_FT_MM_THREADS` | a quarter of the CPUs the server may use, at most 8, at least one per API thread. 0 gives each API thread its own thread and cache | Patch 10 |
| `VLLM_FT_IMMORTALIZE` | 1 | Patch 6 |
| `VLLM_FT_PREHASH_THREADS` | 4 per GPU. 0 turns it off | Patch 8 |
| `VLLM_FT_PREHASH_MIN_TOKENS` | 2048 | Patch 8 |
| `VLLM_FT_MODEL_THREAD` | 1, and 0 with speculative decoding | Patch 7 |
| `VLLM_FT_MODEL_THREAD_POLL_MS` | 50 | Patch 7 |
| `VLLM_FT_ALLOW_GIL_MODULES` | 0 | Patch 4. 1 stops hiding the three libraries |
| all others | off | experiment and profiling |

Patches 3, 5 and 11 have no switch.

## Experiment that is still in the code, switched off

| Part | Option | What it does | Why it is off |
|---|---|---|---|
| FT-29 | `VLLM_FT_FILLMASK_THRESHOLD` | Fills grammar masks for structured output in parallel, for smaller batches | 3.5–7 times faster in isolation. Its answers were checked (12 of 12 valid JSON), its speed in a server was not. **Worth a test** |

Code: FT-29 in commit 7 (`structured_output/__init__.py`).

## Profiling only

No effect unless profiling is on.

| Part | What it does | Where |
|---|---|---|
| FT-31 | Records how long every hand-over between processes or threads takes, on stock's layout and ours (`VLLM_TRACE_OUTPUT_STAGES` adds detail) | commits 13, 14, 17, 18, 19, 21, 22; `profiler/ipc_trace.py`, `shm_broadcast.py`, `profile/api_router.py`, `core.py`, `core_client.py`, `output_processor.py`, `multiproc_executor.py` |
| FT-32 | One profiler for the whole process, CPU and GPU (`VLLM_FT_PROFILE_PROCESS_WIDE`) | commits 17, 20; `async_llm.py`, `ft_threaded_api_server.py` |

## Patches to dependencies

All versions equal stock's, except `tokenizers`.

| Package | What was changed | Patch |
|---|---|---|
| Triton 3.6.0 | 13 changes in use, one more for its tests. Ten by Neil Schemenauer add locks where two threads could compile or launch the same kernel at once. Three are ours: declare that the GIL is not needed, fix a deadlock in the first of Neil's locks, and load compiled launchers one at a time | [`patches/triton-3.6.0/`](../patches/triton-3.6.0/) `0001`–`0014` |
| flash-attention | Builds on Python 3.14 (Neil Schemenauer), and declares that the GIL is not needed | [`patches/flash-attention/`](../patches/flash-attention/) `0001`, `0002` |
| openai-harmony 0.0.8 | Declares that the GIL is not needed | [`patches/openai-harmony/`](../patches/openai-harmony/) `0001` |
| cudnn-frontend 1.18.0 | Build fix only: it was built for the wrong Python | [`patches/cudnn-frontend/`](../patches/cudnn-frontend/) `0001` |
| opencv-python 5.1.0.95 | Build fix only, for free-threaded Python | [`patches/opencv-python-headless/`](../patches/opencv-python-headless/) `0001` |
| tokenizers | 0.23.1 instead of stock's 0.22.2, unpatched. The first release that is safe without the GIL. The version limit in transformers is relaxed for it | — |
| grpcio, fastsafetensors, tilelang | Rebuilt for free-threaded Python, unpatched | — |

## Known problems that need a patch

| Backlog | Problem | Plan |
|---|---|---|
| R14 | **Many clients that leave in the middle of an answer can still make garbage collection freeze the server.** FT only. The other source, requests with several prompts, is fixed by patch 11 | part 2, in `anyio` and CPython |
| H17 | On Qwen3-0.6B, chats beside requests of 64 prompts are slower than on stock: 11 against 15 chats/s on 2× H200 | explained 24 Dec: in steps too large for a recorded GPU graph, the model threads of two engines slow each other down. The same weakness as eager mode (P2-0) |
| R15 | The first output token of a long prompt decodes the whole prompt again, about 30 ms at 100K tokens. Stock 0.22.1 has it too, and vLLM 0.35.0 has fixed it | port upstream's fix |
| R18 | One thread prepares all pictures of an API thread, and memory faults slow it down with large pictures | several threads |
| R11 | API threads slow each other down on shared objects, more than FT-17 covers | part 2, in CPython |
| P2-0 | Eager mode is 13–18% behind stock | part 2, mostly PyTorch and CPython |

## Tried and taken out on 23 December 2026

The fork without them is as fast on the H200 and gives stock's answers ([RESULTS.md](h200_vlm_20261223/RESULTS.md), section 5). They are still in the commit history, and each was taken out by a commit of its own.

| Part | What it did | Why it went | Was in |
|---|---|---|---|
| FT-01 | Qwen2-VL loaded its slower image processor | written for transformers 4.57.1. Stock works without it on the same package versions | commit 1, removed by commit 41; `models/qwen2_vl.py` |
| FT-02 | Qwen2 models started without a field in their config | our transformers has the field | commit 2, removed by commit 42; `models/qwen2.py` |
| FT-03 | Fell back to PyTorch's sampler without FlashInfer | FlashInfer is installed on both sides. **Needed again if it ever is not** | commit 4, removed by commit 43; `topk_topp_sampler.py` |
| FT-04 | Loaded `mistral_common` only when used | it is installed on both sides. **Needed again if it ever is not** | commit 5, removed by commit 44; `tool_parsers/streaming.py` |
| FT-25 | `VLLM_FT_BLOCKING_CUDA_EVENT`: the engine thread slept while waiting for the GPU copy | no gain, and the CPU saving seen on the RTX 2060s is not there on the H200 | commit 7, removed by commit 45; `gpu_model_runner.py` |
| FT-26 | `VLLM_FT_SERIALIZE_SHARDS`: built streamed chunks on a thread pool | mostly worse: token gaps 19–40% longer | commits 7, 11, removed by commit 46; `ft_serialize.py`, `completion/serving.py`, `chat_completion/serving.py` |
| FT-28 | `VLLM_FT_COORD_ROUTING`, `VLLM_FT_FRONTEND_BACKLOG_WEIGHT`, `VLLM_FT_INPUT_DRAIN_MAX`: routed by estimated work | 6% in the first test, nothing in a longer repeat | commit 38, removed by commit 47; `async_inproc_client.py`, `ft_sharded_frontend.py` |
| FT-30 | `VLLM_FT_PROFILE_FRONTEND_ONLY`: profiled only the frontend | FT-32 profiles the whole process | commit 10, removed by commit 48; `async_llm.py` |

## Tests

`tests/v1/engine/test_ft_inproc.py` (commit 39, extended by commits 40, 47 and 50 to 60), 112 tests for FT-08, FT-09, FT-12, FT-20, FT-21, FT-27, FT-33 to FT-49 and patches 11 and 12. Undoing any one of the fixes FT-34 to FT-46 makes at least one fail. **No other part has a test of its own**, which matters most for the race fixes FT-13 to FT-15. The benchmark's answer checks (`scout/equiv.py`, `scout/dual.py`) cover the whole fork from outside.

## Change history

| Date | Change |
|---|---|
| Feb 2026 | FT-01, FT-02 |
| Apr–Jun 2026 | FT-03, FT-04, FT-10, Triton patches 1–10 |
| Jul 2026 | FT-05, FT-06, first version of FT-07, FT-11, FT-13, FT-15, FT-16, FT-25 to FT-27, FT-29, FT-30 |
| Aug 2026 | FT-28, FT-31, FT-32 |
| 15–16 Dec 2026 | FT-14, FT-17, FT-18, FT-19, first version of FT-21, FT-22 to FT-24, Triton patches 11–14, the other dependency patches |
| 22 Dec 2026 | FT-08, FT-09, FT-12, FT-20. FT-07 for any number of GPUs, FT-11 without its switch, FT-21 kept awake and on by default. FT-33 |
| 22 Dec 2026 | Test of the nine patches that look unused (FT-01 to FT-04, FT-25 to FT-28, FT-30) prepared, see [VLM_PLAN.md](VLM_PLAN.md) section 5. A copy of the fork without them is in `/work/vllm-ft-aligned/without9`, made by `patches/old/remove9.py` and saved as `old/remove-9-unused-patches.patch`. Nothing removed from the fork yet |
| 23 Dec 2026 | H200 result, see [RESULTS.md](h200_vlm_20261223/RESULTS.md): the fork without the nine is as fast and gives the same answers. FT-27 is worth keeping. The other eight can go |
| 23 Dec 2026 | **The eight removed** (user's yes). 31 tests pass. Checked against stock on the development machine: text on both GPUs 16 of 16 each, pictures 22 of 22, 20 logprobs 10 of 10 one at a time with FT-27 off and on |
| 23 Dec 2026 | **FT-27 on by default with one API thread,** first for one GPU, then for any number after tests on the RTX 2060s. A bug in it was fixed first: it built each request's first output before storing the cached-token count and the routed experts, so streams would have reported no cached tokens with 16 or more requests running. The H200 numbers are from before this fix, which moves two assignments |
| 23 Dec 2026 | **FT-34 to FT-38: six bugs fixed** (R19 to R24). 44 tests, each fix has one that fails without it. No change in speed, see [FT_BACKLOG.md](FT_BACKLOG.md) |
| 23 Dec 2026 | **FT-39 to FT-46: nine bugs fixed** (R25 to R33), 75 tests, checked on real servers against stock. **All work committed,** one commit per patch |
| 24 Dec 2026 | **FT-47: a shared pool of tokenizing threads,** found while looking for the slower first tokens of the second H200 run (H14). 81 tests, three of them fail when the pool is taken out or broken. Same answers as before and as stock |
| 24 Dec 2026 | **FT-48: a shared picture processor** (H15). 88 tests, nine ways of breaking it are each caught. Pictures prepared by 8 threads are bit for bit those of one thread, answers match stock as closely as stock matches itself |
| 24 Dec 2026 | **FT-47 and FT-48 measured on 2× H200** against stock and against the fork without them, 126 timed runs. Both stay on. Built from the public repositories, 88 tests pass there |
| 24 Dec 2026 | **FT-49: up to 8 picture threads by default** (H16), the user's decision after the H200 run. 89 tests, two of them fail with the old default. Answers match stock as closely as stock matches itself, with one and with two API threads |
| 24 Dec 2026 | **Commits regrouped into ten patches** (user's decision): a patch is one major change, and several commits can belong to it. Only titles changed, the code of every commit is the same. The commits with the old titles stay available as tag `ft-numbered-20261224` |
| 24 Dec 2026 | **Patch 11: no garbage from requests with several prompts** (R14), after 72 timed runs on 2× H200. 91 tests. One of the two new ones fails on the old code, and each of two wrong versions is caught. Answers match stock as closely as stock matches itself: 515 of 528 under load, stock against itself also 515 |
| 25 Dec 2026 | **Patch 12: kernels are launched without lookups that all threads share** (H17, and most of what made eager mode slow), found by counting every cache miss and lock wait in a copy of Python, and measured on 2× H200. 99 tests, eight of them new. Hidden states and sampled tokens are bit for bit the same as before, answers match stock as closely as stock matches itself: 513 of 528 under load, stock against itself 514. Commit 57 is a fix under patch 1, for a compile cache that is switched off |
| 25 Dec 2026 | **Requests are divided evenly over the engines, and built while the GPU works** (H18, two commits under patch 1), after 45 timed runs of a 7B model on 2× H200, and 24 of Qwen3-0.6B without a loss. 112 tests, 13 of them new, each of eleven deliberate breaks is caught. Answers match stock as closely as stock matches itself: 514 of 528 under load, stock against itself 517 |
