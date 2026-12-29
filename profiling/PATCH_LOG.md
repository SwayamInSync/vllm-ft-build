# vllm-ft patch log

What differs between stock vLLM 0.22.1 and our fork, in plain words. **Update it in the same sitting as any code change**, then run `python3 patch_log_check.py`, which fails if a changed file, an option, a commit or a patch file is missing here.

- **Base:** vLLM 0.22.1 (`0decac0d96`). **Source:** branch [`vllm-ft-v0.22.1`](https://github.com/SwayamInSync/vllm/tree/vllm-ft-v0.22.1). [`patches/vllm/`](../patches/vllm/) keeps every commit as a file with the same number.
- **A patch is one major change** and can take several commits. A commit's title names its patch, for example "Patch 10: …". Other titles start with "Profiling", "Experiment" or "Cleanup". A new major change gets the next number, 14. A fix goes under the patch it belongs to.
- **Rebuilt on 28 December 2026** after a review of every patch. The ideas stayed, most of the code is new. Commits 1 to 60 and their measurements are described in [PATCH_LOG_HISTORY.md](PATCH_LOG_HISTORY.md).
- **Authors:** Amineh Dadsetan and Neil Schemenauer wrote the first commits and nine of the Triton patches, SwayamInSync the rest.
- **How to build and test it:** [`repro/README.md`](../repro/README.md). **For users:** `docs/serving/free_threading.md` in the fork.

## The idea

vLLM starts a process for every engine and every API server, because the GIL lets only one thread of a process run Python. The processes serialize each request and each step's results to exchange them. Without the GIL, the fork runs all of them as threads of one process and passes references.

Everything that makes this work is in one package, `vllm/v1/threaded/`. The engines run stock's own loop, `EngineCoreProc`, and the API servers run stock's own server. About 770 lines in 50 other files change, mostly where vLLM keeps something once per process that every engine needs for itself. The rest of vLLM only knows one new field, `VllmConfig.threaded_layout`.

**One option:** `VLLM_USE_THREADED_SERVER`. Unset, one process is used wherever that is supported. 0 always uses processes, 1 fails if one process is not possible. Python has to be started with `PYTHON_GIL=0`.

## The path of one request

1. The connection arrives at one of several API server threads, each with its own listening socket (patch 1).
2. Shared threads tokenize the prompt (patch 9) and prepare its pictures (patch 10).
3. The API server picks the GPU with the fewest requests, or the one the request asks for (patch 1). The request takes its place in that engine's queue.
4. Another thread hashes the prompt. The engine keeps stepping meanwhile, and takes requests in their order of arrival (patch 8).
5. The engine thread schedules the step, and a model thread runs it (patch 7), with that GPU's own graphs and scratch memory (patch 3).
6. An output thread turns the tokens into text and wakes the API server once for all outputs of the step (patch 2).

## The thirteen patches

| Patch | Major change | In one line | Commits |
|---|---|---|---|
| 1 | [**Engines and API servers in one process**](#patch-1-engines-and-api-servers-in-one-process) (`threaded/__init__.py` explains the parts) | The port itself | 6, 15, 16, 24, 34, 36, 37, 39, 40, 51, 52, 57, 59, 60, 71, 74, 75, 80 |
| 2 | [**Output threads**](#patch-2-output-threads) | One thread per engine and API server turns tokens into text | 9, 12, 23, 33, 49, 50, 63, 64, 76, 77 |
| 3 | [**Several GPUs in one process**](#patch-3-several-gpus-in-one-process) | What vLLM keeps once per process exists once per GPU | 3, 8, 31, 32, 65, 66, 82 |
| 4 | [**Keep the GIL off**](#patch-4-keep-the-gil-off) | vLLM's own modules declare that they do not need it, and the server checks it | 26, 27, 28, 62, 67 |
| 5 | [**Count token ranks without `torch.compile`**](#patch-5-count-token-ranks-without-torchcompile) | Logprobs no longer stop every thread | 25, 68 |
| 6 | [**Immortal shared objects**](#patch-6-immortal-shared-objects-taken-out) | Taken out on 28 December 2026 | 29, 61 |
| 7 | [**A thread for the model**](#patch-7-a-thread-for-the-model) | The next step is scheduled while the current one runs | 30, 83 |
| 8 | [**Prepare requests on other threads**](#patch-8-prepare-requests-on-other-threads) | The engine keeps stepping while a long prompt is hashed | 35 |
| 9 | [**Shared tokenizing threads**](#patch-9-shared-tokenizing-threads) | Every prompt is its own job, for all API servers | 53 |
| 10 | [**Shared picture preparation**](#patch-10-shared-picture-preparation) | One cache and one set of threads for all API servers | 54, 55, 69 |
| 11 | [**No garbage from requests with several prompts**](#patch-11-no-garbage-from-requests-with-several-prompts) | The server no longer stands still while Python collects garbage | 56, 73 |
| 12 | [**Launch kernels without shared lookups**](#patch-12-launch-kernels-without-shared-lookups) | Two engines no longer wait for each other while they start GPU operations | 58, 70, 78, 79 |
| 13 | [**Record larger steps**](#patch-13-record-larger-steps) (not about free-threading) | Steps with more than 512 tokens no longer wait for Python on small models | 81 |

Patches 7, 8, 9 and 10 are part of the package and the renderer, so commit 71 holds their present form.

---

## Patch 1: Engines and API servers in one process

| Part | What it does | Where |
|---|---|---|
| **Layout** | Decides from the complete command line whether one process can serve it and with how many threads. Says why if it can not | `threaded/layout.py`, `config/threaded.py`, `config/vllm.py`, `envs.py`, `cli/serve.py` |
| **Server** | Loads the models and builds what the API servers share on the main thread, then starts the API servers. The first one stays on the main thread. That thread made all modules, classes and functions, and only the thread that made an object can count its references without atomic operations. They open the port together when all are ready. For a signal they close the port, let requests end within `--shutdown-timeout` or abort them, and only then the engines stop. A second Ctrl-C or a part that hangs ends the process | `threaded/server.py`, `launcher.py` |
| **Engine** | Stock's `EngineCoreProc` on a thread. Its input queue and output queue lead to other threads instead of sockets. Scheduling, administration calls, pausing and draining are stock's code. One thing differs: after a step that starts nothing, stock sleeps for 1 ms to hand over the GIL. The fork goes on at once, or waits until a request arrives, so with few users the GPU does not stand still | `threaded/engine.py` |
| **Client** | Stock's `AsyncMPClient` over the same queues. Picks the engine with the fewest requests, and divides the prompts of one request evenly | `threaded/client.py`, `threaded/async_llm.py`, `v1/engine/async_llm.py` |
| **State per thread or engine** | The forward context, rotary embeddings, grammar backends, HTTP sessions, HTTP metrics, media threads and the children of a request with several answers | `forward_context.py`, `ubatching.py`, `rotary_embedding/__init__.py`, `structured_output/__init__.py`, `connections.py`, `instrumentator/metrics.py`, `media/connector.py`, `parallel_sampling.py`, `compilation/wrapper.py`, `sched/output.py` |

**Processes are used instead** for tensor and pipeline parallelism, several nodes, external load balancers, expert parallelism, mixture-of-experts models with several engines (stock divides their experts among the engines), cache transfer and offloading, micro-batching, NUMA binding and weight offloading with several engines. The log names the reason.

## Patch 2: Output threads

Every API server has one thread per engine that turns tokens into text and logprobs. It alone touches the requests it handles, so it needs no locks, and the event loop never waits for it. All outputs of a step wake the event loop once. `threaded/output.py`

**The text of a token is decoded once** (`detokenizer_utils.py`). vLLM asks the tokenizer for the text of every single logprob. Until 28 December eight threads shared that work. Now one thread is enough. RTX 2060, SmolLM2-360M, 128 streams with 20 logprobs, one GPU and one API server: 85 → 128 requests/s with 3.3 instead of 5.4 CPU cores.

**The text of an answer starts from the end of its prompt** (`detokenizer.py`, `test_decode_stream_seed.py`). vLLM 0.22.1 decodes the whole prompt, twice, before the first token of an answer: 100 ms of CPU for a prompt of 100,000 tokens. The last few tokens are enough. This is upstream's [#67153](https://github.com/vllm-project/vllm/pull/67153), merged in November 2026, with its tests. **It is not a gain of free threading,** stock will have it too in a later version.

**The threads that tokenize share a vocabulary** (`tokenizers/hf.py`). Each needs truncation settings of its own, not a vocabulary of its own. 16 copies of Qwen3's tokenizer took 9.4 s and 950 MB, now each takes 3 ms and almost no memory. The token IDs are the same, and tokenizing is as fast.

**Each output thread has a vocabulary of its own.** `tokenizers` locks the vocabulary for every token it looks up. Eight threads that share one decode 1.9 million tokens per second, with copies of their own 7 to 8 million. The threads make their copies at the same time, at the start.

## Patch 3: Several GPUs in one process

Stock has one GPU per process, so vLLM keeps some GPU state once per process.

- **Streams and scratch memory** come from one small helper, `PerDevice`: `torch_utils.py`, `lora/layers/utils.py`, `attention/backends/flashinfer.py`, `flashinfer_mla.py`, `flashinfer_mla_sparse.py`, `cutlass_mla.py`, `mm_encoder_attention.py`, `worker/workspace.py`. Sleep mode leaves the memory of other GPUs alone: `cumem.py`, `cumem_allocator.cpp`.
- **CUDA graphs** are told apart by the engine's config and captured on the engine's own stream: `cuda_graph.py`, `breakable_cudagraph.py`, `gpu_model_runner.py`, `encoder_cudagraph.py`, `cudagraph_utils.py`, `gemma4.py`.

The compile cache needs no change any more, because every engine has an index of its own.

**An engine can compile a function while another one works** (`threaded/torch_backports.py`, 29 December). PyTorch 2.11 marks "somebody is tracing" once for the whole process. While one engine compiled a helper, every compiled function called by another engine failed, and its engine stopped. PyTorch marks it per thread since July 2026 ([#168999](https://github.com/pytorch/pytorch/pull/168999)). Until then the fork uses PyTorch's own setting to run the uncompiled function in that moment, with the same result. Usual requests never met this, because nothing is compiled while they are served. From the code, speculative decoding with several GPUs could. It was found with a stage of chapter 2 that lacks patch 5.

## Patch 4: Keep the GIL off

A library that does not declare support for free threading turns the GIL on for the whole process when it is imported. `PYTHON_GIL=0` prevents that, so the fork asks for it, checks the GIL when the server is ready and while it runs, and logs an error if it is on.

vLLM's own C++ modules declare that they do not need the GIL: `csrc/core/registration.h`, `cumem_allocator.cpp`, `spinloop.cpp`. DeepGEMM is only loaded for models that can use it: `deep_gemm_warmup.py`.

**Taken out:** hiding `cv2`, `cudnn` and `cutlass` from all of Python, and late imports of two libraries.

## Patch 5: Count token ranks without `torch.compile`

Every call into a function made by `torch.compile` stops all threads of free-threaded Python several times. For logprobs, a small GPU kernel counts the ranks instead, with the same result. `sample/ops/logprobs.py`, `sampler.py`. [PyTorch #209595](https://github.com/pytorch/pytorch/pull/209595), still open on 29 December, would remove the reason for it.

It has no effect on Qwen3 text models without quantization. Stock uses its newer model runner for them, which has a kernel of its own.

## Patch 6: Immortal shared objects (taken out)

It made 142,000 Python objects permanent, so that threads would not slow each other down on their reference counts. In vLLM's default mode it gained nothing (0.985 to 1.010 times the speed in 15 comparisons), it ran Python code while all threads were stopped, which could block the start for good, and it used internal functions of CPython.

## Patch 7: A thread for the model

`threaded/executor.py`. A separate thread builds and runs the model, so the engine schedules the next step meanwhile. It looks for work for 50 ms before it sleeps, because a core that sleeps clocks down. It gives the CPU to other threads if they need it, and never polls with the GIL on. It is not used for embeddings and speculative decoding, where steps do not overlap.

**The engine sleeps while the GPU works** (29 December). It asks the GPU every 50 µs whether the step has finished: `is_ready` in `outputs.py`, `gpu/async_utils.py` and `gpu_model_runner.py`. CUDA's own wait asks without a pause and keeps a core busy, which slows down the threads that launch steps and answer requests. That cost little while Python's launch was slower than the GPU. With patch 13 the engine waits in nearly every step. With 1,024 users and one-token requests, two H200s: 5,277 requests/s before patch 13, 5,178 with it, 5,271 when the engine sleeps. Chats need 6.7 instead of 7.8 cores at the same speed.

## Patch 8: Prepare requests on other threads

`threaded/engine.py`. A request takes its place in the engine's queue at once, and another thread hashes its prompt. The queue is empty for the engine until its first request is ready, so nothing overtakes. Before 28 December, long prompts and short ones took different ways and could overtake each other.

## Patch 9: Shared tokenizing threads

All API servers use one renderer, which prepares prompts on shared threads. Every prompt is a job of its own, as in upstream since [#45759](https://github.com/vllm-project/vllm/pull/45759). A request with many prompts has at most twice as many of them waiting as there are threads, so others are not held up. `renderers/base.py`, `renderers/hf.py`, `async_utils.py`

## Patch 10: Shared picture preparation

All API servers share one processor, one cache and up to eight threads. A request keeps the pictures it has found, even if others push them out of the cache. If several requests bring the same new picture, it is prepared once. `multimodal/cache.py`, `multimodal/registry.py`, `processing/processor.py`, `utils/cache.py`, `interns1.py`

## Patch 11: No garbage from requests with several prompts

vLLM merges the answers of one request in a function that used to leave reference cycles behind. Free-threaded Python collects them rarely and then stops the server for seconds. Now nothing is left, whether the request succeeds or fails. `async_utils.py`. A client that leaves in the middle of a plain answer still leaves some, through `anyio`.

## Patch 12: Launch kernels without shared lookups

PyTorch looks up attributes by name in every GPU operation that Python starts, and makes a new string for the name each time. Free-threaded Python keeps such lookups in one cache for all threads and compares names by address, so these never match. Each one takes the slow way and throws out another entry. [PyTorch #210098](https://github.com/pytorch/pytorch/pull/210098) removes the cause in a later version than the one that vLLM 0.22.1 uses. Until then:

- **The launcher gets addresses instead of tensors** (`threaded/torch_backports.py`), so it does not look for `data_ptr`. Also with one engine since 28 December: without it, 16 users with one-token requests got 7% fewer answers on an H200.
- **Compiled code gets plain tensors instead of vLLM's parameters** (`piecewise_backend.py`), so PyTorch does not look for `__torch_function__`. The classes of the parameters only matter while the weights are loaded.
- **vLLM's parameters no longer override torch functions.** The method did nothing, but torch called it for every operation. Upstream deleted it in [#63785](https://github.com/vllm-project/vllm/pull/63785). `parameter.py`

With several engines, `torch_backports.py` also makes compiled helper functions safe for several threads.

**Taken out:** switching PyTorch's checks for overridden functions off during the whole forward pass. It broke mixture-of-experts models.

## Patch 13: Record larger steps

**The only patch that has nothing to do with free-threading.** Stock has options for it, `--cudagraph-capture-sizes` and `cudagraph_mode`, and would probably gain from them as well. We have not measured that, because we compare with stock as it is shipped. Any text about the fork's speed on small models has to say so.

vLLM records the GPU operations of a step once and replays them later (CUDA graphs), but only for steps of up to 512 tokens. In a larger step Python launches every operation. For Qwen3-0.6B on an H200 this takes 9 to 13 ms, almost regardless of the size, while the GPU needs 2 to 8 ms for up to 4,000 tokens. Every request in the step waits for it. Chats beside batch requests suffer most, because then nearly every step holds a prompt.

- **The engine finds the useful sizes by itself** (`compilation/cuda_graph.py`). At start it times a few steps, from small to large, and records graphs up to the size at which the GPU needs longer than the launch. That is about 3,800 tokens for Qwen3-0.6B on an H200. Qwen2.5-7B stops at the first try, so it keeps the graphs it had. The search takes about a second.
- **Whole steps in one graph with the newer model runner** (Qwen3 and others), so that Python does not launch the attention either. The older runner (Qwen2.5, Llama) keeps vLLM's default mode. Its whole-step mode gives wrong answers with FlashAttention 3, also in untouched vLLM 0.22.1.
- **Off** for mixture-of-experts models, with speculative decoding, or if one of vLLM's options about graphs is set. The option is `-cc.cudagraph_for_every_step`. For users: `docs/design/cuda_graphs.md`.

**Measured on 2× H200** with the engine that sleeps while the GPU works (patch 7), 15 loads, three starts each, against the fork right before this patch. Qwen3-0.6B: chats beside 8 waiting batch clients 2.0 times and their batch prompts 1.2 times, 20 logprobs 1.37, chats 1.22, one-token requests from 16 users on one GPU 1.15. One-token floods from 1,024 users 0.99, within the spread. The 7B, pictures and embeddings do not change, because their steps are limited by the GPU.

`config/compilation.py`, `config/vllm.py`, `gpu/cudagraph_utils.py`, `gpu/input_batch.py`, `gpu/model_runner.py`, `gpu_model_runner.py`, `flash_attn.py`, `flashattn_mla.py`

## Profiling

- `profiler/wrapper.py`, `gpu_worker.py` (commit 72): the PyTorch profiler records all threads in one trace. Python stacks are off without the GIL, because PyTorch crashes with them.
- **Taken out:** the span recorder in the hot loops (commits 13, 14, 17, 18, 19, 20, 21, 22) and the older options (commits 10, 48).

## Experiments, all taken out

The first workarounds and some experiments came and went in commits 1, 2, 4, 5, 7, 11, 38, 41, 42, 43, 44, 45, 46 and 47. See the history.

## Patches to dependencies

All versions equal stock's, except `tokenizers`.

| Package | What was changed | Patch |
|---|---|---|
| Triton 3.6.0 | 13 changes in use, one more for its tests. Nine by Neil Schemenauer add locks where two threads could compile or launch the same kernel at once. Four are ours: declare that the GIL is not needed, fix a deadlock in the first of Neil's locks, load compiled launchers one at a time, and recover from a failed launch without breaking torch.compile's worker processes. The AMD code is declared safe but was never tested | [`patches/triton-3.6.0/`](../patches/triton-3.6.0/) `0001`–`0014` |
| flash-attention | Builds on Python 3.14 (Neil Schemenauer), and declares that the GIL is not needed | [`patches/flash-attention/`](../patches/flash-attention/) `0001`, `0002` |
| openai-harmony 0.0.8 | Declares that the GIL is not needed | [`patches/openai-harmony/`](../patches/openai-harmony/) `0001` |
| transformers 4.57.6 | Allows tokenizers 0.23.1. Only the version limit | [`patches/transformers/`](../patches/transformers/) `0001` |
| cudnn-frontend 1.18.0 | Build fix only: it was built for the wrong Python | [`patches/cudnn-frontend/`](../patches/cudnn-frontend/) `0001` |
| opencv-python 5.1.0.95 | Build fix only, for free-threaded Python | [`patches/opencv-python-headless/`](../patches/opencv-python-headless/) `0001` |
| tokenizers | 0.23.1 instead of stock's 0.22.2, unpatched. The first release that is safe without the GIL | — |
| grpcio, fastsafetensors, tilelang | Rebuilt for free-threaded Python, unpatched | — |

## Tests

`tests/v1/threaded/` has about 100 tests without a GPU or a model:

| File | What it covers |
|---|---|
| `test_server.py`, `serve_fake.py` | The layout for each kind of command line, and a real server process with fake engines: start, stop, signals, failures |
| `test_engine.py`, `threaded/utils.py` | The engines and their queue, how requests are divided, output threads, pausing, aborts, a dead engine |
| `test_renderer.py` | Shared tokenizing, the window for large requests, the picture cache |
| `test_executor.py` | The model thread |
| `test_shared_state.py` | State per GPU and per engine, compiled functions called from several threads |

`tests/v1/cudagraph/test_graph_for_every_step.py` covers patch 13. More are in `test_async_utils.py` and `test_batched_count_greater_than.py`. vLLM's own tests give the same results as on an untouched copy. [`checks/`](checks) compares real servers with stock: every kind of request, metrics, traces, KV events, LoRA, sleeping, pausing, streamed prompts, embeddings, speculation, eager mode and a mixture-of-experts model.

## Change history

| Date | Change |
|---|---|
| Feb to 26 Dec 2026 | See [PATCH_LOG_HISTORY.md](PATCH_LOG_HISTORY.md) |
| 28 Dec 2026 | **Review of all patches, then rebuilt.** One package around stock's engine loop instead of modules between stock's classes, one option instead of eighteen, 770 changed lines in stock's files instead of 4,500. Patch 6, the hidden modules, the span recorder and the last experiment are out. Compared with the fork before, on 2× RTX 2060 and with five kinds of load, nothing got slower |
| 29 Dec 2026 | **Patch 13:** graphs for steps that take longer to launch than to run. The engine sleeps while the GPU works (patch 7), and compiled functions no longer fail while another engine compiles (patch 3). All 15 loads measured on 2× H200: no load is measurably slower than before, and every one is faster than stock. Report: `h200_gap_20261229/REPORT.md` (private) |
