# Stock against vllm-ft

A benchmark that treats both sides alike: official models with real weights, the same requests, the same launch options, equal numbers of API servers (stock) and API threads (fork), and stock exactly as vLLM ships it. Build both sides first, see [`repro/README.md`](../../repro/README.md).

| File | What it does |
|---|---|
| `mkmachine.py` | Writes `machine.json`: CPU cores for the server and the client, KV cache size, models at pinned revisions |
| `fairness.py`, `test_fairness.py` | The gate. Nothing is timed and no table is printed unless stock is exactly as shipped and both sides match |
| `equiv.py`, `equiv_mm.py`, `dual.py` | Do both sides give the same answers? Run one before any timing. `equiv.py` and `dual.py` need two GPUs |
| `runner.py` | Starts each setup, runs its workloads, saves one line per run. Continues where it stopped |
| `pairs.py`, `analyze.py` | Tables, paired by repeat |
| `report.py` | What users feel in one run: slowest request, longest pause, seconds without an answer |
| `batch_answers.py` | The same answers for requests with many prompts, and for embeddings? |
| `gc_diag.py`, `gc_site/` | How often and how long garbage collection stops each process. Not for timing |
| `lcclient.py`, `mock_server.py`, `test_client.py` | The client that sends the requests, and the tests of its measurements |
| `paths.py` | Where the two environments and the models are |

`P2` is stock with two API servers, `FT2` the fork with two API threads. A stock setup is only ever compared with the fork at the same count.

## Workloads

The blocks are defined at the top of `runner.py`.

| Block | GPUs | Model | Workload |
|---|---|---|---|
| `V1` | all | Qwen3-VL-8B-Instruct | New pictures, repeated questions about the same pictures, document pages, text with pictures arriving |
| `V2` | one | Qwen3-VL-8B-Instruct | New pictures and repeated questions |
| `L1` | one | Qwen3-0.6B, or SmolLM2-360M on small GPUs | 20 logprobs per token |
| `B1` | all | Qwen2.5-7B-Instruct-1M | 100,000 cached tokens and a short new part |
| `G4`, `G8` | all | Qwen3-0.6B | 64 prompts per request, with 4 and 8 API servers, and chats beside such requests |
| `G7` | all | Qwen2.5-7B-Instruct-1M | 64 and 8 prompts per request, and plain requests |
| `N1`, `N7` | all | Qwen3-0.6B, Qwen2.5-7B-Instruct-1M | Chats beside batch requests, and loads with large steps |
| `N8` | all | Qwen2.5-7B-Instruct-1M | Chats beside batch requests: from clients that wait for their answers, and at a fixed rate, which is the same work on both sides |
| `GE` | all | Qwen3-Embedding-0.6B | Embeddings, 64 texts per request |

`B3` to `B5` use more models, which `mkmachine.py` does not list. Add them to its table first.

## Rules built in

- `runner.py` refuses any option on stock except the server count. Every file of stock's environment must match the checksum of its package.
- Every option that is not vLLM's default is listed in `fairness.py` with the reason, and both sides get it.
- Prompt counts are set once per workload, on the first setup, and reused for the others.
- Request number i has the same tokens on every server. Repeats use different tokens, so no run hits a cache filled by an earlier one, except for a prefix that is meant to be cached.
- Lengths vary between 80 and 100% of the nominal one, equally on both sides. With equal lengths, all streams end and restart together, and first-token time then depends on whether the engines happen to be in phase.
- Where vLLM's own `vllm bench serve` can express a workload, the `V*bench` blocks use it, unchanged, for both sides. `lcclient.py` covers what it cannot: follow-up questions about the same pictures, long prompts arriving among running streams, cache hits and several client processes.
- Prompts are text, so tokenizing is part of every measurement. It is work of the server's CPU, and for 100,000 tokens it takes about 0.3 s per request. `text=False` in `runner.py` sends token IDs instead.
- All connections open at once, as in `vllm bench serve`. Stock's API processes share one listening socket, so a few of them can take most connections, while the fork's threads each have their own. `--arrive` spreads the users out, to show how much of a difference comes from this.
- Every workload gets an untimed warm-up on every server, and the order of the setups reverses with every repeat.
- Server and client run on separate physical cores.
