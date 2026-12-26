# Reproduce vllm-ft

vllm-ft is vLLM 0.22.1 changed to run on free-threaded Python: the API servers and the engines are threads of one process, where stock vLLM uses separate processes. These scripts build both sides at the same package versions, check them, and compare them.

| | Stock | vllm-ft |
|---|---|---|
| vLLM | 0.22.1 from PyPI, untouched | [branch `vllm-ft-v0.22.1`](https://github.com/SwayamInSync/vllm/tree/vllm-ft-v0.22.1), 60 commits on 0.22.1 |
| Python | CPython 3.14.6 with the GIL | CPython 3.14.6 free-threaded, GIL off |
| Packages | as `pip install vllm==0.22.1` gives them, pinned in [`packages.txt`](packages.txt) | the same versions, except tokenizers 0.23.1 (stock's 0.22.2 is not thread-safe) |
| Installed as | a package | a package |

The 60 commits belong to twelve patches, each one major change: [`profiling/PATCH_LOG.md`](../profiling/PATCH_LOG.md). The same commits are kept as files in [`patches/vllm`](../patches/vllm).

## 1. What you need

- Linux on x86-64 with one or more NVIDIA GPUs. An H200 or another GPU with FlashAttention support for benchmarks, any recent one for the checks.
- The CUDA 13.1 toolkit, the version these builds were tested with. NVIDIA's package `cuda-toolkit-13-1` installs it next to other versions; then set `CUDA_HOME=/usr/local/cuda-13.1`. The default is `/usr/local/cuda`.
- [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs/). uv downloads both Pythons.
- `apt-get install -y git curl patch build-essential pkg-config libnuma-dev zlib1g-dev ninja-build ccache`. ccache is optional.
- About 45 GB of free disk while building, and 8 GB of memory per compile job. The number of jobs is chosen from the memory.

## 2. Build

```bash
git clone -b ft-inproc-serving https://github.com/SwayamInSync/vllm-ft-build.git
```

```bash
cd vllm-ft-build && ./repro/build_stock.sh && ./repro/build_ft.sh
```

Everything goes into `env/stock` and `env/ft`. Set `STOCK_DIR` or `FT_DIR` for other places. The GPU code is compiled for the GPUs in the machine. To build for another type, set `TORCH_CUDA_ARCH_LIST`, for example `9.0` for an H200.

`build_stock.sh` ends by comparing every file with the checksums of its package. `build_ft.sh` ends by checking the package versions, that the installed fork equals its source commit, and that no module turns the GIL on.

With empty caches the fork took 35 to 40 minutes, on 64 CPU threads with 251 GB of memory and on an H200 machine with 88 threads. It compiles Triton, eight smaller packages and vLLM's own GPU code. Running the script again continues where it stopped.

## 3. Test

```bash
./repro/run_tests.sh
```

These are the fork's own 112 tests, on the CPU. To compare the features around plain requests (metrics, traces, LoRA, sleep, pausing, streaming input), see [`profiling/checks`](../profiling/checks).

## 4. Compare with stock

```bash
cd profiling/scout && P=../../env/stock/.venv/bin/python
```

```bash
$P mkmachine.py machine.json --models 0.6B,VL8B --download
```

```bash
$P equiv_mm.py machine.json 0.6B out/answers --text-only
```

```bash
$P runner.py machine.json out/run --blocks L1,V1,V2 && $P pairs.py out/run
```

On a small GPU use `--models 360M --kv-gb 2` and `--blocks L1`. Qwen3-0.6B does not work there under load: on an RTX 2060 FlashInfer's prefill kernel fails with "invalid argument", on stock and the fork alike.

`equiv_mm.py` checks that both sides give the same answers. `runner.py` times them and refuses to start if stock is not exactly as shipped or if the two sides differ in any setting. [`profiling/scout/README.md`](../profiling/scout/README.md) explains the workloads and the rules.

## 5. Run a server

```bash
PYTHON_GIL=0 VLLM_USE_DEEP_GEMM=0 FLASHINFER_WORKSPACE_BASE=$PWD/env/ft/fi-workspace env/ft/.venv/bin/vllm serve Qwen/Qwen3-0.6B
```

Start it by its path like this, on stock too. FlashInfer compiles kernels at the first start, with the first `nvcc` on the path or else the one in `/usr/local/cuda`. An activated environment puts NVIDIA's `nvcc` 13.5 package first, which does not fit the headers FlashInfer brings, and the server does not start. This is a problem of the stock packages.

The normal vLLM options apply. `--data-parallel-size` sets the number of GPUs and `--api-server-count` the number of API threads. DeepGEMM is switched off because its module turns the GIL on; only FP8 and DeepSeek models use it.

## 6. Change the fork

```bash
./repro/build_ft.sh --dev
```

This installs the fork from `env/ft/vllm`, so that Python changes take effect at once. A patch is one major change and can take several commits, so start the commit's title with the patch it belongs to (`Patch 9: ...`). After a commit:

1. Run `patches/make_patches.sh`. It writes the files again and checks that they rebuild the fork.
2. Describe the change in `profiling/PATCH_LOG.md` and run `python3 profiling/patch_log_check.py`.
3. Compare the speed of the builds before and after with `profiling/checks/speed.py`.
4. Push the fork's branch, then put its new commit into `FORK_COMMIT` in `repro/build_ft.sh`.

Run `build_ft.sh` without `--dev` again before measuring. The results are measured with the package, installed as stock is.

## Known limits

- Many clients that leave in the middle of an answer can make garbage collection stop the fork's server for seconds. Stock does not have this problem. The other cause, requests with several prompts, was fixed by patch 11.
- With one API thread and new, large pictures the fork was slower than stock until patch 10. The fix has not been measured on an H200 yet.
- Eager mode (`--enforce-eager`) is slower than stock.
- With a mixture-of-experts model on several GPUs, stock couples the GPUs and uses another kernel than on one GPU. The fork's engines are independent and use the one-GPU kernel. Name this when comparing such runs.
- Expert parallelism, Ray, micro-batching, KV transfer and KV offloading fall back to stock's process layout.
- cuDNN, CuTe-DSL and OpenCV are hidden while the GIL is off, because their modules would turn it on. The fork's OpenCV is also built without FFmpeg. Video input does not work yet.
- Mixture-of-experts models crash on H200 with the kernel vLLM picks for one GPU, on stock and on the fork alike. The segfault is in FlashInfer 0.6.11.post2's CUTLASS kernel, compiled here with CUDA 13.1. On several GPUs stock picks the Triton kernel and works, while the fork's engines keep the one-GPU kernel and crash. Start the fork with `--moe-backend triton`: it then gives the answers of stock on one GPU, with one GPU and with two (OLMoE-1B-7B).
- FlashInfer compiles its mixture-of-experts kernels at the first start, with one job per CPU thread. That ran out of 334 GB of memory when two servers did it at once. Start one server first and set `MAX_JOBS`, which FlashInfer reads.
