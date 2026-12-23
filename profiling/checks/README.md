# Server checks against stock

They start real servers and compare the fork with stock. The benchmark is in [`scout`](../scout); nothing here is a benchmark result, and the stand-in models are never used for one. Each server needs about 2 GB of memory per GPU.

| File | What it compares |
|---|---|
| `make_models.py` | Writes a small random mixture-of-experts model and two random LoRA adapters. Run it once, first |
| `features.py` | Metrics, traces, KV events, LoRA, cache resets, sleep and wake, three ways of pausing, automatic context length, the mixture-of-experts model |
| `stream.py` | Requests whose prompt arrives in pieces |
| `speed.py` | The speed of two builds of the fork, side by side, for before and after a change |

```bash
P=../../env/stock/.venv/bin/python
```

```bash
$P make_models.py && $P features.py P2 0,1 9000 /tmp/p2.json && $P features.py FT2 0,1 9000 /tmp/ft2.json && diff /tmp/p2.json /tmp/ft2.json
```

Start-up times, memory figures and the state of requests at the moment of a pause differ from run to run. The answers must not. One exception: with several GPUs, stock runs the mixture-of-experts model with its Triton kernel, because it couples the GPUs for such models. The fork's engines are independent and use FlashInfer's CUTLASS kernel, as stock does on one GPU. Compare those answers on one GPU, `P1` with `FT1`.
