# Server checks against stock

They start real servers and compare the fork with stock. They do not measure speed, and the stand-in models are never used for benchmarks. Each server needs about 2 GB of memory per GPU.

| File | What it compares |
|---|---|
| `make_models.py` | Writes a small random mixture-of-experts model and two random LoRA adapters. Run it once, first |
| `features.py` | Metrics, traces, KV events, LoRA, cache resets, sleep and wake, three ways of pausing, automatic context length, the mixture-of-experts model |
| `stream.py` | Requests whose prompt arrives in pieces |

```bash
P=../../env/stock/.venv/bin/python
```

```bash
$P make_models.py && $P features.py P2 0,1 9000 /tmp/p2.json && $P features.py FT2 0,1 9000 /tmp/ft2.json && diff /tmp/p2.json /tmp/ft2.json
```

Start-up times, memory figures and the state of requests at the moment of a pause differ from run to run. The answers must not.
