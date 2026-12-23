"""GPU milliseconds per request on H200 and B200 for long cached prompts, to set against the engine's CPU milliseconds.

A lower bound on GPU work, not a prediction of throughput: attention over the cached context during prefill of the
new tokens, plus reading the KV cache once per output token. MLP, MoE and small kernels are left out.
Efficiencies are assumptions. The memory one is close to a measurement: Qwen2.5-7B at c1 on the H200 (4.95 ms per step,
17 Dec) reads its weights at 64% of peak. The scouting session replaces both with measured numbers.
"""
GPUS = {"H200": (989e12, 4.8e12), "B200": (2250e12, 8.0e12)}  # dense BF16 FLOP/s and memory bytes/s, vendor peak
FLOP_EFF, MEM_EFF = 0.5, 0.7
MODELS = {  # full-attention layers, query heads x head dim, KV heads x head dim
    "Qwen3-0.6B": (28, 16 * 128, 8 * 128),
    "Qwen2.5-7B": (28, 28 * 128, 4 * 128),
    "gpt-oss-20b": (12, 64 * 64, 8 * 64),
    "gpt-oss-120b": (18, 64 * 64, 8 * 64),
    "Qwen3-30B-A3B": (48, 32 * 128, 4 * 128),
}


def gpu_ms(model, gpu, cached, new, out):
    layers, qdim, kvdim = MODELS[model]
    flops, mem = GPUS[gpu]
    prefill = 4 * new * (cached + new / 2) * qdim * layers / (flops * FLOP_EFF)
    decode = out * (cached + new + out / 2) * layers * 2 * kvdim * 2 / (mem * MEM_EFF)
    return prefill * 1e3, decode * 1e3


if __name__ == "__main__":
    for cached, new, out in ((100_000, 875, 16), (100_000, 875, 214), (100_000, 128, 16), (32_000, 256, 16), (142_000, 5_000, 444)):
        print(f"\n{cached:,} cached + {new:,} new -> {out}: GPU ms per request (prefill attention + KV reads)")
        for m in MODELS:
            print(f"  {m:14s} " + "   ".join(f"{g}: {sum(p):6.1f} ({p[0]:.1f}+{p[1]:.1f})" for g in GPUS for p in [gpu_ms(m, g, cached, new, out)]))
