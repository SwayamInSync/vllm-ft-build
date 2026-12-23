"""CPU cost of one request crossing stock's API->EngineCore boundary, next to the
CPU cost both designs pay anyway (JSON + pydantic parse of the HTTP body)."""
import json, statistics as st, time, sys
import torch
from vllm.v1.engine import EngineCoreRequest, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.serial_utils import MsgpackEncoder, MsgpackDecoder
from vllm.sampling_params import SamplingParams
from vllm.entrypoints.openai.completion.protocol import CompletionRequest

def med(fn, n):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return st.median(ts) * 1e6

def req(n, embeds=None):
    return EngineCoreRequest(request_id="r" * 40, prompt_token_ids=None if embeds is not None else [(i * 7919) % 49000 for i in range(n)],
        mm_features=None, sampling_params=SamplingParams(max_tokens=1), pooling_params=None,
        arrival_time=0.0, lora_request=None, cache_salt=None, data_parallel_rank=None, prompt_embeds=embeds)

print("python", sys.version.split()[0], "| median us per request")
print(f"{'payload':28s} {'KB':>9s} {'encode':>8s} {'decode':>8s} {'IPC codec':>10s} {'json+pydantic':>14s}")
for n in (8, 128, 1024, 8192, 32768):
    r = req(n); enc = MsgpackEncoder(); dec = MsgpackDecoder(EngineCoreRequest)
    frames = enc.encode(r); kb = sum(memoryview(f).nbytes for f in frames) / 1024
    reps = 400 if n < 8192 else 80
    e = med(lambda: enc.encode(r), reps); d = med(lambda: dec.decode([bytes(f) for f in frames]), reps)
    body = json.dumps({"model": "m", "prompt": r.prompt_token_ids, "max_tokens": 1, "stream": True}).encode()
    p = med(lambda: CompletionRequest(**json.loads(body)), reps)
    print(f"{'token ids, ' + str(n):28s} {kb:9.1f} {e:8.1f} {d:8.1f} {e + d:10.1f} {p:14.1f}")
for n, h in ((1024, 960), (1024, 3584), (4096, 3584)):
    t = torch.zeros(n, h, dtype=torch.float16); r = req(n, t)
    enc = MsgpackEncoder(); dec = MsgpackDecoder(EngineCoreRequest); frames = enc.encode(r)
    kb = sum(memoryview(f).nbytes for f in frames) / 1024
    e = med(lambda: enc.encode(r), 80); d = med(lambda: dec.decode([bytearray(memoryview(f)) for f in frames]), 80)
    print(f"{f'prompt_embeds {n}x{h}':28s} {kb:9.1f} {e:8.1f} {d:8.1f} {e + d:10.1f} {'-':>14s}")
print("\nper-step output message (LP0)")
for b in (1, 16, 256, 1024):
    o = EngineCoreOutputs(outputs=[EngineCoreOutput(request_id="r" * 40, new_token_ids=[i]) for i in range(b)])
    enc = MsgpackEncoder(); dec = MsgpackDecoder(EngineCoreOutputs); frames = enc.encode(o)
    e = med(lambda: enc.encode(o), 400); d = med(lambda: dec.decode([bytes(f) for f in frames]), 400)
    print(f"batch {b:5d}: encode {e:7.1f}  decode {d:7.1f}  total {e + d:7.1f} us")
