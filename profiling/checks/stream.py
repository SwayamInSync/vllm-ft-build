"""Streaming input through AsyncLLM: chunks sent while the previous one is still generating and after it finished.
Run with either Python: stream.py ENGINES. For the fork set PYTHON_GIL=0, which makes it build the engines as the threaded server does. Compare the two RESULT lines"""
import asyncio, sys, os, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scout")); from paths import small_model
n = int(sys.argv[1])
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM
try: from vllm.engine.protocol import StreamingInput
except ImportError: from vllm.v1.engine.async_llm import StreamingInput
BASE = small_model()
def threaded(engine_args):
    """The fork's engine as its server builds it, for one API server."""
    from vllm.config.threaded import ThreadedLayout
    from vllm.renderers import renderer_from_config
    from vllm.v1.threaded.async_llm import ThreadedAsyncLLM
    from vllm.v1.threaded.engine import EnginePool
    from vllm.v1.threaded.executor import executor_class_for
    config = engine_args.create_engine_config(); config.threaded_layout = ThreadedLayout(engines=n, api_servers=1)
    pool = EnginePool(config, executor_class_for(config), log_stats=False); pool.start()
    return ThreadedAsyncLLM(engine_args, pool, renderer_from_config(config), None, 0, 1)
async def main():
    engine_args = AsyncEngineArgs(model=BASE, max_model_len=2048, kv_cache_memory_bytes=300_000_000, gpu_memory_utilization=.28, max_num_seqs=32, enforce_eager=True, disable_log_stats=True, data_parallel_size=n)
    llm = threaded(engine_args) if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled() else AsyncLLM.from_engine_args(engine_args)
    tok = llm.get_tokenizer(); chunks = ["The capital of France is", " a city with many museums. The capital of Spain is", " also known for its food. The capital of Italy is"]
    async def session(i, wait):
        async def feed():
            for c in chunks: yield StreamingInput(prompt=dict(prompt_token_ids=tok.encode(c))); await asyncio.sleep(wait)
        out, why = [], []
        async for o in llm.generate(feed(), SamplingParams(max_tokens=8, temperature=0, ignore_eos=True, output_kind=RequestOutputKind.DELTA), f"s{i}-{wait}"):
            out += o.outputs[0].token_ids; why.append(o.outputs[0].finish_reason)
        return out, sum(w is not None for w in why)
    async def noise(i):
        async for _ in llm.generate(dict(prompt_token_ids=[7 + i] * 20), SamplingParams(max_tokens=150, temperature=0, ignore_eos=True), f"n{i}"): pass
    res = {}
    for wait in (0.0, 0.4):
        bg = [asyncio.create_task(noise(i + int(wait * 100))) for i in range(6)]
        try: r = await asyncio.wait_for(asyncio.gather(*(session(i, wait) for i in range(6)), return_exceptions=True), 40)
        except TimeoutError: r = ["hung after 40 s"]
        res[f"next chunk after {wait} s"] = dict(ok=sum(isinstance(x, tuple) for x in r), distinct_answers=len({str(x[0]) if isinstance(x, tuple) else repr(x)[:120] for x in r}), first=str(r[0])[:200])
        for b in bg: b.cancel()
        await asyncio.gather(*bg, return_exceptions=True)
    print("RESULT", json.dumps(res)); sys.stdout.flush(); llm.shutdown(); os._exit(0)
if __name__ == "__main__": asyncio.run(main())
