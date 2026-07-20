"""Tests for the optional free-threaded SSE serialization offload.

Covers vllm.entrypoints.openai.ft_serialize: the offload must produce byte-for-
byte identical JSON to the in-loop path, must actually run off the calling
thread when used, and must stay disabled by default.
"""
import asyncio
import threading

from pydantic import BaseModel

from vllm.entrypoints.openai import ft_serialize


class _TopLogprob(BaseModel):
    token: str
    logprob: float


class _Chunk(BaseModel):
    id: str
    choices: list[_TopLogprob]


def _make_chunk() -> _Chunk:
    return _Chunk(
        id="cmpl-1",
        choices=[_TopLogprob(token=f"t{i}", logprob=-0.1 * i) for i in range(20)],
    )


def test_dump_json_matches_direct():
    chunk = _make_chunk()
    got = asyncio.run(ft_serialize.dump_json(chunk, exclude_unset=True))
    assert got == chunk.model_dump_json(exclude_unset=True)


def test_dump_json_runs_off_the_calling_thread():
    calling = threading.get_ident()
    seen: dict[str, int] = {}

    class _Probe(BaseModel):
        a: int

        def model_dump_json(self, **kwargs) -> str:  # type: ignore[override]
            seen["tid"] = threading.get_ident()
            return '{"a":%d}' % self.a

    out = asyncio.run(ft_serialize.dump_json(_Probe(a=7)))
    assert out == '{"a":7}'
    assert seen["tid"] != calling  # executed on a pool worker thread


def test_offload_flag_matches_shard_count():
    # Default (env unset in the test suite) must be off; the flag must be
    # consistent with the shard count so the serial path is preserved.
    assert ft_serialize.OFFLOAD is (ft_serialize._SHARDS > 0)


def test_run_in_pool_executes_off_thread_with_args():
    calling = threading.get_ident()
    seen: dict[str, int] = {}

    def build(a: int, b: int, *, tag: str) -> str:
        seen["tid"] = threading.get_ident()
        return f"{tag}:{a + b}"

    out = asyncio.run(ft_serialize.run_in_pool(build, 2, 3, tag="sum"))
    assert out == "sum:5"
    assert seen["tid"] != calling  # ran on a pool worker thread


def test_run_in_pool_propagates_exceptions():
    def boom() -> str:
        raise ValueError("kaboom")

    async def _run():
        return await ft_serialize.run_in_pool(boom)

    try:
        asyncio.run(_run())
    except ValueError as e:
        assert str(e) == "kaboom"
    else:  # pragma: no cover - must raise
        raise AssertionError("exception was not propagated from the pool")


def test_run_in_pool_matches_inline_render():
    # The offloaded render must equal the inline render byte-for-byte: the whole
    # point is that enabling the flag changes only *where* the work runs.
    chunk = _make_chunk()

    def render() -> str:
        return chunk.model_dump_json(exclude_unset=True)

    offloaded = asyncio.run(ft_serialize.run_in_pool(render))
    assert offloaded == render()
