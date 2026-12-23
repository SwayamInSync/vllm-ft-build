import asyncio
import threading

import pytest


def test_inproc_client_rejects_multi_api_contract():
    from vllm.v1.engine.async_inproc_client import AsyncInprocClient

    with pytest.raises(ValueError, match="supports exactly one API process"):
        AsyncInprocClient(
            vllm_config=None,
            executor_class=None,
            log_stats=False,
            client_count=2,
            client_index=0,
        )


@pytest.mark.parametrize("value, expected", (("1", 1), ("2", 2), ("8", 8)))
def test_ft_api_thread_count(monkeypatch, value, expected):
    from vllm.entrypoints.openai.ft_threaded_api_server import (
        get_ft_api_thread_count,
    )

    monkeypatch.setenv("VLLM_FT_API_THREADS", value)
    assert get_ft_api_thread_count() == expected


@pytest.mark.parametrize("value", ("0", "-1", "bad"))
def test_ft_api_thread_count_rejects_invalid_values(monkeypatch, value):
    from vllm.entrypoints.openai.ft_threaded_api_server import (
        get_ft_api_thread_count,
    )

    monkeypatch.setenv("VLLM_FT_API_THREADS", value)
    with pytest.raises(ValueError, match="VLLM_FT_API_THREADS"):
        get_ft_api_thread_count()


def test_process_wide_profiler_control_runs_on_main_thread():
    from vllm.v1.engine import async_llm

    calls = []

    class Profiler:
        def start(self):
            calls.append(("start", threading.get_ident()))

        def stop(self):
            calls.append(("stop", threading.get_ident()))

    broker = object.__new__(async_llm.FTProcessWideProfilerBroker)
    broker.profiler = Profiler()
    broker._commands = async_llm.queue.Queue()
    broker._closed = False
    completed = threading.Event()

    def request_control():
        async def control():
            await broker.control(start=True)
            await broker.control(start=False)

        asyncio.run(control())
        completed.set()

    thread = threading.Thread(target=request_control)
    thread.start()
    main_thread_id = threading.get_ident()
    while not completed.wait(timeout=0.01):
        broker.process_pending()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert calls == [
        ("start", main_thread_id),
        ("stop", main_thread_id),
    ]
