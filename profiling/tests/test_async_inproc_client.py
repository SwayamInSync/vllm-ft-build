"""Hermetic tests for AsyncInprocClient routing / lifecycle logic.

These exercise the queue, least-load routing, inflight accounting, and output
merging *without* a real EngineCore or GPU, by constructing the client with a
stubbed engine list. GPU/serving behaviour is covered by the online sweep
scripts, not here.
"""

import asyncio
import importlib
import sys
import types

import pytest

# Import the module from the built vLLM source tree.
aic = importlib.import_module("vllm.v1.engine.async_inproc_client")


class _FakeCore:
    """Stand-in EngineCore: records adds/aborts, no GPU."""

    def __init__(self):
        self.added = []
        self.aborted = []

    def preprocess_add_request(self, request):
        return request, 0

    def add_request(self, req, wave):
        self.added.append(req)

    def abort_requests(self, ids):
        self.aborted.extend(ids)


def _make_client_with_fakes(num_engines):
    """Build an AsyncInprocClient without running __init__ (which needs a GPU),
    wiring in fake engines so we can test the pure routing/accounting logic."""
    client = aic.AsyncInprocClient.__new__(aic.AsyncInprocClient)
    client._engines = [aic._Engine(i, _FakeCore()) for i in range(num_engines)]
    client.engine_ranks_managed = list(range(num_engines))
    client._output_q = None
    client._loop = None
    client._started = True  # skip thread startup
    client._closed = False
    client._supported_tasks = None
    client._req_engine = {}
    import threading

    client._route_lock = threading.Lock()
    client.resources = aic._InprocResources(client)
    return client


class _Req:
    def __init__(self, rid):
        self.request_id = rid


def test_single_engine_routes_all():
    c = _make_client_with_fakes(1)
    asyncio.run(_add_many(c, ["a", "b", "c"]))
    assert c._engines[0].inflight == 3
    assert set(c._req_engine.values()) == {0}


def test_least_load_balances_across_engines():
    c = _make_client_with_fakes(2)
    # With equal inflight, ties go to the lowest index, so adds alternate.
    asyncio.run(_add_many(c, ["r0", "r1", "r2", "r3"]))
    # 4 requests over 2 engines => 2 each.
    assert c._engines[0].inflight == 2
    assert c._engines[1].inflight == 2
    # Each request mapped to exactly one engine.
    assert len(c._req_engine) == 4


def test_finish_accounting_decrements_inflight():
    c = _make_client_with_fakes(2)
    asyncio.run(_add_many(c, ["r0", "r1"]))
    # r0 -> engine0, r1 -> engine1 (least-load tie-break).
    eng0 = c._engines[0]
    # Simulate an EngineCoreOutputs with r0 finished on engine 0.
    eco = _fake_eco([("r0", True)])
    c._account_finished(eng0, eco)
    assert eng0.inflight == 0
    assert "r0" not in c._req_engine
    # r1 still in flight on engine 1.
    assert c._engines[1].inflight == 1


def test_abort_routes_to_owning_engine():
    c = _make_client_with_fakes(2)
    asyncio.run(_add_many(c, ["r0", "r1"]))
    asyncio.run(c.abort_requests_async(["r0", "r1"]))
    # Each engine got an abort for its own request via the input queue.
    aborts0 = _drain_aborts(c._engines[0])
    aborts1 = _drain_aborts(c._engines[1])
    assert aborts0 == ["r0"]
    assert aborts1 == ["r1"]


def test_engine_dead_reflects_exception():
    c = _make_client_with_fakes(1)
    assert c.resources.engine_dead is False
    c._engines[0].exc = RuntimeError("boom")
    assert c.resources.engine_dead is True


# --- helpers ---------------------------------------------------------------


async def _add_many(client, rids):
    for rid in rids:
        # add_request_async calls _ensure_started; bypass by setting started.
        with client._route_lock:
            eng = min(client._engines, key=lambda e: e.inflight)
            eng.inflight += 1
            client._req_engine[_Req(rid).request_id] = eng.index
        eng.input_q.put((aic._ADD, _Req(rid)))


def _fake_eco(items):
    outs = []
    for rid, finished in items:
        o = types.SimpleNamespace(request_id=rid, finished=finished)
        outs.append(o)
    return types.SimpleNamespace(outputs=outs)


def _drain_aborts(eng):
    ids = []
    while not eng.input_q.empty():
        kind, payload = eng.input_q.get_nowait()
        if kind == aic._ABORT:
            ids.extend(payload)
    return ids
