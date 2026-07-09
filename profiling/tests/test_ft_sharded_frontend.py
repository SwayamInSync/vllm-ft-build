"""Hermetic tests for the sharded (multi-threaded) frontend facade.

Exercise the shard routing / abort / unfinished-count logic with a fake client
and fake OutputProcessor shards — no GPU, no real engines.
"""

import importlib
import threading
import types

sf = importlib.import_module("vllm.v1.engine.ft_sharded_frontend")


class _FakeClient:
    def __init__(self, num_engines):
        self._n = num_engines
        self._next = 0

    def pick_engine(self):
        # Round-robin for deterministic tests.
        i = self._next % self._n
        self._next += 1
        return i


class _FakeShard:
    def __init__(self):
        self.added = []
        self.aborted = []
        self.unfinished = 0

    def add_request(self, request, prompt, parent_req, index, queue):
        self.added.append(request.request_id)
        self.unfinished += 1

    def abort_requests(self, ids, internal):
        self.aborted.extend(ids)
        self.unfinished -= len(ids)
        return list(ids)

    def get_num_unfinished_requests(self):
        return self.unfinished

    def has_unfinished_requests(self):
        return self.unfinished > 0

    def propagate_error(self, e):
        self.error = e


def _make(num_shards):
    facade = sf.ShardedOutputProcessor.__new__(sf.ShardedOutputProcessor)
    facade._client = _FakeClient(num_shards)
    facade._num_shards = num_shards
    facade._log_stats = False
    facade.shards = [_FakeShard() for _ in range(num_shards)]
    facade._req_shard = {}
    facade._lock = threading.Lock()
    facade._threads = []
    facade._closed = False
    facade._error_cb = None
    return facade


class _Req:
    def __init__(self, rid):
        self.request_id = rid


def test_add_request_routes_round_robin_and_records_shard():
    f = _make(2)
    assert f.add_request(_Req("a"), None) == 0
    assert f.add_request(_Req("b"), None) == 1
    assert f.add_request(_Req("c"), None) == 0
    assert f._req_shard == {"a": 0, "b": 1, "c": 0}
    assert f.shards[0].added == ["a", "c"]
    assert f.shards[1].added == ["b"]


def test_abort_routes_to_owning_shard():
    f = _make(2)
    f.add_request(_Req("a"), None)  # shard 0
    f.add_request(_Req("b"), None)  # shard 1
    merged = f.abort_requests(["a", "b"])
    assert set(merged) == {"a", "b"}
    assert f.shards[0].aborted == ["a"]
    assert f.shards[1].aborted == ["b"]


def test_unfinished_counts_sum_across_shards():
    f = _make(2)
    f.add_request(_Req("a"), None)
    f.add_request(_Req("b"), None)
    assert f.get_num_unfinished_requests() == 2
    assert f.has_unfinished_requests() is True
    f.abort_requests(["a"])
    assert f.get_num_unfinished_requests() == 1


def test_propagate_error_hits_all_shards():
    f = _make(3)
    err = RuntimeError("x")
    f.propagate_error(err)
    for s in f.shards:
        assert s.error is err


def test_handler_loop_processes_and_reclaims(monkeypatch):
    """One iteration of the handler loop must call the shard's process_outputs
    and drop finished requests from the routing map."""
    f = _make(1)
    f.add_request(_Req("a"), None)  # shard 0

    processed = {}

    def fake_process(outputs, ts, itstats):
        processed["called"] = [o.request_id for o in outputs]

    f.shards[0].process_outputs = fake_process

    eco = types.SimpleNamespace(
        outputs=[types.SimpleNamespace(request_id="a", finished=True)],
        timestamp=0.0,
    )
    seq = [eco, None]  # deliver one batch, then signal shutdown

    def fake_get(i, timeout=None):
        item = seq.pop(0)
        if not seq:
            f._closed = True
        return item

    f._client.get_output_blocking = fake_get
    f._handler_loop(0)

    assert processed["called"] == ["a"]
    # 'a' finished -> reclaimed from the routing map.
    assert "a" not in f._req_shard
