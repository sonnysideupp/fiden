import asyncio

import pytest

import fiden as fd
from fiden.tracing import Cassette, ReplayedError, ReplayMiss, TraceStore


class Agent:
    def __init__(self):
        self.calls = 0

    @fd.tool
    def lookup(self, key: str) -> dict:
        self.calls += 1
        return {"key": key, "value": len(key)}

    @fd.llm
    def think(self, prompt: str) -> str:
        fd.set_attrs(model="m1", temperature=0)
        return prompt.upper()

    @fd.tool
    def boom(self, x: int) -> int:
        raise ValueError(f"bad {x}")

    @fd.agent
    def run(self, q: str) -> str:
        return self.think(q) + str(self.lookup(q)["value"])


def test_span_tree_and_inputs():
    a = Agent()
    with fd.trace("t", {"q": "hi"}) as t:
        assert a.run("hi") == "HI2"
    names = [(s.kind, s.name) for s in t.spans]
    assert names == [("agent", "Agent.run"), ("llm", "Agent.think"), ("tool", "Agent.lookup")]
    root = t.spans[0]
    assert all(s.parent_id == root.span_id for s in t.spans[1:])
    assert t.spans[2].inputs == {"__dict__": {"key": "hi"}}  # `self` is not recorded
    assert t.spans[1].attrs["model"] == "m1"
    assert t.spans[2].attrs["replayable"] is True and t.spans[1].attrs["replayable"] is False


def test_errors_are_recorded_and_reraised():
    a = Agent()
    with fd.trace() as t, pytest.raises(ValueError):
        a.boom(3)
    assert t.spans[0].error == "ValueError: bad 3"


def test_no_trace_means_plain_call():
    assert Agent().run("ab") == "AB2"


def test_replay_serves_recorded_tool_outputs():
    a = Agent()
    with fd.trace() as recorded:
        a.run("hello")
    b = Agent()
    with fd.trace(cassette=Cassette.from_trace(recorded)) as replayed:
        assert b.run("hello") == "HELLO5"
    assert b.calls == 0
    assert [s.replay for s in replayed.spans] == [None, None, "hit"]
    assert replayed.meta["replay"] == {"hits": 1, "misses": 0}


def test_replay_miss_runs_live_or_raises_when_strict():
    a = Agent()
    with fd.trace() as recorded:
        a.lookup("x")
    with fd.trace(cassette=Cassette.from_trace(recorded)) as t:
        a.lookup("y")
    assert t.spans[0].replay == "live" and a.calls == 2
    with fd.trace(cassette=Cassette.from_trace(recorded), policy="strict"), pytest.raises(ReplayMiss):
        a.lookup("y")


def test_repeated_calls_replay_in_order_and_errors_replay():
    a = Agent()
    with fd.trace() as rec:
        a.lookup("x")
        a.lookup("x")
        with pytest.raises(ValueError):
            a.boom(1)
    cas = Cassette.from_trace(rec)
    assert len(cas) == 3
    with fd.trace(cassette=cas):
        a.lookup("x")
        a.lookup("x")
        with pytest.raises(ReplayedError, match="bad 1"):
            a.boom(1)
    assert a.calls == 2


def test_replay_llm_only_when_asked():
    a = Agent()
    with fd.trace() as rec:
        a.think("q")
    with fd.trace(cassette=Cassette.from_trace(rec)) as t:
        a.think("q")  # LLM calls are not replayable by default: this one runs
    assert t.spans[0].replay is None
    cas = Cassette.from_trace(rec, include={"Agent.think"})
    with fd.trace(cassette=cas, replay_names={"Agent.think"}) as t:
        assert a.think("q") == "Q"
    assert t.spans[0].replay == "hit"


def test_live_names_override_replay():
    a = Agent()
    with fd.trace() as rec:
        a.lookup("x")
    with fd.trace(cassette=Cassette.from_trace(rec), live_names={"Agent.lookup"}) as t:
        a.lookup("x")
    assert t.spans[0].replay is None and a.calls == 2


def test_async_components():
    @fd.tool
    async def fetch(x: int) -> int:
        await asyncio.sleep(0)
        return x * 2

    async def main():
        with fd.trace() as t:
            assert await fetch(4) == 8
        return t

    t = asyncio.run(main())
    assert t.spans[0].output == 8


def test_instrument_existing_objects_without_editing_them():
    class Legacy:
        def search(self, q, k=2):
            return [q] * k

    undo = fd.instrument(Legacy, "search", kind="retriever")
    try:
        with fd.trace() as t:
            Legacy().search("a", k=3)
        assert t.spans[0].name == "Legacy.search" and t.spans[0].kind == "retriever"
        assert t.spans[0].inputs == {"__dict__": {"q": "a", "k": 3}}
    finally:
        undo()
    with fd.trace() as t2:
        Legacy().search("a")
    assert t2.spans == []


def test_instrument_instance():
    class DB:
        def execute(self, sql):
            return [1]

    db = DB()
    fd.instrument(db, "execute", kind="tool")
    with fd.trace() as t:
        db.execute("select 1")
    assert t.spans[0].inputs == {"__dict__": {"sql": "select 1"}}


def test_production_mode_writes_agent_traces(tmp_path):
    store = TraceStore(tmp_path / "prod.jsonl")
    fd.configure(store)
    try:
        Agent().run("abc")
    finally:
        fd.configure(None)
    (t,) = store.load()
    assert [s.kind for s in t.spans] == ["agent", "llm", "tool"]
    assert t.output == "ABC3"
