"""Agents whose tools change things: snapshot, diff, and replay against the restored starting state."""

import sqlite3

import pytest

import proofloop as pl
from proofloop.tracing.state import SnapshotStore, diff, pointer_get


class Shop:
    """A toy agent environment: tools mutate an in-memory order database."""

    def __init__(self):
        self.data = {
            "orders": {
                "#1": {"status": "pending", "items": ["mug"]},
                "#2": {"status": "delivered", "items": []},
            }
        }

    @pl.tool(replayable=False)
    def cancel(self, order_id: str) -> str:
        order = self.data["orders"][order_id]
        if order["status"] != "pending":
            return f"cannot cancel: {order['status']}"
        order["status"] = "cancelled"
        return "cancelled"


@pl.llm
def decide(question: str) -> str:
    decide.calls += 1
    return "#1" if "first" in question else "#2"


decide.calls = 0


def agent(shop: Shop, question: str) -> str:
    pl.track_state(pl.DictState(shop, "data", name="orders_db"))
    return shop.cancel(decide(question))


def test_run_records_the_state_diff_and_the_starting_snapshot(tmp_path):
    store = SnapshotStore(tmp_path / "snaps")
    shop = Shop()
    with pl.trace("run", snapshots=store) as t:
        assert agent(shop, "cancel my first order") == "cancelled"
    info = t.meta["state"]["orders_db"]
    assert info["changes"] == [
        {"op": "change", "path": "/orders/#1/status", "before": "pending", "after": "cancelled"}
    ]
    assert info["n_changes"] == 1 and info["restored"] is False
    assert info["before"]["snapshot"] in store and info["after"]["snapshot"] in store
    assert store.get(info["before"]["snapshot"])["orders"]["#1"]["status"] == "pending"


def test_replay_restores_the_starting_state_and_reruns_side_effects_live(tmp_path):
    store = SnapshotStore(tmp_path / "snaps")
    with pl.trace("run", snapshots=store) as recorded:
        agent(Shop(), "cancel my first order")
    back = pl.tracing.Trace.from_dict(recorded.to_dict())  # as loaded from a trace store

    drifted = Shop()  # today's environment: the order was already cancelled by someone else
    drifted.data["orders"]["#1"]["status"] = "cancelled"
    cassette = pl.Cassette.from_trace(back, include={"decide"}, snapshots=store)
    before_calls = decide.calls
    with pl.trace("replay", cassette=cassette, replay_names={"decide"}, policy="strict") as t:
        out = agent(drifted, "cancel my first order")
    assert out == "cancelled"  # ran against the restored state, not today's
    assert decide.calls == before_calls  # the model call came from the recording
    assert t.meta["state"]["orders_db"]["restored"] is True
    assert t.meta["state"]["orders_db"]["changes"] == recorded.meta["state"]["orders_db"]["changes"]
    assert [s.replay for s in t.spans] == ["hit", None]  # decide replayed, cancel ran live


def test_without_a_snapshot_store_only_hashes_and_diffs_are_kept():
    with pl.trace("run") as t:
        agent(Shop(), "cancel my first order")
    info = t.meta["state"]["orders_db"]
    assert set(info["before"]) == {"sha"} and info["n_changes"] == 1
    assert pl.Cassette.from_trace(t).states == {}


def test_replay_through_evaluate_uses_each_cases_starting_state(tmp_path):
    store = SnapshotStore(tmp_path / "snaps")
    cases = [
        pl.Case("a", {"question": "cancel my first order"}),
        pl.Case("b", {"question": "cancel the second"}),
    ]

    def build(cfg):
        return lambda question: agent(Shop(), question)

    def changed(case, out, trace):
        return trace.meta["state"]["orders_db"]["n_changes"] == (1 if case.id == "a" else 0)

    pl.configure(snapshots=store)
    try:
        first = pl.evaluate(build, {}, cases, changed)
        cassettes = {
            t.case_id: pl.Cassette.from_trace(t, include={"decide"}, snapshots=store) for t in first.traces
        }
        again = pl.evaluate(build, {}, cases, changed, cassettes=cassettes, replay={"decide"}, workers=2)
    finally:
        pl.configure()
    assert first.pass_rate == again.pass_rate == 1.0
    assert all(t.meta["state"]["orders_db"]["restored"] for t in again.traces)
    assert cassettes["a"].states  # copies made per run kept the starting state


def test_tracking_twice_or_with_a_broken_adapter():
    class Broken:
        name = "broken"

        def snapshot(self):
            if getattr(self, "started", False):
                raise RuntimeError("lost connection")
            self.started = True
            return {}

        def restore(self, s):
            pass

    with pl.trace("run") as t:
        pl.track_state(Broken())
        with pytest.raises(ValueError, match="already tracked"):
            pl.track_state(pl.DictState({}, name="broken"))
    assert "lost connection" in t.meta["state"]["broken"]["error"]  # the trace itself survived
    assert pl.track_state(pl.DictState({})) is not None  # outside a trace: a no-op


def test_sqlite_state_diffs_rows_and_restores_for_every_connection(tmp_path):
    path = tmp_path / "app.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE orders (id TEXT PRIMARY KEY, status TEXT, total REAL);"
        "CREATE TABLE log (msg TEXT);"
        "INSERT INTO orders VALUES ('#1', 'pending', 10.0), ('#2', 'delivered', 5.5);"
    )
    conn.commit()
    db = pl.SQLiteState(conn, name="db")
    store = SnapshotStore(tmp_path / "snaps")
    with pl.trace("run", snapshots=store) as t:
        pl.track_state(db)
        conn.execute("UPDATE orders SET status = 'cancelled' WHERE id = '#1'")
        conn.execute("DELETE FROM orders WHERE id = '#2'")
        conn.execute("INSERT INTO orders VALUES ('#3', 'pending', 1.0)")
        conn.execute("INSERT INTO log VALUES ('refund issued')")
        conn.commit()
    ch = {(c["op"], c["path"]): c for c in t.meta["state"]["db"]["changes"]}
    assert ch[("change", "/orders/#1/status")]["after"] == "cancelled"
    assert ch[("remove", "/orders/#2")]["before"]["total"] == 5.5
    assert ch[("add", "/orders/#3")]["after"]["status"] == "pending"
    assert any(op == "add" and p.startswith("/log/") for op, p in ch)

    other = sqlite3.connect(path)  # a second connection, as a real app would have
    cassette = pl.Cassette.from_trace(t, snapshots=store)
    with pl.trace("replay", cassette=cassette):
        pl.track_state(pl.SQLiteState(conn, name="db"))
        rows = dict(other.execute("SELECT id, status FROM orders"))
    assert rows == {"#1": "pending", "#2": "delivered"}


def test_diff_and_pointer():
    before = {"a": {"b": 1, "c/d": [1, 2, 3]}, "gone": True}
    after = {"a": {"b": 2, "c/d": [1, 5]}, "new": None}
    d = diff(before, after)
    assert {"op": "change", "path": "/a/b", "before": 1, "after": 2} in d
    assert {"op": "change", "path": "/a/c~1d/1", "before": 2, "after": 5} in d
    assert {"op": "remove", "path": "/a/c~1d/2", "before": 3} in d
    assert {"op": "remove", "path": "/gone", "before": True} in d
    assert {"op": "add", "path": "/new", "after": None} in d
    assert diff(1, 1.0) == [{"op": "change", "path": "/", "before": 1, "after": 1.0}]
    assert diff({"x": [1]}, {"x": [1]}) == []
    assert pointer_get(after, "/a/c~1d/1") == 5
    with pytest.raises(KeyError):
        pointer_get(after, "/missing")
