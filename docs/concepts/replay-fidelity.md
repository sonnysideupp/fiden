# Replay fidelity

A gate compares two configs on the same cases. If the tools they call return different things on the
two sides (a search index updated, a ticket closed, a rate limit hit), the difference is about the
world, not the change. So fiden replays recorded tool calls: each side gets what the tool returned
when the case was recorded.

Replaying a recording works while the candidate makes the calls it holds. A fix usually changes
them: new SQL, another retrieval, reads in another order or after a write. For that, build a
[sandbox](sandbox.md) from production traces. It gives each case an environment (real state per
run, stateful fakes matched by normalized arguments and session state, simulation only as a marked
last resort) and a measured fidelity score that every verdict reports.

That score measures how far the sandbox moves the agent's outcomes from production's, beyond the
agent's own run-to-run variation ([the definition](sandbox.md#the-fidelity-score)). An agent that
samples is not scored as a broken sandbox, provided production's variation is measured (`fiden
sandbox fidelity --retest 1`, or several production runs per case).

## The gate's rule

When more than 10% of replayable calls on either side had to run live (`GatePolicy.max_replay_miss_rate
= 0.1`), the verdict is **INCONCLUSIVE** (exit 2) with the measured miss rate, e.g. "candidate 30% (90
of 300) of replayable calls ran live". That is no verdict either way: record the missing calls and
re-run.

## Coverage before the first gate

A call can only be replayed if it was recorded whole: its arguments, and its full result (or its
error). `fiden.tracing.coverage` measures this on any traces, and `fiden start` and `fiden doctor`
report it:

```
Replay coverage
  134 of 150 tool calls (89%) are recorded whole enough to replay (16 cut short), in 150 of 150 traces
    search_docs: 106 of 122 replayable
  a gate needs 90% (GatePolicy.max_replay_miss_rate): record tool results whole (fd.tool, or raise the exporter's size limit)
  16 results stop at exactly 2,000 characters: a size cap
```

A result is "cut short" when it ends in an ellipsis, `[truncated]`, "(N more characters)" and the
like, or when three or more different results stop at exactly the same length (a size cap in an
exporter or a platform's attribute limit). A call with no recorded result can't be replayed at all.
Calls that errored are replayable: the error is what replays.

Tools and retrievers are replayable by default. Inside `fd.trace(cassette=Cassette.from_trace(t))`
they return what they returned in trace `t`, without running. Other settings:

- **A call with new inputs** runs live and is marked as a replay miss. Under `policy="strict"` it
  raises instead.
- **Holding an upstream LLM call fixed** while testing a downstream component: pass
  `include={"planner.generate"}` to the cassette and `replay_names={"planner.generate"}` to the
  trace.

## Environment state

Replaying an agent that writes (orders, tickets, database rows) needs the world it wrote to.
`fd.track_state(adapter)` snapshots the state when a trace starts and records a JSON-Pointer diff of
what the run changed when it ends. Under a cassette, the snapshot is restored first, so model calls
come from the recording while side-effecting tools run for real against the same starting state.

```python
with fd.trace("run", inputs) as t:
    fd.track_state(fd.SQLiteState(conn))  # or fd.DictState(env, "data")
    agent(inputs)
t.meta["state"]["db"]["changes"]  # [{"op": "replace", "path": "/orders/7/status", ...}]
```

Snapshots are content-addressed (gzip JSON in a `SnapshotStore`), so identical starting states are
stored once. Adapters are a two-method protocol (`snapshot`, `restore`) for anything else.
