"""Backends: what answers a tool call in the sandbox, one rung of the fidelity ladder each.

From the most faithful down (a tool's policy lists the ones it may use, in order; the first that can
answer a call does):

- `Real(adapter, handler)`: real state, per run (`fiden.sandbox.state`). Any call, recorded or new,
  runs against a private copy; whatever it writes is discarded when the run ends.
- `"live"`: the tool itself, for a tool declared read-only (`effects="read"`): a search API, a price
  lookup. Real, but not pinned: it answers as the world is now.
- `"fake"`: a stateful fake built from recorded traces. A call is matched to a fixture by its
  normalized arguments and the session state (the writes this run made so far), never by its position
  in the run, so a candidate that reorders commutative calls gets the right payload, and one that reads
  after a write gets what production returned after that write.
- `Simulated(model)`: a model writes the response, shown examples of the tool's recorded ones. The
  last resort: cheap and too clean (EnvSimBench, MirrorAPI), so every such call is marked and the gate
  stops trusting a verdict that leans on them (`GatePolicy.max_simulated_rate`).

A call none of them answers is **unmatched**: recorded as such, with why each backend passed, and
either fails (the agent sees a `ReplayMiss`, the default) or runs live (`miss="live"`, marked as a
replay miss). Nothing is invented silently."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from fiden.sandbox.fixtures import Fixture, FixtureIndex
from fiden.sandbox.normalize import canonical
from fiden.tracing.codec import OpaqueValue, decode, encode
from fiden.tracing.recorder import Served

LADDER = ("real", "live", "fake", "simulated")  # most faithful first


@dataclass
class Call:
    tool: str
    kind: str
    args: Any  # encoded, as the span has them
    plain: Any  # plain JSON view of the arguments
    normalized: Any
    key: str
    state: str  # the session state before this call
    k: int  # earlier calls in this run with this key in this state


@dataclass
class RunState:
    """One run's view of the sandbox: its writes, its open copies, what served each call."""

    writes: set[str] = field(default_factory=set)
    counts: dict[tuple[str, str, str], int] = field(default_factory=dict)
    handles: dict[int, tuple[Any, Any]] = field(default_factory=dict)  # id(adapter) -> (adapter, handle)
    served: list[dict] = field(default_factory=list)  # per call: tool, backend, detail
    unmatched: list[dict] = field(default_factory=list)
    unknown_tools: set[str] = field(default_factory=set)

    def handle(self, adapter: Any) -> Any:
        got = self.handles.get(id(adapter))
        if got is None:
            got = (adapter, adapter.begin())
            self.handles[id(adapter)] = got
        return got[1]

    def close(self) -> list[str]:
        """End every copy this run opened; the errors (a copy that could not be discarded), if any."""
        errors = []
        for adapter, handle in self.handles.values():
            try:
                adapter.end(handle)
            except Exception as exc:  # noqa: BLE001 - report it; the next copy is a fresh one anyway
                errors.append(
                    f"{getattr(adapter, 'name', type(adapter).__name__)}: {type(exc).__name__}: {exc}"
                )
        self.handles.clear()
        return errors


class Backend:
    kind = "backend"

    def serve(self, call: Call, run: RunState, env: Any) -> tuple[Served | None, str]:
        """(how it answered, "") or (None, why it could not)."""
        raise NotImplementedError

    def describe(self) -> str:
        return self.kind


class Real(Backend):
    """Real state per run: `handler(handle, args)` does what the tool does, against the copy
    `adapter.begin()` made for this run. An exception from the handler is the tool's own error (the
    agent sees it, as in production). A copy that cannot be made passes the call to the next backend."""

    kind = "real"

    def __init__(self, adapter: Any, handler: Any):
        self.adapter, self.handler = adapter, handler

    def serve(self, call: Call, run: RunState, env: Any) -> tuple[Served | None, str]:
        try:
            handle = run.handle(self.adapter)
        except Exception as exc:  # noqa: BLE001 - no copy: the next rung answers, and says why
            return (
                None,
                f"real: no copy of {getattr(self.adapter, 'name', 'the state')} ({type(exc).__name__}: {exc})"[
                    :300
                ],
            )
        try:
            args = decode(call.args)
        except OpaqueValue:
            return None, "real: the arguments cannot be rebuilt"
        kwargs = args if isinstance(args, dict) else {"args": args}
        try:
            value = self.handler(handle, kwargs)
        except Exception as exc:  # noqa: BLE001 - the tool's own error, as production would raise it
            return Served(
                "real", "real", error=exc, detail={"state": getattr(self.adapter, "name", "state")}
            ), ""
        return Served(
            "real", "real", value=value, detail={"state": getattr(self.adapter, "name", "state")}
        ), ""

    def describe(self) -> str:
        from fiden.sandbox.state import describe

        return f"real ({describe(self.adapter)})"


class Live(Backend):
    """The tool itself, for read-only tools."""

    kind = "live"

    def serve(self, call: Call, run: RunState, env: Any) -> tuple[Served | None, str]:
        return Served("real", "live", run=True), ""


class Fake(Backend):
    """Recorded responses matched by normalized arguments and session state, independent of order."""

    kind = "fake"

    def serve(self, call: Call, run: RunState, env: Any) -> tuple[Served | None, str]:
        index: FixtureIndex = env.index
        pol = env.policy(call.tool)
        fx, where = index.lookup(call.tool, call.key, call.state, env.own, call.k, pol.shared)
        if fx is None:
            other = index.other_states(call.tool, call.key, call.state)
            if other:
                return None, f"fake: recorded with these arguments only in another session state ({other})"
            if index.by_tool.get(call.tool):
                return None, "fake: never recorded with these arguments"
            return None, "fake: no recordings of this tool"
        detail = {"fixture": f"{fx.trace_id}/{fx.span_id}", "match": where}
        if fx.error:
            return Served("hit", "fake", error=fx.error, detail=detail), ""
        return Served("hit", "fake", output=fx.output, detail=detail), ""


class Simulated(Backend):
    """A model writes the response from the tool's name, the call's arguments and up to `examples`
    recorded calls of the same tool (the most similar arguments first). Marked `simulated`, never
    stored as a fixture. `model` is any fiden chat model (`fiden.llm.make_llm("claude-code:haiku")`)."""

    kind = "simulated"

    def __init__(self, model: Any, examples: int = 4, max_chars: int = 3000):
        self.model, self.examples, self.max_chars = model, examples, max_chars

    def _examples(self, call: Call, env: Any) -> list[Fixture]:
        rows = [f for f in env.index.by_tool.get(call.tool, []) if not f.error]
        target = set(canonical(call.normalized).split())
        return sorted(rows, key=lambda f: -len(target & set(canonical(f.args).split())))[: self.examples]

    def serve(self, call: Call, run: RunState, env: Any) -> tuple[Served | None, str]:
        from fiden.llm import complete, extract_json

        examples = self._examples(call, env)
        if not examples:
            return None, "simulated: no recorded response of this tool to imitate"
        shown = "\n\n".join(f"arguments: {canonical(f.args)[: self.max_chars]}\nresponse: "
                            f"{json.dumps(f.output, default=str)[: self.max_chars]}" for f in examples)  # fmt: skip
        messages = [
            {"role": "system", "content": "You stand in for a software tool in a test environment. Given "
             "recorded calls of the tool and a new call, reply with the JSON the tool would return for the "
             "new call, in exactly the same encoding as the recorded responses. Reply with the JSON only."},
            {"role": "user", "content": f"tool: {call.tool}\n\nrecorded calls:\n\n{shown}\n\nnew call arguments: "
             f"{canonical(call.plain)[: self.max_chars]}\nresponse:"},
        ]  # fmt: skip
        try:
            reply = complete(self.model, messages, max_tokens=2000)
        except Exception as exc:  # noqa: BLE001 - a simulator that fails is a miss, not a crash
            return None, f"simulated: the model failed ({type(exc).__name__})"
        try:
            out = json.loads(reply.strip())
        except ValueError:
            try:
                out = extract_json(reply)
            except ValueError:
                return None, "simulated: the model's reply was not JSON"
        try:
            decode(out)
        except Exception:  # noqa: BLE001 - not in the tool's encoding: can't hand it to the agent
            return None, "simulated: the reply is not a value the tool could return"
        model = getattr(self.model, "model", None) or type(self.model).__name__
        return Served("simulated", "simulated", output=encode(decode(out), max_str=None),
                      detail={"simulated_by": str(model)}), ""  # fmt: skip

    def describe(self) -> str:
        return f"simulated ({getattr(self.model, 'model', None) or type(self.model).__name__})"


def backend(spec: Any) -> Backend:
    """A backend from a name ("fake", "live") or a Backend itself."""
    if isinstance(spec, Backend):
        return spec
    if spec == "fake":
        return Fake()
    if spec == "live":
        return Live()
    if spec in ("real", "simulated"):
        raise ValueError(f"the {spec!r} backend needs arguments: use fiden.sandbox.{spec.title()}(...)")
    raise ValueError(f"unknown backend {spec!r}: 'fake', 'live', Real(adapter, handler) or Simulated(model)")


__all__ = ["LADDER", "Backend", "Call", "Fake", "Live", "Real", "RunState", "Simulated", "backend"]
