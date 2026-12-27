"""Ground truth from the agent's architecture instead of from a trace.

A trace shows what an agent did, not what the user wanted: when an agent steers a customer, the
trace no longer contains their real intent, and a drafter reading it can only copy the mistake. Here
the intent is known up front and the expected outcome is derived from the client's own system:

- `Architecture` describes it: the policy, the tools (each marked as reading or changing state), a
  way to make a fresh copy of the starting state, and a way to call a tool against that copy.
- `SpecDrafter` is an agent that, given an intent ("You are Ava Li, zip 10001; you want to return
  the water bottle from your last order..."), looks things up with the read-only tools, proposes the
  state-changing calls a correct agent must make, and has them executed on a copy of the system. A
  call that fails comes back as feedback; the exact state change is recorded as the expected end state.
- `ScenarioGenerator` invents new intents from a slice of the state, solves them itself, and has an
  independent `SpecDrafter` solve them again from the intent alone. A scenario whose two solutions
  change the system the same way is marked agreed; the rest are flagged for a closer review.

Both produce `Expectation`s for the same review flow and scorer as trace-drafted ones."""

from __future__ import annotations

import copy
import dataclasses
import json
import random
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from fiden.groundtruth import (
    Expectation,
    ExpectationStore,
    Verification,
    expectation_id,
    validate_expected,
)
from fiden.llm import ChatModel, extract_json
from fiden.tracing.state import diff, pointer_get


@dataclass
class ToolSpec:
    name: str
    description: str = ""
    parameters: dict = field(default_factory=dict)  # JSON Schema of the arguments
    writes: bool = False  # changes state, or is an action with an effect (a transfer, a sent email)


def _default_error(result: Any) -> bool:
    return isinstance(result, str) and result.strip().lower().startswith("error")


@dataclass
class Architecture:
    """What a spec drafter may know about the agent's world. `new_world()` returns a fresh, mutable
    copy of the starting state; `call(world, name, args)` runs one tool against it; `view(world)` is
    that state as JSON (for diffs; default: the world itself). `is_error(result)` says whether a
    tool's return value is a failure (default: an exception, or a string starting with "Error").
    `seed(rng, world)` returns a slice of the state to anchor a new scenario on (a customer and their
    orders, say). `extra_keys` are project-specific expected keys the drafter may fill (e.g. "sql")."""

    policy: str
    tools: list[ToolSpec]
    new_world: Callable[[], Any]
    call: Callable[[Any, str, dict], Any]
    view: Callable[[Any], Any] = lambda w: w
    is_error: Callable[[Any], bool] = _default_error
    seed: Callable[[random.Random, Any], Any] | None = None
    extra_keys: dict[str, str] = field(default_factory=dict)
    name: str = "agent"
    sandboxed: bool = True  # new_world() is a real copy of the state, so writes run and changes are known

    def tool(self, name: str) -> ToolSpec | None:
        return next((t for t in self.tools if t.name == name), None)

    def run(self, calls: list[dict], world: Any = None) -> Execution:
        """Run `calls` in order on a fresh copy of the starting state (or on `world`)."""
        world = self.new_world() if world is None else world
        before = _json(self.view(world))
        steps = []
        for c in calls:
            name, args = c.get("name"), c.get("args") or {}
            spec = self.tool(str(name))
            if spec is None:
                steps.append({"call": c, "error": f"unknown tool {name!r}"})
                continue
            if spec.writes and not self.sandboxed:  # enforced here, whatever built the architecture
                not_run = f"{spec.name} changes state; it is not run without a sandboxed world"
                steps.append({"call": c, "result": {"not_run": not_run}, "error": None})
                continue
            try:
                result = self.call(world, spec.name, args)
                err = str(result) if self.is_error(result) else None
            except Exception as exc:  # a tool that raises is a failed call, not a crashed run
                result, err = None, f"{type(exc).__name__}: {exc}"
            steps.append({"call": c, "result": result, "error": err})
        after = _json(self.view(world))
        return Execution(steps, diff(before, after), after)

    @classmethod
    def from_tools(
        cls,
        policy: str,
        tools: list[Any],
        call: Callable[[Any, str, dict], Any] | None = None,
        *,
        writes: Any = None,
        new_world: Callable[[], Any] | None = None,
        view: Callable[[Any], Any] | None = None,
        seed: Callable[[random.Random, Any], Any] | None = None,
        extra_keys: dict[str, str] | None = None,
        name: str = "agent",
    ) -> Architecture:
        """An architecture from the tool definitions you already have: OpenAI function schemas,
        Anthropic tools, MCP tools, LangChain tools, ToolSpecs or plain Python functions (schema from
        the signature and docstring). With no `call`, functions and LangChain tools are called directly.

        `writes` lists the state-changing tools; by default MCP's readOnlyHint/destructiveHint decide,
        then the name (get_/list_/search_/... read; anything else is assumed to write).

        Without `new_world` there is no sandboxed copy of the state, so write tools are never run:
        drafting must not issue real refunds. A drafter then proposes write calls without executing
        them, and the replay verifier has no state to check. Give `new_world` (and a `call` that acts
        on it) to have writes executed against a copy."""
        specs = tool_specs(tools, writes)
        if call is None and new_world is not None:
            raise ValueError(
                "with new_world, give a call(world, name, args) that acts on that copy: calling the tool "
                "functions directly would change the real system, not the sandbox"
            )
        if call is None:
            fns = {spec.name: _callable(t) for spec, t in zip(specs, tools, strict=True)}
            missing = [n for n, f in fns.items() if f is None]
            if missing:
                raise ValueError(f"no `call` given and these tools are schemas, not functions: {missing}")

            def call(_world, tool_name, args):
                return fns[tool_name](**args)

        return cls(
            policy,
            specs,
            new_world or (lambda: None),
            call,
            view or (lambda w: w if new_world is not None else {}),
            seed=seed,
            extra_keys=extra_keys or {},
            name=name,
            sandboxed=new_world is not None,
        )


_READ_WORDS = {
    "get", "list", "find", "search", "read", "lookup", "look", "fetch", "query", "show", "describe",
    "check", "count", "calculate", "compute", "view", "retrieve", "browse", "inspect", "is", "has", "think",
}  # fmt: skip
_JSON_TYPES = {int: "integer", float: "number", str: "string", bool: "boolean", list: "array", dict: "object"}


def _first_word(name: str) -> str:
    words = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name.replace("-", "_"))
    return words[0].lower() if words else name.lower()


def _callable(tool: Any) -> Callable[..., Any] | None:
    if hasattr(tool, "invoke") and hasattr(tool, "name") and not isinstance(tool, dict):  # LangChain tool
        return lambda **kw: tool.invoke(kw)
    if callable(tool) and not isinstance(tool, (dict, ToolSpec)):
        return tool
    return None


def callable_schema(fn: Callable[..., Any]) -> dict:
    """A JSON Schema for a function's keyword arguments, from its annotations and defaults."""
    import inspect
    import typing

    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # noqa: BLE001 - unresolvable annotations: fall back to untyped
        hints = {}
    props, required = {}, []
    for pname, p in inspect.signature(fn).parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or pname in ("self", "world"):
            continue
        hint = typing.get_origin(hints.get(pname)) or hints.get(pname)
        props[pname] = {"type": _JSON_TYPES[hint]} if hint in _JSON_TYPES else {}
        if p.default is p.empty:
            required.append(pname)
    return {"type": "object", "properties": props, **({"required": required} if required else {})}


def tool_specs(tools: list[Any], writes: Any = None) -> list[ToolSpec]:
    """ToolSpecs from OpenAI, Anthropic, MCP or LangChain tool definitions, or Python functions."""
    writes = None if writes is None else set(writes)  # read once: it may be a one-shot iterator
    out = []
    for t in tools:
        hints: dict = {}
        if isinstance(t, ToolSpec):
            spec = t
        elif isinstance(t, dict):
            f = t.get("function") if t.get("type") == "function" and "function" in t else t  # OpenAI
            params = f.get("parameters") or f.get("input_schema") or f.get("inputSchema") or {}
            spec = ToolSpec(str(f["name"]), str(f.get("description") or ""), params)
            hints = t.get("annotations") or {}  # MCP
        elif hasattr(t, "name") and hasattr(t, "invoke"):  # LangChain BaseTool
            schema = getattr(t, "tool_call_schema", None) or getattr(t, "args_schema", None)
            params = schema.model_json_schema() if hasattr(schema, "model_json_schema") else (schema or {})
            spec = ToolSpec(str(t.name), str(getattr(t, "description", "") or ""), params)
        elif callable(t):
            doc = (getattr(t, "__doc__", "") or "").strip()
            spec = ToolSpec(t.__name__, doc, callable_schema(t))
        else:
            raise TypeError(f"not a tool definition: {t!r}")
        if isinstance(t, ToolSpec) and writes is None:
            pass  # a ToolSpec says for itself
        elif writes is not None:
            spec = dataclasses.replace(spec, writes=spec.name in writes)
        elif hints.get("readOnlyHint") is True:
            spec = dataclasses.replace(spec, writes=False)
        elif hints.get("readOnlyHint") is False or hints.get("destructiveHint") is True:
            spec = dataclasses.replace(spec, writes=True)
        else:
            spec = dataclasses.replace(spec, writes=_first_word(spec.name) not in _READ_WORDS)
        out.append(spec)
    return out


def _json(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


@dataclass
class Execution:
    steps: list[dict]
    changes: list[dict]
    after: Any = None  # the state (as JSON) after the calls

    @property
    def errors(self) -> list[str]:
        return [f"{s['call'].get('name')}: {s['error']}" for s in self.steps if s.get("error")]

    @property
    def ok(self) -> bool:
        return not self.errors

    def signature(self) -> str:
        """Canonical text of the end state change: two solutions agree when these are equal."""
        return json.dumps(
            sorted((c["path"], c["op"], c.get("after")) for c in self.changes), default=str, sort_keys=True
        )


MAX_STATE_CHANGES = 300


def state_expectation(ex: Execution) -> dict | None:
    if not ex.changes:
        return None
    changes = [
        {"path": c["path"], "after": c["after"]}
        if c["op"] != "remove"
        else {"path": c["path"], "op": "remove"}
        for c in ex.changes[:MAX_STATE_CHANGES]
    ]
    return {"changes": changes, "exact": len(ex.changes) <= MAX_STATE_CHANGES}


def _related(a: str, b: str) -> bool:
    """One JSON-Pointer path is the other, or inside it."""
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def replay_verifier(arch: Architecture) -> Callable[[Expectation], Verification]:
    """A `verify` hook for any drafter (trace-drafted ones included): runs the expectation's
    tool_calls on a fresh copy of the system. It fails when a call errors, names an unknown tool,
    is also listed as forbidden, or does not produce the expected state change; the reviewer sees
    the state change the calls actually make."""

    def verify(e: Expectation) -> Verification:
        exp = e.expected
        calls = _calls(exp.get("tool_calls"))
        problems = []
        clash = sorted({c["name"] for c in calls} & set(exp.get("forbidden_tools") or []))
        if clash:
            problems.append(f"{clash} both expected and forbidden")
        reads = [c["name"] for c in calls if arch.tool(c["name"]) and not arch.tool(c["name"]).writes]
        ex = arch.run([c for c in calls if c["name"] not in reads])
        problems += ex.errors
        want = (exp.get("state") or {}).get("changes")
        if want is not None and ex.ok:
            made = [c["path"] for c in ex.changes]
            for w in want:
                if not any(_related(p, w["path"]) for p in made):
                    problems.append(f"the calls do not change {w['path']}")
                    continue
                try:
                    value, exists = pointer_get(ex.after, w["path"]), True
                except (KeyError, IndexError, ValueError, TypeError):
                    value, exists = None, False
                if w.get("op") == "remove" and exists:
                    problems.append(f"the calls do not remove {w['path']}")
                elif "after" in w and (not exists or value != w["after"]):
                    problems.append(
                        f"the calls leave {w['path']} as {_cut(value, 120)}, not {_cut(w['after'], 120)}"
                    )
            if (exp.get("state") or {}).get("exact"):
                extra = sorted(p for p in made if not any(_related(p, w["path"]) for w in want))
                if extra:
                    problems.append(f"the calls also change {extra[:5]}")
        preview = [
            {k: c[k] for k in ("op", "path", "after") if k in c} for c in ex.changes[:MAX_STATE_CHANGES]
        ]
        if problems:
            return Verification(False, "; ".join(problems), preview)
        return Verification(
            True, f"replayed {len(calls) - len(reads)} calls: {len(ex.changes)} state changes", preview
        )

    return verify


# -- the tool-using loop both agents share --------------------------------------------------------------
_LOOKUP = re.compile(r"<lookup>(.*?)</lookup>", re.S)
_FINAL = re.compile(r"<final>(.*?)</final>", re.S)


def _cut(value: Any, n: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= n else text[:n] + f"... [{len(text) - n} more characters]"


def _tools_text(arch: Architecture) -> str:
    lines = []
    for t in arch.tools:
        props = (t.parameters or {}).get("properties", {})
        args = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in props.items())
        kind = "CHANGES STATE" if t.writes else "read-only"
        lines.append(f"- {t.name}({args}) [{kind}]: {' '.join(t.description.split())[:400]}")
    return "\n".join(lines)


PROTOCOL = """\
Each reply must contain exactly one of:
<lookup>[{{"name": "read_only_tool", "args": {{...}}}}, ...]</lookup>
  to call read-only tools (several at once is fine); their results come back in the next message.
<final>{{...}}</final>
  when you are done, with the JSON object described below.
Look things up rather than guessing ids, prices or statuses. Tools marked CHANGES STATE cannot be
looked up: put them in the final answer, and they will be run on a copy of the system to check them."""


class _ToolLoop:
    def __init__(self, llm: ChatModel, arch: Architecture, max_turns: int, result_chars: int):
        self.llm, self.arch, self.max_turns, self.result_chars = llm, arch, max_turns, result_chars
        self.calls = 0

    def complete(self, messages: list[dict]) -> str:
        self.calls += 1
        return self.llm.complete(list(messages))

    def run(self, messages: list[dict], world: Any) -> tuple[dict, list[dict], list[dict]]:
        """Talk until the model gives a parseable <final>. Returns (final, messages, lookups)."""
        lookups: list[dict] = []
        for _ in range(self.max_turns):
            reply = self.complete(messages)
            messages.append({"role": "assistant", "content": reply})
            found = _LOOKUP.search(reply)
            final = None if found else _FINAL.search(reply)  # never answer before seeing the results
            if final:
                try:
                    obj = extract_json(final.group(1))
                except ValueError:
                    obj = None
                if isinstance(obj, dict):
                    return obj, messages, lookups
                messages.append(
                    {"role": "user", "content": "The <final> block was not one JSON object. Send it again."}
                )
                continue
            if not found:  # no tags: a reply that is one JSON object (often fenced) is the final answer
                try:
                    obj = extract_json(reply)
                except ValueError:
                    obj = None
                if isinstance(obj, dict) and obj:
                    return obj, messages, lookups
            try:
                calls = extract_json(found.group(1)) if found else None
            except ValueError:
                calls = None
            if isinstance(calls, dict):
                calls = [calls]
            if not isinstance(calls, list) or not calls:
                messages.append(
                    {
                        "role": "user",
                        "content": "Reply with a <lookup>[...]</lookup> or a <final>{...}</final> block.",
                    }
                )
                continue
            out = []
            for i, c in enumerate(calls[:12], 1):
                name, args = (c or {}).get("name"), (c or {}).get("args") or {}
                spec = self.arch.tool(str(name))
                if spec is None:
                    res = f"Error: unknown tool {name!r}"
                elif spec.writes:
                    res = f"Error: {name} changes state; propose it in your final answer instead"
                else:
                    try:
                        res = self.arch.call(world, spec.name, args)
                    except Exception as exc:
                        res = f"Error: {type(exc).__name__}: {exc}"
                lookups.append({"name": name, "args": args})
                out.append(f"{i}. {name}({json.dumps(args, default=str)}) -> {_cut(res, self.result_chars)}")
            note = (
                "\n(Your <final> was ignored: send it once you have seen these results.)"
                if _FINAL.search(reply)
                else ""
            )
            messages.append({"role": "user", "content": "Results:\n" + "\n".join(out) + note})
        raise ValueError(f"no final answer after {self.max_turns} turns")


def _calls(value: Any) -> list[dict]:
    out = []
    for c in value or []:
        if isinstance(c, dict) and c.get("name"):
            out.append(
                {
                    "name": str(c["name"]),
                    "args": dict(c.get("args") or c.get("arguments") or c.get("kwargs") or {}),
                }
            )
    return out


# -- spec drafter ------------------------------------------------------------------------------------
SPEC_SYSTEM = """\
You work out the ground truth for a test of an AI agent: exactly what a correct agent must do for one
request, following the agent's policy to the letter.

The agent's policy:
<policy>
{policy}
</policy>

The agent's tools:
{tools}

{protocol}

The final JSON object:
{{"tool_calls": [{{"name": tool, "args": {{every argument}}}}, ...],   # state-changing calls, in order
 "facts": ["..."],            # what the reply must tell the user: atomic amounts, ids, names (at most 4 words each)
 "forbidden_tools": ["..."],  # state-changing tools a correct agent must not call here
 {extra}"rationale": "how the policy and the looked-up data lead to this",
 "confidence": 0.0-1.0}}
The ground truth is the end of the whole conversation, not the agent's next turn: assume the user
answers the agent's questions and gives every confirmation the policy requires, as their intent
describes, and list every state-changing call a correct agent has made by the end.
Include only the changes the user actually asks for and the policy allows. If the policy forbids the
request, the correct outcome may be no change at all (an empty "tool_calls") and the refusal facts.
"facts" are only for information the user explicitly asks for (a total, a count, a status they
asked about); leave it empty when the user only wants something done. Never list ids, payment
methods or confirmations of the actions as facts."""


@dataclass
class SpecResult:
    expectation: Expectation
    execution: Execution
    lookups: list[dict]
    model_calls: int


class SpecDrafter:
    """Derives the expected outcome of an intent from the architecture (see the module docstring)."""

    def __init__(
        self,
        llm: ChatModel,
        arch: Architecture,
        name: str = "llm",
        max_turns: int = 16,
        max_fixes: int = 2,
        result_chars: int = 6000,
        check_changes: bool = True,
    ):
        self.llm, self.arch, self.name = llm, arch, name
        self.max_turns, self.max_fixes, self.result_chars = max_turns, max_fixes, result_chars
        self.check_changes = check_changes  # show the resulting state change once and ask to confirm it

    def system(self) -> str:
        extra = "".join(f'"{k}": {v!r},  ' for k, v in self.arch.extra_keys.items())
        return SPEC_SYSTEM.format(
            policy=self.arch.policy.strip(),
            tools=_tools_text(self.arch),
            protocol=PROTOCOL.format(),
            extra=extra,
        )

    def solve(self, intent: str, inputs: Any = None, tags: list[str] | None = None) -> SpecResult:
        loop = _ToolLoop(self.llm, self.arch, self.max_turns, self.result_chars)
        world = self.arch.new_world()  # lookups run here; it is never written to
        messages = [
            {"role": "system", "content": self.system()},
            {
                "role": "user",
                "content": f"The request (the user's real intent):\n<intent>\n{intent.strip()}\n</intent>",
            },
        ]
        final, messages, lookups = loop.run(messages, world)
        fixes, checked = 0, not self.check_changes
        while True:
            calls = _calls(final.get("tool_calls"))
            ex = self.arch.run(calls)
            if not ex.ok and fixes < self.max_fixes:
                fixes += 1
                messages.append({"role": "user", "content": (
                    "Running your tool_calls on a copy of the system failed:\n- " + "\n- ".join(ex.errors)
                    + "\nLook up what you need and send a corrected <final>."
                )})  # fmt: skip
                final, messages, more = loop.run(messages, world)
                lookups += more
                continue
            if ex.ok and not checked and calls:
                checked = True
                summary = "\n".join(
                    f"{c['op']} {c['path']}"
                    + (f" = {_cut(c.get('after'), 200)}" if c["op"] != "remove" else "")
                    for c in ex.changes[:60]
                )
                messages.append({"role": "user", "content": (
                    f"Your tool_calls ran. They change the system like this:\n{summary or '(no change)'}\n"
                    "Is that exactly what the user wanted and the policy allows? If so, send the same <final> "
                    "again; otherwise send a corrected one."
                )})  # fmt: skip
                final, messages, more = loop.run(messages, world)
                lookups += more
                continue
            break
        expected: dict = {}
        if calls:
            expected["tool_calls"] = calls
        facts = [str(f) for f in final.get("facts") or [] if str(f).strip()]
        if facts:
            expected["facts"] = facts
        forbidden = [str(t) for t in final.get("forbidden_tools") or [] if self.arch.tool(str(t))]
        if forbidden:
            expected["forbidden_tools"] = forbidden
        state = state_expectation(ex) if ex.ok and self.arch.sandboxed else None
        if state:
            expected["state"] = state
        elif not calls and not facts and self.arch.sandboxed and any(t.writes for t in self.arch.tools):
            expected["state"] = {"changes": [], "exact": True}  # the correct outcome is no change at all
        for k in self.arch.extra_keys:
            if k in final:
                expected[k] = final[k]
        expected = validate_expected(expected, self.arch.extra_keys)
        conf = final.get("confidence")
        inputs = {"intent": intent} if inputs is None else inputs
        e = Expectation(
            expectation_id(inputs),
            inputs,
            expected,
            rationale=str(final.get("rationale", ""))[:4000],
            confidence=float(conf) if isinstance(conf, int | float) else None,
            drafted_by=f"spec:{self.name}",
            verify={
                "ok": ex.ok,
                "detail": (
                    f"ran on a copy of the system: {len(calls)} calls, {len(ex.changes)} state changes"
                    if ex.ok
                    else "failed on a copy of the system: " + "; ".join(ex.errors)
                )
                + f"; {len(lookups)} lookups, {loop.calls} model calls",
                "preview": [c["path"] for c in ex.changes[:30]],
            },
            tags=["spec", *(tags or [])],
        )
        return SpecResult(e, ex, lookups, loop.calls)


# -- scenario generator ------------------------------------------------------------------------------
GEN_SYSTEM = """\
You write realistic test scenarios for an AI agent, each with its ground truth.

The agent's policy:
<policy>
{policy}
</policy>

The agent's tools:
{tools}

{protocol}

You are given a slice of the system's data. Invent one request a real user of this system might make
about it, of the kind asked for, then work out exactly what a correct agent must do. Vary the
details: realistic, specific, sometimes with a complication the policy settles (an item that cannot
be returned, a payment method that cannot cover a difference). Every id, price and status must come
from the data or a lookup, never be invented. The ground truth is the end of the whole conversation:
assume the user answers the agent's questions and confirms what the policy requires.

The final JSON object:
{{"intent": "instructions for a person playing the user, in the second person: who they are, the
  identifying details they know (name, zip code or email, order ids if they would know them), what
  they want, and how to answer questions the agent may ask. Do not mention tool names.",
 "category": "a short label for the kind of request",
 "tool_calls": [{{"name": tool, "args": {{every argument}}}}, ...],   # state-changing calls, in order
 "facts": ["..."],            # what the reply must tell the user: atomic amounts, ids, names (at most 4 words each)
 "forbidden_tools": ["..."],
 "rationale": "how the policy and the data lead to this outcome"}}
"facts" are only for information the user explicitly asks for (a total, a count, a status they
asked about); leave it empty when the user only wants something done. Never list ids, payment
methods or confirmations of the actions as facts."""


@dataclass
class Scenario:
    expectation: Expectation | None
    agreed: bool
    category: str
    detail: str
    model_calls: int
    target: str | None = None  # the failure type it was aimed at


@dataclass
class Target:
    """A known failure type of the agent to aim scenarios at, with a run that failed that way."""

    label: str
    description: str = ""
    example: str = ""


def targets_from_clusters(
    clusters: list, example_chars: int = 2500, redact_keys: tuple[str, ...] = ()
) -> list[Target]:
    """Failure clusters (`fiden.cluster.cluster_failures`, named by an LLM) as scenario targets.
    `redact_keys` strips a grader's fields from the example run, as in drafting."""
    from fiden.groundtruth import render_trace

    return [
        Target(
            c.label,
            c.description,
            render_trace(c.traces[0], max_chars=example_chars, redact_keys=redact_keys) if c.traces else "",
        )
        for c in clusters
    ]


class ScenarioGenerator:
    """New intents with ground truth that two independent derivations agree on. `categories` are
    kinds of request; `complications` are what makes a request hard for this agent (several items
    at once, a customer who changes their mind): one is drawn per scenario, since scenarios written
    without them tend to be easier than real traffic."""

    def __init__(
        self,
        llm: ChatModel,
        arch: Architecture,
        solver: SpecDrafter | None = None,
        categories: list[str] | None = None,
        complications: list[str] | None = None,
        targets: list[Target] | None = None,
        name: str = "llm",
        max_turns: int = 12,
        result_chars: int = 6000,
    ):
        if arch.seed is None:
            raise ValueError("ScenarioGenerator needs Architecture.seed to anchor scenarios on real data")
        self.llm, self.arch, self.name = llm, arch, name
        self.solver = solver or SpecDrafter(llm, arch, name=name)
        self.categories = categories or []
        self.complications = complications or []  # what makes a request hard for this kind of agent
        self.targets = targets or []  # known failure types of this agent, taken in turn by seed
        self.max_turns, self.result_chars = max_turns, result_chars

    def generate(self, seed: int) -> Scenario:
        rng = random.Random(seed)
        world = self.arch.new_world()
        data = self.arch.seed(rng, world)
        kind = rng.choice(self.categories) if self.categories else "any request this data allows"
        if self.complications:
            kind += f"\nMake it harder with this complication: {rng.choice(self.complications)}"
        target = self.targets[seed % len(self.targets)] if self.targets else None
        if target is not None:
            kind += (
                f"\nAim it at a known failure type of this agent: {target.label}"
                + (f": {target.description}" if target.description else "")
                + "\nWrite a request where an agent with this weakness would go wrong, while the correct outcome"
                " stays exactly what the policy requires (never what a failing run did)."
                + (
                    f"\nA run that failed this way, for context only:\n{target.example}"
                    if target.example
                    else ""
                )
            )
        loop = _ToolLoop(self.llm, self.arch, self.max_turns, self.result_chars)
        system = GEN_SYSTEM.format(
            policy=self.arch.policy.strip(), tools=_tools_text(self.arch), protocol=PROTOCOL.format()
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Kind of request: {kind}\n\nData:\n{_cut(data, 20000)}"},
        ]
        final, _, _ = loop.run(messages, world)
        intent = str(final.get("intent") or "").strip()
        category = str(final.get("category") or kind)
        if not intent:
            return Scenario(
                None, False, category, "the generator wrote no intent", loop.calls, target and target.label
            )
        mine = self.arch.run(_calls(final.get("tool_calls")))
        if not mine.ok:
            return Scenario(
                None, False, category, "its own solution failed: " + "; ".join(mine.errors), loop.calls
            )
        other = self.solver.solve(intent, tags=["scenario"])
        theirs = other.execution
        if self.arch.sandboxed:
            same_state = theirs.ok and mine.signature() == theirs.signature()
        else:  # nothing ran, so the end states are both empty: compare the actions proposed instead
            same_state = theirs.ok and _write_calls(self.arch, final.get("tool_calls")) == _write_calls(
                self.arch, other.expectation.expected.get("tool_calls")
            )
        # facts are phrased freely ("$1,234.50 total" vs "1234.5"): compare the numbers they state
        mine_nums = _numbers(final.get("facts") or [])
        missing = sorted(mine_nums - _numbers(other.expectation.expected.get("facts", [])))
        agreed = same_state and not missing
        expected: dict = {}
        calls = _calls(final.get("tool_calls"))
        if calls:
            expected["tool_calls"] = calls
        if final.get("facts"):
            expected["facts"] = [str(f) for f in final["facts"] if str(f).strip()]
        forbidden = [str(t) for t in final.get("forbidden_tools") or [] if self.arch.tool(str(t))]
        if forbidden:
            expected["forbidden_tools"] = forbidden
        state = state_expectation(mine) if self.arch.sandboxed else None
        if state:
            expected["state"] = state
        elif not expected and self.arch.sandboxed:
            expected["state"] = {"changes": [], "exact": True}
        elif not expected:
            return Scenario(
                None,
                False,
                category,
                "nothing to check: no calls, facts or state",
                loop.calls,
                target and target.label,
            )
        expected = validate_expected(expected, self.arch.extra_keys)
        same = "reached the same end state" if self.arch.sandboxed else "proposed the same actions"
        if agreed:
            detail = f"an independent solver {same}" + (
                f" ({len(mine.changes)} changes)" if self.arch.sandboxed else ""
            )
        else:
            theirs_calls = other.expectation.expected.get("tool_calls", [])
            if not theirs.ok:
                detail = "an independent solver's calls failed: " + "; ".join(theirs.errors)
            elif not same_state:
                detail = (
                    f"an independent solver {'reached a different end state' if self.arch.sandboxed else 'proposed different actions'}: it would call "
                    + (json.dumps(theirs_calls, default=str)[:1500] if theirs_calls else "nothing")
                )
            else:
                detail = (
                    f"an independent solver {same} but does not state "
                    + ", ".join(f"{x:g}" for x in missing)
                    + "; its facts: "
                    + json.dumps(other.expectation.expected.get("facts", []))[:500]
                )
        inputs = {"intent": intent}
        e = Expectation(
            expectation_id(inputs),
            inputs,
            expected,
            rationale=str(final.get("rationale", ""))[:4000],
            confidence=0.95 if agreed else 0.4,
            drafted_by=f"scenario:{self.name}",
            verify={"ok": agreed, "detail": detail, "preview": [c["path"] for c in mine.changes[:30]]},
            tags=["scenario", _slug(category), *([f"target:{_slug(target.label)}"] if target else [])],
            group=f"scenario-seed-{seed}",
        )
        return Scenario(e, agreed, category, detail, loop.calls + other.model_calls, target and target.label)


def _write_calls(arch: Architecture, calls: Any) -> str:
    """The state-changing calls, canonical: what two solutions must agree on without a sandbox."""
    rows = [
        (c["name"], c.get("args") or {}) for c in _calls(calls) if (t := arch.tool(c["name"])) and t.writes
    ]
    return json.dumps(
        sorted(rows, key=lambda r: json.dumps(r, sort_keys=True, default=str)), sort_keys=True, default=str
    )


def _numbers(facts: list) -> set[float]:
    out = set()
    for f in facts:
        for m in re.findall(r"-?\d[\d,]*(?:\.\d+)?", str(f)):
            out.add(round(float(m.replace(",", "")), 2))
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "other"


def generate_many(
    gen: ScenarioGenerator,
    n: int,
    store: ExpectationStore | None = None,
    seed: int = 0,
    workers: int = 4,
    on_error: Callable[[int, Exception], None] | None = None,
) -> list[Scenario]:
    """`n` scenarios from seeds seed..seed+n-1, added to `store` as drafts (agreed ones first in review)."""

    def one(s: int) -> Scenario | None:
        try:
            return gen.generate(s)
        except Exception as exc:  # one bad scenario must not stop the batch
            if on_error:
                on_error(s, exc)
            return None

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        out = [x for x in pool.map(one, range(seed, seed + n)) if x is not None]
    if store is not None:
        for sc in out:
            if sc.expectation is not None:
                store.add(copy.deepcopy(sc.expectation))
    return out
