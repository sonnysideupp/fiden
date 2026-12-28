"""Ground truth from production traces: draft the expected outcome, have a person confirm it, test on it.

Most agents have no gold answers, and writing them from scratch is slow. Checking a proposed answer is
much faster than writing one. So:

1. `Drafter` reads a trace (the request, the tool calls and their results, the reply) and proposes
   what a correct run must achieve: the answer, facts the reply must state, tool calls that must be
   made (with the arguments that matter), tools that must not be called, and the changes to the
   environment's state. It is told the agent's run may be wrong, so it reasons from the evidence in
   the tool results, not from the agent's reply.
2. An optional `verify` hook checks the draft against the real system before anyone sees it (run the
   gold SQL, replay the expected actions in a sandbox) and attaches what it found for the reviewer.
3. A person confirms, edits or rejects each draft (`fiden review`). The time each review took is
   recorded, so the cost of ground truth is measured, not guessed.
4. Confirmed expectations become cases (`cases_from`) scored by `expectation_scorer`: deterministic,
   no LLM judge, with partial credit and a readable reason for every failure.

Expected outcomes are plain dicts; every key is optional:

    {"answer": 42 | {"value": 42, "match": "exact" | "normalized" | "number", "tol": 1e-6},
     "facts": ["refund of $54.04", "5-7 business days"],          # must appear in the reply
     "tool_calls": [{"name": "cancel_order", "args": {"order_id": "#W1", "reason": "ordered by mistake"}}],
     "tool_calls_ordered": false,
     "forbidden_tools": ["transfer_to_human_agents"],
     "state": {"name": "db", "changes": [{"path": "/orders/#W1/status", "after": "cancelled"}], "exact": true}}

Tool-call args match as a subset (extra arguments are fine); facts match case- and
whitespace-insensitively. Projects add their own keys (gold SQL, say) with `extra` checks."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import statistics
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fiden import jsonl
from fiden.evals.cases import Case
from fiden.evals.scoring import Score, as_score
from fiden.llm import ChatModel, extract_json
from fiden.tracing.codec import plain
from fiden.tracing.span import Span, Trace
from fiden.tracing.state import pointer_get

KEYS = ("answer", "facts", "tool_calls", "tool_calls_ordered", "forbidden_tools", "state")
STATUSES = ("draft", "confirmed", "rejected")


def expectation_id(inputs: Any) -> str:
    """Stable id from the request: the same request seen in many traces is one test."""
    body = json.dumps(plain(inputs), sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


@dataclass
class Expectation:
    id: str
    inputs: Any  # plain case inputs (keyword arguments of the agent)
    expected: dict
    status: str = "draft"  # draft | confirmed | rejected
    source_trace: str | None = None
    case_id: str | None = None
    rationale: str = ""
    confidence: float | None = None  # the drafter's own estimate, shown to reviewers
    drafted_by: str = ""
    reviewed_by: str | None = None
    review_s: float | None = None  # seconds the review took
    edited: bool = False  # the reviewer changed the draft before confirming
    verify: dict | None = None  # {"ok": bool, "detail": str, "preview": ...} from the verify hook
    note: str = ""
    tags: list[str] = field(default_factory=list)
    group: str | None = None
    at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Expectation:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def validate_expected(expected: Any, extra_keys: Iterable[str] = ()) -> dict:
    """Raise ValueError unless `expected` has the documented shape. Returns it."""
    if not isinstance(expected, dict) or not expected:
        raise ValueError("expected outcome must be a non-empty object")
    allowed = set(KEYS) | set(extra_keys)
    unknown = set(expected) - allowed
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)} (allowed: {sorted(allowed)})")
    if "facts" in expected and not (
        isinstance(expected["facts"], list)
        and all(isinstance(f, str) and f.strip() for f in expected["facts"])
    ):
        raise ValueError("facts must be a list of non-empty strings")
    for c in expected.get("tool_calls") or []:
        if not (
            isinstance(c, dict) and isinstance(c.get("name"), str) and isinstance(c.get("args", {}), dict)
        ):
            raise ValueError(f"each tool call needs a name and an args object: {c!r}")
    if "forbidden_tools" in expected and not all(isinstance(n, str) for n in expected["forbidden_tools"]):
        raise ValueError("forbidden_tools must be a list of tool names")
    st = expected.get("state")
    if st is not None:
        if not isinstance(st, dict) or not isinstance(st.get("changes", []), list):
            raise ValueError("state must be an object with a changes list")
        for ch in st.get("changes", []):
            if not (isinstance(ch, dict) and isinstance(ch.get("path"), str) and ch["path"].startswith("/")):
                raise ValueError(f"each state change needs a JSON-Pointer path: {ch!r}")
    ans = expected.get("answer")
    if (
        isinstance(ans, dict)
        and "value" in ans
        and ans.get("match", "exact") not in ("exact", "normalized", "number")
    ):
        raise ValueError("answer.match must be exact, normalized or number")
    return expected


class ReviewConflict(Exception):
    """Someone else reviewed this expectation after the reviewer opened it."""


class ExpectationStore:
    """Append-only JSONL; the latest version of each expectation wins, and every version is kept, so
    who confirmed or changed what, and when, is never lost."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def add(self, e: Expectation) -> Expectation:
        if e.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        jsonl.append(self.path, e.to_dict())
        return e

    def versions(self) -> list[Expectation]:
        return [Expectation.from_dict(json.loads(line)) for line in jsonl.lines(self.path)]

    def load(self) -> dict[str, Expectation]:
        out: dict[str, Expectation] = {}
        for e in self.versions():
            out[e.id] = e
        return out

    def get(self, eid: str) -> Expectation | None:
        return self.load().get(eid)

    def with_status(self, status: str) -> list[Expectation]:
        return [e for e in self.load().values() if e.status == status]

    def review(
        self,
        eid: str,
        action: str,
        by: str = "human",
        expected: dict | None = None,
        review_s: float | None = None,
        note: str = "",
        extra_keys: Iterable[str] = (),
        seen_at: float | None = None,
    ) -> Expectation:
        """Record a reviewer's decision: `confirm` (optionally with an edited `expected`), `reject`,
        or `reopen` (back to draft). `seen_at` is the version the reviewer looked at (its `at`): if
        someone else decided since, this raises ReviewConflict instead of overruling them unseen."""
        status = {"confirm": "confirmed", "reject": "rejected", "reopen": "draft"}.get(action)
        if status is None:
            raise ValueError("action must be confirm, reject or reopen")
        with jsonl.locked(self.path) as fd:  # read, check and append as one step
            cur = self.get(eid)
            if cur is None:
                raise KeyError(eid)
            if seen_at is not None and cur.at != seen_at:
                verb = {"confirmed": "confirmed", "rejected": "rejected", "draft": "reopened"}[cur.status]
                raise ReviewConflict(
                    f"{cur.reviewed_by or 'someone else'} {verb} this while you were looking at it"
                )
            new = Expectation.from_dict(cur.to_dict())
            if expected is not None and expected != cur.expected:
                new.expected, new.edited = validate_expected(expected, extra_keys), True
            new.status, new.reviewed_by, new.review_s, new.note = status, by, review_s, note
            new.at = max(time.time(), (cur.at or 0) + 1e-6)  # strictly newer, even on a coarse clock
            jsonl.write(fd, [new.to_dict()])
        return new


def review_stats(store: ExpectationStore) -> dict:
    """How much ground truth exists and what it cost: counts, edit rate, review time."""
    cur = list(store.load().values())
    reviewed = [e for e in cur if e.status != "draft"]
    times = [e.review_s for e in reviewed if e.review_s is not None]
    confirmed = [e for e in cur if e.status == "confirmed"]
    return {
        "total": len(cur),
        "draft": sum(e.status == "draft" for e in cur),
        "confirmed": len(confirmed),
        "rejected": sum(e.status == "rejected" for e in cur),
        "edited": sum(e.edited for e in confirmed),
        "edit_rate": (sum(e.edited for e in confirmed) / len(confirmed)) if confirmed else None,
        "median_review_s": statistics.median(times) if times else None,
        "total_review_min": sum(times) / 60 if times else 0.0,
    }


def _source(e: Expectation) -> str:
    return e.drafted_by.split(":", 1)[0] if e.drafted_by.split(":", 1)[0] in ("spec", "scenario") else "trace"


def corrections(store: ExpectationStore) -> list[dict]:
    """Every reviewed draft as a training pair for the drafter: what it proposed, what a person
    decided (confirmed as is, edited, rejected) and the final expectation. The input a drafter saw is
    referenced (the source trace, or the intent for spec and scenario drafts), not copied."""
    first: dict[str, Expectation] = {}
    for v in store.versions():
        first.setdefault(v.id, v)
    out = []
    for e in store.load().values():
        if e.status == "draft":
            continue
        d = first[e.id]
        decision = "rejected" if e.status == "rejected" else "edited" if e.edited else "confirmed"
        out.append(
            {
                "id": e.id,
                "source": _source(d),
                "drafted_by": d.drafted_by,
                "inputs": e.inputs,
                "source_trace": e.source_trace,
                "draft": d.expected,
                "draft_rationale": d.rationale,
                "draft_confidence": d.confidence,
                "decision": decision,
                "final": e.expected if decision != "rejected" else None,
                "note": e.note,
                "reviewed_by": e.reviewed_by,
                "review_s": e.review_s,
                "tags": e.tags,
            }
        )
    return sorted(out, key=lambda r: r["id"])


def accuracy_by_source(store: ExpectationStore) -> dict[str, dict]:
    """How often people accepted each kind of draft unchanged: the drafter's accuracy as measured by
    review, per source (trace, spec, scenario) and confidence band."""
    out: dict[str, dict] = {}
    for r in corrections(store):
        row = out.setdefault(
            r["source"],
            {"reviewed": 0, "confirmed": 0, "edited": 0, "rejected": 0, "confident": 0, "confident_ok": 0},
        )
        row["reviewed"] += 1
        row[r["decision"]] += 1
        if (r["draft_confidence"] or 0) >= 0.85:
            row["confident"] += 1
            row["confident_ok"] += r["decision"] == "confirmed"
    for row in out.values():
        row["as_is_rate"] = row["confirmed"] / row["reviewed"]
        row["confident_as_is_rate"] = row["confident_ok"] / row["confident"] if row["confident"] else None
    return out


# -- drafting ----------------------------------------------------------------------------------------
def redact(value: Any, keys: tuple[str, ...] | list[str] = ()) -> Any:
    """`value` without the top-level `keys` (a grader's answer key carried in the agent's output)."""
    if keys and isinstance(value, dict):
        return {k: v for k, v in value.items() if k not in keys}
    return value


def render_trace(
    trace: Trace,
    max_chars: int = 30_000,
    model_chars: int = 300,
    hide: Callable[[Span], bool] | None = None,
    redact_keys: tuple[str, ...] = (),
) -> str:
    """The trace as evidence for a drafter: the request, every tool call with its arguments and
    result, model outputs (up to `model_chars` each; raise it when model calls carry the conversation,
    e.g. a simulated user), and the final reply. Model prompts are left out (long, and they say what
    the agent was told, not what is true).

    With `hide`, spans for which `hide(span)` is true are left out, and so are the final output and
    the state diff: a blind draft, which cannot copy the agent's own decisions."""

    def cut(value: Any, n: int) -> str:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        return text if len(text) <= n else text[:n] + f"... [{len(text) - n} chars cut]"

    lines = [f"REQUEST: {cut(plain(trace.inputs), 3000)}"]
    for s in trace.spans:
        if hide is not None and hide(s):
            continue
        if s.kind in ("tool", "retriever"):
            result = f"ERROR {s.error}" if s.error else cut(plain(s.output), 1500)
            lines.append(f"TOOL {s.name}({cut(plain(s.inputs), 800)}) -> {result}")
        elif s.kind == "llm":
            lines.append(f"MODEL {s.name} said: {cut(plain(s.output), model_chars)}")
    if hide is None:
        lines.append(
            "CRASHED: " + trace.error
            if trace.error
            else f"FINAL OUTPUT: {cut(redact(plain(trace.output), redact_keys), 8000)}"
        )
        for name, info in (trace.meta.get("state") or {}).items():
            if "changes" in info:
                lines.append(f"STATE {name} CHANGES MADE BY THE AGENT: {cut(info['changes'], 3000)}")
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    return text[: max_chars // 2] + "\n... [cut] ...\n" + text[-max_chars // 2 :]


DRAFT_PROMPT = """You are writing the ground truth for one test of an AI agent: what a CORRECT run on this \
request must achieve. A person will check your draft, so be precise and say why.

The agent's own run is shown as evidence, but it may be wrong: the trace was picked because it may have \
failed. Derive the expected outcome from the request and from what the tool results show is true. Do not \
copy the agent's reply or actions unless the evidence supports them.

{brief}{blind}
Use only these keys (all optional; include the ones this request needs):
- "answer": the correct final answer, when there is one: a value, or {{"value": v, "match": "exact"|"normalized"|"number", "tol": 0.01}}
- "facts": strings the reply must contain verbatim. Each one atomic: a single amount, id, date, name or \
short phrase of at most four words ("$54.04", "#W123", "5-7 business days"), never a sentence. Split \
"$3.10 refunded to paypal_1" into "$3.10" and "paypal_1". A correct reply may word everything else freely.
- "tool_calls": calls a correct run must make: [{{"name": tool, "args": {{only the arguments that matter}}}}]
- "forbidden_tools": tools a correct run must not call
- "state": changes the environment must end with: {{"changes": [{{"path": "/json/pointer", "after": value}}], "exact": true|false}}
{extra}
Reply with only a JSON object:
{{"expected": {{...}}, "rationale": "why this is correct, citing the evidence", "confidence": 0.0-1.0}}

THE RUN:
{trace}"""


@dataclass
class Verification:
    ok: bool
    detail: str = ""
    preview: Any = None  # what the reviewer should see (query result rows, the replayed state diff)


@dataclass
class GroundTruthSpec:
    """How a project drafts and checks its ground truth; set it as `Project.groundtruth`.

    `brief`: the agent's policy and what counts as correct (put the real policy here: drafts are
    only as good as it). `extra_keys`: project-specific expected keys and what they mean, e.g.
    {"sql": "the gold SQL query"}, each checked by the matching `checks` entry when scoring.
    `verify`: checks a draft against the real system before review. `hide`: blind drafting.
    `model_chars`: how much of each model output the drafter sees. `architecture`: a
    `fiden.groundtruth.spec.Architecture` (policy, tools, a fresh copy of the system) for
    drafting from known intents and generating scenarios; when set and `verify` is not, drafts are
    verified by replaying their tool calls on it. `categories`: kinds of request to generate;
    `complications`: what makes a request hard for this agent, one drawn per generated scenario."""

    brief: str = ""
    extra_keys: dict[str, str] = field(default_factory=dict)
    checks: dict[str, Callable[[Any, Any, Trace], Any]] = field(default_factory=dict)
    verify: Callable[[Expectation], Verification] | None = None
    hide: Callable[[Span], bool] | None = None
    model_chars: int = 300
    architecture: Any = None
    categories: list[str] = field(default_factory=list)
    complications: list[str] = field(default_factory=list)

    def verifier(self) -> Callable[[Expectation], Verification] | None:
        if self.verify is not None or self.architecture is None:
            return self.verify
        from fiden.groundtruth.spec import replay_verifier

        return replay_verifier(self.architecture)

    def drafter(
        self, llm: ChatModel, name: str = "llm", brief: str | None = None, redact_keys: tuple[str, ...] = ()
    ) -> Drafter:
        return Drafter(
            llm,
            brief or self.brief,
            self.extra_keys,
            self.verifier(),
            name=name,
            model_chars=self.model_chars,
            hide=self.hide,
            redact_keys=redact_keys,
        )

    def scorer(self, **kw) -> Callable:
        return expectation_scorer(extra={**self.checks, **kw.pop("extra", {})}, **kw)


def _json_or_none(reply: str) -> Any:
    try:
        return extract_json(reply)
    except ValueError:
        return None


class Drafter:
    """Drafts an Expectation from a trace with an LLM. `brief` describes the domain (the agent's
    policy, the tools, what counts as correct); `extra_keys` documents project-specific keys (e.g.
    {"sql": "the gold SQL query"}); `verify(expectation) -> Verification` checks a draft against the
    real system before review."""

    def __init__(
        self,
        llm: ChatModel,
        brief: str = "",
        extra_keys: dict[str, str] | None = None,
        verify: Callable[[Expectation], Verification] | None = None,
        name: str = "llm",
        inputs_of: Callable[[Trace], Any] | None = None,
        max_chars: int = 30_000,
        model_chars: int = 300,
        hide: Callable[[Span], bool] | None = None,
        redact_keys: tuple[str, ...] = (),
    ):
        self.redact_keys = tuple(redact_keys)  # output keys the drafter must not see (an answer key)
        self.llm, self.brief, self.extra_keys, self.verify = llm, brief, dict(extra_keys or {}), verify
        self.name, self.inputs_of, self.max_chars, self.model_chars = name, inputs_of, max_chars, model_chars
        self.hide = hide  # blind drafting: hide the agent's own decisions (its replies, its changing calls)

    def prompt(self, trace: Trace) -> str:
        extra = "".join(f'- "{k}": {v}\n' for k, v in self.extra_keys.items())
        brief = f"About this agent:\n{self.brief.strip()}\n" if self.brief.strip() else ""
        blind = (
            "\nThe agent's own replies and actions are hidden from you, so you cannot copy them. Work out the "
            "correct outcome yourself from the request and the information the lookups returned.\n"
            if self.hide
            else ""
        )
        trace_text = render_trace(trace, self.max_chars, self.model_chars, self.hide, self.redact_keys)
        return DRAFT_PROMPT.format(brief=brief, blind=blind, extra=extra, trace=trace_text)

    MAX_FACT_WORDS = 6  # longer "facts" are sentences no correct reply will contain verbatim

    def draft(self, trace: Trace) -> Expectation:
        inputs = self.inputs_of(trace) if self.inputs_of else plain(trace.inputs)
        messages = [{"role": "user", "content": self.prompt(trace)}]
        reply = self.llm.complete(messages)
        obj = _json_or_none(reply)
        if not isinstance(obj, dict) or "expected" not in obj:  # one retry: models occasionally drift
            nudge = 'That reply had no JSON object with an "expected" key. Reply with only the JSON object.'
            messages = [
                *messages,
                {"role": "assistant", "content": reply},
                {"role": "user", "content": nudge},
            ]
            reply = self.llm.complete(messages)
            obj = _json_or_none(reply)
        if not isinstance(obj, dict) or "expected" not in obj:
            raise ValueError("drafter reply has no 'expected' object")
        expected = validate_expected(obj["expected"], self.extra_keys)
        long = [f for f in expected.get("facts", []) if len(f.split()) > self.MAX_FACT_WORDS]
        if long:  # one correction round: facts are matched verbatim, so sentences always fail
            fix = (
                f"These facts are sentences, which no correct reply would contain word for word: "
                f"{json.dumps(long)}. Rewrite them as atomic facts (single amounts, ids, dates or "
                f"phrases of at most four words) and reply with the whole JSON object again."
            )
            retry = _json_or_none(
                self.llm.complete(
                    [*messages, {"role": "assistant", "content": reply}, {"role": "user", "content": fix}]
                )
            )
            if isinstance(retry, dict) and "expected" in retry:
                with contextlib.suppress(ValueError):  # keep the first draft if the rewrite is malformed
                    expected, obj = validate_expected(retry["expected"], self.extra_keys), retry
        conf = obj.get("confidence")
        e = Expectation(
            expectation_id(inputs),
            inputs,
            expected,
            source_trace=trace.trace_id,
            case_id=trace.case_id,
            rationale=str(obj.get("rationale", ""))[:4000],
            confidence=float(conf) if isinstance(conf, int | float) else None,
            drafted_by=self.name,
            tags=list(trace.meta.get("case_tags") or []),
            group=trace.meta.get("group"),  # an imported session: its turns stay one unit
        )
        if self.verify is not None:
            try:
                e.verify = asdict(self.verify(e))
            except Exception as exc:  # a failed check is information for the reviewer, not a crash
                e.verify = {
                    "ok": False,
                    "detail": f"verify raised {type(exc).__name__}: {exc}",
                    "preview": None,
                }
        return e


def draft_many(
    traces: Iterable[Trace],
    drafter: Drafter,
    store: ExpectationStore,
    only_failed: bool = False,
    limit: int | None = None,
    workers: int = 1,
    on_error: Callable[[Trace, Exception], None] | None = None,
) -> list[Expectation]:
    """Draft one expectation per distinct request not already in the store (any status)."""
    have = set(store.load())
    todo: list[Trace] = []
    for t in traces:
        if limit is not None and len(todo) >= limit:
            break
        if only_failed and not (t.error or t.passed is False):
            continue
        inputs = drafter.inputs_of(t) if drafter.inputs_of else plain(t.inputs)
        eid = expectation_id(inputs)
        if eid in have:
            continue
        have.add(eid)
        todo.append(t)

    def one(t: Trace) -> Expectation | None:
        try:
            return store.add(drafter.draft(t))
        except Exception as exc:
            if on_error is not None:
                on_error(t, exc)
            return None

    with ThreadPoolExecutor(max(1, workers)) as pool:
        return [e for e in pool.map(one, todo) if e is not None]


def cases_from(
    store: ExpectationStore, status: str = "confirmed", pin: str | None = None, tag: str = "groundtruth"
) -> list[Case]:
    """Confirmed expectations as cases. `pin` (e.g. "test") fixes their split; by default they are
    split like any other case. Cases are marked so `expectation_scorer` knows to score them."""
    out = []
    for e in sorted(store.with_status(status), key=lambda e: e.id):
        meta = {
            "source": "groundtruth",
            "expectation": e.id,
            "trace": e.source_trace,
            "group": e.group or f"gt-{e.id}",
        }
        if pin:
            meta["split"] = pin
        out.append(Case(f"gt-{e.id}", dict(e.inputs), e.expected, [*e.tags, tag], meta))
    return out


# -- scoring -----------------------------------------------------------------------------------------
def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _number(x: Any) -> float | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, int | float):
        return float(x)
    m = re.fullmatch(r"\s*[$€£]?\s*(-?[\d,]*\.?\d+)\s*%?\s*", str(x))
    return float(m.group(1).replace(",", "")) if m else None


def _answer_ok(spec: Any, got: Any) -> tuple[bool, str]:
    if isinstance(spec, dict) and "value" in spec:
        want, match, tol = spec["value"], spec.get("match", "exact"), float(spec.get("tol", 1e-6))
    else:
        want, match, tol = spec, "exact", 1e-6
    if match == "number":
        a, b = _number(want), _number(got)
        ok = a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(a))
    elif match == "normalized":
        ok = _norm(want) == _norm(got)
    else:
        ok = want == got
    return ok, f"answer: expected {want!r}, got {got!r}"


def _args_match(want: dict, got: dict) -> bool:
    return all(k in got and (got[k] == v or _norm(got[k]) == _norm(v)) for k, v in want.items())


def tool_calls_of(trace: Trace) -> list[dict]:
    """Every tool call in a trace, in order: {"name", "args"}."""
    out = []
    for s in trace.spans:
        if s.kind == "tool" and not s.error:
            args = plain(s.inputs)
            out.append(
                {
                    "name": s.name.removeprefix("tool."),
                    "args": args if isinstance(args, dict) else {"input": args},
                }
            )
    return out


def _tool_calls_ok(expected: list[dict], actual: list[dict], ordered: bool) -> tuple[bool, str]:
    used: set[int] = set()
    pos = 0
    for want in expected:
        hits = [
            i
            for i, c in enumerate(actual)
            if i not in used
            and (not ordered or i >= pos)
            and c["name"] == want["name"]
            and _args_match(want.get("args", {}), c["args"])
        ]
        if not hits:
            same = [c["args"] for c in actual if c["name"] == want["name"]]
            why = f"called with {same[-1]}" if same else "never called"
            return False, f"tool {want['name']}({json.dumps(want.get('args', {}))}): {why}"
        used.add(hits[0])
        pos = hits[0] + 1
    return True, ""


def _state_ok(spec: dict, trace: Trace) -> tuple[bool, str]:
    states = trace.meta.get("state") or {}
    name = spec.get("name") or (next(iter(states)) if len(states) == 1 else None)
    info = states.get(name) if name else None
    if info is None or "changes" not in info:
        return False, f"state: no tracked state {name or '(name it in expected.state.name)'} in this run"
    if info.get("n_changes", 0) > len(info["changes"]):
        return False, f"state: {info['n_changes']} changes, more than were recorded; cannot check"
    made = {c["path"]: c for c in info["changes"]}
    for want in spec.get("changes", []):
        got = made.get(want["path"])
        if got is None:
            # a change to a parent (e.g. a whole new row) contains the wanted path
            parent = next(
                (c for p, c in made.items() if want["path"].startswith(p + "/") and "after" in c), None
            )
            if parent is None:
                return False, f"state: {want['path']} was not changed"
            try:
                value = pointer_get(parent["after"], want["path"][len(parent["path"]) :])
            except (KeyError, IndexError, ValueError):
                return False, f"state: {want['path']} was not changed"
            got = {"op": "change", "after": value}
        if "op" in want and want["op"] != got["op"]:
            return False, f"state: {want['path']} expected {want['op']}, was {got['op']}"
        if "after" in want and got.get("after") != want["after"]:
            return False, f"state: {want['path']} is {got.get('after')!r}, expected {want['after']!r}"
    if spec.get("exact"):
        wanted = [w["path"] for w in spec.get("changes", [])]
        stray = [
            p
            for p in made
            if not any(p == w or p.startswith(w + "/") or w.startswith(p + "/") for w in wanted)
        ]
        if stray:
            return False, f"state: unexpected changes at {stray[:5]}"
    return True, ""


def expectation_scorer(
    answer_of: Callable[[Any], Any] | None = None,
    text_of: Callable[[Any], str] | None = None,
    tool_calls: Callable[[Trace], list[dict]] | None = None,
    extra: dict[str, Callable[[Any, Any, Trace], Any]] | None = None,
    fallback: Callable | None = None,
) -> Callable:
    """Score a run against `case.expected`. Each key present is one check; the score is the share of
    checks passed and the case passes only if all do. `answer_of(output)` picks the answer out of the
    output (default: `output["answer"]` for dicts, else the output), `text_of(output)` the reply text
    that facts are looked for in (default: the whole output as text), `tool_calls(trace)` the calls
    made (default: tool spans). `extra[key](expected_value, output, trace)` checks project keys.
    With `fallback`, cases that are not ground-truth cases are scored by it instead."""
    extra = dict(extra or {})

    def default_answer(output):
        return output.get("answer") if isinstance(output, dict) and "answer" in output else output

    def default_text(output):
        return output if isinstance(output, str) else json.dumps(plain(output), default=str)

    get_answer, get_text, get_calls = (
        answer_of or default_answer,
        text_of or default_text,
        tool_calls or tool_calls_of,
    )

    def scorer(case: Case, output: Any, trace: Trace | None = None) -> Score:
        if fallback is not None and case.meta.get("source") != "groundtruth":
            return as_score(fallback(case, output, trace))
        exp = case.expected or {}
        results: list[tuple[str, bool, str]] = []
        if "answer" in exp:
            ok, why = _answer_ok(exp["answer"], get_answer(output))
            results.append(("answer", ok, why))
        if exp.get("facts"):
            text = _norm(get_text(output))
            missing = [f for f in exp["facts"] if _norm(f) not in text]
            results.append(("facts", not missing, f"reply does not say {missing}"))
        calls = (
            get_calls(trace)
            if trace is not None and ("tool_calls" in exp or "forbidden_tools" in exp)
            else []
        )
        if exp.get("tool_calls"):
            ok, why = _tool_calls_ok(exp["tool_calls"], calls, bool(exp.get("tool_calls_ordered")))
            results.append(("tool_calls", ok, why))
        if exp.get("forbidden_tools"):
            bad = sorted({c["name"] for c in calls} & set(exp["forbidden_tools"]))
            results.append(("forbidden_tools", not bad, f"called forbidden tools {bad}"))
        if "state" in exp:
            ok, why = _state_ok(exp["state"], trace) if trace is not None else (False, "state: no trace")
            results.append(("state", ok, why))
        for key, check in extra.items():
            if key in exp:
                s = as_score(check(exp[key], output, trace))
                results.append((key, s.passed, f"{key}: {s.detail or 'failed'}"))
        unknown = set(exp) - set(KEYS) - set(extra)
        if unknown:
            raise ValueError(f"no check for expected keys {sorted(unknown)}; pass them in extra=")
        if not results:
            raise ValueError(f"case {case.id} has no expected outcome to check")
        failed = [why for _, ok, why in results if not ok]
        passed = len(results) - len(failed)
        return Score(
            passed / len(results), not failed, "; ".join(failed) or None, {k: ok for k, ok, _ in results}
        )

    return scorer
