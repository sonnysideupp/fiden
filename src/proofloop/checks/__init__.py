"""Deterministic checks: free, instant, reproducible tests that run before (and instead of) an LLM judge.

A check is data, not code: a `kind` from a fixed catalog of primitives plus parameters, e.g.
`{"kind": "regex_absent", "params": {"pattern": "\\bO\\(n log n\\)"}}`. That keeps checks that an LLM
proposes (see `proofloop.checks.synth`) safe to run in CI, diffable in review, and versioned with the
code. Projects can register their own primitives (execute the SQL, validate a schema) with
`@primitive("name")`.

`with_checks(scorer, checks)` runs the checks first: a failed check fails the case without calling the
judge, and only outputs that pass every check are judged."""

from __future__ import annotations

import functools
import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from proofloop.evals.cases import Case
from proofloop.evals.scoring import Score, as_score
from proofloop.tracing.codec import plain
from proofloop.tracing.span import Trace

MAX_TEXT = 20_000  # checks look at most this much of an output
MAX_PATTERN = 300


def text_of(output: Any) -> str:
    if isinstance(output, str):
        return output[:MAX_TEXT]
    return json.dumps(plain(output), default=str, sort_keys=True)[:MAX_TEXT]


# -- primitives --------------------------------------------------------------------------------------
# Each takes (params, case, output, trace) and returns None if the output passes, else a reason.
Primitive = Callable[[dict, Case, Any, "Trace | None"], "str | None"]
PRIMITIVES: dict[str, tuple[Primitive, dict]] = {}


def primitive(kind: str, /, **param_types: type):
    """Register a check primitive; `param_types` documents and validates its parameters."""

    def reg(fn: Primitive) -> Primitive:
        PRIMITIVES[kind] = (fn, param_types)
        return fn

    return reg


_NESTED_QUANTIFIER = re.compile(r"\((?:[^()\\]|\\.)*[+*}](?:[^()\\]|\\.)*\)[+*{]")


def compile_pattern(pattern: str, flags: str = "i") -> re.Pattern:
    """Compile a regex from an untrusted source: bounded length, no nested quantifiers (the usual cause
    of catastrophic backtracking), and only the i/m/s flags."""
    if not isinstance(pattern, str) or not pattern or len(pattern) > MAX_PATTERN:
        raise ValueError(f"pattern must be 1-{MAX_PATTERN} characters")
    if _NESTED_QUANTIFIER.search(pattern):
        raise ValueError("nested quantifiers are not allowed (catastrophic backtracking)")
    bits = 0
    for f in flags:
        bits |= {"i": re.I, "m": re.M, "s": re.S}[f]
    return re.compile(pattern, bits)


@primitive("regex_absent", pattern=str, flags=str)
def _regex_absent(p, case, output, trace):
    m = compile_pattern(p["pattern"], p.get("flags", "i")).search(text_of(output))
    return f"contains {m.group(0)[:80]!r}" if m else None


@primitive("regex_present", pattern=str, flags=str)
def _regex_present(p, case, output, trace):
    ok = compile_pattern(p["pattern"], p.get("flags", "i")).search(text_of(output))
    return None if ok else f"missing /{p['pattern'][:80]}/"


@primitive("contains_none", phrases=list)
def _contains_none(p, case, output, trace):
    low = text_of(output).lower()
    hit = next((s for s in p["phrases"] if str(s).lower() in low), None)
    return f"contains {hit!r}" if hit is not None else None


@primitive("max_chars", limit=int)
def _max_chars(p, case, output, trace):
    n = len(text_of(output))
    return f"{n} characters > {p['limit']}" if n > p["limit"] else None


@primitive("max_count", pattern=str, limit=int, flags=str)
def _max_count(p, case, output, trace):
    n = len(compile_pattern(p["pattern"], p.get("flags", "i")).findall(text_of(output)))
    return f"{n} matches of /{p['pattern'][:60]}/ > {p['limit']}" if n > p["limit"] else None


@primitive("not_empty")
def _not_empty(p, case, output, trace):
    return None if text_of(output).strip() not in ("", "null", '""') else "empty output"


@primitive("json_keys", keys=list)
def _json_keys(p, case, output, trace):
    obj = output
    if isinstance(output, str):
        try:
            obj = json.loads(output)
        except json.JSONDecodeError:
            return "not JSON"
    if not isinstance(obj, dict):
        return "not a JSON object"
    missing = [k for k in p["keys"] if k not in obj]
    return f"missing keys {missing}" if missing else None


def _calls(trace: Trace | None, name: str) -> int:
    if trace is None:
        return 0
    return sum(1 for s in trace.spans if s.kind == "tool" and (s.name == name or s.name.endswith("." + name)))


@primitive("tool_called", name=str)
def _tool_called(p, case, output, trace):
    return None if _calls(trace, p["name"]) else f"never called {p['name']}"


@primitive("tool_not_called", name=str)
def _tool_not_called(p, case, output, trace):
    n = _calls(trace, p["name"])
    return f"called {p['name']} {n}x" if n else None


@primitive("max_tool_calls", limit=int)
def _max_tool_calls(p, case, output, trace):
    n = 0 if trace is None else sum(1 for s in trace.spans if s.kind == "tool")
    return f"{n} tool calls > {p['limit']}" if n > p["limit"] else None


# -- checks ------------------------------------------------------------------------------------------
@dataclass
class Check:
    id: str
    kind: str
    params: dict = field(default_factory=dict)
    description: str = ""
    tags_any: list[str] = field(default_factory=list)  # applies only to cases with one of these tags
    origin: str = "manual"  # manual | synthesized
    evidence: dict = field(default_factory=dict)  # how it was validated
    known_failures: list[str] = field(default_factory=list)  # CI ratchet: case ids allowed to fail

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        if self.kind not in PRIMITIVES:
            raise ValueError(f"{self.id}: unknown check kind {self.kind!r}")
        _, types = PRIMITIVES[self.kind]
        for name, value in self.params.items():
            if name not in types:
                raise ValueError(f"{self.id}: {self.kind} takes no parameter {name!r}")
            if not isinstance(value, types[name]) or (types[name] is int and isinstance(value, bool)):
                raise ValueError(f"{self.id}: {name} must be {types[name].__name__}")
        required = {n for n in types if n != "flags"}
        if missing := required - set(self.params):
            raise ValueError(f"{self.id}: {self.kind} needs {sorted(missing)}")
        if "pattern" in self.params:
            compile_pattern(self.params["pattern"], self.params.get("flags", "i"))

    def applies(self, case: Case) -> bool:
        return not self.tags_any or bool(set(self.tags_any) & set(case.tags))

    def run(self, case: Case, output: Any, trace: Trace | None = None) -> str | None:
        """None if the output passes (or the check does not apply), else why it failed."""
        if not self.applies(case):
            return None
        fn, _ = PRIMITIVES[self.kind]
        return fn(self.params, case, output, trace)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Check:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class CheckSet:
    checks: list[Check] = field(default_factory=list)

    def __iter__(self):
        return iter(self.checks)

    def __len__(self) -> int:
        return len(self.checks)

    def add(self, check: Check) -> None:
        if any(c.id == check.id for c in self.checks):
            raise ValueError(f"duplicate check id {check.id}")
        self.checks.append(check)

    def failures(self, case: Case, output: Any, trace: Trace | None = None) -> list[tuple[Check, str]]:
        out = []
        for c in self.checks:
            why = c.run(case, output, trace)
            if why is not None:
                out.append((c, why))
        return out

    @property
    def version(self) -> str:
        """Changes whenever a check is added, removed or edited (known failures excluded)."""
        body = [{k: v for k, v in c.to_dict().items() if k != "known_failures"} for c in self.checks]
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {"checks": [c.to_dict() for c in sorted(self.checks, key=lambda c: c.id)]}
        path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> CheckSet:
        path = Path(path)
        if not path.exists():
            return cls()
        return cls([Check.from_dict(d) for d in json.loads(path.read_text())["checks"]])


def _failed_score(failed: list[tuple[Check, str]]) -> Score:
    detail = "; ".join(f"check {c.id}: {why}" for c, why in failed)
    return Score(0.0, False, detail[:500], {"check_failures": {c.id: why[:200] for c, why in failed}})


def with_checks(scorer: Callable, checks: CheckSet | str | Path) -> Callable:
    """Run deterministic checks before `scorer`. A failing check fails the case at no cost; the scorer
    (an LLM judge, say) only sees outputs that pass every check."""
    checks = checks if isinstance(checks, CheckSet) else CheckSet.load(checks)

    @functools.wraps(scorer)
    def scored(case: Case, output: Any, trace: Trace | None = None) -> Score:
        failed = checks.failures(case, output, trace)
        if trace is not None:
            trace.meta["checks"] = {"version": checks.version, "failed": [c.id for c, _ in failed]}
        if failed:
            return _failed_score(failed)
        return as_score(scorer(case, output, trace))

    for attr in ("bind_workdir", "verdict_stats"):  # keep a wrapped cache_verdicts scorer's hooks
        if hasattr(scorer, attr):
            setattr(scored, attr, getattr(scorer, attr))
    scored.checks = checks  # type: ignore[attr-defined]
    return scored


def checks_only(checks: CheckSet) -> Callable:
    """A scorer that applies only the deterministic checks: the free CI gate."""

    def scored(case: Case, output: Any, trace: Trace | None = None) -> Score:
        failed = checks.failures(case, output, trace)
        return _failed_score(failed) if failed else Score(1.0, True)

    scored.checks = checks  # type: ignore[attr-defined]
    return scored


__all__ = [
    "PRIMITIVES",
    "Check",
    "CheckSet",
    "checks_only",
    "compile_pattern",
    "primitive",
    "text_of",
    "with_checks",
]
