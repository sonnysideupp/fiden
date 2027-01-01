"""What `fiden ui` shows, as JSON: runs, spans, the system graph, blame, failure types and gate
verdicts, read from fiden's own files and computed with fiden's own code. Every value that came from
a trace passes through `Privacy` first: the `[privacy]` filter (emails, keys, card numbers, ...) and
the output keys `redact` hides, as `fiden.toml` sets them."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.evals.costs import span_tokens
from fiden.groundtruth import redact as drop_keys
from fiden.redact import Redactor
from fiden.text import clip
from fiden.tracing.codec import plain
from fiden.tracing.span import Span, Trace, tree_order, without_bulk

CLIP = 20_000  # characters of one string shown; the rest is cut, saying how much
ITEMS = 400  # items of one list shown


def _clip(value: Any, n: int = CLIP, depth: int = 0) -> Any:
    if isinstance(value, str):
        return value if len(value) <= n else value[:n] + f"… [{len(value) - n:,} more characters]"
    if depth > 40:
        return "…"
    if isinstance(value, dict):
        return {str(k): _clip(v, n, depth + 1) for k, v in value.items()}
    if isinstance(value, list | tuple):
        out = [_clip(v, n, depth + 1) for v in list(value)[:ITEMS]]
        if len(value) > ITEMS:
            out.append(f"… [{len(value) - ITEMS:,} more items]")
        return out
    if isinstance(value, float) and value != value:  # NaN is not JSON
        return None
    return value


@dataclass
class Privacy:
    """The `[privacy]` filter and the hidden output keys, applied to everything shown."""

    kinds: tuple[str, ...] = ()
    patterns: dict[str, str] = field(default_factory=dict)
    keys: tuple[str, ...] = ()

    @classmethod
    def from_settings(cls, st: Any) -> Privacy:
        return cls(tuple(st.pii), dict(st.pii_patterns or {}), tuple(st.redact or ()))

    @property
    def on(self) -> bool:
        return bool(self.kinds or self.patterns)

    def scrubber(self) -> Scrub:
        return Scrub(self)

    def describe(self) -> dict:
        return {"pii": list(self.kinds), "patterns": sorted(self.patterns), "hidden_keys": list(self.keys)}


class Scrub:
    """One view's redaction: the same value gets the same placeholder throughout it."""

    def __init__(self, p: Privacy):
        self.p = p
        self.r = Redactor(p.kinds, p.patterns) if p.on else None

    def text(self, s: str | None) -> str | None:
        return self.r.redact(s) if (self.r is not None and isinstance(s, str) and s) else s

    def value(self, v: Any, depth: int = 0) -> Any:
        """A decoded value, cut to size, its hidden keys dropped and its strings filtered."""
        return self._walk(_clip(without_bulk(plain(v))), depth)

    def _walk(self, v: Any, depth: int) -> Any:
        if isinstance(v, str):
            return self.text(v)
        if depth > 40:
            return v
        if isinstance(v, dict):
            v = drop_keys(v, self.p.keys)
            return {self.text(k) if len(k) > 24 else k: self._walk(x, depth + 1) for k, x in v.items()}
        if isinstance(v, list):
            return [self._walk(x, depth + 1) for x in v]
        return v


# -- runs ------------------------------------------------------------------------------------------
_TEXT_KEYS = ("question", "query", "q", "message", "input", "request", "prompt", "text", "task",
              "instruction", "intent", "content")  # fmt: skip


def _title(inputs: Any) -> str:
    v = plain(inputs)
    if isinstance(v, dict) and set(v) <= {"args", "kwargs"}:  # an @fd.agent entry point's call
        args, kwargs = v.get("args") or [], v.get("kwargs") or {}
        v = args[0] if len(args) == 1 and not kwargs else kwargs if kwargs and not args else v
    if isinstance(v, list) and v and isinstance(v[-1], dict) and "content" in v[-1]:
        v = v[-1]  # a conversation: its last message
    if isinstance(v, dict):
        for k in _TEXT_KEYS:
            if isinstance(v.get(k), str) and v[k].strip():
                v = v[k]
                break
    text = v if isinstance(v, str) else json.dumps(v, default=str) if v is not None else ""
    return clip(text.strip(), 160, words=True)


def _cost(s: Span) -> float | None:
    v = plain((s.attrs or {}).get("cost_usd"))
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def status(t: Trace, running: bool = False) -> str:
    if running:
        return "running"
    if t.error:
        return "error"
    if t.passed is True:
        return "passed"
    if t.passed is False:
        return "failed"
    return "unscored"


def totals(t: Trace) -> dict:
    tin = tout = 0
    cost: float | None = None
    for s in t.spans:
        if s.kind == "llm":
            i, o = span_tokens(s)
            tin, tout = tin + i, tout + o
        c = _cost(s)
        if c is not None:
            cost = (cost or 0.0) + c
    return {
        "spans": len(t.spans),
        "llm": sum(s.kind == "llm" for s in t.spans),
        "tools": sum(s.kind in ("tool", "retriever") for s in t.spans),
        "errors": sum(bool(s.error) for s in t.spans),
        "tokens_in": tin,
        "tokens_out": tout,
        "cost_usd": cost,
    }


def _end(t: Trace) -> float:
    return max([t.end, *(s.end for s in t.spans)]) if t.end or t.spans else 0.0


def run_summary(t: Trace, scrub: Scrub, *, running: bool = False, source: str = "file",
                updated: float | None = None) -> dict:  # fmt: skip
    start = t.start or min((s.start for s in t.spans if s.start), default=0.0)
    end = _end(t)
    models = sorted({s.model for s in t.spans if s.model})
    fb = t.outcome.get("feedback") or {}
    return {
        "id": t.trace_id,
        "name": scrub.text(t.name),
        "title": scrub.text(_title(t.inputs)),
        "case": scrub.text(t.case_id),
        "status": status(t, running),
        "start": start,
        "ms": round(max(0.0, (end if end else time.time()) - start) * 1000) if start else None,
        "score": t.outcome.get("score"),
        "feedback": {k: v for k, v in fb.items() if isinstance(v, int | float | bool)},
        "error": scrub.text(clip(t.error, 300)) if t.error else None,
        "models": models,
        "source": source,
        "updated": updated,
        **_context(t, scrub),
        **totals(t),
    }


def _context(t: Trace, scrub: Scrub) -> dict:
    """Who the run was for and which build served it (fiden.tracing.production): the user as stored
    (hashed by default), the conversation and the release; only the fields the trace has."""
    from fiden.tracing.production import production

    p = production(t)
    out = {"user": scrub.text(p.user), "session": scrub.text(p.session), "release": scrub.text(p.release),
           "environment": scrub.text(p.environment)}  # fmt: skip
    return {k: v for k, v in out.items() if v}


def span_view(s: Span, depth: int, scrub: Scrub, t0: float, text: str | None = None) -> dict:
    tin, tout = span_tokens(s) if s.kind == "llm" else (0, 0)
    running = not s.end and not s.error
    return {
        "id": s.span_id,
        "parent": s.parent_id,
        "depth": depth,
        "kind": s.kind,
        "name": scrub.text(s.name),
        "component": s.component,
        "attempt": s.attempt,
        "status": "running" if running else "error" if s.error else (s.status or "ok"),
        "start": round(s.start - t0, 6) if s.start and t0 else 0.0,
        "ms": None if running else round(s.duration_s * 1000, 3),
        "model": s.model,
        "tokens_in": tin,
        "tokens_out": tout,
        "cost_usd": _cost(s),
        "finish_reason": s.finish_reason,
        "error": scrub.text(s.error),
        "error_type": s.error_type,
        "replay": s.replay,
        "inputs": scrub.value(s.inputs),
        "output": scrub.value(s.output),
        "attrs": scrub.value(
            {k: v for k, v in (s.attrs or {}).items() if k not in ("replayable", "observed", "cost_usd")}
        ),
        **({"streamed": scrub.text(text)} if text else {}),
    }


def trace_view(t: Trace, scrub: Scrub, *, running: bool = False, source: str = "file",
               streamed: dict[str, str] | None = None, updated: float | None = None) -> dict:  # fmt: skip
    summary = run_summary(t, scrub, running=running, source=source, updated=updated)
    t0 = summary["start"] or 0.0
    streamed = streamed or {}
    o = t.outcome or {}
    return {
        **summary,
        "inputs": scrub.value(t.inputs),
        "output": scrub.value(t.output),
        "error": scrub.text(t.error),
        "outcome": scrub.value(
            {
                k: o[k]
                for k in (
                    "passed",
                    "score",
                    "detail",
                    "expected",
                    "feedback",
                    "feedback_reasons",
                    "scorer_error",
                )
                if k in o
            }
        ),  # fmt: skip
        "meta": scrub.value(
            {
                k: v
                for k, v in (t.meta or {}).items()
                if k in ("config", "environment", "trial", "source", "session")
            }
        ),  # fmt: skip
        "production": scrub.value(_production_dict(t)),
        "spans": [span_view(s, d, scrub, t0, streamed.get(s.span_id)) for s, d in tree_order(t.spans)],
    }


def _production_dict(t: Trace) -> dict:
    from fiden.tracing.production import production

    p = production(t)
    d = p.to_dict()
    if p.release:
        d["release"] = p.release
    return d


# -- analysis views -----------------------------------------------------------------------------------
def failed(t: Trace) -> bool:
    from fiden.attribution import not_scored

    return not not_scored(t) and (bool(t.error) or t.passed is False)


def graph_view(traces: list[Trace], blame: Any = None, clusters: list | None = None) -> dict:
    from fiden.graph import SystemGraph

    g = SystemGraph.from_traces(traces)
    if blame is not None:
        g.attach_blame(blame)
    if clusters is not None:
        g.attach_clusters(clusters)
    d = g.to_dict()
    n_failed = sum(failed(t) for t in traces)
    for n in d["nodes"]:
        through = max(0, int(n.get("scored") or 0) - int(n.get("passed") or 0))
        n["failed_through"] = through
        n["failure_share"] = round(through / n_failed, 4) if n_failed else None
        for c in n.get("clusters") or []:
            c["title"] = _cut_label(c.get("label") or "")
    d["runs"], d["failed"] = len(traces), n_failed
    d["scored"] = sum(t.passed is not None for t in traces)
    return d


_LABEL_CUTS = (("wrong: ", 80), ("after: ", 120))


def _cut_label(label: str) -> str:
    """A failure type's label to show: the clustering cuts a long reason at a fixed length (the label
    is also its key, so it stays as it is); a cut one ends in an ellipsis."""
    for prefix, n in _LABEL_CUTS:
        if label.startswith(prefix) and len(label) - len(prefix) >= n:
            return label.rstrip() + "\u2026"
    head, sep, rest = label.partition(": ")
    if sep and " " in head and len(rest) >= 80:  # kind:name ErrorClass: <reason cut at 80>
        return label.rstrip() + "\u2026"
    return label


def clusters_view(traces: list[Trace], clusters: list, scrub: Scrub) -> dict:
    n_failed = sum(failed(t) for t in traces)
    out = []
    for c in clusters:
        d = c.to_dict()
        d["title"] = _cut_label(d.get("label") or "")
        for k in ("label", "title", "description", "example"):
            d[k] = scrub.text(d.get(k))
        d["evidence"] = [scrub.text(e) for e in d.get("evidence") or []]
        d["signatures"] = [scrub.text(e) for e in d.get("signatures") or []]
        d["cases"] = [scrub.text(x) for x in d.get("cases") or []][:50]
        d["traces"] = [t.trace_id for t in c.traces][:50]
        d["share"] = round(c.size / n_failed, 4) if n_failed else None
        out.append(d)
    return {"runs": len(traces), "failed": n_failed, "clusters": out}


def blame_view(b: Any, traces: list[Trace], path: Path) -> dict:
    d = b.to_dict()
    d.pop("runs", None)
    by_id = {t.trace_id: t for t in traces}
    found = [tid for tid in b.failing if tid in by_id]
    # the failure rate of the runs blame was computed on: only when every one of them is in the traces
    # file, and then among the scored runs of the same config as the failing ones
    context = None
    if b.failing and len(found) == len(b.failing):
        configs = {json.dumps(plain(by_id[t].meta.get("config")), sort_keys=True, default=str) for t in found}
        same = [t for t in traces if t.passed is not None
                and json.dumps(plain(t.meta.get("config")), sort_keys=True, default=str) in configs]  # fmt: skip
        scored = len(same)
        n_failed = sum(failed(t) for t in same)
        if scored:
            context = {"scored": scored, "failed": n_failed, "fail_rate": n_failed / scored}
    comps = []
    for name in b.components:
        r, c = d["rates"].get(name), d["chance"].get(name)
        row: dict[str, Any] = {"component": name, "rate": r, "chance": c}
        if r is not None and context is not None:
            f = context["fail_rate"] * 100
            row["points"] = {"mid": r["rate"] * f, "low": r["ci_low"] * f, "high": r["ci_high"] * f}
            if c is not None:
                row["points"]["floor"] = c["rate"] * f
        comps.append(row)
    comps.sort(key=lambda x: -(x["rate"] or {}).get("rate", -1))
    return {"available": True, "path": str(path), "at": path.stat().st_mtime, "components": comps,
            "failing": len(b.failing), "context": context, "attribution": d["attribution"],
            "skipped": d["skipped"], "cost": d["cost"]}  # fmt: skip


def gate_view(path: Path, scrub: Scrub) -> dict:
    from fiden.compare import load

    comp = load(path)
    d = comp.to_dict()
    for row in d.get("cases") or []:
        for k in ("input", "expected"):
            row[k] = scrub.text(clip(row.get(k) or "", 2000, one_line=False)) if row.get(k) else row.get(k)
        for side in ("base_trials", "candidate_trials"):
            for tr in row.get(side) or []:
                for k in ("input", "output", "detail", "error"):
                    if isinstance(tr.get(k), str):
                        tr[k] = scrub.text(clip(tr[k], 2000, one_line=False))
                tr.pop("spans", None)
    d["score_line"] = comp.score_line()
    d["improved"] = comp.improved
    d["path"] = str(path)
    d["at"] = (path / "gate.json").stat().st_mtime if (path / "gate.json").is_file() else None
    return d
