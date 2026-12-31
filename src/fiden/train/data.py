"""Training data from recorded runs: what one component (or the whole agent) said when it was right,
on training cases only.

- **SFT** rows are (input -> known-good output). Known-good is a run the scorer passed: a passing run
  of the base config, or a teacher config's run (a stronger model in that role) that passes. With
  `unit="llm"` (the default) a row is one model call inside the component, exactly as the model saw
  it (its chat messages) and answered, so a model fine-tuned on the rows is trained on the prompts it
  will be served; `unit="component"` makes one row per component call, its inputs to its output.
- **DPO** rows pair a passing and a failing output for the same prompt (the same case, the same
  messages): `{"prompt", "chosen", "rejected"}`.

**Only training cases.** Every row passes through `TrainOnly`, built from the project's split
assignment: its case must be in the train split, the case its run came from (a component case's
`source_case`) must be a train case too, and its group must hold no validation or test case. A row
that fails any of these raises `SplitLeak`; nothing is silently dropped, because a leak means the
caller handed over the wrong runs. The manifest written next to the data (`manifest.json`) records
the cases, the split assignment's fingerprint, the teacher config and the files' hashes; it travels
with the trained model into the gate, which checks it again against the test set it judges on."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fiden.evals.cases import SPLITS, Case, Splits
from fiden.tracing.codec import plain
from fiden.tracing.recorder import component_spans
from fiden.tracing.span import Span, Trace


class SplitLeak(ValueError):
    """A validation or test case (or one in their groups) was about to become training data."""


def split_fingerprint(splits: Splits) -> str:
    """A hash of which case is in which split (and group): two exports agree on it only if the split
    assignment they were cut from is the same."""
    rows = sorted((c.id, name, c.group) for name in SPLITS for c in splits[name])
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


class TrainOnly:
    """The check every training row passes. `splits` is the split assignment of the cases the rows
    come from; `source` (for component cases) the end-to-end project's, which their `source_case`
    must be a training case of."""

    def __init__(self, splits: Splits, source: Splits | None = None):
        self.train = {c.id for c in splits.train}
        held = [*splits.val, *splits.test, *((source.val + source.test) if source else [])]
        self.held_ids = {c.id for c in held} | {c.meta.get("source_case") for c in held} - {None}
        self.held_groups = {c.group for c in held}
        self.source_train = {c.id for c in source.train} if source else None
        self.fingerprint = split_fingerprint(splits)

    def check(self, case: Case) -> Case:
        if case.id not in self.train:
            raise SplitLeak(f"{case.id} is not a training case: only the train split may be trained on")
        if case.group in self.held_groups:
            raise SplitLeak(f"{case.id}: its group {case.group!r} holds a validation or test case")
        src = case.meta.get("source_case")
        if src is not None and (
            src in self.held_ids or (self.source_train is not None and src not in self.source_train)
        ):
            raise SplitLeak(f"{case.id}: it comes from {src!r}, which is not a training case")
        return case


# -- rows from traces -----------------------------------------------------------------------------------
def _text(value: Any) -> str:
    value = plain(value)
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):  # content blocks
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in value)
    if isinstance(value, dict):
        for k in ("content", "text", "output"):
            if isinstance(value.get(k), (str, list)):
                return _text(value[k])
    return json.dumps(value, default=str)


def chat_messages(raw: Any) -> list[dict] | None:
    """A model call's recorded input as plain chat turns (system / user / assistant text), the way a
    text-only chat model receives it: content blocks joined, tool results as user turns, consecutive
    turns of one role merged. None if the input holds no messages."""
    raw = plain(raw)
    if isinstance(raw, dict):
        raw = raw.get("messages", raw.get("prompt"))
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}]
    if not isinstance(raw, list) or not all(isinstance(m, dict) for m in raw):
        return None
    out: list[dict] = []
    for m in raw:
        role = m.get("role", "user")
        role = role if role in ("system", "assistant") else "user"
        text = _text(m.get("content"))
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + text
        else:
            out.append({"role": role, "content": text})
    return out or None


def _children(trace: Trace) -> dict[str | None, list[Span]]:
    kids: dict[str | None, list[Span]] = {}
    for s in trace.spans:
        kids.setdefault(s.parent_id, []).append(s)
    return kids


def model_calls(trace: Trace, span: Span | None, component: str | None) -> list[Span]:
    """The model calls (kind "llm") that ran live inside `span` (the whole run when None), leaving out
    replayed copies and the calls of another component nested in it (a coworker it delegated to)."""
    kids = _children(trace)
    roots = kids.get(span.span_id, []) if span is not None else kids.get(None, [])
    out, stack = [], list(reversed(roots))
    while stack:
        s = stack.pop()
        if s.attrs.get("replayed"):
            continue
        nested = s.kind in ("agent", "component") and not s.attrs.get("observed") and s.name != component
        if nested and component is not None:
            continue
        if s.kind == "llm":
            out.append(s)
        stack.extend(reversed(kids.get(s.span_id, [])))
    return sorted(out, key=lambda s: s.start or 0)


@dataclass
class Row:
    case: str
    source_case: str | None
    group: str
    origin: str  # "passing" (a passing run of the base config) or "teacher"
    trace: str
    messages: list[dict]
    completion: str
    passed: bool
    call: int = 0  # which model call of the component call


def rows(trace: Trace, case: Case, component: str | None, origin: str, unit: str = "llm") -> list[Row]:
    """The rows one run gives: its `case`'s component call (`meta["component"]["call"]`, or the whole
    run), as model calls or as one component row."""
    k = int((case.meta.get("component") or {}).get("call", 0))
    span = None
    if component is not None:
        spans = component_spans(trace, component)
        if len(spans) <= k or spans[k].error:
            return []
        span = spans[k]
    base = {"case": case.id, "source_case": case.meta.get("source_case"), "group": case.group,
            "origin": origin, "trace": trace.trace_id, "passed": bool(trace.passed)}  # fmt: skip
    if unit == "component":
        inputs = plain(span.inputs if span is not None else trace.inputs)
        output = span.output if span is not None else trace.output
        prompt = inputs if isinstance(inputs, str) else json.dumps(inputs, indent=1, default=str)
        return [Row(**base, messages=[{"role": "user", "content": prompt}], completion=_text(output))]
    out = []
    for i, s in enumerate(model_calls(trace, span, component)):
        msgs = chat_messages(s.inputs)
        if msgs is None or s.error:
            continue
        out.append(Row(**base, messages=msgs, completion=_text(s.output), call=i))
    return out


def collect(
    runs: Iterable[tuple[str, list[Trace]]],
    cases: list[Case],
    guard: TrainOnly,
    component: str | None,
    unit: str = "llm",
) -> list[Row]:
    """Every row from `runs` ((origin, traces) pairs) whose case is one of `cases`, each case checked by
    `guard` first: a run of a case outside the train split raises `SplitLeak`."""
    by_id = {c.id: c for c in cases}
    out: list[Row] = []
    for origin, traces in runs:
        for t in traces:
            if t.outcome.get("unavailable") or t.outcome.get("scorer_error"):
                continue
            case = by_id.get(t.case_id or "")
            if case is None:
                raise SplitLeak(f"run {t.trace_id} is of {t.case_id!r}, which is not a training case")
            guard.check(case)
            out.extend(rows(t, case, component, origin, unit))
    return out


def _key(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def sft(all_rows: list[Row], per_case: int | None = None) -> list[Row]:
    """The passing rows, at most `per_case` component calls per case (teacher runs first in the
    order given), with exact duplicates removed."""
    seen, kept, calls = set(), [], {}
    for r in all_rows:
        if not r.passed:
            continue
        chosen = calls.setdefault(r.case, [])
        if r.trace not in chosen:
            if per_case is not None and len(chosen) >= per_case:
                continue
            chosen.append(r.trace)
        key = (_key(r.messages), r.completion)
        if key not in seen:
            seen.add(key)
            kept.append(r)
    return kept


def dpo(all_rows: list[Row]) -> list[dict]:
    """Pairs of a passing and a failing completion of the same prompt, one per failing row."""
    passing: dict[tuple[str, str], list[Row]] = {}
    for r in all_rows:
        if r.passed:
            passing.setdefault((r.case, _key(r.messages)), []).append(r)
    pairs = []
    for r in all_rows:
        good = passing.get((r.case, _key(r.messages))) if not r.passed else None
        if good:
            g = good[len(pairs) % len(good)]
            if g.completion != r.completion:
                pairs.append({"prompt": r.messages, "chosen": g.completion, "rejected": r.completion,
                              "_case": r.case, "_origin": [g.origin, r.origin]})  # fmt: skip
    return pairs


def _valid_groups(groups: list[str], share: float = 0.12) -> set[str]:
    """A few training groups held out for the trainer's own validation loss (still train-split cases:
    the project's validation split stays untouched)."""
    ranked = sorted(set(groups), key=lambda g: hashlib.sha256(f"fiden-train-valid:{g}".encode()).hexdigest())
    n = max(1, round(share * len(ranked))) if len(ranked) > 1 else 0
    return set(ranked[:n])


def write(
    out: str | Path,
    fmt: str,
    all_rows: list[Row],
    guard: TrainOnly,
    *,
    component: str | None,
    unit: str,
    project: str,
    teacher: dict | None = None,
    scorer: str | None = None,
    per_case: int | None = None,
    test_fingerprint: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Write `train.jsonl`, `valid.jsonl` and `manifest.json` into `out`; returns the manifest."""
    if fmt not in ("sft", "dpo"):
        raise ValueError(f"format must be sft or dpo, not {fmt!r}")
    from fiden.provenance import output_dir

    out = output_dir(out)
    if fmt == "sft":
        kept = sft(all_rows, per_case)
        records = [{"messages": [*r.messages, {"role": "assistant", "content": r.completion}]} for r in kept]
        meta = [(r.case, r.group, r.origin, r.source_case) for r in kept]
    else:
        pairs = dpo(all_rows)
        records = [{k: v for k, v in p.items() if not k.startswith("_")} for p in pairs]
        by_case = {r.case: r for r in all_rows}
        meta = [(p["_case"], by_case[p["_case"]].group, "+".join(p["_origin"]), by_case[p["_case"]].source_case)
                for p in pairs]  # fmt: skip
    if not records:
        raise ValueError(
            "no training rows: no passing run of a training case"
            + (" with a failing pair" if fmt == "dpo" else "")
        )
    hold = _valid_groups([m[1] for m in meta])
    files = {"train.jsonl": [], "valid.jsonl": []}
    for rec, m in zip(records, meta, strict=True):
        files["valid.jsonl" if m[1] in hold else "train.jsonl"].append(rec)
    digests = {}
    for name, recs in files.items():
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
        (out / name).write_text(body)
        digests[name] = hashlib.sha256(body.encode()).hexdigest()[:16]
    origins: dict[str, int] = {}
    for m in meta:
        origins[m[2]] = origins.get(m[2], 0) + 1
    manifest = {
        "kind": "fiden.training-data",
        "version": 1,
        "project": project,
        "component": component,
        "format": fmt,
        "unit": unit,
        "split": "train",
        "split_fingerprint": guard.fingerprint,
        "test_fingerprint": test_fingerprint,
        "cases": sorted({m[0] for m in meta}),
        "source_cases": sorted({m[3] for m in meta if m[3]}),
        "groups": sorted({m[1] for m in meta}),
        "rows": {"train": len(files["train.jsonl"]), "valid": len(files["valid.jsonl"])},
        "valid_groups": sorted(hold),
        "by_origin": origins,
        "teacher": teacher,
        "scorer": scorer,
        "per_case": per_case,
        "files": digests,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **(extra or {}),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_manifest(data: str | Path) -> dict:
    path = Path(data) / "manifest.json"
    if not path.exists():
        raise ValueError(f"{data}: no manifest.json (write the data with fiden train export)")
    manifest = json.loads(path.read_text())
    for name, digest in (manifest.get("files") or {}).items():
        body = (Path(data) / name).read_bytes()
        if hashlib.sha256(body).hexdigest()[:16] != digest:
            raise ValueError(f"{data}/{name} changed since it was exported: export it again")
    return manifest
