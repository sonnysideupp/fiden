"""Turn judged failures into deterministic checks.

An LLM judge explains each failure ("tells the candidate the approach is right", "markdown in a
spoken turn"). Many of those failures have a mechanical signature. `synthesize_checks` shows a model
the judged failures (and some passes) and asks for checks from the primitive catalog; then every
proposal must earn its place on the labeled data, never on the model's word:

- it compiles and is safe to run (fixed primitives, bounded regexes, no code);
- it never fails an output the judge passed (zero false alarms on every labeled pass): a check that
  blocks good outputs makes CI flaky and teaches people to ignore it;
- it catches judged failures on held-out examples, not only on the ones it was written from
  (examples are split by case group, so it cannot just memorize those cases);
- it catches something the existing checks don't.

Accepted checks are written to a checks file for review in a PR, like any other test change."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from proofloop.checks import PRIMITIVES, Check, CheckSet, text_of
from proofloop.evals.cases import Case, split
from proofloop.evals.stats import wilson
from proofloop.llm import ChatModel, extract_json
from proofloop.tracing.span import Trace


@dataclass
class Example:
    """One judged output: the material checks are proposed from and validated on."""

    case: Case
    output: Any
    passed: bool
    reason: str = ""
    trace: Trace | None = None


def examples_from_traces(traces: list[Trace], cases: list[Case] | None = None) -> list[Example]:
    """Judged runs from a trace store. Unscored runs (the judge failed) and crashes are skipped."""
    by_id = {c.id: c for c in cases or []}
    out = []
    for t in traces:
        if t.error or t.outcome.get("scorer_error") or t.outcome.get("passed") is None:
            continue
        case = by_id.get(t.case_id) or Case(
            t.case_id or t.trace_id, {}, tags=list(t.meta.get("case_tags", []))
        )
        out.append(Example(case, t.output, bool(t.outcome["passed"]), t.outcome.get("detail") or "", t))
    return out


def _catalog() -> str:
    lines = []
    for name, (_fn, types) in sorted(PRIMITIVES.items()):
        params = ", ".join(f"{k}: {v.__name__}" for k, v in types.items()) or "none"
        lines.append(f"- {name}({params})")
    return "\n".join(lines)


SYNTH_PROMPT = """You turn an LLM judge's verdicts into deterministic checks that can run in CI \
without the judge.

## What the system does
{brief}

## Check kinds you may use (nothing else; no code)
{catalog}
Regex flags default to "i" (case-insensitive); allowed flags are i, m, s. Use \\b word boundaries. \
`tags_any` restricts a check to cases having one of those tags.

## Judged FAILURES (output, then the judge's reason)
{failures}

## Judged PASSES (a check must not fail any output like these)
{passes}

## Existing checks (do not duplicate)
{existing}

Propose up to {n} checks. Each must catch a recurring, mechanical failure pattern above and must not \
fire on any of the passing outputs. Prefer precise patterns over broad ones: a check that blocks good \
outputs is worse than no check. Do not encode one case's specifics.

Return JSON only: [{{"id": "short-kebab-id", "kind": "...", "params": {{...}}, "description": "the \
failure it catches", "tags_any": []}}]"""


def _show(ex: Example, n: int = 600) -> str:
    tags = f" [tags: {', '.join(ex.case.tags[:4])}]" if ex.case.tags else ""
    body = re.sub(r"\s+", " ", text_of(ex.output))[:n]
    return f"- {body}{tags}" + (f"\n  reason: {ex.reason[:300]}" if ex.reason else "")


@dataclass
class Synthesized:
    accepted: list[Check] = field(default_factory=list)
    rejected: list[tuple[dict, str]] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"{len(self.accepted)} checks accepted, {len(self.rejected)} rejected"]
        for c in self.accepted:
            e = c.evidence
            lines.append(
                f"  + {c.id} ({c.kind}): catches {e['caught_fit']}+{e['caught_holdout']} failures "
                f"(fit+held-out), 0 of {e['passes']} passes (false-alarm rate < {e['false_alarm_upper95']:.1%})"
            )
        lines += [f"  - {r.get('id', '?')}: {why}" for r, why in self.rejected]
        return "\n".join(lines)


def _caught(check: Check, examples: list[Example]) -> set[int]:
    """Identities of the examples `check` fires on."""
    out = set()
    for ex in examples:
        try:
            fired = check.run(ex.case, ex.output, ex.trace) is not None
        except Exception:  # a primitive that cannot handle this output counts as firing
            fired = True
        if fired:
            out.add(id(ex))
    return out


def _halves(examples: list[Example], salt: str) -> tuple[list[Example], list[Example]]:
    cases = list({ex.case.id: ex.case for ex in examples}.values())
    fit_ids = {c.id for c in split(cases, (0.5, 0.0, 0.5), salt=salt, text=None).train}
    return [ex for ex in examples if ex.case.id in fit_ids], [
        ex for ex in examples if ex.case.id not in fit_ids
    ]


def validate_check(
    check: Check,
    examples: list[Example],
    existing: CheckSet | None = None,
    min_caught: int = 2,
    salt: str = "checks",
) -> str | None:
    """None if `check` earns its place on the labeled examples (and fills in check.evidence), else why
    not. Use it for synthesized checks and for every hand edit of one."""
    fit, held = _halves(examples, salt)
    passes = [ex for ex in examples if ex.passed]
    fit_fail = [ex for ex in fit if not ex.passed]
    held_fail = [ex for ex in held if not ex.passed]
    if false_alarms := _caught(check, passes):
        return f"fails {len(false_alarms)} judged-pass outputs"
    caught_fit, caught_held = _caught(check, fit_fail), _caught(check, held_fail)
    if len(caught_fit | caught_held) < min_caught or not caught_held:
        return f"catches {len(caught_fit)} fit / {len(caught_held)} held-out failures (needs held-out)"
    others = [c for c in existing or [] if c.id != check.id]
    already: set[int] = set().union(*(_caught(c, fit_fail + held_fail) for c in others))
    if (caught_fit | caught_held) <= already:
        return "catches nothing the existing checks miss"
    check.evidence = {
        "caught_fit": len(caught_fit),
        "caught_holdout": len(caught_held),
        "failures": len(fit_fail) + len(held_fail),
        "passes": len(passes),
        # zero false alarms in N passes still allows a true rate up to this (95% upper bound)
        "false_alarm_upper95": round(wilson(0, len(passes))[1], 4),
    }
    return None


def synthesize_checks(
    llm: ChatModel,
    examples: list[Example],
    brief: str,
    existing: CheckSet | None = None,
    n: int = 8,
    min_caught: int = 2,
    max_show: int = 40,
    salt: str = "checks",
) -> Synthesized:
    """Propose checks from the fit half of `examples` and keep only those that validate (see module
    docstring). Every labeled pass counts against a check, fit and held-out alike."""
    existing = existing or CheckSet()
    fit, _ = _halves(examples, salt)
    fit_fail = [ex for ex in fit if not ex.passed]
    out = Synthesized()
    if not fit_fail:
        return out
    prompt = SYNTH_PROMPT.format(
        brief=brief,
        catalog=_catalog(),
        failures="\n".join(_show(ex) for ex in fit_fail[:max_show]),
        passes="\n".join(_show(ex, 300) for ex in [ex for ex in fit if ex.passed][: max_show // 2])
        or "(none)",
        existing="\n".join(f"- {c.id}: {c.kind} {json.dumps(c.params)}" for c in existing) or "(none)",
        n=n,
    )
    raw = extract_json(llm.complete([{"role": "user", "content": prompt}]))
    kept = CheckSet(list(existing))
    for prop in raw if isinstance(raw, list) else []:
        if not isinstance(prop, dict):
            continue
        try:
            check = Check(
                id=str(prop["id"])[:60],
                kind=prop["kind"],
                params=dict(prop.get("params") or {}),
                description=str(prop.get("description", ""))[:300],
                tags_any=[str(t) for t in prop.get("tags_any") or []],
                origin="synthesized",
            )
        except (KeyError, TypeError, ValueError, re.error) as exc:
            out.rejected.append((prop, f"invalid: {exc}"))
            continue
        if any(c.id == check.id for c in kept):
            out.rejected.append((prop, "duplicate id"))
            continue
        why = validate_check(check, examples, kept, min_caught, salt)
        if why:
            out.rejected.append((prop, why))
            continue
        out.accepted.append(check)
        kept.add(check)
    return out
