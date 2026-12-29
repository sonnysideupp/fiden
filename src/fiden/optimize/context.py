"""What a proposer is shown about failures: the failure context, shared by `reflect` and `code`.

A one-paragraph summary of a run hides what a fix needs: the exact prompt a model saw, the full
tool result it misread, the code path a gate took. So each failure type is shown through a few of
its runs, and in each run the spans the evidence points at are shown whole:

- each span error the run did not recover from (a later span of the same kind went on without
  one), unless passing runs show the same error about as often (`fiden.cluster.Contrasts`: routine,
  not a cause);
- each span showing a pattern the contrast with passing runs singles out (a tool output in 13 of 18
  failing runs and 2 of 102 passing ones), the cluster's own evidence; here the contrast also covers
  what every other step returned (`StepContrasts`: a gate component that returned `true` in 20 of 20
  failing runs and 0 of 23 passing ones is the code path that failed, though nothing errored);
- with a blame result (`fiden.blame`), the calls to the component whose swap for a known-good one
  fixed the largest share of these failures above what re-running it as is fixed by chance (the
  cluster's own swaps when it has some, else the component rates over every blamed run);
- when none of these points anywhere: the span that gave the run its answer (else its last span).

Each run also shows its input, output, expected value, the scorer's verdict with its detail (an LLM
judge's reasoning) and failure label, and an outline of every span (one line each, the implicated
ones marked), so the reader sees where in the run the shown spans sit.

Budgets: `span_chars` per implicated span (its inputs and output share it, the shorter keeping its
whole length), and the run's input and output each; `outline_chars` per outline; `total_chars` for
the whole context. Runs are picked round-robin over the failure types (each type's first run, then
each type's second, ...), so a type with huge spans cannot crowd out the others; the run that does
not fit is cut to what is left, with a note, and no run comes after it. Every choice is a pure
function of the traces (and the blame result): the same failures give the same context."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from fiden.cluster import (
    Cluster,
    Contrast,
    Contrasts,
    cluster_failures,
    normalize,
    recovered,
    span_feature,
    span_name,
)
from fiden.text import clip
from fiden.tracing.codec import plain
from fiden.tracing.recorder import component_spans
from fiden.tracing.span import Span, Trace, tree_order, without_bulk

SPAN_CHARS = 7000
TOTAL_CHARS = 40_000
OUTLINE_CHARS = 4000
CUT = "[... the rest of the failure context is cut: its budget (total_chars) is spent]"


@dataclass
class Implicated:
    """A span the evidence points at, and why (one reason per line of evidence)."""

    span: Span
    why: list[str] = field(default_factory=list)


def step_feature(s: Span) -> tuple[str, str] | None:
    """What a step that is not a tool or retriever returned, as (comparable key, raw example), the way
    `fiden.cluster.span_feature` keys a tool's output; None for a tool, an error or no output."""
    if s.error or s.kind in ("tool", "retriever") or s.output is None:
        return None
    text = " ".join(_value(s.output).split())
    if not text:
        return None
    return (f"output {s.kind}:{span_name(s.name)} {normalize(text)[:70]}",
            f"{s.kind} {s.name} returned {clip(text, 160)!r}")  # fmt: skip


class StepContrasts:
    """What the failing runs' steps returned, counted against the passing runs (`Contrast`)."""

    def __init__(self, failing: list[Trace], passing: list[Trace]):
        def keys(t: Trace) -> dict[str, str]:
            out: dict[str, str] = {}
            for s in t.spans:
                if (f := step_feature(s)) is not None:
                    out.setdefault(*f)
            return out

        self.features = {t.trace_id: keys(t) for t in failing}
        counts: dict[str, list] = {}
        for t in failing:
            for k, ex in self.features[t.trace_id].items():
                counts.setdefault(k, [ex, 0, 0])[1] += 1
        for t in passing:
            for k in keys(t):
                if k in counts:
                    counts[k][2] += 1
        self.by_feature = {
            k: Contrast(k, ex, f, len(failing), p, len(passing)) for k, (ex, f, p) in counts.items()
        }

    def shared(self, traces: list[Trace], top: int = 3) -> list[tuple[Contrast, int]]:
        """The distinctive step outputs at least half of these failures show, most common first."""
        counts: dict[str, int] = {}
        for t in traces:
            for k in self.features.get(t.trace_id, {}):
                counts[k] = counts.get(k, 0) + 1
        ranked = sorted((c for k, n in counts.items() if (c := self.by_feature[k]).distinctive and n * 2 >= len(traces)),
                        key=lambda c: (-counts[c.feature], c.pass_share, c.feature))  # fmt: skip
        return [(c, counts[c.feature]) for c in ranked[:top]]


def blamed(cluster: Cluster, blame) -> tuple[str, str] | None:
    """(component, why) for the component a blame result points these failures at: the highest
    swap-fix rate above its chance floor (the `rerun` control's rate, 0 without one); None when no
    component beats its floor. The cluster's own swaps when it has some, else every blamed run's."""
    if blame is None:
        return None
    chance = {k: r.rate for k, r in blame.rates("rerun").items()}
    if cluster.blame:
        rates = {c: (f / n, f, n) for c, (f, n) in cluster.blame.items() if n}
        scope = "of these failures"
    else:
        rates = {c: (r.rate, r.fixed, r.tried) for c, r in blame.rates().items() if r.tried}
        scope = "failing runs blamed"
    ranked = sorted(((rate - chance.get(c, 0.0), c, rate, f, n) for c, (rate, f, n) in rates.items()),
                    key=lambda x: (-x[0], x[1]))  # fmt: skip
    if not ranked or ranked[0][0] <= 0:
        return None
    _, comp, rate, fixed, n = ranked[0]
    floor = f", {chance[comp]:.0%} when re-run as is" if comp in chance else ""
    return (
        comp,
        f"blamed: swapping {comp} for a known-good one fixed {fixed:g} of {n} {scope} ({rate:.0%}{floor})",
    )


def implicated(t: Trace, contrasts: Contrasts, features: dict[str, str] | None = None,
               component: tuple[str, str] | None = None) -> list[Implicated]:  # fmt: skip
    """The spans of failing run `t` the evidence points at, in run order (see the module doc).
    `features`: the cluster's distinctive patterns (feature key -> its evidence line); `component`:
    (name, why) from `blamed`."""
    found: dict[str, Implicated] = {}

    def add(s: Span, why: str) -> None:
        found.setdefault(s.span_id, Implicated(s)).why.append(why)

    for s in t.errored_spans():
        key = (span_feature(s) or ("", ""))[0]
        if not contrasts.routine(key) and not recovered(t, s):
            add(s, "an error the run did not recover from")
    wanted = dict(features or {})
    cause = contrasts.cause(t)
    if cause is not None:
        wanted.setdefault(cause.feature, f"distinctive: {cause.line()}")
    for s in t.spans:
        for f in (span_feature(s), step_feature(s)):
            if f is not None and f[0] in wanted:
                add(s, wanted[f[0]])
                break
    if component is not None:
        for s in component_spans(t, component[0]):
            add(s, component[1])
    if not found and t.spans:
        s, answered = _answering(t)
        add(s, "gave the run its answer" if answered else "the run's last step")
        found[s.span_id].why[-1] += " (nothing else stands out)"
    order = {s.span_id: i for i, s in enumerate(t.spans)}
    return sorted(found.values(), key=lambda x: order.get(x.span.span_id, 0))


def _answering(t: Trace) -> tuple[Span, bool]:
    """(the last span whose output is the run's output (the deepest such call), True), else (the last
    span, False)."""
    out = _norm(t.output)
    same = [s for s in t.spans if s.output is not None and _norm(s.output) == out]
    return (same[-1], True) if same and out else (t.spans[-1], False)


def _norm(value: Any) -> str:
    return " ".join(_value(value).split())


def _value(value: Any) -> str:
    """A recorded value as text: strings as they are, anything else as indented JSON."""
    value = without_bulk(plain(value))
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=1, default=str, ensure_ascii=False)


def _fit(a: str, b: str, n: int) -> tuple[str, str]:
    """Two texts that share `n` characters: each keeps all of itself if the pair fits, else the
    shorter keeps its length up to half and the longer gets the rest."""
    if len(a) + len(b) <= n:
        return a, b
    half = n // 2
    if len(a) <= half:
        return a, clip(b, n - len(a), one_line=False, more=True)
    if len(b) <= half:
        return clip(a, n - len(b), one_line=False, more=True), b
    return clip(a, half, one_line=False, more=True), clip(b, n - half, one_line=False, more=True)


def outline(t: Trace, marked: set[str], max_chars: int = OUTLINE_CHARS, line_chars: int = 160) -> str:
    """Every span on one line, depth-indented, the `marked` ones starred."""
    lines = []
    for s, depth in tree_order(t.spans):
        if s.error:
            out = f"ERROR {s.error}"
        elif s.status in ("cancelled", "interrupted", "pending"):
            out = s.status.upper()
        else:
            out = _value(s.output)
        star = "*" if s.span_id in marked else "-"
        lines.append(clip(f"{'  ' * depth}{star} {s.kind}:{s.name} -> {' '.join(out.split())}", line_chars))
    return clip("\n".join(lines), max_chars, one_line=False, more=True)


def render_run(t: Trace, spans: list[Implicated], span_chars: int = SPAN_CHARS,
               outline_chars: int = OUTLINE_CHARS) -> str:  # fmt: skip
    """One failing run: input, output, expected, verdict, outline, and the implicated spans whole."""
    o = t.outcome
    head = f"#### Run {t.trace_id}" + (f" (case {t.case_id})" if t.case_id else "")
    parts = [head, "Input:", clip(_value(t.inputs), span_chars, one_line=False, more=True)]
    if t.error:
        parts += ["CRASHED:", clip(t.error, span_chars, one_line=False, more=True)]
    else:
        parts += ["Output:", clip(_value(t.output), span_chars, one_line=False, more=True)]
    if "expected" in o:
        parts += ["Expected:", clip(_value(o["expected"]), span_chars, one_line=False, more=True)]
    passed = o.get("passed")
    verdict = "PASS" if passed else "FAIL" if passed is False or t.error else "UNSCORED"
    parts.append(
        f"Verdict: {verdict}" + (f" ({o['score']:g})" if isinstance(o.get("score"), int | float) else "")
    )
    if o.get("detail"):
        parts += ["Scorer's reason:", clip(str(o["detail"]), span_chars, one_line=False, more=True)]
    label = (o.get("labels") or {}).get("failure")
    if label:
        parts.append(f"Failure label: {label}")
    marked = {x.span.span_id for x in spans}
    n = len(t.spans)
    parts += [
        f"Outline ({n} span{'s' * (n != 1)}; * = shown in full below):",
        outline(t, marked, outline_chars),
    ]
    for x in spans:
        s = x.span
        inputs, output = _fit(_value(s.inputs), s.error or _value(s.output), span_chars)
        what = "error" if s.error else "output"
        parts += [f"##### {s.kind}:{s.name}: " + "; ".join(x.why), "inputs:", inputs, f"{what}:", output]
    return "\n".join(parts)


def failure_context(
    traces: list[Trace],
    *,
    clusters: list[Cluster] | None = None,
    blame=None,
    errors=None,
    examples: int = 2,
    max_clusters: int = 6,
    span_chars: int = SPAN_CHARS,
    total_chars: int = TOTAL_CHARS,
    outline_chars: int = OUTLINE_CHARS,
) -> str:
    """The failure context of `traces` (every run, passing ones too: they are the contrast) as one
    text, at most about `total_chars` long; "" when nothing failed. `clusters` reuses failure types
    already made from these traces (`cluster_failures`); `errors` is the project's error rules."""
    if clusters is None:
        clusters = cluster_failures(traces, blame=blame, errors=errors)
    if not clusters:
        return ""
    failing = [t for c in clusters for t in c.traces]
    ids = {t.trace_id for t in failing}
    steps = StepContrasts(
        failing, [t for t in traces if t.trace_id not in ids and t.passed is True and not t.error]
    )
    clusters = clusters[:max_clusters]
    contrasts = Contrasts(traces)
    heads, runs = [], []
    for i, c in enumerate(clusters, 1):
        comp = blamed(c, blame)
        features = {k.feature: f"distinctive: {k.line(n, c.size)}" for k, n in contrasts.shared(c.traces)}
        stepped = {k.feature: f"distinctive: {k.line(n, c.size)}" for k, n in steps.shared(c.traces)}
        lines = [f"### {i}. {c.label} ({c.size} failure{'s' * (c.size != 1)}, error class {c.error_class})"]
        if c.description:
            lines.append(c.description)
        lines += [f"seen: {e}" for e in c.evidence]
        lines += [f"seen: {why.removeprefix('distinctive: ')}" for why in stepped.values()]
        features.update(stepped)
        if comp is not None:
            lines.append(comp[1])
        heads.append("\n".join(lines))
        runs.append([render_run(t, implicated(t, contrasts, features, comp), span_chars, outline_chars)
                     for t in c.traces[:examples]])  # fmt: skip
    left = total_chars - sum(len(h) + 2 for h in heads)
    shown: list[list[str]] = [[] for _ in clusters]
    cut = False
    for k in range(examples):
        for i, blocks in enumerate(runs):
            if cut or k >= len(blocks):
                continue
            block = blocks[k]
            if len(block) + 2 > left:
                if left >= 1500:  # enough to say something: the run, cut to what is left
                    shown[i].append(clip(block, left - len(CUT) - 4, one_line=False))
                cut = True
                continue
            shown[i].append(block)
            left -= len(block) + 2
    out = []
    for i, head in enumerate(heads):
        out.append("\n\n".join([head, *shown[i]]))
    return "\n\n".join(out) + (f"\n\n{CUT}" if cut else "")
