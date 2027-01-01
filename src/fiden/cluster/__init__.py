"""Group failing traces into failure types, so fixes target a pattern rather than one example.

Two stages. A deterministic signature groups failures that broke the same way (same component, same
error class, same scorer verdict) with numbers, quoted literals and ids masked. Optionally an LLM then
names each group and merges groups that are the same underlying problem, working only from a few
examples per group (cheap, and bounded no matter how many traces there are).

Failures are read against the passing runs (a contrast): a span error or tool output that passing
runs show about as often is routine, not a cause, so it neither names a group nor is offered to the
labeler as one. A tool output that is much more common in failures (a lookup answering "I don't
know") groups the failures it precedes, however their scorer details differ. Each group carries
that evidence ("in 13/18 failing runs, 2/102 passing"), and near-identical labels and details
("Includes internal QA notes" / "Reply includes internal QA notes") are merged without a model.

Each failure carries its error class (`fiden.attribution`: tool, tool_args, model, harness,
quality), and groups never mix classes: a tool outage and a wrong answer are different problems
even when the scorer words them alike. Runs an infra error spoiled (a provider's rate limit, a
replay miss) are not failures of the agent and are left out.

With a blame result (`fiden blame`, counterfactual swaps), each group also says which component
caused it: the share of its failures that swapping that component for a known-good one fixed
("caused by qa (82%, 9 of 11)").

A single failure may be chance: models sample, simulated users vary. When a traces file holds
several runs of a case (`fiden eval --repeat-failures K`), `failure_rates` says how often each
case failed, and `cluster_failures(min_fail_rate=...)` keeps only the failures that repeat."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from fiden import attribution
from fiden.attribution import ErrorRules
from fiden.llm import ChatModel, extract_json
from fiden.tracing.codec import plain
from fiden.tracing.span import Span, Trace

_MASKS = [
    (re.compile(r"'[^']*'|\"[^\"]*\""), "<lit>"),
    (re.compile(r"\b[0-9a-f]{8,}\b"), "<id>"),
    (re.compile(r"\b[A-Za-z]+(?:_\d[\w-]*|-\d{3,}[\w-]*)\b"), "<id>"),  # acct_12345, order-9876 (not gpt-5)
    (re.compile(r"\b\d+(\.\d+)?\b"), "<n>"),
    (re.compile(r"\s+"), " "),
]


def normalize(text: str) -> str:
    for pattern, repl in _MASKS:
        text = pattern.sub(repl, text)
    return text.strip()[:160]


def span_name(name: str) -> str:
    """A span name with step and turn numbers masked ("Step 3" -> "Step <n>")."""
    return re.sub(r"\b\d+\b", "<n>", name)


_CLASS = re.compile(r"[A-Za-z_][\w.]*")


def error_parts(s: Span) -> tuple[str, str]:
    """(error class, message) of a span's error: "KeyError: 'x'" splits at its class; a bare message
    ("order 7 not found", as JavaScript errors and OpenTelemetry status messages often are) has the
    class its exception event recorded, or none, so the message's ids and numbers never split a group."""
    err = s.error or ""
    head, sep, rest = err.partition(":")
    if sep and _CLASS.fullmatch(head.strip()):
        return head.strip(), rest.strip()
    return str((s.attrs or {}).get("error_type") or "error"), err


def _error_key(s: Span) -> str:
    return f"error {s.kind}:{span_name(s.name)} {error_parts(s)[0][:60]}"


def _text(value) -> str:
    value = plain(value)
    return value if isinstance(value, str) else ("" if value is None else str(value))


def span_feature(s: Span) -> tuple[str, str] | None:
    """What one span shows, as (comparable key, raw example): its error (by component and error
    class), or a tool or retriever's output (masked, cut to its start); None for anything else."""
    if s.error:
        return _error_key(s), f"{s.kind} {s.name} failed: {s.error[:160]}"
    if s.kind in ("tool", "retriever"):
        text = " ".join(_text(s.output).split())
        if text:
            return (f"output {s.kind}:{span_name(s.name)} {normalize(text)[:70]}",
                    f"{s.kind} {s.name} returned {text[:160]!r}")  # fmt: skip
    return None


def _features(t: Trace) -> dict[str, str]:
    """What a run's spans show, as comparable keys -> a raw example (`span_feature`)."""
    out: dict[str, str] = {}
    for s in t.spans:
        if (f := span_feature(s)) is not None:
            out.setdefault(*f)
    return out


@dataclass
class Contrast:
    """How often one span pattern shows in failing and in passing runs."""

    feature: str
    example: str
    failed: int
    failed_total: int
    passed: int
    passed_total: int

    @property
    def fail_share(self) -> float:
        return self.failed / self.failed_total if self.failed_total else 0.0

    @property
    def pass_share(self) -> float:
        return self.passed / self.passed_total if self.passed_total else 0.0

    @property
    def routine(self) -> bool:
        """About as common in passing runs: not a cause."""
        return self.passed_total > 0 and self.pass_share >= 0.5 * self.fail_share

    @property
    def distinctive(self) -> bool:
        """Much more common in failures, and in more than a stray one."""
        return (
            self.failed >= max(2, 0.15 * self.failed_total)
            and self.passed_total > 0
            and self.fail_share >= 3 * self.pass_share + 0.1
        )

    def line(self, failed: int | None = None, of: int | None = None) -> str:
        f, n = (self.failed, self.failed_total) if failed is None else (failed, of)
        return f"{self.example}: in {f}/{n} failing runs, {self.passed}/{self.passed_total} passing"


class Contrasts:
    """Span patterns of failing runs, counted against passing runs."""

    def __init__(self, traces: list[Trace]):
        failing = [t for t in traces if _failed(t)]
        passing = [t for t in traces if not _failed(t) and t.passed is True]
        self.features = {t.trace_id: _features(t) for t in failing}
        counts: dict[str, list] = {}
        for t in failing:
            for k, ex in self.features[t.trace_id].items():
                counts.setdefault(k, [ex, 0, 0])[1] += 1
        for t in passing:
            for k in _features(t):
                if k in counts:
                    counts[k][2] += 1
        self.by_feature = {
            k: Contrast(k, ex, f, len(failing), p, len(passing)) for k, (ex, f, p) in counts.items()
        }

    def routine(self, key: str) -> bool:
        c = self.by_feature.get(key)
        return c is not None and c.routine

    def cause(self, t: Trace) -> Contrast | None:
        """The distinctive tool output shared by the most failures, among this run's."""
        found = [self.by_feature[k] for k in self.features.get(t.trace_id, {}) if k.startswith("output ")]
        found = [c for c in found if c.distinctive]
        return max(found, key=lambda c: (c.failed, c.fail_share - c.pass_share), default=None)

    def shared(self, traces: list[Trace], top: int = 3) -> list[tuple[Contrast, int]]:
        """The distinctive patterns at least half of these failures show, most common first, each with
        how many of them show it."""
        n = len(traces)
        counts: dict[str, int] = defaultdict(int)
        for t in traces:
            for k in self.features.get(t.trace_id, {}):
                counts[k] += 1
        ranked = sorted(
            (c for k in counts if (c := self.by_feature[k]).distinctive and counts[k] * 2 >= n),
            key=lambda c: (-counts[c.feature], c.pass_share),
        )
        return [(c, counts[c.feature]) for c in ranked[:top]]

    def evidence(self, traces: list[Trace], top: int = 3) -> list[str]:
        """The distinctive patterns most common in these failures, with their counts."""
        return [c.line(k, len(traces)) for c, k in self.shared(traces, top)]

    def routine_lines(self, top: int = 4) -> list[str]:
        shared = sorted((c for c in self.by_feature.values() if c.routine and c.fail_share >= 0.3),
                        key=lambda c: -c.failed)  # fmt: skip
        return [c.line() for c in shared[:top]]


def recovered(t: Trace, s: Span) -> bool:
    """The run went on past this error: a later span of the same kind, under the same parent or with
    the same (number-masked) name, ended without one."""
    later = t.spans[t.spans.index(s) + 1 :]
    return any(
        not x.error
        and x.kind == s.kind
        and (x.parent_id == s.parent_id or span_name(x.name) == span_name(s.name))
        for x in later
    )


def error_class(t: Trace, rules: ErrorRules | None = None) -> str:
    """A failed run's error class (`fiden.attribution`): what its group is split by."""
    return attribution.of(t, rules).cls or "quality"


# a failed run whose verdict carries no reason (a bare pass/fail, a score under the threshold): its
# group is named for that, not "wrong: wrong output"
NO_REASON = "no reason given (the verdict is a bare fail)"


def signature(t: Trace, contrasts: Contrasts | None = None) -> str:
    """Where and how a trace failed. Span errors the run recovered from (a retry after a tool error,
    a step re-prompted after a parsing error) don't count: the last unrecovered one does. Given the
    contrast with passing runs, span errors that passing runs share are skipped too, and failures a
    distinctive tool output precedes are grouped by it."""
    if t.error:
        return f"crash: {normalize(t.error)}"
    label = t.outcome.get("labels", {}).get("failure")
    if label:
        return f"labelled: {label}"
    errored = [s for s in t.errored_spans() if not (contrasts and contrasts.routine(_error_key(s)))]
    if errored and not recovered(t, errored[-1]):
        s = errored[-1]
        err_class, rest = error_parts(s)
        return f"{s.kind}:{span_name(s.name)} {err_class}: {normalize(rest or err_class)[:80]}"
    cause = contrasts.cause(t) if contrasts else None
    if cause is not None:
        return f"after: {cause.example[:120]}"
    detail = t.outcome.get("detail")
    return f"wrong: {normalize(detail)[:80]}" if detail else f"wrong: {NO_REASON}"


def example(t: Trace) -> str:
    """One failure as it was, unmasked: the crash, the error it started from, the scorer's label or
    detail."""
    if t.error:
        return t.error[:300]
    a = attribution.of(t)
    if a.cls not in (None, "quality") and a.evidence is not None:
        return a.evidence.line()[:300]
    o = t.outcome
    return str(o.get("labels", {}).get("failure") or o.get("detail") or NO_REASON)[:300]


_WORD = re.compile(r"[a-z0-9]+")


_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "not",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "with",
        "lit",
        "n",
        "id",
    ]
)


def _words(key: str) -> set[str]:
    """Content words, lowercased, with a plural or verb "s" dropped ("notes" -> "note")."""
    text = key.partition(": ")[2].lower()
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in _WORD.findall(text) if w not in _STOP}  # fmt: skip


def _similar(a: str, b: str) -> bool:
    """Two labels or details that say the same thing in slightly different words."""
    if a.partition(": ")[0] != b.partition(": ")[0] or not a.startswith(("labelled: ", "wrong: ")):
        return False
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    shared = len(wa & wb)
    return shared >= 2 and (shared / len(wa | wb) >= 0.5 or shared == min(len(wa), len(wb)))


@dataclass
class Cluster:
    key: str
    label: str
    traces: list[Trace] = field(default_factory=list)
    description: str = ""
    keys: list[str] = field(default_factory=list)  # signatures merged into this cluster
    rates: dict[str, tuple[int, int]] = field(default_factory=dict)  # case -> (failed runs, runs)
    evidence: list[str] = field(default_factory=list)  # span patterns these failures share, vs passing runs
    blame: dict[str, tuple[float, int]] = field(
        default_factory=dict
    )  # component -> (fixed by its swap, swaps scored)
    error_class: str | None = None  # where these failures came from (fiden.attribution); never mixed

    @property
    def size(self) -> int:
        return len(self.traces)

    @property
    def case_ids(self) -> list[str]:
        return sorted({t.case_id for t in self.traces if t.case_id})

    @property
    def production(self) -> dict:
        """Who and which builds these failures reached (fiden.tracing.production): distinct users,
        sessions, the releases they ran on and when the first and last happened; empty when no trace
        says (a test run's failures)."""
        from fiden.tracing.production import production

        ctxs = [production(t) for t in self.traces]
        users = {c.user for c in ctxs if c.user}
        sessions = {c.session for c in ctxs if c.session}
        releases: dict[str, int] = {}
        for c in ctxs:
            if c.release:
                releases[c.release] = releases.get(c.release, 0) + 1
        if not (users or sessions or releases):
            return {}
        times = [t.end or t.start for t in self.traces if (t.end or t.start)]
        out: dict = {"users": len(users), "sessions": len(sessions)}
        if releases:
            out["releases"] = dict(sorted(releases.items(), key=lambda kv: (-kv[1], kv[0]))[:5])
        if times:
            out["first_seen"], out["last_seen"] = round(min(times), 3), round(max(times), 3)
        return out

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "error_class": self.error_class,
            "description": self.description,
            "size": self.size,
            "cases": self.case_ids,
            "signatures": self.keys or [self.key],
            "example": self.example,
            **({"evidence": self.evidence} if self.evidence else {}),
            **({"production": prod} if (prod := self.production) else {}),
            **({"fail_rates": {k: list(v) for k, v in sorted(self.rates.items())}} if self.rates else {}),
            **(
                {"blame": {k: list(v) for k, v in self.blame.items()}, "cause": self.cause}
                if self.blame
                else {}
            ),
        }

    @property
    def cause(self) -> str:
        """ "caused by qa (82%, 9 of 11)": the component whose swap fixed most of these failures, when
        it fixed at least half of those it was tried on; else what the swaps showed."""
        if not self.blame:
            return ""
        comp, (fixed, n) = max(
            self.blame.items(), key=lambda kv: (kv[1][0] / kv[1][1] if kv[1][1] else 0, kv[1][1])
        )
        if not n:
            return ""
        if fixed / n >= 0.5:
            return f"caused by {comp} ({fixed / n:.0%}, {fixed:g} of {n})"
        return f"no single component: the best swap ({comp}) fixed {fixed:g} of {n}"

    @property
    def example(self) -> str:
        return example(self.traces[0]) if self.traces else ""

    @property
    def fail_rate(self) -> float | None:
        """Failed runs over all runs of this cluster's cases, when they were run more than once."""
        runs = sum(n for _, n in self.rates.values())
        return sum(f for f, _ in self.rates.values()) / runs if runs else None


def _failed(t: Trace) -> bool:
    if attribution.not_scored(t):  # never ran, or an infra error spoiled it: not the agent's failure
        return False
    return bool(t.error) or t.passed is False


def failure_rates(traces: list[Trace]) -> dict[str, tuple[int, int]]:
    """For each case run more than once: (failed runs, scored runs). Unscored runs are left out."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for t in traces:
        if t.case_id is None or attribution.not_scored(t) or (not t.error and t.passed is None):
            continue
        out[t.case_id][1] += 1
        out[t.case_id][0] += _failed(t)
    return {k: (f, n) for k, (f, n) in out.items() if n > 1}


def cluster_failures(
    traces: list[Trace],
    llm: ChatModel | None = None,
    examples: int = 3,
    min_fail_rate: float | None = None,
    behavior: str | None = None,
    blame=None,
    errors: ErrorRules | None = None,
) -> list[Cluster]:
    """Failure types. With `min_fail_rate`, only cases that failed in at least that share of their
    runs count, once each (cases run only once are kept: there is no evidence either way). With
    `blame` (a `fiden.blame.Blame`), each type says which component its failures were fixed by.
    `errors` says what counts as a tool error (`fiden.attribution.ErrorRules`)."""
    failed = [t for t in traces if _failed(t)]
    rates = failure_rates(traces)
    if min_fail_rate is not None:
        last: dict[str, Trace] = {}
        for t in failed:
            cid = t.case_id or t.trace_id
            f, n = rates.get(cid, (1, 1))
            if f / n >= min_fail_rate:
                last[cid] = t
        failed = list(last.values())
    contrasts = Contrasts(traces)
    groups: dict[tuple[str, str], list[Trace]] = defaultdict(list)
    for t in failed:  # split by error class first: a tool outage and a wrong answer never share a group
        groups[(error_class(t, errors), signature(t, contrasts))].append(t)
    clusters = _merge_similar([Cluster(k, k, v, keys=[k], error_class=cls) for (cls, k), v in groups.items()])
    for c in clusters:
        c.evidence = contrasts.evidence(c.traces)
    if llm is not None and clusters:
        clusters = _label(clusters, llm, examples, contrasts, behavior)
    swaps = blame.by_trace() if blame is not None else {}
    for c in clusters:
        c.rates = {cid: rates[cid] for cid in c.case_ids if cid in rates}
        if not c.evidence:
            c.evidence = contrasts.evidence(c.traces)
        for t in c.traces:
            for comp, fixed in swaps.get(t.trace_id, {}).items():
                if fixed is not None:
                    share, k = c.blame.get(comp, (0.0, 0))
                    c.blame[comp] = (share + fixed, k + 1)
    return sorted(clusters, key=lambda c: -c.size)


def _merge_similar(clusters: list[Cluster]) -> list[Cluster]:
    """Fold near-identical labels and details into the largest group that says the same thing."""
    out: list[Cluster] = []
    for c in sorted(clusters, key=lambda c: -c.size):
        home = next((o for o in out if o.error_class == c.error_class and _similar(o.key, c.key)), None)
        if home is None:
            out.append(c)
        else:
            home.traces.extend(c.traces)
            home.keys.extend(c.keys)
    return out


def _label(
    clusters: list[Cluster],
    llm: ChatModel,
    examples: int,
    contrasts: Contrasts | None = None,
    behavior: str | None = None,
) -> list[Cluster]:
    from fiden.behavior import section

    blocks = []
    for i, c in enumerate(clusters):
        shown = "\n\n".join(t.summary(1200) for t in c.traces[:examples])
        seen = "".join(f"\n- {e}" for e in c.evidence)
        evidence = f"\nSpan patterns these failures share, against passing runs:{seen}" if seen else ""
        blocks.append(f"## Group {i} ({c.size} failures, error class {c.error_class}, signature: {c.key})"
                      f"{evidence}\n{shown}")  # fmt: skip
    routine = contrasts.routine_lines() if contrasts else []
    context = (
        "Seen about as often in PASSING runs, so not a cause (don't name a group after these):\n"
        + "\n".join(f"- {r}" for r in routine) + "\n\n"
        if routine else ""
    )  # fmt: skip
    prompt = (
        "These are groups of failed runs of an AI agent, grouped by a mechanical signature. Name the "
        "underlying failure type of each group in a few words (what the agent got wrong, not the symptom), "
        "describe it in one sentence, and merge groups that are the same problem (never groups of different "
        "error classes). A cause must be more "
        "common in failing runs than in passing ones: use the counts given, and read tool inputs and "
        "outputs in the spans, not only the scorer's verdict.\n"
        'Reply with JSON only: [{"groups": [0, 3], "label": "...", "description": "..."}, ...] covering '
        "every group exactly once.\n\n" + section(behavior) + context + "\n\n".join(blocks)
    )
    try:
        spec = extract_json(llm.complete([{"role": "user", "content": prompt}]))
    except (ValueError, RuntimeError):  # a spent budget included: the mechanical groups still stand
        return clusters
    merged, used = [], set()
    for item in spec if isinstance(spec, list) else []:
        idx = [
            i
            for i in item.get("groups", [])
            if isinstance(i, int) and 0 <= i < len(clusters) and i not in used
        ]
        idx = [i for i in idx if clusters[i].error_class == clusters[idx[0]].error_class] if idx else idx
        if not idx:
            continue
        used.update(idx)
        parts = [clusters[i] for i in idx]
        merged.append(
            Cluster(
                parts[0].key,
                str(item.get("label") or parts[0].label),
                [t for p in parts for t in p.traces],
                str(item.get("description") or ""),
                [p.key for p in parts],
                error_class=parts[0].error_class,
            )
        )
    merged.extend(c for i, c in enumerate(clusters) if i not in used)  # anything the model skipped
    return merged
