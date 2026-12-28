"""Latency, model calls and tokens per run, compared with the same paired statistics as the score.

A candidate that is no better but 2.6 s faster per run with a 95% interval of [-4.2, -1.2] s has a
real, certifiable win; reported as two means it looks like noise. Each metric is averaged per case
(over trials), then per case group, and compared with the gate's cluster bootstrap."""

from __future__ import annotations

from fiden.evals.stats import PairedResult, paired_compare
from fiden.tracing.codec import plain

METRICS = ("latency_s", "llm_calls", "tokens")
LABELS = {"latency_s": "latency (s)", "llm_calls": "model calls", "tokens": "tokens"}


def _int(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def span_tokens(span) -> tuple[int, int]:
    """(input, output) tokens a model-call span recorded, in any of the shapes integrations use:
    `usage={"input_tokens", "output_tokens"}` (Anthropic, fiden), `{"prompt_tokens",
    "completion_tokens"}` (OpenAI), or the counts directly on the span's attributes."""
    attrs = span.attrs or {}
    usage = plain(attrs.get("usage"))
    src = usage if isinstance(usage, dict) else attrs
    i = _int(src.get("input_tokens") or src.get("prompt_tokens"))
    o = _int(src.get("output_tokens") or src.get("completion_tokens"))
    if not i and not o and isinstance(src, dict) and src.get("total_tokens"):
        return _int(src.get("total_tokens")), 0
    return i, o


def run_metrics(trace) -> dict[str, float]:
    # copies of a replayed component's recorded steps were not made in this run
    llm = [s for s in trace.spans if s.kind == "llm" and not s.attrs.get("replayed")]
    return {
        "latency_s": trace.duration_s,
        "llm_calls": float(len(llm)),
        "tokens": float(sum(sum(span_tokens(s)) for s in llm)),
    }


def per_case(run) -> dict[str, dict[str, float]]:
    """metric -> case id -> mean over the case's runs that happened (not those never run)."""
    acc: dict[str, dict[str, list[float]]] = {m: {} for m in METRICS}
    for t in run.traces:
        if t.outcome.get("unavailable") or t.case_id is None:
            continue
        for m, v in run_metrics(t).items():
            acc[m].setdefault(t.case_id, []).append(v)
    return {m: {k: sum(v) / len(v) for k, v in by.items()} for m, by in acc.items()}


def cost_compare(
    baseline, candidate, groups: dict[str, str], confidence: float = 0.95
) -> dict[str, PairedResult]:
    """Paired comparison per metric. A metric no run recorded (tokens, when no integration reports
    usage) is left out rather than shown as 0 -> 0."""
    b, c = per_case(baseline), per_case(candidate)
    out = {}
    for m in METRICS:
        if not b[m] or not c[m] or (m == "tokens" and not any(b[m].values()) and not any(c[m].values())):
            continue
        out[m] = paired_compare(b[m], c[m], groups, confidence=confidence)
    return out


def describe(metric: str, r: PairedResult, confidence: float = 0.95) -> str:
    """'latency 10.3s -> 7.7s (Δ -2.58s, 95% CI [-4.22, -1.18])'."""
    unit, fmt = {"latency_s": ("s", "{:.2f}"), "llm_calls": ("", "{:.2f}"), "tokens": ("", "{:,.0f}")}[metric]
    name = {"latency_s": "latency", "llm_calls": "model calls", "tokens": "tokens"}[metric]
    scale = 1.0
    if metric == "latency_s" and max(abs(r.baseline), abs(r.candidate)) < 1.0:
        unit, fmt, scale = "ms", "{:.1f}", 1000.0  # sub-second runs: "0.00s -> 0.00s" says nothing
    f = fmt.format
    certain = (
        " (lower, CI excludes 0)" if r.ci_high < 0 else " (higher, CI excludes 0)" if r.ci_low > 0 else ""
    )
    d = "{:+.1f}" if scale != 1.0 else "{:+.2f}"
    return (
        f"{name} per run {f(r.baseline * scale)}{unit} -> {f(r.candidate * scale)}{unit} "
        f"(Δ {d.format(r.delta * scale)}{unit}, "
        f"{confidence:.0%} CI [{d.format(r.ci_low * scale)}, {d.format(r.ci_high * scale)}]){certain}"
    )
