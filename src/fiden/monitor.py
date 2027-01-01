"""What a loop run reports beside quality: speed, outcomes, usage, how verdicts were sampled, the judge's
health and the labeling queue. Summaries only (counts, rates, names), so they may leave the machine.

Trace conventions read here (all optional; a missing one is reported as unknown, never guessed):

- timing: ``trace.start`` / ``trace.end`` (seconds since the epoch);
- cancelled: ``meta["cancelled"]`` is true, or the error or the failure label says cancelled;
- tokens: ``meta["input_tokens"]`` / ``meta["output_tokens"]`` (or ``prompt_tokens`` / ``completion_tokens``),
  else the sum over spans' ``usage`` (or ``gen_ai.usage.*`` attributes);
- cost: ``meta["cost_usd"]``, else the sum of spans' ``attrs["cost_usd"]``;
- sampling: why a trace was judged, in ``outcome["labels"]["sample_reason"]`` (or ``sampled``) or
  ``meta["sample_reason"]`` (or ``sampled``). ``"random"`` means drawn at random; anything else (a failed
  check, a thumbs-down) means the trace was picked because it looked bad, which inflates failure rates.
  Traces the loop scored itself are a random sample by construction."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from fiden.tracing.span import Trace

# Latency histogram: bucket k holds durations in [B * 2^((k-1)/4), B * 2^(k/4)); bucket 0 everything below B.
# Fixed edges, so histograms from any number of runs add up and percentiles can be taken over any period.
LATENCY_BASE_S = 0.1
LATENCY_STEPS_PER_DOUBLING = 4
_CANCEL = re.compile(r"\bcancel+(?:ed|led)?\b", re.I)
_UNSET = ("", "none", "null")


def latency_bucket(seconds: float) -> int:
    if seconds < LATENCY_BASE_S:
        return 0
    return int(math.floor(math.log2(seconds / LATENCY_BASE_S) * LATENCY_STEPS_PER_DOUBLING)) + 1


def bucket_upper(k: int) -> float:
    return LATENCY_BASE_S * 2 ** (k / LATENCY_STEPS_PER_DOUBLING)


def percentile(sorted_values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..1) of an ascending list."""
    if not sorted_values:
        return None
    i = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[i]


# -- per trace ----------------------------------------------------------------------------------------
def cancelled(t: Trace) -> bool:
    if t.meta.get("cancelled") is True:
        return True
    failure = str((t.outcome.get("labels") or {}).get("failure") or "")
    return bool(_CANCEL.search(t.error or "") or _CANCEL.search(failure))


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0:
        return None
    return float(v)


def _pick(d: dict, *keys: str) -> float | None:
    for k in keys:
        v = _num(d.get(k))
        if v is not None:
            return v
    return None


def tokens(t: Trace) -> tuple[float, float] | None:
    """(input, output) tokens of the run, or None when the trace does not carry them."""
    m = t.meta or {}
    i, o = _pick(m, "input_tokens", "prompt_tokens"), _pick(m, "output_tokens", "completion_tokens")
    if i is not None or o is not None:
        return i or 0.0, o or 0.0
    total = _pick(m, "total_tokens")
    if total is not None:
        return total, 0.0
    si = so = 0.0
    seen = False
    for s in t.spans:
        a = s.attrs or {}
        u = s.usage if isinstance(s.usage, dict) else a
        i = _pick(
            u, "input_tokens", "prompt_tokens", "gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens"
        )
        o = _pick(u, "output_tokens", "completion_tokens", "gen_ai.usage.output_tokens",
                  "gen_ai.usage.completion_tokens")  # fmt: skip
        if i is not None or o is not None:
            seen, si, so = True, si + (i or 0.0), so + (o or 0.0)
    return (si, so) if seen else None


def cost(t: Trace) -> float | None:
    c = _pick(t.meta or {}, "cost_usd")
    if c is not None:
        return c
    spans = [_pick(s.attrs or {}, "cost_usd") for s in t.spans]
    spans = [x for x in spans if x is not None]
    return sum(spans) if spans else None


def sample_reason(t: Trace) -> str | None:
    labels = t.outcome.get("labels") if isinstance(t.outcome.get("labels"), dict) else {}
    for d in (labels, t.meta or {}):
        for k in ("sample_reason", "sampled"):
            v = d.get(k)
            if isinstance(v, str) and v.strip().lower() not in _UNSET:
                return v.strip().lower()
    return None


# -- per run ------------------------------------------------------------------------------------------
def run_stats(traces: list[Trace], scored_here: Iterable[str] = ()) -> dict:
    """Period, latency, outcomes, usage and the random-sample pass rate of one run's new traces.
    `scored_here` are the traces the loop scored itself (a random sample)."""
    ours = set(scored_here)
    starts = [t.start for t in traces if t.start and t.start > 0]
    ends = [t.end for t in traces if t.end and t.end > 0]
    out: dict[str, Any] = {
        "period": {"start": round(min(starts or ends), 3), "end": round(max(ends or starts), 3)}
        if starts or ends else None,
        "outcomes": {"total": len(traces), "cancelled": sum(cancelled(t) for t in traces),
                     "errored": sum(bool(t.error) and not cancelled(t) for t in traces)},
    }  # fmt: skip

    # latency of answered runs: a cancelled run's duration is how long someone waited before giving up
    durations = sorted(t.end - t.start for t in traces
                       if t.start > 0 and t.end >= t.start and not t.error and not cancelled(t))  # fmt: skip
    if durations:
        hist = Counter(latency_bucket(d) for d in durations)
        out["latency"] = {"n": len(durations), "p50_s": round(percentile(durations, 0.5), 3),
                          "p90_s": round(percentile(durations, 0.9), 3), "p99_s": round(percentile(durations, 0.99), 3),
                          "buckets": sorted([k, n] for k, n in hist.items())}  # fmt: skip
    else:
        out["latency"] = None

    toks = [x for x in (tokens(t) for t in traces) if x is not None]
    costs = [x for x in (cost(t) for t in traces) if x is not None]
    if toks or costs:
        per_run = sorted(i + o for i, o in toks)
        out["usage"] = {
            "runs": len(toks), "input_tokens": int(sum(i for i, _ in toks)),
            "output_tokens": int(sum(o for _, o in toks)),
            "tokens_p50": percentile(per_run, 0.5), "tokens_p90": percentile(per_run, 0.9),
            "cost_runs": len(costs), "usd": round(sum(costs), 6) if costs else None,
        }  # fmt: skip
    else:
        out["usage"] = None

    judged = [t for t in traces if t.outcome.get("passed") is not None]
    reasons = {t.trace_id: ("random" if t.trace_id in ours else sample_reason(t)) for t in judged}
    if any(r is not None for r in reasons.values()):
        rnd = [t for t in judged if reasons[t.trace_id] == "random"]
        out["sample"] = {
            "random": {"total": len(rnd), "passed": sum(bool(t.outcome["passed"]) for t in rnd),
                       "failed": sum(not t.outcome["passed"] for t in rnd)},
            "targeted": sum(1 for r in reasons.values() if r is not None and r != "random"),
            "unknown": sum(1 for r in reasons.values() if r is None),
        }  # fmt: skip
    else:
        out["sample"] = None  # the traces do not say how they were picked: no rate can claim to be unbiased
    from fiden.tracing.production import summary, users

    prod = summary(traces)
    if prod is not None:  # who the traffic was for and which builds served it
        failing = [t for t in traces if t.outcome.get("passed") is False or (t.error and not cancelled(t))]
        prod["failed_users"] = len(users(failing))
        out["production"] = prod
    return out


# -- the judge ----------------------------------------------------------------------------------------
_FAMILIES = [
    ("anthropic", r"claude|haiku|sonnet|opus|fable"),
    ("openai", r"gpt|chatgpt|davinci|^o\d"),
    ("google", r"gemini|gemma|palm|bard"),
    ("meta", r"llama"),
    ("mistral", r"mistral|mixtral|codestral|ministral|magistral|pixtral"),
    ("alibaba", r"qwen"),
    ("deepseek", r"deepseek"),
    ("xai", r"grok"),
    ("cohere", r"command|aya"),
    ("amazon", r"nova|titan"),
    ("microsoft", r"\bphi"),
]
_PROVIDERS = {"anthropic": "anthropic", "claude-code": "anthropic", "openai": "openai", "google": "google",
              "gemini": "google", "vertex": "google", "mistral": "mistral", "xai": "xai", "deepseek": "deepseek",
              "cohere": "cohere"}  # fmt: skip


def model_family(model: str | None) -> str | None:
    """The vendor family of a model name ("gpt-6-luna" -> "openai", "claude-code:sonnet" -> "anthropic"), or
    None when it cannot be told (a self-hosted fine-tune, an alias)."""
    if not model or not isinstance(model, str):
        return None
    name = model.strip().lower()
    provider, sep, rest = name.partition(":")
    if sep and provider in _PROVIDERS and not re.search("|".join(p for _, p in _FAMILIES), rest):
        return _PROVIDERS[provider]
    name = rest if sep else name
    name = name.rsplit("/", 1)[-1]  # "openrouter/meta-llama/llama-4" -> "llama-4"
    for family, pattern in _FAMILIES:
        if re.search(pattern, name):
            return family
    return _PROVIDERS.get(provider) if sep else None


def agent_model(traces: list[Trace]) -> str | None:
    """The model most of these runs used: ``meta["model"]``, else the llm spans' ``model``."""
    seen: Counter[str] = Counter()
    for t in traces:
        m = (t.meta or {}).get("model")
        if isinstance(m, str) and m:
            seen[m] += 1
            continue
        for s in t.spans:
            m = s.model
            if s.kind == "llm" and m:
                seen[m] += 1
                break
    return seen.most_common(1)[0][0] if seen else None


def audit_summary(traces: list[Trace], view: Callable[[Trace], str], name: str | None) -> dict | None:
    """`fiden judge audit`'s summary over these runs' judged traces, or None when none was judged."""
    from fiden.judge.audit import audit

    report = audit(traces, view)
    if not report.traces:
        return None
    s = report.summary()
    mean = s.get("evidence_shown_mean")
    return {**s, "evidence_shown_mean": round(mean, 4) if mean is not None else None,
            "threshold": report.threshold, "view": name}  # fmt: skip


def calibration(labels_path: Path | None, traces_path: Path | None) -> dict | None:
    """Agreement of the judge's verdicts with people's random-sample labels, and the pass rate corrected for
    the judge's errors (prediction-powered inference), or None when there are no such labels."""
    if not labels_path or not Path(labels_path).exists() or not traces_path or not Path(traces_path).exists():
        return None
    from fiden.judge import LabelStore, calibrate, judge_vs_labels, ppi_mean

    labels = {k: v for k, v in LabelStore(labels_path).load().items() if v.sampled == "random"}
    if not labels:
        return None
    wanted = {lab.case_id for lab in labels.values()}
    matched: list[Trace] = []
    judged: list[float] = []
    with open(traces_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            passed = (d.get("outcome") or {}).get("passed")
            if passed is None or d.get("error"):
                continue
            judged.append(float(bool(passed)))
            if (d.get("case_id") or d.get("trace_id")) in wanted:
                matched.append(Trace.from_dict(d))
    pairs = judge_vs_labels(matched, labels)
    if not pairs:
        return None
    c = calibrate(pairs)
    r = lambda x: round(x, 4)  # noqa: E731
    out = {"labels": c.n, "agreement": r(c.agreement), "agreement_ci": [r(x) for x in c.agreement_ci],
           "kappa": r(c.kappa), "false_pass": r(c.false_pass_rate), "false_pass_ci": [r(x) for x in c.false_pass_ci],
           "false_fail": r(c.false_fail_rate), "false_fail_ci": [r(x) for x in c.false_fail_ci], "corrected": None}  # fmt: skip
    if judged:
        est = ppi_mean(judged, [(float(j), float(h)) for j, h in pairs])
        out["corrected"] = {"pass_rate": r(min(1.0, max(0.0, est.value))),
                            "ci": [r(max(0.0, est.ci_low)), r(min(1.0, est.ci_high))],
                            "judge_says": r(est.judge_only), "judged": est.n_judged}  # fmt: skip
    return out


def judge_health(settings, traces: list[Trace], project=None) -> dict:
    """The judge's model and family against the agent's, the audit of what it is shown, and its agreement
    with people's labels. Unknown stays unknown: a model nobody configured is reported as None."""
    cfg = getattr(settings, "judge", None) or {}
    model = cfg.get("model")
    agent = cfg.get("agent_model") or agent_model(traces)
    fam, agent_fam = model_family(model), model_family(agent)
    out: dict[str, Any] = {
        "model": model, "family": fam, "agent_model": agent, "agent_family": agent_fam,
        "same_family": (fam == agent_fam) if fam and agent_fam else None,
        "audit": None, "calibration": None,
    }  # fmt: skip
    view, name = judge_view(settings, project)
    if view is not None:
        out["audit"] = audit_summary(traces, view, name)
    out["calibration"] = calibration(getattr(settings, "labels", None), getattr(settings, "traces", None))
    return out


def judge_view(settings, project) -> tuple[Callable[[Trace], str] | None, str | None]:
    """What the production judge is shown for a trace, and where that came from: `[judge] view` in
    fiden.toml, else the project's judge's own view (an fd.llm_judge's prompt, a DeepEval metric's
    fields); (None, None) when neither exists."""
    spec = (getattr(settings, "judge", None) or {}).get("view")
    if spec:
        from fiden.project import load_attr

        return load_attr(spec, "view"), str(spec).rsplit("/", 1)[-1]
    scorer = getattr(project, "scorer", None) if project is not None else None
    if scorer is None:
        return None, None
    from fiden.judge import audit

    judge = audit.find_judge(scorer)
    if judge is None:
        return None, None
    return audit.judge_view(judge), f"the project's {getattr(judge, 'kind', 'llm_judge')}"


# -- labeling -----------------------------------------------------------------------------------------
LABEL_TARGET = 100  # random labels that give agreement, kappa and error rates with useful intervals


def labeling(settings) -> dict:
    """How many outputs wait for a person: the unlabeled items of a triaged label plan
    (``<workdir>/label_plan.json``) if there is one, else the random sample still short of LABEL_TARGET.
    Labels are given in the local review UI (`fiden review`); outputs never leave the machine."""
    labels: dict = {}
    path = getattr(settings, "labels", None)
    if path and Path(path).exists():
        from fiden.judge import LabelStore

        labels = LabelStore(path).load()
    plan_path = Path(settings.workdir) / "label_plan.json"
    out: dict[str, Any] = {"review_url": review_url(settings)}
    plan = None
    if plan_path.exists():
        try:
            plan = json.loads(plan_path.read_text())
        except (OSError, json.JSONDecodeError):
            plan = None
    if isinstance(plan, dict) and isinstance(plan.get("items"), list):
        items = [i for i in plan["items"] if isinstance(i, dict) and i.get("key")]
        done = sum(1 for i in items if i["key"] in labels)
        strata = Counter(str(i.get("stratum") or "other") for i in items if i["key"] not in labels)
        return out | {"source": "plan", "queue": len(items) - done, "labeled": done, "target": len(items),
                      "strata": dict(strata)}  # fmt: skip
    done = sum(1 for lab in labels.values() if lab.sampled == "random")
    return out | {"source": "random", "queue": max(0, LABEL_TARGET - done), "labeled": done,
                  "target": LABEL_TARGET, "strata": None}  # fmt: skip


def review_url(settings) -> str:
    url = getattr(settings, "review_url", None)
    if url:
        return str(url).rstrip("/") + "/#labels"
    host = getattr(settings, "review_host", "127.0.0.1")
    host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host  # noqa: S104 - a link, not a bind
    return f"http://{host}:{getattr(settings, 'review_port', 8765)}/#labels"
