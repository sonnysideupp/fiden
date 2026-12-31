"""fiden's results as sink records: a gate run, the scores on production traces, certified prompts.

Nothing here knows which tool the records go to. `gate_record` keeps one gate run as plain data
(`fiden gate --out DIR` writes it to DIR/gate_run.json, and `fiden push --run DIR` reads it back);
`experiments`, `experiment_scores`, `trace_scores` and `prompt_versions` turn fiden's results into
the records every sink takes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.sinks.base import PromptVersion, Score, Scrub, item_ids
from fiden.text import clip
from fiden.tracing.codec import plain
from fiden.tracing.span import Trace

RECORD_FILE = "gate_run.json"
RECORD_VERSION = 1
SIDES = ("baseline", "candidate")
_CONTENT_CAP = 4000  # characters of each input and output kept in gate_run.json


# -- the gate run ---------------------------------------------------------------------------------------
_SPAN_CAP = 200  # spans of each run kept in its outline (names, kinds, timing; never their content)


def _cap(v: Any) -> str:
    text = json.dumps(plain(v), default=str, ensure_ascii=False)
    return clip(text, _CONTENT_CAP, one_line=False)


def _outline(t: Trace) -> list[dict]:
    """The run's spans in tree order, as (depth, name, kind, seconds, error, replay): enough to put two
    runs side by side and see where they went different ways, without any span's inputs or outputs."""
    by_parent: dict[str | None, list] = {}
    ids = {s.span_id for s in t.spans}
    for s in t.spans:
        by_parent.setdefault(s.parent_id if s.parent_id in ids else None, []).append(s)
    out: list[dict] = []
    stack = [(s, 0) for s in reversed(sorted(by_parent.get(None, []), key=lambda s: s.start))]
    while stack and len(out) < _SPAN_CAP:
        s, depth = stack.pop()
        out.append({"depth": depth, "name": str(s.name)[:120], "kind": s.kind, "s": round(s.duration_s, 4),
                    "error": bool(s.error), "replay": s.replay})  # fmt: skip
        kids = sorted(by_parent.get(s.span_id, []), key=lambda k: k.start)
        stack.extend((k, depth + 1) for k in reversed(kids))
    return out


def run_row(t: Trace) -> dict:
    """One run as plain data: its score, timing, cost, replay counts, span outline, and its input and
    output capped (kept locally)."""
    from fiden import attribution, monitor
    from fiden.evals.costs import run_metrics

    o = t.outcome
    found = attribution.of(t)
    metrics = run_metrics(t)
    replay = t.meta.get("replay") or {}
    return {
        "trace": t.trace_id,
        "case": t.case_id,
        "trial": int(t.meta.get("trial") or 0),
        "score": o.get("score"),
        "passed": o.get("passed"),
        "unscored": attribution.not_scored(t),  # an infra error included: not run, never a failure
        "error_class": found.label if found.cls else None,
        "detail": clip(str(o.get("detail") or ""), 1000, one_line=False),
        "error": clip(t.error or "", 500, one_line=False) or None,
        "start": t.start,
        "end": t.end,
        "input": _cap(t.inputs),
        "output": _cap(t.output),
        # for the comparison report (fiden.compare): what the run cost, and how faithfully it replayed
        "latency_s": round(metrics["latency_s"], 6),
        "llm_calls": metrics["llm_calls"],
        "tokens": metrics["tokens"],
        "usd": monitor.cost(t),
        "replay": {"hits": int(replay.get("hits") or 0), "misses": int(replay.get("misses") or 0)},
        "tags": list(t.meta.get("case_tags") or []),
        "spans": _outline(t),
    }


def gate_record(run: Any, project: str) -> dict:
    """One gate run (`fiden.actions.GateRun`) as plain data: the verdict and its statistics, the
    candidate, and each side's runs (ids, scores, timing; inputs and outputs capped, kept locally and
    sent only with `--include-content`)."""
    rec = run.record or {}
    r = run.result
    primary = r.primary.to_dict() if r is not None else None
    checks = [c.to_dict() for c in run.checks]
    from fiden import history

    return {
        "fiden_gate_run": RECORD_VERSION,
        "run_id": rec.get("id") or history.new_id(),
        "at": rec.get("at") or (max((t.end for t in run.base_run.traces), default=0) if run.base_run else 0),
        "project": project,
        "verdict": run.verdict,
        "fingerprint": run.fingerprint,
        "confidence": run.confidence,
        "change": plain(run.change),
        "candidate": plain(run.candidate),
        "primary": primary,
        "checks": checks,
        "reasons": run.reasons,
        "summary": run.summary(),
        "headline": run.headline,
        "note": run.note,
        "stopped": run.stopped,
        "base_values": plain(getattr(run, "base_values", None) or {}),
        # the gate's design when it is not the default (fiden.evals.design): every choice it planned
        **({"design": plain(run.design)} if getattr(run, "design", None) else {}),
        "cases": {
            c.id: {"group": c.group, "tags": list(c.tags), "expected": _cap(c.expected)}
            for c in getattr(run, "test_cases", None) or []
        },
        "runs": {
            side: [run_row(t) for t in res.traces]
            for side, res in (("baseline", run.base_run), ("candidate", run.candidate_run))
            if res is not None
        },
    }


def save_gate_record(record: dict, outdir: str | Path) -> Path:
    from fiden.provenance import output_dir

    path = output_dir(outdir) / RECORD_FILE
    path.write_text(json.dumps(record, indent=1, default=str))
    return path


def load_gate_record(path: str | Path) -> dict:
    """A gate run from DIR/gate_run.json (`fiden gate --out DIR`), or that file itself."""
    p = Path(path)
    if p.is_dir():
        p = p / RECORD_FILE
    if not p.is_file():
        hint = (
            " (gate.json alone is not enough: run the gate again with this fiden)"
            if (p.parent / "gate.json").exists()
            else ""
        )
        raise ValueError(f"{p}: no gate run here; `fiden gate --out DIR` writes DIR/{RECORD_FILE}{hint}")
    rec = json.loads(p.read_text())
    if not isinstance(rec, dict) or rec.get("fiden_gate_run") != RECORD_VERSION:
        raise ValueError(f"{p}: not a fiden gate run record (version {RECORD_VERSION})")
    return rec


# -- experiments ----------------------------------------------------------------------------------------
@dataclass
class ExperimentItem:
    item: str  # the case id, with #trial when a case ran more than once
    case: str  # `case_label`: the id, or a hash of it when the [privacy] filter catches something in it
    trial: int
    trace_id: str  # 32 hex characters, from the run id, side and item
    span_id: str  # 16 hex characters: the item's root observation
    score: float | None
    passed: bool | None
    detail: str  # scrubbed, short; only with include_content
    error: str | None  # scrubbed, short with include_content; else "error (<class>)"
    start: float
    end: float
    input: Any = None  # the scrubbed content, only with include_content
    output: Any = None
    error_class: str | None = None  # fiden.attribution: tool/raised, infra/rate_limit, ...


@dataclass
class Experiment:
    id: str
    name: str
    side: str  # baseline | candidate
    dataset_id: str  # the test set: shared by both sides, so the tool can compare them item by item
    description: str
    metadata: dict[str, str]
    items: list[ExperimentItem] = field(default_factory=list)


def _fmt(x: Any, spec: str) -> str:
    return format(x, spec) if isinstance(x, (int, float)) else "n/a"


def decided_on(record: dict) -> dict[str, str]:
    """The statistic the verdict was decided on, as metadata: paired-v2's permutation test (its p and
    one-sided bounds), or nothing more for paired-v1, whose CI and sign test are the record's own."""
    from fiden.compare.model import Perm

    perm = Perm.from_design(record.get("design"))
    if perm is None:
        return {"design": "paired-v1"} if record.get("design") else {}
    return {"design": "paired-v2", "permutation_p": f"{perm.p:.6g}", "bound_low": f"{perm.low:.6g}",
            "bound_high": f"{perm.high:.6g}"}  # fmt: skip


def gate_line(record: dict) -> str:
    """The verdict with its numbers, in one line (a score comment, a commit message)."""
    p = record.get("primary")
    if not p:
        reasons = "; ".join(record.get("reasons") or [])
        return f"{record['verdict']}: {reasons}" if reasons else record["verdict"]
    from fiden.compare.model import Perm

    perm = Perm.from_design(record.get("design"))
    if perm is not None:  # paired-v2: the statistic the verdict was decided on, the permutation test
        stat = (f"one-sided {1 - perm.alpha:.0%} bounds [{_fmt(perm.low, '+.3f')}, {_fmt(perm.high, '+.3f')}], "
                f"permutation p = {_fmt(perm.p, '.3g')}")  # fmt: skip
    else:
        stat = (f"{record.get('confidence', 0.95):.0%} CI [{_fmt(p['ci_low'], '+.3f')}, {_fmt(p['ci_high'], '+.3f')}], "
                f"one-sided sign test p = {_fmt(p.get('p_better'), '.3g')}")  # fmt: skip
    line = (
        f"{record['verdict']}: test {_fmt(p['baseline'], '.3f')} -> {_fmt(p['candidate'], '.3f')}, "
        f"delta {_fmt(p['delta'], '+.3f')}, {stat} over {p['n']} groups ({p['wins']} better, {p['losses']} worse)"
    )
    failed = [c["name"] for c in record.get("checks") or [] if not c["passed"]]
    return line + (f"; failed: {', '.join(failed)}" if failed else "")


def case_label(case: str, scrub: Scrub) -> str:
    """A case id as it may leave the machine: as it is, unless the `[privacy]` filter catches something
    in it (an email used as an id), then `case-<hash>`: the same on every push and both sides, so items
    still line up, and nothing of the id itself."""
    if not scrub.sensitive(case):
        return case
    return "case-" + hashlib.sha256(case.encode()).hexdigest()[:12]


def _run_error(row: dict, scrub: Scrub, include_content: bool) -> str | None:
    """A run's error as sent: its text (scrubbed, short) with `include_content`, else only that it
    failed and fiden's class for it. An error message often quotes the input or the output."""
    if not row.get("error"):
        return None
    if include_content:
        return scrub.text(row["error"])
    return f"error ({row['error_class']})" if row.get("error_class") else "error"


def experiment_id(record: dict, side: str) -> str:
    return f"fiden-gate-{record['run_id']}-{side}"


def experiments(record: dict, scrub: Scrub, include_content: bool = False) -> list[Experiment]:
    """One experiment per side that ran: the base config's runs and the candidate's, on the same test
    set (one dataset id), each run one item. The verdict and its statistics are in each one's metadata.

    Without `include_content` an item holds ids, numbers and fiden's own words only: no input, output,
    scorer detail or error text (each can quote the run), and a case id the `[privacy]` filter catches
    is sent as a hash (`case_label`)."""
    p = record.get("primary") or {}
    meta = {
        "fiden_run": record["run_id"],
        "fiden_verdict": record["verdict"],
        "fiden_fingerprint": record["fingerprint"],
        "fiden_project": str(record.get("project") or ""),
        "fiden_changed": ",".join(sorted(record.get("change") or {})),
    }
    for k in (
        "delta",
        "ci_low",
        "ci_high",
        "p_better",
        "p_value",
        "n",
        "wins",
        "losses",
        "baseline",
        "candidate",
    ):
        if p.get(k) is not None:
            meta[f"fiden_{'groups' if k == 'n' else k}"] = f"{p[k]:.6g}"
    meta.update({f"fiden_{k}": v for k, v in decided_on(record).items()})
    out = []
    for side in SIDES:
        rows = (record.get("runs") or {}).get(side)
        if not rows:
            continue
        counts: dict[str, int] = {}
        for r in rows:
            counts[str(r["case"])] = counts.get(str(r["case"]), 0) + 1
        items = []
        for r in rows:
            n_runs = counts[str(r["case"])]
            case = case_label(str(r["case"]), scrub)
            item = case if n_runs == 1 else f"{case}#{r['trial']}"
            trace_id, span_id = item_ids(record["run_id"], side, item)
            start = float(r.get("start") or record.get("at") or 0)
            items.append(ExperimentItem(
                item=item, case=case, trial=int(r.get("trial") or 0), trace_id=trace_id, span_id=span_id,
                score=None if r.get("unscored") else r.get("score"),
                passed=None if r.get("unscored") else r.get("passed"),
                # a scorer's detail quotes the output as often as not: run content, like the output
                detail=scrub.text(r.get("detail") or "") if include_content else "",
                error=_run_error(r, scrub, include_content),
                start=start, end=max(start, float(r.get("end") or start)),
                input=scrub.value(r.get("input")) if include_content else None,
                output=scrub.value(r.get("output")) if include_content else None,
                error_class=r.get("error_class") or None,
            ))  # fmt: skip
        out.append(
            Experiment(
                id=experiment_id(record, side),
                name=f"fiden gate {record['run_id']} {side}",
                side=side,
                dataset_id=f"fiden-test-{record['fingerprint']}",
                description=scrub.text(
                    f"fiden gate {record['run_id']} on {record.get('project') or 'the project'}: {side} "
                    f"runs. {gate_line(record)}",
                    500,
                ),
                metadata={**meta, "fiden_side": side},
                items=items,
            )
        )
    return out


def experiment_scores(record: dict, exps: list[Experiment], scrub: Scrub) -> list[Score]:
    """Each run's score and pass/fail on its item's root observation, and the verdict (`fiden.gate`) on
    the candidate's experiment (the baseline's, when the candidate never ran)."""
    at = float(record.get("at") or 0) or None
    out: list[Score] = []
    for exp in exps:
        for it in exp.items:
            common = dict(trace_id=it.trace_id, observation_id=it.span_id, at=it.start or at,
                          environment=None, metadata={"fiden_run": record["run_id"], "case": it.case})  # fmt: skip
            if it.score is not None:
                out.append(Score("fiden.score", float(it.score), "numeric", **common))
            if it.passed is not None:
                out.append(
                    Score("fiden.verdict", bool(it.passed), "boolean", comment=it.detail or None, **common)
                )
            if it.error_class:
                out.append(Score("fiden.error_class", it.error_class, "categorical", **common))
    if exps:
        target = next((e for e in exps if e.side == "candidate"), exps[0])
        p = record.get("primary") or {}
        out.append(
            Score(
                "fiden.gate",
                str(record["verdict"]).lower(),
                "categorical",
                experiment_id=target.id,
                comment=scrub.text(gate_line(record), 500),
                metadata={
                    "fiden_run": record["run_id"],
                    "fingerprint": record["fingerprint"],
                    **{
                        k: p[k]
                        for k in ("delta", "ci_low", "ci_high", "p_better", "n")
                        if p.get(k) is not None
                    },
                    **decided_on(record),
                },
                at=at,
            )
        )
    return out


# -- scores on production traces ------------------------------------------------------------------------
AUDIT_FLAGS = {
    "judge_missing_input": "the judge saw {evidence_shown} of {evidence} facts in the tool results",
    "judge_output_clipped": "the judge saw {output_shown} of {output} facts in the agent's output",
    "judge_calls_dropped": "{dropped} of {calls} tool calls are not in the judge's input",
    "judge_blind_citation": "the failed verdict cites {blind} facts the judge never saw",
}


def audit_flags(a: Any, threshold: float = 0.9) -> dict[str, str]:
    """Flag -> short reason for one `fiden.judge.audit.TraceAudit` (counts only, never the facts)."""
    flags = {}
    nums = dict(evidence=a.evidence, evidence_shown=a.evidence_shown, output=a.output,
                output_shown=a.output_shown, calls=a.calls, dropped=a.calls - a.calls_shown, blind=len(a.blind))  # fmt: skip
    if a.evidence_share is not None and a.evidence_share < threshold:
        flags["judge_missing_input"] = AUDIT_FLAGS["judge_missing_input"].format(**nums)
    if a.output_share is not None and a.output_share < threshold:
        flags["judge_output_clipped"] = AUDIT_FLAGS["judge_output_clipped"].format(**nums)
    if a.calls_shown < a.calls:
        flags["judge_calls_dropped"] = AUDIT_FLAGS["judge_calls_dropped"].format(**nums)
    if a.blind:
        flags["judge_blind_citation"] = AUDIT_FLAGS["judge_blind_citation"].format(**nums)
    return flags


def _word(passed: bool) -> str:
    return "pass" if passed else "fail"


@dataclass
class TraceScores:
    scores: list[Score]
    traces: int  # traces with at least one score
    skipped: dict[str, int]  # reason -> traces


def trace_scores(
    traces: list[Trace],
    scrub: Scrub,
    *,
    labels: dict | None = None,
    votes: dict | None = None,
    view: Callable[[Trace], str] | None = None,
    audit_threshold: float = 0.9,
    blame: Any = None,
    clusters: bool = True,
    component: str | None = None,
    call: int = 0,
) -> TraceScores:
    """fiden's results on traces imported from the tool, one score per result:

    - `fiden.verdict`: the corrected pass/fail. A person's label wins, then the reference judge's
      majority (`fiden judge reference`), then fiden's own scorer (a rescored trace).
    - `fiden.judge_disagrees`: whether that correction overturns the verdict the trace came with (the
      tool's evaluator), written when the correction is a label or the reference judge.
    - `fiden.audit_flag`: what the judge was not shown (`fiden judge audit`), one score per flag.
    - `fiden.failure_type`: the failing trace's failure type (`fiden clusters`).
    - `fiden.error_class`: where the run's error came from (`fiden.attribution`): `tool/raised`,
      `infra/rate_limit`, `quality/ungrounded_pass`, ...; runs without an error get none.
    - `fiden.blame`: the component whose swap alone fixed the run, or `several`, or `shared`.

    With `component`, the verdict, the disagreement and the audit flags are about that component's
    call (its observation), not the whole trace."""
    from fiden.judge import output_key

    skipped: dict[str, int] = {}
    out: list[Score] = []
    views: list[tuple[Trace, Trace, str | None]] = []  # (trace, what was judged, observation id)
    for t in traces:
        if component:
            from fiden.components import component_view
            from fiden.tracing.recorder import component_spans

            v = component_view(t, component, call)
            if v is None:
                skipped[f"no call {call} of {component}"] = (
                    skipped.get(f"no call {call} of {component}", 0) + 1
                )
                continue
            views.append((t, v, component_spans(t, component)[call].span_id))
        else:
            views.append((t, t, None))

    def score(t: Trace, obs: str | None, name: str, value: Any, kind: str, comment: str | None = None,
              key: str = "") -> None:  # fmt: skip
        out.append(Score(name, value, kind, trace_id=t.trace_id, observation_id=obs,
                         comment=scrub.text(comment) if comment else None, at=t.start or None, key=key,
                         environment=t.meta.get("environment"), container=t.meta.get("container")))  # fmt: skip

    for t, v, obs in views:
        original = v.outcome.get("passed")
        corrected, source, why = None, None, ""
        lab = (labels or {}).get(output_key(v.case_id or v.trace_id, v.output))
        vote = (votes or {}).get(t.trace_id)
        if lab is not None:
            corrected, source, why = (
                lab.passed,
                "label",
                f"a person's label ({lab.by})" + (f": {lab.note}" if lab.note else ""),
            )
        elif vote is not None and vote.majority is not None:
            corrected, source = vote.majority, "reference"
            why = f"the reference judge, {sum(vote.verdicts)} of {len(vote.verdicts)} votes pass"
            if vote.reasons:
                why += f": {vote.reasons[0]}"
        elif v.outcome.get("scorer") and original is not None:
            corrected, source, why = (
                original,
                "scorer",
                "fiden's scorer: " + str(v.outcome.get("detail") or ""),
            )
        if corrected is not None:
            score(t, obs, "fiden.verdict", bool(corrected), "boolean", why)
            if source in ("label", "reference") and original is not None:
                differs = bool(corrected) != bool(original)
                score(t, obs, "fiden.judge_disagrees", differs, "boolean",
                      f"the evaluator said {_word(original)}; {why.split(':')[0]} says {_word(corrected)}")  # fmt: skip
        if view is not None and original is not None:
            from fiden.judge.audit import audit_trace

            for flag, reason in audit_flags(audit_trace(v, view(v)), audit_threshold).items():
                score(t, obs, "fiden.audit_flag", flag, "categorical", reason, key=flag)
    if clusters:
        from fiden import attribution
        from fiden.cluster import cluster_failures

        for t, v, _ in views:
            if (a := attribution.of(v)).cls is not None:
                score(t, None, "fiden.error_class", a.label, "categorical", a.line())
        by_id = {v.trace_id: (t, obs) for t, v, obs in views}
        for c in cluster_failures([v for _, v, _ in views]):
            for ft in c.traces:
                t, _ = by_id[ft.trace_id]
                score(
                    t,
                    None,
                    "fiden.failure_type",
                    scrub.text(c.label, 100),
                    "categorical",
                    c.description or None,
                )
    if blame is not None:
        ours = {t.trace_id: t for t, _, _ in views}
        for tid, comps in blame.by_trace().items():
            if tid not in ours or not comps:
                continue
            if any(x is None for x in comps.values()):
                skipped["blame not scored for every component"] = (
                    skipped.get("blame not scored for every component", 0) + 1
                )
                continue
            fixers = [c for c, x in comps.items() if x >= 0.5]
            value = fixers[0] if len(fixers) == 1 else "several" if fixers else "shared"
            detail = ", ".join(f"{c} {x:.0%}" for c, x in sorted(comps.items()))
            score(
                ours[tid],
                None,
                "fiden.blame",
                value,
                "categorical",
                f"swapping each component fixed it: {detail}",
            )
    return TraceScores(out, len({s.trace_id for s in out}), skipped)


# -- certified prompts ----------------------------------------------------------------------------------
def prompt_versions(
    record: dict, prompts: dict[str, str], scrub: Scrub, report_url: str | None = None
) -> tuple[list[PromptVersion], list[str]]:
    """The accepted candidate's prompts to certify: `prompts` maps a prompt name in the tool to the
    config key holding its text. Only an ACCEPTED gate certifies, only keys the candidate changed,
    and never a prompt with something the `[privacy]` filter catches in it (a certified version is
    the exact text that was gated, so it is not redacted either: it is not written at all)."""
    if not prompts:
        return [], []
    if record["verdict"] != "ACCEPTED":
        return [], [f"no prompt certified: the gate's verdict is {record['verdict']}"]
    p = record.get("primary") or {}
    out, notes = [], []
    for name, key in prompts.items():
        if key not in record["candidate"]:
            raise ValueError(f"--prompt {name}={key}: the candidate has no config key {key!r}")
        if key not in (record.get("change") or {}):
            notes.append(f"{name}: not certified, the candidate does not change {key}")
            continue
        found = scrub.sensitive(record["candidate"][key])
        if found:
            notes.append(
                f"{name}: not certified, {key} contains {', '.join(found)} the [privacy] filter catches"
            )
            continue
        evidence = {
            "run": record["run_id"],
            "at": record.get("at"),  # when the gate ran: a version is never replaced by an older run's
            "verdict": record["verdict"],
            "fingerprint": record["fingerprint"],
            "config_key": key,
            "delta": p.get("delta"),
            "ci": [p.get("ci_low"), p.get("ci_high")],
            "p_better": p.get("p_better"),
            **decided_on(record),
            "groups": p.get("n"),
            "experiment": experiment_id(record, "candidate"),
            "baseline_experiment": experiment_id(record, "baseline"),
            **({"report": report_url} if report_url else {}),
        }
        message = f"fiden gate {record['run_id']}: {gate_line(record)}; fingerprint {record['fingerprint']}"
        if report_url:
            message += f"; evidence: {report_url}"
        version = PromptVersion(
            name, record["candidate"][key], record["run_id"], message[:1000], evidence, key
        )
        version.kind  # noqa: B018 - raises on a value that is not a prompt
        out.append(version)
    return out, notes
