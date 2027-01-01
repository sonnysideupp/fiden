"""`fiden push SINK` and `fiden gate --push SINK`: the command-line side of write-back. SINK is
langfuse, langsmith, phoenix, braintrust or raindrop.

fiden push SINK --run DIR [--prompt NAME=KEY ...] [--report-url URL] [--include-content]
fiden push SINK --scores TRACES.jsonl [--labels F] [--votes F] [--blame F] [--audit | --view F:fn]
fiden push SINK ... --dry-run        (prints each request with its ids; sends nothing, reads no key)
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any

from fiden.sinks import SINKS, make_sink, push_gate
from fiden.sinks.base import PushResult, Scrub
from fiden.sinks.records import gate_record, load_gate_record, save_gate_record, trace_scores


def _prompts(items: list[str] | None) -> dict[str, str]:
    out = {}
    for item in items or []:
        name, eq, key = item.rpartition("=")
        if not (eq and name and key):
            raise SystemExit(f"fiden: --prompt {item!r}: expected NAME=KEY (a prompt name, a config key)")
        out[name] = key
    return out


def _sink(name: str, settings: Any, dry_run: bool, rate: float | None, runs: bool = False):
    """The sink, or exit with what is missing. `runs`: it will be given a gate run, so whatever that
    needs beyond the credentials (Braintrust: the project to write experiments to) is checked now."""
    from fiden.tracing.http_api import APIError

    try:
        sink = make_sink(name, dry_run=dry_run, scrub=Scrub.from_settings(settings), per_minute=rate)
        if runs and not dry_run and hasattr(sink, "check_runs"):
            sink.check_runs()
        return sink
    except (APIError, ValueError) as exc:
        raise SystemExit(f"fiden push {name}: {exc}") from None


def report(res: PushResult, dry_run: bool, prefix: str = "") -> int:
    """Print what was (or would be) sent; 1 when anything failed or was rejected."""
    if dry_run:
        print(f"{prefix}dry run: nothing was sent and no key was read")
    for method, path, summary in res.requests:
        first, *rest = summary.split("\n")
        print(f"{prefix}{method} {path}  {first}")
        for line in rest:
            print(f"{prefix}{line}")
    for note in res.notes:
        print(f"{prefix}note: {note}")
    if not dry_run:
        print(f"{prefix}written: {res.written}, already there: {res.skipped}, rejected: {res.rejected}")
    for err in res.errors:
        print(f"{prefix}error: {err}", file=sys.stderr)
    return 1 if res.errors or res.rejected else 0


def _scores(a, settings) -> tuple[list, list[str]]:
    from fiden.tracing.store import TraceStore

    traces = TraceStore(a.scores).load()
    sink_traces = [t for t in traces if t.meta.get("source") == a.sink]
    lines = []
    if len(sink_traces) < len(traces):
        lines.append(f"{len(traces) - len(sink_traces)} of {len(traces)} traces did not come from {a.sink} "
                     f"(fiden import {a.sink}): left out")  # fmt: skip
    labels = votes = view = blame = None
    label_file = Path(a.labels) if a.labels else settings.labels
    if label_file and Path(label_file).exists():
        from fiden.judge import LabelStore

        labels = LabelStore(label_file).load()
    elif a.labels:
        raise SystemExit(f"fiden: --labels {a.labels}: no such file")
    vote_file = Path(a.votes) if a.votes else Path(settings.workdir) / "reference.jsonl"
    if vote_file.exists():
        from fiden.judge.triage import load_votes

        votes = load_votes(vote_file)
    elif a.votes:
        raise SystemExit(f"fiden: --votes {a.votes}: no such file")
    if a.view:
        from fiden.project import load_attr

        view = load_attr(a.view, "view")
    elif a.audit:
        from fiden.judge.audit import find_judge, judge_view
        from fiden.project import load_project

        spec = a.project or (settings.project and str(settings.project))
        judge = find_judge(load_project(spec).scorer if spec else None)
        if judge is None:
            raise SystemExit("fiden: --audit needs a --project whose scorer is an fd.llm_judge or a DeepEval "
                             "metric, or pass --view file.py:fn")  # fmt: skip
        view = judge_view(judge)
    if a.blame:
        from fiden.blame import Blame

        blame = Blame.load(a.blame)
    made = trace_scores(sink_traces, Scrub.from_settings(settings), labels=labels, votes=votes, view=view,
                        audit_threshold=a.audit_threshold, blame=blame, clusters=not a.no_clusters,
                        component=a.component, call=a.call)  # fmt: skip
    counts = Counter(s.name for s in made.scores)
    lines.append(f"{len(made.scores)} fiden scores on {made.traces} traces"
                 + (": " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) if counts else ""))  # fmt: skip
    lines += [f"not scored ({n}): {reason}" for reason, n in sorted(made.skipped.items())]
    return made.scores, lines


def cmd_push(a, settings) -> int:
    if not (a.run or a.scores):
        raise SystemExit("fiden push: pass --run (a gate run) or --scores (traces), or both")
    sink = _sink(a.sink, settings, a.dry_run, a.rate, runs=bool(a.run))
    res = PushResult()
    if a.run:
        try:
            record = load_gate_record(a.run)
        except ValueError as exc:
            raise SystemExit(f"fiden push: {exc}") from None
        print(f"gate run {record['run_id']} ({record['verdict']}) on {record.get('project')}")
        try:
            res.add(push_gate(sink, record, prompts=_prompts(a.prompt), report_url=a.report_url,
                              include_content=a.include_content))  # fmt: skip
        except ValueError as exc:
            raise SystemExit(f"fiden push: {exc}") from None
    if a.scores:
        scores, lines = _scores(a, settings)
        for line in lines:
            print(line)
        res.add(sink.post_scores(scores))
    return report(res, a.dry_run)


def add_push_parser(sub) -> None:
    p = sub.add_parser(
        "push",
        help="write fiden's results back to Langfuse, LangSmith, Phoenix, Braintrust or Raindrop: scores, "
        "experiments, certified prompts",
    )
    SINKS.offer(
        p.add_argument("sink", help="where to write: langfuse, langsmith, phoenix, braintrust or raindrop")
    )
    p.add_argument("--run", metavar="DIR", help="a gate run: `fiden gate --out DIR` (or DIR/gate_run.json)")
    p.add_argument("--prompt", action="append", metavar="NAME=KEY",
                   help="on ACCEPTED, add a version of prompt NAME from the candidate's config KEY, labeled "
                   "fiden-certified (never production); repeatable")  # fmt: skip
    p.add_argument(
        "--report-url", help="where the gate's evidence lives (a PR, a report): linked from the version"
    )
    p.add_argument("--include-content", action="store_true",
                   help="send each test run's input, output, scorer detail and error text (scrubbed, capped) "
                   "instead of ids and numbers only")  # fmt: skip
    p.add_argument(
        "--scores", metavar="TRACES", help="a traces file imported from the sink: fiden's verdicts on them"
    )
    p.add_argument("--labels", help="people's labels (default: `labels` in fiden.toml, when it exists)")
    p.add_argument(
        "--votes",
        help="the reference judge's votes (default: the work dir's reference.jsonl, "
        "from fiden judge reference, when it exists)",
    )
    p.add_argument("--blame", help="blame.json from fiden blame")
    p.add_argument(
        "--audit", action="store_true", help="audit what the project's judge is shown; flag what it missed"
    )
    p.add_argument("--view", help="file.py:fn, trace -> the text the judge is given (implies --audit)")
    p.add_argument(
        "--audit-threshold",
        type=float,
        default=0.9,
        help="with --audit: share of facts a view must carry (default 0.9)",
    )
    p.add_argument("--project", help="module:attr, for --audit (default: fiden.toml's)")
    p.add_argument("--no-clusters", action="store_true", help="do not write failure types")
    p.add_argument("--component", help="score this component's call (its observation), not the whole trace")
    p.add_argument("--call", type=int, default=0, help="which call of --component (default the first)")
    p.add_argument("--dry-run", action="store_true", help="print each request and its ids; send nothing")
    p.add_argument(
        "--rate",
        type=float,
        help="requests per minute (default: Langfuse 30, its Hobby limit; Braintrust 60; LangSmith, Phoenix and "
        "Raindrop 300)",
    )


# -- fiden gate --push ----------------------------------------------------------------------------------
def add_gate_flags(p) -> None:
    SINKS.offer(p.add_argument("--push", help="also write the run and its verdict there (opt-in)"))
    p.add_argument("--push-prompt", action="append", metavar="NAME=KEY",
                   help="with --push, on ACCEPTED: certify prompt NAME from config KEY (as fiden push --prompt)")  # fmt: skip
    p.add_argument(
        "--report-url", help="with --push: where the evidence lives, linked from a certified version"
    )
    p.add_argument(
        "--push-rate",
        type=float,
        help="with --push: requests per minute (default: the sink's, as fiden push --rate)",
    )


def gate_sink(a, settings):
    """The sink for `fiden gate --push`, made before the gate runs: missing keys fail fast."""
    if not getattr(a, "push", None):
        return None
    _prompts(a.push_prompt)  # a malformed NAME=KEY fails before any run
    return _sink(a.push, settings, False, a.push_rate, runs=True)


def gate_writeback(a, project: str, run, sink) -> None:
    """After a gate: DIR/gate_run.json with --out, and the push with --push. A failed write or push
    is reported, and never changes the gate's exit code: the verdict stands. Nothing but an interrupt
    (Ctrl-C) leaves this function."""
    if not (a.out or sink):
        return
    try:
        record = gate_record(run, project)
        if a.out:
            path = save_gate_record(record, a.out)
            print(
                f"gate run {record['run_id']}: {path}" + ("" if sink else f" (fiden push SINK --run {a.out})")
            )
    except Exception as exc:  # noqa: BLE001 - the verdict is already written; this is extra
        print(f"WRITE error: gate_run.json not written: {type(exc).__name__}: {exc}", file=sys.stderr)
        return
    if sink is not None:
        try:
            res = push_gate(sink, record, prompts=_prompts(a.push_prompt), report_url=a.report_url)
            report(res, False, prefix="PUSH  ")
        except Exception as exc:  # noqa: BLE001 - a sink's failure, whatever it is, is not the gate's
            print(f"PUSH  error: {type(exc).__name__}: {exc}; the verdict stands. Push again with "
                  f"`fiden push {getattr(sink, 'name', 'SINK')} --run DIR`", file=sys.stderr)  # fmt: skip
