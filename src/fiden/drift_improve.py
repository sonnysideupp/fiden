"""The suggested improvement for a confirmed drift: `fiden monitor --improve [METRIC]`, and fiden cloud's
job kind `improve`. It adds no machinery of its own; it points fiden's existing pieces at the drift:

1. **A confirmed alarm only.** The metric must be an open alarm of the current drift epoch
   (`fiden.drift`), not a hunch. Its failing runs since the epoch began are clustered
   (`fiden.cluster.cluster_failures`), so the report says what broke.
2. **Held-out cases aimed at the drift: one case-drafting path.** New test cases are written the way
   `fiden tests generate --to-power` writes them (`fiden.evals.testsets.generate_to_power`): into a new
   test-set version on the project's test set, aimed at the drift's failure types, with production
   failures as the examples, deduplicated against every known case, never mixed into an existing test
   set. One version per alarm; it is reused on every later run. Its cases wait for a person
   (`fiden review --tests <version>/expectations.jsonl`). Until `min_new_cases` are confirmed it
   stops there, because a gate that never saw the new failures could not show they are fixed.
3. **One ledger path.** The gate judges on that version's test set (`testsets.on_version`): its
   fingerprint is the version's, so the gate ledger (`GateLedger`, `fiden.improve.looks`) counts its
   looks there, and a test set with no look left is not used.
4. **One improvement loop.** A project whose search space configures components
   (`Param(component=...)`) is improved by `fiden improve` (`fiden.improve.Improver`): blame-ordered,
   one component per gated step, with its thin-blame stop and its refusal when the looks can't cover
   the plan. A project with only whole-config parameters is improved by the optimizer that
   `fiden loop` runs (`Loop._optimize`). Either way every gate is `fiden.actions.run_gate`.
5. **Can't tell, then add evidence.** A gate that ends INSUFFICIENT_EVIDENCE or INCONCLUSIVE leaves a
   `gate.json` in its directory, and the report gives its next step: `fiden tests generate --to-power
   --gate DIR`, then `fiden gate --continue DIR` (`fiden.evals.continuation` keeps the error rate).
6. **Never merges.** An accepted change is shipped the way `fiden loop` ships one, as a pull request or a
   local branch for a person to merge. While that change is open, no new search starts."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fiden.online import Monitor, MonitorState, _relative, _when, observation
from fiden.tracing.span import Trace


def _matches(t: Trace, metric: str) -> bool:
    if t.outcome.get("passed") is not False and not metric.startswith("component:"):
        return False
    if metric.startswith("failure:"):
        return (t.outcome.get("labels") or {}).get("failure_type") == metric.removeprefix("failure:")
    if metric.startswith("component:"):
        c = (t.outcome.get("components") or {}).get(metric.removeprefix("component:")) or {}
        return c.get("passed") is False
    if metric == "session_pass_rate":
        return (t.meta or {}).get("unit") == "session"
    return (t.meta or {}).get("unit") != "session"


def _example(t: Trace, redact_keys) -> str:
    """A production failure as an example for the case writer: what was asked and what came back,
    redacted (the same filter as every drafted test)."""
    from fiden.groundtruth import redact
    from fiden.tracing.codec import plain

    asked = json.dumps(redact(plain(t.inputs), redact_keys), default=str)[:400]
    got = str(redact(plain(t.output), redact_keys) if t.output is not None else t.error or "")[:200]
    return f"{asked}\n(the agent answered: {got})"


def aims(clusters, redact_keys=None, examples: int = 3) -> list:
    """`testsets.Aim`s from clusters of production failures (which have no case ids)."""
    from fiden.evals.testsets import Aim

    out = [
        Aim(c.label, c.size, [_example(t, redact_keys) for t in c.traces[:examples]])
        for c in clusters
        if c.size
    ]
    return sorted(out, key=lambda a: (-a.size, a.label))


def _ledger_path(monitor: Monitor) -> Path:
    return Path(monitor.state_path).with_name("improvements.json")


def improve(
    monitor: Monitor,
    loop,
    metric: str | None = None,
    min_new_cases: int = 3,
    new_cases: int = 12,
    max_steps: int | None = 1,
    blame_kw: dict | None = None,
) -> dict[str, Any]:
    """Run the suggested improvement for `metric` (a drift metric key such as "pass_rate" or
    "failure:type:wrong-filter"; default: the open alarm with the largest change). `loop` is the
    project's `fiden.loop.Loop`: its model, settings, optimizer and shipper. `new_cases` held-out cases
    are asked for once per alarm; `max_steps` caps `fiden improve`'s component gates per run, and
    `blame_kw` is its blame's options (`sources`, `stronger`, ...)."""
    from fiden.cluster import cluster_failures
    from fiden.evals import testsets
    from fiden.evals.gate import GatePolicy, project_fingerprint
    from fiden.improve import looks
    from fiden.loop import LoopState

    started = time.time()
    emit = loop.emit
    state = MonitorState.load(monitor.state_path)
    ep = state.epoch or {}
    alarms = ep.get("alarms") or {}
    report: dict[str, Any] = {"kind": "improve", "metric": metric, "status": None, "alarm": None, "clusters": [],
                              "tests": None, "loop": None, "optimize": None, "change": None}  # fmt: skip

    def done(status: str, message: str | None = None, event: str | None = None) -> dict:
        report["status"] = status
        if message:
            report["message"] = message
            if event:
                emit(event, message, metric=metric)
        report["duration_s"] = round(time.time() - started, 2)
        return report

    if not alarms:
        return done("no_alarm", "no confirmed drift in the current epoch: nothing to improve")
    if metric is None:
        metric = max(alarms, key=lambda k: abs(alarms[k].get("delta") or 0))
    if metric not in alarms:
        return done("no_alarm", f"{metric} is not a confirmed drift of the current epoch "
                    f"(open: {', '.join(sorted(alarms))})")  # fmt: skip
    report["metric"], report["alarm"] = metric, alarms[metric]
    start = float(ep["start"])
    recent = [t for t in monitor.stored() if _when(t) > start and observation(t) is not None]
    failures = [t for t in recent if _matches(t, metric)]
    passes = [t for t in recent if t.outcome.get("passed") is True][:500]
    report["failures"] = len(failures)
    if not failures:
        return done("no_failures", "the alarm's runs are no longer in the monitor's store")

    clusters = [c for c in cluster_failures(failures + passes, loop.llm) if c.size]
    report["clusters"] = [
        {"label": c.label, "description": c.description, "size": c.size} for c in clusters[:8]
    ]
    label = alarms[metric].get("label") or metric
    emit("improvement_started", f"Suggested improvement for {label}: {len(failures)} failing runs in "
         f"{len(clusters)} failure types", metric=metric)  # fmt: skip

    project = loop.project()
    if project is None:
        return done("no_project", "no project to improve: the failure types are above; a person can take it "
                    "from there")  # fmt: skip
    if loop.llm is None:
        return done("needs_llm", "writing test cases aimed at the drift needs a model: set [draft] llm in "
                    "fiden.toml or pass --llm", "needs_llm")  # fmt: skip

    # 2. the held-out cases aimed at this drift: one test-set version per alarm, made once
    key = f"{ep.get('number')}:{metric}"
    ledger_file = _ledger_path(monitor)
    made = json.loads(ledger_file.read_text()) if ledger_file.exists() else {}
    vid = (made.get(key) or {}).get("testset")
    if vid is None:
        parent_fp = project_fingerprint(project, project.splits().test)
        gen = testsets.generate_to_power(project, loop.llm, new_cases, parent_fp, None,
                                         aims(clusters, getattr(loop.s, "redact", None)),
                                         llm_name=getattr(loop.llm, "name", "") or "fiden monitor --improve",
                                         log=lambda s: None)  # fmt: skip
        gen.version.manifest["drift"] = {"metric": metric, "epoch": ep.get("number"), "label": label}
        (gen.version.root / "manifest.json").write_text(
            json.dumps(gen.version.manifest, indent=1, default=str)
        )
        vid = gen.version.id
        made[key] = {"testset": vid, "at": round(time.time(), 3)}
        ledger_file.parent.mkdir(parents=True, exist_ok=True)
        ledger_file.write_text(json.dumps(made, indent=1))
        emit("drafted_tests", f"Wrote {len(gen.kept)} held-out test cases aimed at {label} into test set {vid}; "
             "they wait for review", count=len(gen.kept), testset=vid)  # fmt: skip
    loop._check("after drafting test cases")
    version = testsets.get_version(project.workdir, vid)
    confirmed = version.confirmed()
    review = f"fiden review --tests {_relative(Path(version.tests_file), getattr(loop.s, 'root', None))}"
    report["tests"] = {"testset": vid, "cases": len(version.cases()), "confirmed": len(confirmed),
                       "needed": min_new_cases, "review": review}  # fmt: skip
    if len(confirmed) < min_new_cases:
        return done("needs_review", f"{len(confirmed)} of the {min_new_cases} confirmed test cases the gate needs "
                    f"in test set {vid}: confirm them ({review}), then run this again", "needs_review")  # fmt: skip

    lstate = LoopState.load(loop.state_path)
    if lstate.change and lstate.change.get("state") == "open":
        where = lstate.change.get("url") or lstate.change.get("branch")
        return done("change_open", f"a shipped change is waiting for review ({where})")

    # 3. the ledger: the gate judges on the version's test set, and its looks are counted there
    view = testsets.on_version(project, vid)
    lk = looks(view, GatePolicy())
    report["ledger"] = lk
    if lk["left"] is not None and lk["left"] < 1:
        return done("test_set_spent", f"test set {vid} has judged {lk['used']} candidates (limit {lk['limit']}): "
                    "confirm more cases aimed at the drift, or start a new one with --rebaseline", "needs_review")  # fmt: skip

    # 4. one improvement loop: fiden improve for a system of components, else fiden loop's optimizer
    from fiden.improve import tunable

    out = Path(loop.dir) / "improvements" / time.strftime("%Y%m%d-%H%M%S")
    if tunable(view):
        result = _improve_components(view, loop, out, max_steps, emit, monitor.component_judges, blame_kw)
        report["loop"] = "fiden improve"
    else:
        result = loop._optimize(view, lstate)
        report["loop"] = "fiden loop"
    root = getattr(loop.s, "root", None)  # local files are named relative to the project: no home paths leave
    for item in [result, *(result.get("steps") or [])]:
        for k in ("report", "gate_dir"):
            if item.get(k):
                item[k] = _relative(Path(item[k]), root)
    report["optimize"] = result
    if result.get("refused"):
        lstate.save(loop.state_path)
        return done("refused", result["refused"], "needs_review")
    ship = (
        result.get("verdict") == "ACCEPTED" and report["loop"] == "fiden improve" and loop.shipper is not None
    )
    if ship and _lease_holds(loop):  # a pull request cannot be taken back: only with the lease confirmed
        shipped = loop.shipper.ship(SimpleNamespace(gate=None, base_config=view.base_config,
                                                    best_config=result["config"]), {"report": Path(root or ".") / result["report"]})  # fmt: skip
        lstate.change = {**shipped, "config": result["config"], "at": time.time()}
        emit("change_shipped", f"Opened {shipped.get('url') or shipped.get('branch')} for review", **shipped)
    report["change"] = lstate.change
    lstate.save(loop.state_path)
    verdict = result.get("verdict")
    if verdict == "ACCEPTED":
        return done("accepted")
    if result.get("next_step"):
        return done(
            "needs_evidence", f"the gate could not tell ({verdict}): {result['next_step']}", "needs_review"
        )
    return done("rejected", result.get("stop"))


def _lease_holds(loop) -> bool:
    """For `fiden worker`, as `fiden loop` checks it before shipping: LeaseLost if the job is gone, False
    (nothing shipped, said so) if the server could not be asked, True otherwise."""
    loop._check("before shipping")
    if loop.confirm_lease is not None and not loop.confirm_lease():
        loop._check("before shipping")  # the server said it is gone: LeaseLost
        loop.emit("error", "Not shipped: the job's lease could not be confirmed with the server (the network?), "
                  "so nothing was shipped", step="shipping")  # fmt: skip
        return False
    return True


def _improve_components(view, loop, out: Path, max_steps: int | None, emit, judges: dict,
                        blame_kw: dict | None) -> dict:  # fmt: skip
    """`fiden improve` on the version's view: blame-ordered component steps, each gated. A component's
    judge is the monitor's (`[monitor] components`, the same rubric), else `fiden improve`'s own."""
    from fiden.improve import Improver, ImproveRefused, component_scorers, record, write
    from fiden.loop import _next_line
    from fiden.optimize import ReflectiveProposer, SweepProposer
    from fiden.tracing.store import TraceStore

    traces = TraceStore(loop.s.traces).load() if getattr(loop.s, "traces", None) else []
    own = component_scorers(view, loop.llm, log=lambda s: emit("needs_review", s))
    imp = Improver(view, traces, lambda node: judges.get(node) or own(node),
                   lambda: [SweepProposer(), ReflectiveProposer(loop.llm)], max_runs=loop.policy.max_runs,
                   max_steps=max_steps, rounds=loop.policy.rounds, out=out, blame_kw=dict(blame_kw or {}),
                   log=lambda s: None, check_stop=lambda: loop._check("between improvement steps"))  # fmt: skip
    try:
        res = imp.run()
    except ImproveRefused as exc:
        return {"refused": str(exc)}
    paths = write(res, out)
    record(res, view.workdir)
    last = res.steps[-1] if res.steps else None
    accepted = bool(res.accepted)
    nxt = None
    if last is not None and last.verdict in ("INSUFFICIENT_EVIDENCE", "INCONCLUSIVE") and last.report:
        gate_dir = Path(last.report).parent
        if (gate_dir / "gate.json").exists():
            step = json.loads((gate_dir / "gate.json").read_text()).get("next_step")
            nxt = _next_line(SimpleNamespace(verdict=last.verdict, next_step=step), gate_dir)
    return {"verdict": "ACCEPTED" if accepted else (last.verdict if last else "NO_CHANGE"),
            "steps": [s.to_dict() for s in res.steps], "stop": res.stop, "change": res.change,
            "config": res.config, "report": str(paths["report"]), "next_step": nxt}  # fmt: skip
