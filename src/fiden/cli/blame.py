"""`fiden clusters` and `fiden blame`."""

from __future__ import annotations

import json
from pathlib import Path

from fiden import history
from fiden.attribution import CLASSES as ERROR_CLASSES
from fiden.cli._common import (
    _held_out,
    _path,
    _private,
    _project,
    _settings,
    _usage_wait,
    _wait_flags,
    existing_file,
    make_llm,
)
from fiden.cluster import cluster_failures
from fiden.tracing.store import TraceStore


def cmd_clusters(a) -> int:
    traces = TraceStore(a.traces).load()
    from fiden import attribution, behavior

    llm = _private(make_llm(a.llm), a)
    intended = behavior.text(settings=_settings(a)) if llm is not None else None
    rules = _settings(a).errors
    blamed = None
    if a.blame:
        from fiden.blame import Blame

        blamed = Blame.load(a.blame)
    clusters = cluster_failures(traces, llm, min_fail_rate=a.min_fail_rate, behavior=intended, blame=blamed,
                                errors=rules)  # fmt: skip
    failed = sum(c.size for c in clusters)
    what = (
        f"cases failing at least {a.min_fail_rate:.0%} of their runs"
        if a.min_fail_rate is not None
        else "failed"
    )
    print(f"{failed} {what} of {len(traces)} traces, {len(clusters)} failure types")
    infra = [t for t in traces if attribution.of(t, rules).infra]
    if infra:
        print(f"  left out: {len(infra)} run{'s' * (len(infra) != 1)} an infra error spoiled "
              f"({attribution.infra_kinds(infra)})")  # fmt: skip
    for c in clusters:
        rate = f"  (fails {c.fail_rate:.0%} of runs)" if c.fail_rate is not None else ""
        cause = f"  [{c.cause}]" if c.cause else ""
        print(
            f"\n{c.size:4d}  [{c.error_class}] {c.label}{rate}{cause}"
            + (f"\n      {c.description}" if c.description else "")
        )
        if c.case_ids:  # production traces have none
            print("      cases: " + ", ".join(c.case_ids[:8]) + (" …" if len(c.case_ids) > 8 else ""))
        if prod := c.production:  # production traces: who it reached, on which builds
            reach = [f"{prod['users']} user{'s' * (prod['users'] != 1)}"] if prod["users"] else []
            reach += (
                [f"{prod['sessions']} session{'s' * (prod['sessions'] != 1)}"] if prod["sessions"] else []
            )
            builds = ", ".join(f"{r} ({n})" for r, n in list(prod.get("releases", {}).items())[:3])
            if reach or builds:
                print("      reached: " + ", ".join(reach) + (f"; on {builds}" if builds else ""))
        if c.example and c.example not in c.label:
            print(f"      e.g. {c.example[:160]}")
        for e in c.evidence:
            print(f"      seen: {e}")
    return 0


def _stronger(project, a) -> dict[str, dict]:
    """--stronger-config NAME:KEY=VALUE (values read as JSON when they parse) and --stronger VALUE
    (every component's model params set to VALUE)."""
    out: dict[str, dict] = {}
    if a.stronger:
        for p in project.space.params:
            if p.model and p.component:
                if p.choices is not None and a.stronger not in p.choices:
                    raise SystemExit(f"fiden: --stronger {a.stronger!r} is not one of {p.name}'s {p.choices}")
                out.setdefault(p.component, {})[p.name] = a.stronger
        if not out:
            raise SystemExit("fiden: --stronger: no Param(model=True, component=...) in the search space; "
                             "use --stronger-config NAME:KEY=VALUE")  # fmt: skip
    for item in a.stronger_config:
        name, sep, rest = item.partition(":")
        key, eq, value = rest.partition("=")
        if not (sep and eq and name and key):
            raise SystemExit(f"fiden: --stronger-config {item!r}: expected NAME:KEY=VALUE")
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        out.setdefault(name, {})[key] = parsed
    return out


def cmd_blame(a) -> int:
    from fiden.blame import blame
    from fiden.jsonl import lines

    _held_out(a, "blame")
    project = _project(a)
    st = _settings(a)
    traces = TraceStore(_path(a.traces, st.traces, "traces file")).load()
    if a.split != "all":
        ids = {c.id for c in project.splits()[a.split]}
        traces = [t for t in traces if t.case_id in ids]
    fixtures: dict = {}
    if a.fixtures:
        for line in lines(Path(a.fixtures)):
            row = json.loads(line)
            fixtures[(row["case"], row["component"])] = list(row["outputs"])
    kw = dict(
        components=a.component, sources=tuple(x.strip() for x in a.sources.split(",") if x.strip()),
        stronger=_stronger(project, a), fixtures=fixtures, match=a.match, max_runs=a.max_runs,
        trials=a.trials, control=a.control, classes=set(a.error_class) if a.error_class else None,
    )  # fmt: skip
    try:
        planned = blame(project, traces, **kw, dry_run=True)
    except ValueError as exc:
        raise SystemExit(f"fiden: {exc}") from None
    c = planned.cost
    print(f"{len(planned.failing)} failing {a.split} runs, components {', '.join(planned.components) or '(none)'}: "
          f"{c['planned']} swap runs planned, {c['cached']} in the result cache, {c['to_make']} to make"
          + (f", {c['over_budget']} left out by --max-runs {a.max_runs}" if c["over_budget"] else ""))  # fmt: skip
    for reason, k in sorted(planned.skipped.items()):
        print(f"  not tried ({k}): {reason}")
    if a.plan or not c["planned"]:
        return 0
    result = blame(project, traces, **kw, usage_wait=_usage_wait(a), progress=not a.quiet)
    out = Path(a.out) if a.out else Path(project.workdir) / "blame.json"
    result.save(out)
    print(result.render())
    print(f"blame: {out}")
    history.record(project.workdir, "blame", project=project.name, failing=len(result.failing),
                   rates={k: {"rate": r.rate, "ci": [r.ci_low, r.ci_high], "tried": r.tried}
                          for k, r in result.rates().items()},
                   attribution={k: v for k, v in result.attribution().items() if k != "shared_runs"},
                   cost=result.cost)  # fmt: skip
    return 0


def register(sub) -> None:
    p = sub.add_parser("clusters", help="group failed traces into failure types")
    p.add_argument("traces", type=existing_file, help="traces file of failed runs to group")
    p.add_argument(
        "--llm", help="the model that names and groups the failure types (default: draft_llm in fiden.toml)"
    )
    p.add_argument("--min-fail-rate", type=float, help="only cases failing at least this share of their runs")
    p.add_argument(
        "--blame", metavar="FILE", help="a blame.json from fiden blame: which component caused each type"
    )
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.set_defaults(fn=cmd_clusters)

    p = sub.add_parser(
        "blame", help="which component caused each failure: re-run it with one component swapped"
    )
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument(
        "--traces", help="recorded runs; the failing ones are blamed, passing ones give known-good outputs"
    )
    p.add_argument("--split", choices=["train", "val", "test", "all"], default="train",
                   help="only runs of this split's cases (default train: blame decides what to work on; "
                        "test and all need --allow-test)")  # fmt: skip
    p.add_argument("--allow-test", action="store_true",
                   help="allow --split test or all: shows the test split without recording a look")  # fmt: skip
    p.add_argument("--component", action="append", metavar="NAME",
                   help="a component to blame (repeat; default: every one the runs recorded)")  # fmt: skip
    p.add_argument("--sources", default=",".join(("passing", "stronger", "fixture")),
                   help="known-good sources in order of preference (default passing,stronger,fixture)")  # fmt: skip
    p.add_argument("--stronger", metavar="VALUE",
                   help="a stronger model: set each component's model param (Param(model=True)) to it")  # fmt: skip
    p.add_argument("--stronger-config", action="append", default=[], metavar="NAME:KEY=VALUE",
                   help="config change that makes component NAME stronger (repeat), e.g. qa:qa_model=sonnet")  # fmt: skip
    p.add_argument("--fixtures", metavar="FILE",
                   help='JSONL of {"case": ID, "component": NAME, "outputs": [...]}: known-good outputs')  # fmt: skip
    p.add_argument("--match", choices=["order", "key"], default="order",
                   help="swapped calls get outputs by order per caller (default) or by exact inputs")  # fmt: skip
    p.add_argument("--max-runs", type=int, help="swap runs to make at most (cached ones are free)")
    p.add_argument("--trials", type=int, default=1, help="runs per swap")
    p.add_argument("--error-class", action="append", choices=[c for c in ERROR_CLASSES if c != "infra"],
                   metavar="CLASS", help="only failing runs of this error class (repeat): "
                   + ", ".join(c for c in ERROR_CLASSES if c != "infra"))  # fmt: skip
    p.add_argument("--control", action="store_true",
                   help="also re-run each component as is, upstream held: the chance a failure goes away")  # fmt: skip
    p.add_argument("--plan", action="store_true", help="say what it would run, then stop")
    p.add_argument("--out", help="where to write blame.json (default: .fiden/blame.json)")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _wait_flags(p)
    p.set_defaults(fn=cmd_blame)
