"""The `fiden start`, `fiden doctor` and `fiden verify` commands (registered by `fiden.cli.onboard`)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def _say(quiet: bool):
    return (lambda m: None) if quiet else (lambda m: print(m, file=sys.stderr, flush=True))


def cmd_start(a) -> int:
    from fiden import cli
    from fiden.onboard import start
    from fiden.onboard.platforms import PlatformError

    st = cli._settings(a)
    now = time.time()
    view, view_name = None, None
    spec = a.judge_view or (st.judge or {}).get("view")
    if spec:
        from fiden.project import load_attr

        view, view_name = load_attr(str(spec), "view"), f"{spec}"
    elif a.project:
        from fiden.judge.audit import find_judge, judge_view
        from fiden.project import load_project

        judge = find_judge(load_project(a.project).scorer)
        if judge is None:
            raise SystemExit(
                f"fiden start: {a.project}'s scorer is no judge (fd.llm_judge or a DeepEval metric)"
            )
        view, view_name = judge_view(judge), f"{a.project}'s judge"
    opts = start.Options(
        platform=a.platform,
        traces=a.traces,
        demo=a.demo,
        since=cli._when(a.since, now),
        until=cli._when(a.until, now) if a.until else None,
        limit=a.limit,
        max_rows=a.max_rows,
        rate=a.rate,
        feedback=a.feedback,
        threshold=a.threshold,
        judge=cli._private(cli.make_llm(a.judge), a) if a.judge else None,
        judge_sample=a.judge_sample,
        view=view,
        view_name=view_name,
        lift=a.lift,
        workdir=Path(st.workdir),
    )
    try:
        report = start.run(opts, _say(a.quiet or a.json))
    except (start.StartError, PlatformError) as exc:
        from fiden.errors import is_network
        from fiden.exit_codes import INTERNAL, USAGE

        print(f"fiden start: {exc}", file=sys.stderr)
        return INTERNAL if is_network(exc) else USAGE  # never 2, which reads as INCONCLUSIVE
    path = start.write(report)
    if a.json:
        print(json.dumps(start.to_dict(report), indent=1, default=str))
    else:
        print(start.render(report))
        if not a.quiet:
            print(f"(the full report: {path})", file=sys.stderr)
    return 0


def cmd_doctor(a) -> int:
    from fiden.onboard.doctor import Doctor

    d = Doctor(settings_path=getattr(a, "settings", None), project=a.project, traces=a.traces).run()
    if a.json:
        print(json.dumps({"checks": [c.to_dict() for c in d.checks], "exit_code": d.code}, indent=1))
    else:
        print(d.render())
    return d.code


def cmd_verify(a) -> int:
    from fiden import cli
    from fiden.onboard.platforms import PlatformError, Window
    from fiden.onboard.verify import VerifyError, verify

    now = time.time()
    window = Window(cli._when(a.since, now), cli._when(a.until, now) if a.until else None, rate=a.rate,
                    progress=_say(a.quiet or a.json))  # fmt: skip
    if not 0.5 <= a.confidence < 1:
        raise SystemExit("fiden verify: --confidence must be in [0.5, 1)")
    if a.demo:
        demo = Path(__file__).with_name("demo")
        a.a, a.b = a.a or str(demo / "baseline.csv"), a.b or str(demo / "candidate.csv")
    if not (a.a and a.b):
        raise SystemExit(
            "fiden verify: name two experiments, A (the baseline) and B (the candidate); or --demo"
        )
    try:
        v = verify(
            a.a, a.b, window, metric=a.metric, by=a.pair, confidence=a.confidence, progress=window.progress
        )
    except (VerifyError, PlatformError) as exc:
        print(f"fiden verify: {exc}", file=sys.stderr)
        return 4
    print(json.dumps(v.to_dict(), indent=1, default=str) if a.json else v.render())
    return v.code


def add_parsers(sub) -> None:
    """Register start, doctor and verify on `fiden`'s subcommands."""
    from fiden.onboard import platforms as registry

    names = ", ".join(p.name for p in registry.platforms())
    p = sub.add_parser(
        "start",
        help="a first verdict on traces you already have: failure types, judge trust, power, replay coverage",
        description="Read a recent window of traces (from a platform the environment configures, a local "
        "file, or the bundled demo) and report failure types, judge trust, power and replay coverage. "
        "Needs no agent code. Nothing leaves this machine except calls to a --judge model you name, "
        "through the [privacy] filter.",
    )
    p.add_argument(
        "platform", nargs="?", help=f"where the traces are ({names}; default: the first configured)"
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--traces", metavar="FILE", help="a local traces file: any format `fiden import` reads")
    src.add_argument("--demo", action="store_true", help="the bundled demo traces (no keys, no network)")
    p.add_argument("--since", default="7d", help="traces started since: 7d, 36h or a date (default 7d)")
    p.add_argument("--until", help="and before: a duration ago or a date (default now)")
    p.add_argument("--limit", type=int, default=500, help="the newest N traces (default 500)")
    p.add_argument(
        "--max-rows",
        type=int,
        metavar="N",
        help="raw rows (spans, runs) to read at most (default 50 per trace)",
    )
    p.add_argument(
        "--rate", type=float, help="requests per minute (default: the platform's, as for fiden import)"
    )
    p.add_argument(
        "--feedback", metavar="NAME", help="score that gives pass/fail (default: the one most traces carry)"
    )
    p.add_argument(
        "--threshold", type=float, default=0.5, help="a --feedback score below this fails (default 0.5)"
    )
    p.add_argument("--judge", metavar="SPEC", help="grade unscored traces with this model (verdicts cached)")
    p.add_argument(
        "--judge-sample",
        type=int,
        default=50,
        metavar="N",
        help="unscored traces to grade at most (default 50)",
    )
    p.add_argument(
        "--judge-view", metavar="FILE.py:FN", help="trace -> the text your judge is given, to audit it"
    )
    p.add_argument(
        "--project", help="a Project whose judge's input to audit (fd.llm_judge or a DeepEval metric)"
    )
    p.add_argument(
        "--lift", type=float, default=0.05, help="the improvement to size a gate for (default 0.05 = 5 pts)"
    )
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.set_defaults(fn=cmd_start)

    p = sub.add_parser(
        "doctor",
        help="check the environment: providers, keys (presence only), project, replay coverage, ledger, cache",
        description="One PASS/WARN/FAIL line per check, each with a fix. Sends nothing and calls no model. "
        "Exit 1 when a check fails.",
    )
    p.add_argument("--project", help="the Project to load (default: fiden.toml's)")
    p.add_argument(
        "--traces", metavar="FILE", help="traces to check replay coverage on (default: fiden.toml's)"
    )
    p.add_argument("--json", action="store_true", help="print the checks as JSON")
    p.set_defaults(fn=cmd_doctor)

    syntax = "; ".join(x.experiment_syntax for x in registry.platforms() if x.experiment)
    p = sub.add_parser(
        "verify",
        help="recompute the significance of an A/B you already ran (two experiments, or two score files)",
        description="Pair two experiments case by case and recompute the delta with fiden's gate statistics: "
        "the default gate design's (paired-v2) one-sided permutation test, per-case regression checks, "
        "better/worse counts, the paired bootstrap CI, power and a verdict. "
        f"Each side is {syntax}, or a file of per-case scores (CSV, JSON, JSON Lines) or traces. "
        "Exit 0: shown to help; 1: shown to hurt; 2: not shown either way; 4: could not read.",
    )
    p.add_argument("a", metavar="A", nargs="?", help="the baseline experiment")
    p.add_argument("b", metavar="B", nargs="?", help="the candidate experiment")
    p.add_argument(
        "--demo", action="store_true", help="two bundled example experiments (no keys, no network)"
    )
    p.add_argument("--metric", help="the score to compare (default: every score both sides have)")
    p.add_argument("--pair", choices=["auto", "id", "input"], default="auto",
                   help="match cases by dataset item id or by input (default auto: id when both name items)")  # fmt: skip
    p.add_argument("--since", default="365d", help="look for experiments run since (default 365d)")
    p.add_argument("--until", help="and before (default now)")
    p.add_argument(
        "--confidence", type=float, default=0.95, help="confidence level (default 0.95, the gate's)"
    )
    p.add_argument("--rate", type=float, help="requests per minute (default: the platform's)")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    p.set_defaults(fn=cmd_verify)
