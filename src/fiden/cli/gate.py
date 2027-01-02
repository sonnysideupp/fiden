"""`fiden gate`, `fiden compare`, `fiden fingerprint` and `fiden power`."""

from __future__ import annotations

import json
from pathlib import Path

from fiden.cli._common import (
    _component_flags,
    _component_project,
    _design,
    _design_flag,
    _early_stop,
    _project,
    _settings,
    _speed_flags,
    _timing_lines,
    _usage_wait,
    _wait_flags,
    existing_dir,
    existing_file,
    read_json,
)
from fiden.evals.gate import project_fingerprint


def _write_gate(a, payload: dict, comment: str | None = None, comp=None) -> None:
    """gate.json, report.md and report.html with --out (the HTML holds case inputs and outputs: a
    local file only), and the pull-request comment with --comment."""
    if a.out:
        from fiden.provenance import output_dir

        out = output_dir(a.out)
        (out / "gate.json").write_text(json.dumps(payload, indent=2, default=str))
        if comp is not None:
            from fiden.compare import html, markdown

            (out / "report.md").write_text(markdown.report(comp, scrub=_scrub(a)))
            (out / "report.html").write_text(html.render(comp))
    if getattr(a, "comment", None) and comment is not None:
        Path(a.comment).write_text(comment)


def _scrub(a):
    """The [privacy] filter from fiden.toml (every kind, when there is none)."""
    from fiden.sinks.base import Scrub

    try:
        return Scrub.from_settings(_settings(a))
    except (ValueError, OSError):
        from fiden.redact import DEFAULT_KINDS

        return Scrub(DEFAULT_KINDS)


def cmd_gate(a) -> int:
    from fiden.actions import fingerprint_beside, run_gate
    from fiden.evals.gate import GatePolicy
    from fiden.sinks.cli import gate_sink, gate_writeback

    if _sealed(a):
        return _gate_sealed(a)
    if getattr(a, "continue_dir", None):
        return _gate_continue(a)
    if a.base or a.head:
        return _gate_change(a)
    if a.copy_ignored:
        raise SystemExit(
            "fiden gate: --copy-ignored is for --base/--head, whose sides are fresh git worktrees"
        )
    if not a.candidate:
        raise SystemExit("fiden gate: pass --candidate CONFIG (a config change), or --base REF [--head REF] "
                         "(any change between two commits)")  # fmt: skip
    extra = _design(a)  # a usage error, before the project loads
    project, _ = _component_project(a, _project(a))
    if a.trials:
        project.trials = a.trials
    # a candidate file may hold only the changes: the rest is the base config
    candidate = read_json(a.candidate, "--candidate")
    expected = a.expect_fingerprint
    if expected is None:  # a candidate from `fiden optimize --out`: its own record
        expected = fingerprint_beside(a.candidate)
    policy = GatePolicy.from_settings(_settings(a))
    sink = gate_sink(a, _settings(a))  # --push: missing keys fail before anything runs
    vc = _val_check(a, project, candidate)  # before anything runs: a refusal spends no look
    if getattr(a, "test_set", None):  # a test-set version (fiden tests generate --to-power)
        from fiden.evals.testsets import test_cases

        try:
            extra.update(test=test_cases(project, a.test_set), test_version=a.test_set)
        except ValueError as exc:
            raise SystemExit(f"fiden: {exc}") from None
    try:
        run = run_gate(project, candidate, expected_fingerprint=expected, run_anyway=a.run_anyway, policy=policy,
                       max_runs=a.max_runs, usage_wait=_usage_wait(a), progress=not a.quiet,
                       early_stop=_early_stop(a), trust_unverified_model=a.trust_unverified_model,
                       **extra)  # fmt: skip
    except ValueError as exc:  # the candidate changes something the search space doesn't declare
        raise SystemExit(f"fiden: {a.candidate}: {exc}") from None
    run.val_check = vc.to_dict()
    code = _report_gate(a, project.name, project.base_config, run, policy, expected)
    gate_writeback(
        a, project.name, run, sink
    )  # --out: gate_run.json; --push: the run and verdict, written back
    _print_next(a, run)
    return code


def _val_check(a, project, candidate: dict, looks: str = "", sealed: bool = False):
    """The val check (`fiden.evals.valcheck`) of a config candidate, before its gate spends a look:
    refused (exit 64, nothing run) unless it passes, does not apply, or --skip-val-check is given."""
    from fiden.actions import full_config
    from fiden.evals import valcheck

    if getattr(a, "component", None):
        vc = valcheck.not_applicable("a component gate (--component); fiden eval scores the whole agent")
    else:
        try:
            config = full_config(project, candidate)
        except ValueError as exc:  # the candidate changes something the search space doesn't declare
            raise SystemExit(f"fiden: {a.candidate}: {exc}") from None
        try:
            vc = valcheck.require(
                project, config, skip=a.skip_val_check, candidate=a.candidate, looks=looks, sealed=sealed
            )
        except valcheck.ValCheckRefused as exc:
            raise SystemExit(str(exc)) from None
    if not vc.ok:
        print(f"WARN  {vc.line()}")
    elif not a.quiet:
        print(f"NOTE  {vc.line()}")
    return vc


def _sealed(a) -> bool:
    """Whether this project's held-out cases are sealed (fiden.sealed): a fiden.toml that names a store,
    or a root the registry says is sealed (whatever fiden.toml now says)."""
    from fiden.sealed.store import SealedError, for_settings

    try:
        return for_settings(_settings(a)) is not None
    except SealedError:  # sealed, and something is off: the sealed gate says what, as its verdict
        return True


# flags a sealed gate does not take: each would read or change what it keeps from the caller
_NOT_SEALED = {"continue_dir": "--continue", "test_set": "--test-set", "component": "--component",
               "design": "--design", "run_anyway": "--run-anyway", "push": "--push"}  # fmt: skip


def _gate_sealed(a) -> int:
    """A sealed project's gate: in the sealed gate's own process, which answers with a verdict and a
    coarse reason only (fiden.sealed.gate). gate.json (--out) and the comment say as much and no more;
    the full report is for a person at a terminal: `fiden seal report RUN`."""
    from fiden.sealed.gate import request

    used = [flag for dest, flag in _NOT_SEALED.items() if getattr(a, dest, None)]
    if used:
        raise SystemExit(f"fiden gate: {', '.join(used)}: not with a sealed test set (fiden seal status); the sealed "
                         "gate keeps its design, its cases and its evidence to itself")  # fmt: skip
    if a.head and not a.base:
        raise SystemExit("fiden gate: --head needs --base, the commit the change is judged against")
    if not a.base and not a.candidate:
        raise SystemExit("fiden gate: pass --candidate CONFIG (a config change), or --base REF [--head REF] "
                         "(any change between two commits)")  # fmt: skip
    st = _settings(a)
    candidate = read_json(a.candidate, "--candidate") if a.candidate else None
    vc = _sealed_val_check(a, st, candidate)
    if a.expect_fingerprint and not a.quiet:
        print("NOTE  --expect-fingerprint: the sealed gate holds the run to what a person approved instead")
    if not a.quiet:
        print(
            "sealed gate: judging in its own process (the held-out cases never reach this one) ...",
            flush=True,
        )
    verdict = request(st, mode="change" if a.base else "config", project=a.project, candidate=candidate,
                      base=a.base, head=a.head, max_runs=a.max_runs, trials=a.trials,
                      early_stop=_early_stop(a), max_wait=getattr(a, "max_wait", None),
                      no_wait=bool(getattr(a, "no_wait", False)), concurrency=getattr(a, "concurrency", None),
                      copy_ignored=a.copy_ignored, trust_unverified_model=a.trust_unverified_model)  # fmt: skip
    print(verdict.line())
    if verdict.run_id and not a.quiet:
        print(f"report: fiden seal report {verdict.run_id} (a person, in a terminal)")
    if a.out:
        from fiden.provenance import output_dir

        out = output_dir(a.out)
        (out / "gate.json").write_text(json.dumps({**verdict.to_dict(), "accepted": verdict.verdict == "ACCEPTED",
                                                   "candidate": candidate, "base": a.base, "head": a.head,
                                                   "val_check": vc.to_dict()}, indent=2, default=str))  # fmt: skip
    if getattr(a, "comment", None):
        from fiden.compare.markdown import ICON, MARKER

        Path(a.comment).write_text(f"{MARKER}\n### {ICON.get(verdict.verdict, '')} fiden gate: {verdict.verdict.lower()}\n\n"
                                   f"{verdict.reason.replace('_', ' ')}: {verdict.message}\n\n"
                                   "Judged on sealed held-out cases; the detail is kept from proposing agents.\n")  # fmt: skip
    return verdict.exit_code


def _sealed_val_check(a, st, candidate: dict | None):
    """The sealed gate's val check, in this (the caller's) process, whose project holds the
    validation split but no sealed case. A project that does not load as sealed (a tampered
    fiden.toml) is not checked here: the sealed gate answers for it, spending nothing."""
    from fiden.evals import valcheck
    from fiden.sealed.store import SealedError

    if a.base:
        return valcheck.not_applicable("a code change (--base/--head); fiden eval scores one checkout, "
                                       "so evaluate the head on val first")  # fmt: skip
    try:
        project = _project(a)
    except SealedError:
        return valcheck.not_applicable("the sealed store could not be read here; the sealed gate says why")
    return _val_check(a, project, candidate or {}, looks=valcheck.sealed_looks(st), sealed=True)


def _print_next(a, run, gate_dir: str | None = None) -> None:
    """The last line of a gate without a verdict: the single cheapest next step and its cost."""
    step = getattr(run, "next_step", None)
    if run.verdict not in ("INSUFFICIENT_EVIDENCE", "INCONCLUSIVE") or not step:
        return
    where = gate_dir or getattr(a, "out", None)
    line = step["line"].replace("{gate}", where or "DIR")
    if not where and "{gate}" in step["line"]:
        line += " (re-run this gate with --out DIR to keep what continuing needs)"
    print(f"NEXT  {line}")


def _gate_continue(a) -> int:
    """`fiden gate --continue DIR`: the same gate, on added evidence (fiden.evals.continuation)."""
    from fiden.actions import continue_gate
    from fiden.evals.gate import GatePolicy

    if a.candidate or a.base or a.head:
        raise SystemExit(
            "fiden gate --continue DIR takes the candidate from DIR/gate.json: drop --candidate/--base"
        )
    project, _ = _component_project(a, _project(a))
    policy = GatePolicy.from_settings(_settings(a))
    gate_dir = Path(a.continue_dir)
    try:
        run = continue_gate(project, gate_dir, version=a.test_set, trials=a.trials, target_effect=a.effect,
                            policy=policy, max_runs=a.max_runs, usage_wait=_usage_wait(a),
                            progress=not a.quiet,
                            trust_unverified_model=a.trust_unverified_model)  # fmt: skip
    except ValueError as exc:
        raise SystemExit(f"fiden: {exc}") from None
    k = len(list(gate_dir.glob("gate.look*.json"))) + 1
    old = gate_dir / "gate.json"
    (gate_dir / f"gate.look{k}.json").write_text(old.read_text())  # the earlier look, kept
    looks = run.evidence.get("looks", {})
    print(f"LOOK  look {len(looks.get('looks', []))} of gate {looks.get('gate')}: alpha {looks.get('alpha', 0):.3g} "
          f"in all, {looks.get('fixed_alpha', 0):.3g} spent by the first look, the e-process needs "
          f"{looks.get('threshold') or float('inf'):.1f}")  # fmt: skip
    a.out = str(gate_dir)
    code = _report_gate(a, project.name, project.base_config, run, policy, run.fingerprint)
    _print_next(a, run, str(gate_dir))
    return code


def _gate_change(a) -> int:
    """`fiden gate --base REF [--head REF]`: the change between two checkouts (fiden.certify)."""
    from fiden.certify import ChangeError, certify, change_lines
    from fiden.evals.gate import GatePolicy
    from fiden.sinks.cli import gate_sink, gate_writeback

    # with --base/--head the candidate is the head's own config, or --candidate run on the head's code
    candidate = read_json(a.candidate, "--candidate") if a.candidate else None
    if getattr(a, "component", None):
        raise SystemExit("fiden gate: --component does not take --base/--head yet")
    if not a.base:
        raise SystemExit("fiden gate: --head needs --base, the commit the change is judged against")
    st = _settings(a)
    spec = a.project or st.project
    if not spec:
        raise SystemExit("no project: pass PROJECT (module:attr) or set `project` in fiden.toml")
    from_settings = st.path is not None and a.project is None
    policy = GatePolicy.from_settings(st)
    sink = gate_sink(a, st)  # --push: missing keys fail before anything runs
    try:
        run = certify(a.base, a.head or "HEAD", spec, start=st.root if from_settings else None,
                      workdir=st.workdir if from_settings else None, expected_fingerprint=a.expect_fingerprint,
                      run_anyway=a.run_anyway, policy=policy, trials=a.trials, max_runs=a.max_runs,
                      usage_wait=_usage_wait(a), progress=not a.quiet, early_stop=_early_stop(a),
                      concurrency=a.concurrency or int((st.concurrency or {}).get("runs") or 0) or None,
                      limits=st.concurrency, copy_ignored=a.copy_ignored or (), candidate=candidate,
                      **_design(a))  # fmt: skip
    except (ChangeError, ValueError) as exc:
        raise SystemExit(f"fiden: {exc}") from None
    from fiden.evals import valcheck

    run.val_check = valcheck.not_applicable(
        "a code change (--base/--head); fiden eval scores one checkout"
    ).to_dict()
    for line in change_lines(run.diff):
        print(line)
    # the base side is the reference: its fingerprint is the one the head is checked against
    code = _report_gate(a, run.diff["project"], None, run, policy, run.fingerprint)
    gate_writeback(a, run.diff["project"], run, sink)
    return code


def _print_models(comp) -> None:
    """MODEL and LOCAL lines: the local models in the change, before the verdict decides anything."""
    for m in comp.models:
        print(f"MODEL {m.summary}")
        for where, line in m.usage.items():
            print(f"LOCAL {where}: {line}")


def _report_gate(a, name: str, base_config: dict | None, run, policy, expected) -> int:
    """Print a gate's verdict and write gate.json, report.md, report.html and the pull-request
    comment. `base_config` is None for a code change: its reports show the change (run.diff)."""
    from fiden.compare import from_run
    from fiden.compare.text import render, wants_color

    comp = from_run(run, name, component=getattr(a, "component", None))
    comment = _gate_comment(a, comp)
    from fiden.train.report import unseen_note

    if note := unseen_note(run.models):
        print(f"NOTE  {note}")
    result = run.result
    if result is None:  # decided before (all) runs: changed tests, a budget too small, no power
        if run.stopped == "training data":
            _print_models(comp)
            for c in run.checks:
                print(f"FAIL  {c.name}: {c.detail}")
            print(f"REJECTED: {run.headline}")
        elif run.stopped == "fingerprint":
            for c in run.checks:
                print(f"FAIL  {c.name}: {c.detail}")
            if run.diff is not None:
                print(f"REJECTED: {run.note}; no test case was run")
            else:
                print("REJECTED: the test cases, scorer or a guard suite differ from the ones this candidate is "
                      "judged against; no test case was run (--run-anyway runs them)")  # fmt: skip
        elif run.stopped == "power":
            print(f"INSUFFICIENT_EVIDENCE: {run.power.summary()}")
            print(f"The candidate was not run ({run.not_run} runs saved): on this test split no change could be "
                  "accepted, so a verdict would say nothing about it. Add test cases the base config fails "
                  "(--run-anyway runs it regardless).")  # fmt: skip
        else:
            print(f"{run.verdict}: {run.note or run.headline}")
        _write_gate(a, run.report(), comment, comp)
        return run.exit_code
    # --quiet: the verdict, its summary card, the checks that did not pass and the warnings; no
    # progress, case table, DESIGN, STOP or TIME lines (gate.json and --out keep all of it)
    quiet = bool(getattr(a, "quiet", False))
    for c in result.checks:
        if not quiet or c.label != "PASS":
            print(f"{c.label:<5} {c.name}: {c.detail}")
    if expected is None:
        print(
            f"NOTE  tests untouched: not checked (fingerprint {run.fingerprint}); pass --expect-fingerprint from the base branch"
        )
    print()
    if quiet:
        from fiden.compare.text import summary, terminal_width

        print("\n".join(summary(comp, wants_color(), terminal_width(None))))
    else:
        hint = f"fiden compare {a.out}" if a.out else "--out DIR keeps every case: fiden compare DIR"
        print(render(comp, sort=a.sort, only=a.only, limit=a.limit, color=wants_color(), more_hint=hint))
    for w in run.warnings:
        print(f"WARN  {w}")
    from fiden.evals.design import design_lines

    for line in [] if quiet else design_lines(getattr(run, "design", None) or {}):
        print(f"DESIGN {line}")
    if run.early is not None and not quiet:
        print(
            f"STOP  {run.early.summary()} (order seed {run.early.seed}, {run.early.batch} groups per stage)"
        )
    for line in [] if quiet else _timing_lines(run.timing):
        print(f"TIME  {line}")
    if result.fidelity:  # made in a sandbox: the verdict is scoped to how well it mirrors production
        from fiden.sandbox.fidelity import line as fidelity_line

        print(f"FIDELITY {fidelity_line(result.fidelity)}")
    print(f"{result.verdict}: {result.reason}" if result.reason else result.verdict)
    if a.out:
        print(f"report: {Path(a.out) / 'report.html'} (local: it holds each case's input and outputs)")
    _write_gate(a, run.report(), comment, comp)
    return run.exit_code  # 1 rejected, 2 inconclusive (no verdict, re-run), 3 insufficient evidence


def cmd_power(a) -> int:
    """Could a gate on this project accept anything? Reads earlier results only; runs nothing."""
    from fiden.actions import plan_power, power_check

    design = _design(a)["design"]  # a usage error, before the project loads
    if getattr(a, "plan", False) or getattr(a, "gate", None):
        try:
            plan = plan_power(_project(a), gate_dir=a.gate, fix=a.fix, effect=a.effect, design=design)
        except ValueError as exc:
            raise SystemExit(f"fiden: {exc}") from None
        if a.json:
            print(json.dumps(plan.to_dict(), indent=2, default=str))
        else:
            for line in plan.summary():
                print(line)
        return 0 if plan.cheapest is not None or plan.power_now >= plan.target else 3
    check = power_check(_project(a), design=design)
    for line in check.splits:
        print(line)
    print(check.summary())
    if check.note:
        print(f"  note: {check.note}")
    for g in check.guards:  # what each guard can absorb before it leaves a gate INCONCLUSIVE
        print(f"  {'warning: ' if g.tight else ''}{g.line()}")
    return {"no": 3, "unlikely": 3}.get(check.can_decide, 0)


def _gate_comment(a, comp) -> str | None:
    """The pull-request comment (with --comment): regressions first, the rest folded, every outside
    text through the [privacy] filter."""
    if not getattr(a, "comment", None):
        return None
    from fiden.compare.markdown import comment

    return comment(comp, scrub=_scrub(a))


def cmd_compare(a) -> int:
    """A saved gate, baseline vs candidate case by case: `fiden gate --out DIR`, then this."""
    from fiden.compare import html, load, markdown
    from fiden.compare.text import render, wants_color

    try:
        comp = load(a.dir)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"fiden compare: {exc}") from None
    print(render(comp, sort=a.sort, only=a.only, limit=a.limit, color=wants_color() and not a.no_color,
                 more_hint="--limit N shows more"), end="")  # fmt: skip
    if a.html:
        Path(a.html).write_text(html.render(comp))
        print(f"report: {a.html} (local: it holds each case's input and outputs)")
    if a.md:
        Path(a.md).write_text(markdown.report(comp, scrub=_scrub(a), sort=a.sort))
        print(f"markdown: {a.md}")
    return 0


def _compare_flags(p, limit: int | None) -> None:
    from fiden.compare import ONLY, SORTS

    p.add_argument("--sort", choices=SORTS, default="regressions",
                   help="case order: regressions first (default), largest score change, or case id")  # fmt: skip
    p.add_argument("--only", choices=list(ONLY), help="only the cases of this class")
    p.add_argument("--limit", type=int, default=limit, metavar="N",
                   help=f"case rows to print (default {'all' if limit is None else limit})")  # fmt: skip


def cmd_fingerprint(a) -> int:
    print(project_fingerprint(_project(a)))
    return 0


def register(sub) -> None:
    p = sub.add_parser(
        "gate",
        help="accept or reject a candidate config or a code change (exit 1 rejected, 2 inconclusive, 3 insufficient evidence)",
    )
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument("--candidate", type=existing_file,
                   help="a config change: config.json (only the changed keys, or all of them); with --base/--head, "
                        "the config the head's code runs (default: the head's own)")  # fmt: skip
    p.add_argument("--base", metavar="REF",
                   help="certify any change: the commit (or a checkout's directory) it is judged against")  # fmt: skip
    p.add_argument("--head", metavar="REF",
                   help="with --base: the change, as a commit or a checkout's directory (default HEAD)")  # fmt: skip
    p.add_argument("--copy-ignored", metavar="PATH", action="append",
                   help="with --base: a git-ignored file or directory both sides need (.env, a local database), "
                        "copied from this checkout into each worktree; repeat for more")  # fmt: skip
    p.add_argument("--max-runs", type=int,
                   help="agent runs the gate may make (cached ones are free); more needed: INCONCLUSIVE, nothing run")  # fmt: skip
    p.add_argument(
        "--out",
        help="directory for gate.json, report.md and report.html (report.html holds case inputs and outputs)",
    )
    p.add_argument("--comment", help="also write the verdict as a pull-request comment (markdown) here")
    p.add_argument(
        "--expect-fingerprint",
        metavar="FP",
        help="`fiden fingerprint` on the base branch: fail if the tests, scorer or guards changed "
        "(default: the fingerprint in run.json next to the candidate, if any)",
    )
    p.add_argument("--trials", type=int, help="runs per test case (default: the project's trials)")
    _design_flag(p)
    p.add_argument("--run-anyway", action="store_true",
                   help="run every test case even when the verdict is decided before (changed tests, no power)")  # fmt: skip
    p.add_argument("--trust-unverified-model", action="store_true",
                   help="pass the training-data check for a local model whose training data can't be checked "
                        "(served at a URL, or an adapter registered by hand) as trusted, not verified; without "
                        "it such a gate is never ACCEPTED")  # fmt: skip
    p.add_argument("--skip-val-check", action="store_true",
                   help="gate a candidate config with no recorded validation result on this code, or a worse one "
                        "than the base config's (by default the gate refuses, spending no look: run `fiden eval "
                        "--split val --config CANDIDATE` first); recorded in gate.json")  # fmt: skip
    p.add_argument("--quiet", action="store_true",
                   help="no progress lines, and only the verdict, its summary and the checks that did not pass "
                        "(no case table, DESIGN or TIME lines; --out keeps everything)")  # fmt: skip
    p.add_argument("--continue", dest="continue_dir", metavar="DIR", type=existing_dir,
                   help="continue the INSUFFICIENT_EVIDENCE / INCONCLUSIVE gate in DIR on added evidence: its "
                        "looks share one alpha (an e-process; see docs/guides/to-a-verdict.md)")  # fmt: skip
    p.add_argument("--test-set", metavar="VERSION",
                   help="judge on a test-set version from `fiden tests generate --to-power`")  # fmt: skip
    p.add_argument("--effect", type=float,
                   help="with --continue: the effect (0..1 points) the evidence was planned for; a CI below it "
                        "rejects for futility")  # fmt: skip
    p.add_argument("--llm", help="the component judge's model, with --component (or --judge)")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    _component_flags(p, optimize=False)
    _wait_flags(p)
    _speed_flags(p, gate=True)
    from fiden.sinks.cli import add_gate_flags

    add_gate_flags(p)
    _compare_flags(p, limit=15)
    p.set_defaults(fn=cmd_gate)

    p = sub.add_parser(
        "compare", help="a saved gate (fiden gate --out DIR), baseline vs candidate case by case"
    )
    p.add_argument(
        "dir", help="the gate's --out directory (gate.json, gate_run.json), or fiden optimize --out"
    )
    _compare_flags(p, limit=None)
    p.add_argument("--html", metavar="FILE", help="also write the self-contained HTML report here")
    p.add_argument("--md", metavar="FILE", help="also write the markdown report here")
    p.add_argument("--no-color", action="store_true", help="no color, even on a terminal")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("fingerprint", help="print the fingerprint of the test cases, scorer and guards")
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.set_defaults(fn=cmd_fingerprint)

    p = sub.add_parser("power", help="could a gate on this project accept any change? (runs nothing)")
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument("--plan", action="store_true",
                   help="how many more groups or trials 80%% power needs, what each costs in runs, and the "
                        "minimum detectable effect now")  # fmt: skip
    p.add_argument("--gate", metavar="DIR", help="plan for continuing the gate in DIR (implies --plan)")
    p.add_argument("--effect", type=float, help="the change to plan for, in points of pass rate (0..1)")
    p.add_argument("--fix", type=float, help="... or as the share of failing runs it fixes (default 0.5)")
    _design_flag(p)
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.set_defaults(fn=cmd_power)
