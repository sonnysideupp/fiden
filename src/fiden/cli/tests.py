"""`fiden tests`: draft, spec, generate, list, corrections, stats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fiden.cli._common import _path, _private, _project, _settings, existing_file, make_llm
from fiden.tracing.store import TraceStore


def _failures(errors: list[tuple[str, BaseException]], verb: str) -> None:
    """Per-item failures; a spent budget is one line, not one per item it stopped."""
    from fiden.errors import Unavailable

    stopped = [x for x, e in errors if isinstance(e, Unavailable) and str(e).startswith("budget:")]
    for label, exc in [(x, e) for x, e in errors if x not in stopped][:10]:
        print(f"  could not {verb} {label}: {exc}")
    if stopped:
        reason = next(str(e) for _, e in errors if str(e).startswith("budget:"))
        print(f"stopped at the budget ({reason.removeprefix('budget: ')}): {len(stopped)} not done; "
              "run again to continue, finished ones are kept")  # fmt: skip


def _drafter(a, st):
    from fiden.groundtruth import GroundTruthSpec

    spec = a.llm or st.draft_llm
    llm = _private(make_llm(spec), a)
    if llm is None:
        raise SystemExit("tests draft needs --llm (or [draft] llm in fiden.toml)")
    gt = None
    if getattr(a, "project", None) or st.project:  # a project may say how to draft and verify
        gt = _project(a).groundtruth
    gt = gt if isinstance(gt, GroundTruthSpec) else GroundTruthSpec()
    from fiden import behavior

    brief = behavior.with_brief(a.brief or st.draft_brief or None, behavior.text(settings=st))
    d = gt.drafter(llm, name=spec, brief=brief, redact_keys=st.redact)
    if st.draft_blind and d.hide is None:
        raise SystemExit("[draft] blind = true needs a `hide` rule in the project's GroundTruthSpec")
    return d


def cmd_tests_draft(a) -> int:
    from fiden.groundtruth import ExpectationStore, draft_many

    st = _settings(a)
    traces = TraceStore(_path(a.traces, st.traces, "traces file")).load()
    store = ExpectationStore(_path(a.tests, st.tests, "tests file"))
    errors: list = []
    made = draft_many(
        traces, _drafter(a, st), store, only_failed=a.failed, limit=a.n, workers=a.workers,
        on_error=lambda t, e: errors.append((t.case_id or t.trace_id, e)),
    )  # fmt: skip
    low = sum(1 for e in made if e.confidence is not None and e.confidence < 0.85)
    print(f"drafted {len(made)} expected outcomes into {store.path} ({low} low-confidence: look carefully)")
    _failures(errors, "draft")
    print("review them: fiden review")
    return 0 if made or not errors else 1


def _architecture(a, st):
    from fiden.groundtruth import GroundTruthSpec

    gt = _project(a).groundtruth if (getattr(a, "project", None) or st.project) else None
    if not isinstance(gt, GroundTruthSpec) or gt.architecture is None:
        raise SystemExit("this needs a project whose GroundTruthSpec sets `architecture`")
    spec = a.llm or st.draft_llm
    llm = _private(make_llm(spec), a)
    if llm is None:
        raise SystemExit("this needs --llm (or [draft] llm in fiden.toml)")
    return gt, llm, spec


def cmd_tests_spec(a) -> int:
    """Expected outcomes for known intents (one per line in a file), derived from the architecture."""
    from concurrent.futures import ThreadPoolExecutor

    from fiden.groundtruth import ExpectationStore
    from fiden.groundtruth.spec import SpecDrafter

    st = _settings(a)
    gt, llm, spec = _architecture(a, st)
    store = ExpectationStore(_path(a.tests, st.tests, "tests file"))
    intents = [x.strip() for x in Path(a.intents).read_text().splitlines() if x.strip()]
    drafter = SpecDrafter(llm, gt.architecture, name=spec)

    def one(intent):
        try:
            return store.add(drafter.solve(intent).expectation), None
        except Exception as exc:  # noqa: BLE001 - reported per intent
            return None, (intent[:60], exc)

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        done = list(pool.map(one, intents))
    made = [e for e, _ in done if e]
    bad = sum(1 for e in made if not (e.verify or {}).get("ok"))
    print(f"derived {len(made)} expected outcomes into {store.path} ({bad} failed on a copy of the system)")
    _failures([err for _, err in done if err], "derive")
    print("review them: fiden review")
    return 0 if made else 1


def _tests_to_power(a) -> int:
    """`fiden tests generate --to-power`: held-out cases aimed at what the base fails, into a new
    test-set version, as many as the power plan needs."""
    from fiden.actions import generate_for_power

    st = _settings(a)
    spec = a.llm or st.draft_llm
    llm = _private(make_llm(spec), a)
    if llm is None:
        raise SystemExit("tests generate --to-power needs --llm (or [draft] llm in fiden.toml)")
    project = _project(a)
    try:
        plan, gen = generate_for_power(project, llm, gate_dir=a.gate, groups=a.groups, accept=a.accept,
                                       llm_name=spec, fix=a.fix, effect=a.effect,
                                       log=lambda s: print(s, file=sys.stderr))  # fmt: skip
    except ValueError as exc:
        raise SystemExit(f"fiden: {exc}") from None
    if plan is not None and plan.next_step():
        print(f"plan: {plan.next_step()['action']} for {plan.target:.0%} power")
    print(
        f"wrote {len(gen.kept)} new cases ({gen.asked} asked for, {len(gen.dropped)} dropped) into {gen.version.root}"
    )
    for what, why in gen.dropped[:5]:
        print(f"  dropped {what[:80]}: {why}")
    print(gen.version.summary())
    if not a.accept:
        print(f"review them: fiden review --tests {gen.version.tests_file}")
    nxt = (
        f"fiden gate --continue {a.gate}"
        if a.gate
        else f"fiden gate --candidate C --test-set {gen.version.id}"
    )
    print(f"then: {nxt}")
    return 0 if gen.kept else 1


def cmd_tests_generate(a) -> int:
    """New scenarios from the system's data, each solved twice independently."""
    if getattr(a, "to_power", False):
        return _tests_to_power(a)
    from fiden.groundtruth import ExpectationStore
    from fiden.groundtruth.spec import ScenarioGenerator, generate_many, targets_from_clusters

    st = _settings(a)
    gt, llm, spec = _architecture(a, st)
    store = ExpectationStore(_path(a.tests, st.tests, "tests file"))
    errors: list[tuple[str, BaseException]] = []
    targets = None
    if a.aim:
        from fiden.cluster import cluster_failures, failure_rates

        traces = TraceStore(_path(a.traces, st.traces, "traces file")).load()
        floor = a.min_fail_rate if a.min_fail_rate is not None else (0.5 if failure_rates(traces) else None)
        clusters = cluster_failures(traces, llm, min_fail_rate=floor)
        if not clusters:
            raise SystemExit("--aim found no failing traces to aim at")
        targets = targets_from_clusters(clusters, redact_keys=st.redact)
        print(
            f"aiming at {len(targets)} failure types: " + "; ".join(f"{c.label} ({c.size})" for c in clusters)
        )
    gen = ScenarioGenerator(
        llm,
        gt.architecture,
        categories=gt.categories,
        complications=gt.complications,
        targets=targets,
        name=spec,
    )
    scs = generate_many(
        gen, a.n, store, seed=a.seed, workers=a.workers, on_error=lambda s, e: errors.append((f"seed {s}", e))
    )
    written = [sc for sc in scs if sc.expectation is not None]
    errors += [(f"({sc.category})", ValueError(sc.detail)) for sc in scs if sc.expectation is None]
    agreed = sum(sc.agreed for sc in written)
    print(f"generated {len(written)} of {a.n} scenarios into {store.path}: {agreed} agreed by an independent "
          f"solver, {len(written) - agreed} flagged")  # fmt: skip
    _failures(errors, "generate")
    if written:
        print("review them: fiden review")
    return 0 if written else 1


def cmd_tests_list(a) -> int:
    from fiden.groundtruth import ExpectationStore

    st = _settings(a)
    store = ExpectationStore(_path(a.tests, st.tests, "tests file"))
    rows = sorted(store.load().values(), key=lambda e: (e.status, e.id))
    for e in rows:
        if a.status and e.status != a.status:
            continue
        conf = f"{e.confidence:.0%}" if e.confidence is not None else "  - "
        req = json.dumps(e.inputs, default=str)
        print(f"{e.id}  {e.status:9}  {conf:>4}  {req[:90]}")
    return 0


def cmd_tests_corrections(a) -> int:
    """Reviewer decisions as drafter training pairs (JSONL), and acceptance rates per draft source."""
    from fiden.groundtruth import ExpectationStore, accuracy_by_source, corrections

    st = _settings(a)
    store = ExpectationStore(_path(a.tests, st.tests, "tests file"))
    rows = corrections(store)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
        print(f"wrote {len(rows)} reviewed drafts to {a.out}")
    for src, r in sorted(accuracy_by_source(store).items()):
        conf = (
            f"; {r['confident_as_is_rate']:.0%} of {r['confident']} confident ones" if r["confident"] else ""
        )
        print(
            f"{src:9} {r['reviewed']:4} reviewed: {r['as_is_rate']:.0%} accepted as is, {r['edited']} edited, {r['rejected']} rejected{conf}"
        )
    if not rows:
        print("no reviewed drafts yet: confirm or reject some in `fiden review`")
    return 0


def cmd_tests_stats(a) -> int:
    from fiden.groundtruth import ExpectationStore, review_stats

    st = _settings(a)
    s = review_stats(ExpectationStore(_path(a.tests, st.tests, "tests file")))
    print(
        f"{s['confirmed']} confirmed, {s['draft']} waiting, {s['rejected']} rejected"
        + (f"; {s['edited']} confirmed after edits ({s['edit_rate']:.0%})" if s["confirmed"] else "")
        + (
            f"; median review {s['median_review_s']:.0f}s, {s['total_review_min']:.1f} min in all"
            if s["median_review_s"] is not None
            else ""
        )
    )
    return 0


def register(sub) -> None:
    tests = sub.add_parser(
        "tests", help="ground truth: draft from traces or derive from the architecture, review stats"
    )
    tsub = tests.add_subparsers(dest="tests_cmd", required=True)
    p = tsub.add_parser("draft", help="draft an expected outcome for each new request in the traces")
    p.add_argument("--project", help="a Project whose `groundtruth` dict gives brief / extra_keys / verify")
    p.add_argument("--traces", help="traces file (default: traces in fiden.toml)")
    p.add_argument(
        "--tests", help="ground-truth tests file (default: tests in fiden.toml): drafts are added to it"
    )
    p.add_argument(
        "--llm",
        help="the drafting model, e.g. anthropic:claude-sonnet-5-5 (default: draft_llm in fiden.toml)",
    )
    p.add_argument("--brief", help="one paragraph on what the agent does and what a good outcome is")
    p.add_argument("--failed", action="store_true", help="only traces that failed or crashed")
    p.add_argument("-n", type=int, help="draft at most this many")
    p.add_argument("--workers", type=int, default=4, help="drafts made at once")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.set_defaults(fn=cmd_tests_draft)
    p = tsub.add_parser("spec", help="expected outcomes for known intents, derived from the architecture")
    p.add_argument("intents", type=existing_file, help="a text file with one intent per line")
    p.add_argument("--project", help="a Project whose GroundTruthSpec sets `architecture`")
    p.add_argument(
        "--tests", help="ground-truth tests file (default: tests in fiden.toml): drafts are added to it"
    )
    p.add_argument(
        "--llm",
        help="the drafting model, e.g. anthropic:claude-sonnet-5-5 (default: draft_llm in fiden.toml)",
    )
    p.add_argument("--workers", type=int, default=4, help="drafts made at once")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.set_defaults(fn=cmd_tests_spec)
    p = tsub.add_parser("generate", help="new test scenarios from the system's data, each solved twice")
    p.add_argument("--to-power", action="store_true",
                   help="held-out cases aimed at what the base fails, as many as `fiden power --plan` needs, "
                        "into a new test-set version (reviewed before they count)")  # fmt: skip
    p.add_argument("--gate", metavar="DIR", help="with --to-power: plan and aim for continuing this gate")
    p.add_argument("--groups", type=int, help="with --to-power: this many cases, not the plan's number")
    p.add_argument("--accept", action="store_true", help="with --to-power: count them without review")
    p.add_argument("--effect", type=float, help="with --to-power: the change to plan for (points, 0..1)")
    p.add_argument("--fix", type=float, help="with --to-power: ... or the share of failing runs it fixes")
    p.add_argument("-n", type=int, default=10, help="scenarios to generate")
    p.add_argument("--seed", type=int, default=0, help="random seed for the scenarios")
    p.add_argument("--aim", action="store_true", help="aim scenarios at the failure types in the traces")
    p.add_argument(
        "--min-fail-rate",
        type=float,
        help="aim only at cases failing this share of runs (default 0.5 if re-run)",
    )
    p.add_argument("--traces", help="traces file, for --aim (default: traces in fiden.toml)")
    p.add_argument("--project", help="a Project whose GroundTruthSpec says how to generate and verify")
    p.add_argument(
        "--tests", help="ground-truth tests file (default: tests in fiden.toml): scenarios are added to it"
    )
    p.add_argument(
        "--llm",
        help="the drafting model, e.g. anthropic:claude-sonnet-5-5 (default: draft_llm in fiden.toml)",
    )
    p.add_argument("--workers", type=int, default=4, help="scenarios made at once")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--max-llm-usd", type=float, help="model spend for this command, in USD")
    p.set_defaults(fn=cmd_tests_generate)
    p = tsub.add_parser("list", help="every expectation with its status")
    p.add_argument("--tests", help="ground-truth tests file (default: tests in fiden.toml)")
    p.add_argument(
        "--status", choices=["draft", "confirmed", "rejected"], help="only expectations with this status"
    )
    p.set_defaults(fn=cmd_tests_list)
    p = tsub.add_parser(
        "corrections", help="reviewer decisions as drafter training data, and acceptance rates"
    )
    p.add_argument("--tests", help="ground-truth tests file (default: tests in fiden.toml)")
    p.add_argument("--out", help="write the pairs as JSONL here")
    p.set_defaults(fn=cmd_tests_corrections)
    p = tsub.add_parser("stats", help="how much ground truth exists and what it cost to review")
    p.add_argument("--tests", help="ground-truth tests file (default: tests in fiden.toml)")
    p.set_defaults(fn=cmd_tests_stats)
