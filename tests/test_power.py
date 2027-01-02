"""Power before spending: a gate that could not accept anything is reported up front, and its
verdict is INSUFFICIENT_EVIDENCE rather than REJECTED."""

import io
import json
import sqlite3

import fiden as fd
from fiden.errors import Unavailable
from fiden.evals import exact_match
from fiden.evals.cases import split
from fiden.evals.gate import GateLedger, GatePolicy, gate
from fiden.evals.power import best_case, estimate, needed_groups
from fiden.evals.runner import Progress, RunResult, evaluate
from fiden.evals.sanity import scorer_warnings
from fiden.evals.stats import paired_compare
from fiden.optimize import Optimizer, Param, SearchSpace, SweepProposer
from fiden.optimize.cache import ResultCache
from fiden.tracing.codec import plain
from fiden.tracing.span import Trace


def _run(scores: dict[str, float], config=None) -> RunResult:
    traces = [
        Trace(f"t-{cid}-{id(scores)}", "run", case_id=cid, outcome={"score": v, "passed": v >= 1.0})
        for cid, v in scores.items()
    ]
    return RunResult(config or {}, traces)


def _cases(n: int):
    return [fd.Case(f"c{i}", {"i": i}) for i in range(n)]


def test_the_number_of_groups_that_must_improve():
    p = GatePolicy()
    # the exact one-sided sign test sets the bar at the default policy: 5 better, none worse (p = 1/32)
    assert [needed_groups(n, p) for n in (5, 10, 37, 77)] == [5, 5, 5, 5]
    assert needed_groups(4, p) is None  # 4 of 4 better: p = 1/16 > 0.05, however large the gain
    assert needed_groups(0, p) is None
    for margin in (0.3, 0.5):  # with a margin the CI binds too: the closed form agrees with the bootstrap
        policy, n = GatePolicy(min_delta=margin), 12
        k = needed_groups(n, policy)
        assert k > 5
        for better, clears in ((k, True), (k - 2, False)):
            base = {f"c{i}": 0.0 if i < better else 1.0 for i in range(n)}
            cmp = paired_compare(base, dict.fromkeys(base, 1.0))
            assert (cmp.ci_low > margin) is clears
    assert needed_groups(3, GatePolicy(min_delta=1.0)) is None  # a margin no gain can clear
    assert needed_groups(10, GatePolicy(confidence=0.99)) == 7  # 2**-7 < 0.01 < 2**-6


def test_four_better_and_none_worse_is_not_enough():
    """The bootstrap CI alone clears 0 with 4 of 10 groups better and none worse; the exact one-sided
    sign test says p = 1/16, so the gate must not accept."""
    cases = _cases(10)
    base = {c.id: (0.0 if i < 6 else 1.0) for i, c in enumerate(cases)}
    cand = {**base, **{f"c{i}": 1.0 for i in range(4)}}
    result = gate(_run(base), _run(cand), cases)
    assert result.primary.ci_low > 0 and result.primary.wins == 4 and result.primary.losses == 0
    assert result.primary.p_better == 0.0625
    assert result.verdict == "INCONCLUSIVE" and result.finding == "inconclusive"  # not better, not worse
    improvement = next(c for c in result.checks if c.name == "test improvement")
    assert not improvement.passed and "4 better / 0 worse, one-sided sign-test p=0.0625" in improvement.detail
    five = {**base, **{f"c{i}": 1.0 for i in range(5)}}
    assert gate(_run(base), _run(five), cases).verdict == "ACCEPTED"  # p = 1/32


def test_preflight_and_gate_agree_on_every_small_split():
    """`needed_groups` (the preflight's "needs N of M"), `best_case` and the gate decide alike: for each
    n, a candidate fixing k of the base config's failing groups (none worse) is accepted exactly when
    k >= needed, and a perfect candidate is possible exactly when the base fails at least `needed`."""
    policy = GatePolicy()
    for n in [*range(1, 16), 37, 77]:
        need = needed_groups(n, policy)
        assert need == (5 if n >= 5 else None)
        for k in sorted({0, 4, 5, n} & set(range(n + 1))):
            cases = _cases(n)
            base = {c.id: (0.0 if i < k else 1.0) for i, c in enumerate(cases)}
            result = gate(_run(base), _run(dict.fromkeys(base, 1.0)), cases, policy)
            expect = need is not None and k >= need
            assert result.accepted is expect and result.power.possible is expect, (n, k)
            assert result.verdict == ("ACCEPTED" if expect else "INSUFFICIENT_EVIDENCE"), (n, k)
        if need is not None:  # the base fails every group: fixing `need` passes, one fewer does not
            base = {c.id: 0.0 for c in _cases(n)}
            for fixed, ok in ((need, True), (need - 1, False)):
                cand = {**base, **{f"c{i}": 1.0 for i in range(fixed)}}
                assert gate(_run(base), _run(cand), _cases(n), policy).accepted is ok, (n, fixed)


def test_eight_of_ten_passing_cannot_certify_even_a_perfect_fix():
    cases = _cases(10)
    base = {c.id: (0.0 if i < 2 else 1.0) for i, c in enumerate(cases)}
    power = best_case(base, {}, GatePolicy())
    assert power.possible is False and power.headroom == 2 and power.needed == 5
    assert "even a perfect change could not be accepted" in power.summary()

    perfect = dict.fromkeys(base, 1.0)
    result = gate(_run(base), _run(perfect), cases)
    assert not result.accepted and result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.insufficient and result.to_dict()["power"]["possible"] is False
    improvement = next(c for c in result.checks if c.name == "test improvement")
    assert "even a perfect change" in improvement.detail


def test_a_split_with_room_does_not_accept_what_does_not_help():
    cases = _cases(10)
    base = {c.id: (0.0 if i < 6 else 1.0) for i, c in enumerate(cases)}
    result = gate(_run(base), _run(base), cases)
    assert result.power.possible is True and result.verdict == "INCONCLUSIVE" and not result.harm
    assert result.undecided["next_step"] == "don't ship it as it is: it shows no gain on these test cases"
    better = dict.fromkeys(base, 1.0)
    assert gate(_run(base), _run(better), cases).verdict == "ACCEPTED"


def test_a_failing_guard_or_tampering_is_a_rejection_not_missing_evidence():
    cases = _cases(10)
    base = {c.id: (0.0 if i < 2 else 1.0) for i, c in enumerate(cases)}
    cand = dict.fromkeys(base, 1.0)
    tampered = gate(_run(base), _run(cand), cases, expected_fingerprint="a", actual_fingerprint="b")
    assert tampered.verdict == "REJECTED"
    g_cases = _cases(5)
    g_base = {c.id: 1.0 for c in g_cases}
    g_cand = {c.id: 0.0 for c in g_cases}
    guards = {"safety": (_run(g_base), _run(g_cand), g_cases)}
    assert gate(_run(base), _run(cand), cases, guards=guards).verdict == "REJECTED"


def test_gate_json_lists_each_case_with_its_traces_changed_first():
    cases = _cases(10)
    base = {c.id: (0.0 if i < 6 else 1.0) for i, c in enumerate(cases)}
    cand = {**base, "c0": 1.0, "c9": 0.0}
    rows = gate(_run(base), _run(cand), cases).to_dict()["cases"]
    assert [r["case"] for r in rows[:2]] == ["c0", "c9"]
    assert rows[0]["change"] == 1.0 and rows[1]["change"] == -1.0 and rows[0]["base_traces"]
    assert all(r["change"] == 0 for r in rows[2:])


def test_estimate_from_train_and_val_reads_no_test_outcome():
    seen = {f"t{i}": (0.0 if i < 3 else 1.0) for i in range(30)}  # base fails 10% of groups
    power = estimate(10, seen, {}, GatePolicy())
    assert power.unlikely and power.chance < 0.05 and power.possible is None
    assert "1.0 test groups are expected to fail" in power.summary()
    assert "test groups would be needed" in power.advice(50)
    seen = {f"t{i}": (0.0 if i < 15 else 1.0) for i in range(30)}
    assert not estimate(10, seen, {}, GatePolicy()).unlikely


def _project(tmp_path, fail_every=10, n=60, build=None):
    cases = [fd.Case(f"c{i}", {"i": i, "q": f"case {i} " + "w" * i}, expected=i) for i in range(n)]

    def default_build(cfg):
        return lambda i, q: i if (i % fail_every or cfg["mode"] == "fix") else -1

    return fd.Project(
        "power",
        build or default_build,
        {"mode": "base"},
        cases,
        exact_match,
        SearchSpace([Param("mode", ["base", "fix"])]),
        code_version="t",
        workdir=str(tmp_path),
    )


def test_optimize_stops_before_searching_when_the_gate_cannot_accept(tmp_path):
    p = _project(tmp_path, fail_every=10)  # 10% of cases fail: a 12-group test split has ~1
    opt = Optimizer(p, [SweepProposer()], verbose=False, preflight="stop")
    report = opt.run()
    assert report.stopped and "most likely can't accept" in report.stopped
    assert report.gate is None and len(report.history) == 1  # only the base config ran
    assert opt.evaluations == len(p.splits().train) + len(p.splits().val)
    assert report.power.unlikely

    warned = Optimizer(p, [SweepProposer()], verbose=False, preflight="warn").run()
    assert not warned.stopped and any("WARNING: the gate" in m for m in warned.messages)


def test_optimize_with_no_possible_runs_stops_instead_of_reporting_zero(tmp_path):
    def build(cfg):
        def run(i, q):
            raise Unavailable("Claude plan usage limit reached (resets 8:50am)")

        return run

    report = Optimizer(_project(tmp_path, build=build), [SweepProposer()], verbose=False).run()
    assert report.stopped and "resets 8:50am" in report.stopped
    assert not any("0.0%" in m for m in report.messages)
    from fiden.ship import render_report

    assert "Stopped without a verdict" in render_report(report)


def test_lopsided_and_tiny_splits_are_flagged_with_a_suggestion():
    cases = [fd.Case(f"c{i}", {"q": f"question number {i}"}) for i in range(40)]
    s = split(cases, (0.6, 0.2, 0.2), salt="fiden", text=None)
    warnings = s.warnings()
    assert (
        warnings
        and "val has 5 case groups" in warnings[0]
        and "Try fractions (0.50, 0.25, 0.25)" in warnings[0]
    )
    assert any(line.startswith("warning:") for line in s.summary())
    few = split(cases[:20], (0.6, 0.2, 0.2), text=None).warnings()
    assert few and "add cases" in few[0]
    many = [fd.Case(f"c{i}", {"q": f"q {i}"}) for i in range(200)]
    assert split(many, (0.6, 0.2, 0.2), text=None).warnings() == []
    small_test = split(many, (0.94, 0.03, 0.03), text=None).warnings()
    assert small_test and "Try fractions" in small_test[0]
    assert len(split(cases, text=None).listing()) == 40


def test_scorer_that_disagrees_with_itself_is_flagged():
    t = [
        Trace("a", "run", case_id="x", outcome={"score": 1.0, "passed": False}),
        Trace("b", "run", case_id="y", outcome={"score": 0.0, "passed": True}),
        Trace("c", "run", case_id="z", outcome={"score": 0.5, "passed": False}),
    ]
    w = scorer_warnings(t)
    assert len(w) == 2 and "scored 1.0 but failed" in w[0] and "x" in w[0]


def test_progress_lines_on_long_evaluations():
    out = io.StringIO()
    prog = Progress("train", 4, every=0.0, stream=out)
    cases = [fd.Case(f"c{i}", {"i": i}, expected=0) for i in range(4)]
    evaluate(lambda cfg: lambda i: i, {}, cases, exact_match, on_trace=prog.tick)
    lines = out.getvalue().splitlines()
    assert lines and lines[0].startswith("[fiden] train 1/4 runs, 0 failed")
    prog.done()
    assert "3 failed in" in out.getvalue().splitlines()[-1]


def test_progress_estimates_time_left_from_the_runs_in_flight(monkeypatch):
    """162 runs, 12 at a time, 60 s each: the first to finish (after one run's time) must not read as
    one run per minute, ~161 min left (the 2.7 h it showed on a real gate); 14 waves of 12 are left."""
    import fiden.evals.runner as runner_mod
    from fiden.tracing.span import Trace

    clock = [0.0]
    monkeypatch.setattr(runner_mod.time, "monotonic", lambda: clock[0])
    out = io.StringIO()
    prog = Progress("gate:base", 162, every=0.0, stream=out, workers=12)
    clock[0] = 60.0
    prog.tick(Trace("a", "run", start=0.0, end=60.0, outcome={"score": 1.0, "passed": True}))
    assert out.getvalue().splitlines()[-1].endswith("~14 min left"), out.getvalue()
    for i in range(23):  # the rest of two waves, done at 120 s: the pace from here on, 5 s a run
        clock[0] = 60.0 if i < 11 else 120.0
        prog.tick(Trace(f"b{i}", "run", start=0.0, end=60.0, outcome={"score": 1.0, "passed": True}))
    assert out.getvalue().splitlines()[-1].endswith("~12 min left"), out.getvalue()  # 138 runs at 5 s


def test_progress_lines_say_why_runs_were_left_unscored():
    from fiden.errors import Unavailable

    out = io.StringIO()
    prog = Progress("gate", 3, every=0.0, stream=out)
    cases = [fd.Case(f"c{i}", {"i": i}, expected=0) for i in range(3)]

    def agent(i):
        if i:
            raise Unavailable("budget: frozen server (redis 11) did not start")
        return 0

    evaluate(lambda cfg: agent, {}, cases, exact_match, on_trace=prog.tick)
    prog.done()
    last = out.getvalue().splitlines()[-1]
    assert "2 unscored (latest: " in last and "did not start" in last, last


PROJECT_PY = """
import fiden as fd

def build(cfg):
    return lambda q, i: "ok" if (i % 10 or cfg["good"]) else "wrong"

def exact(case, out, trace):
    return out == "ok"

def project():
    cases = [fd.Case(f"c{i}", {"q": f"question {i} of {i * 7}", "i": i}) for i in range(10)]
    space = fd.SearchSpace([fd.Param("good", [False, True])])
    return fd.Project("p", build, {"good": False}, cases, exact, space, fractions=(0.0, 0.0, 1.0))
"""


def test_cli_gate_decides_before_running_what_it_can(tmp_path, monkeypatch, capsys):
    from fiden import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "power_proj.py").write_text(PROJECT_PY)
    (tmp_path / "cand.json").write_text('{"good": true}')
    # paired-v1 runs the base first; paired-v2 interleaves the arms, so it can decide before running only
    # from stored base runs
    args = [
        "gate",
        "power_proj.py:project",
        "--candidate",
        "cand.json",
        "--out",
        "g",
        "--design",
        "paired-v1",
    ]

    # a fingerprint that does not match: rejected before a single run
    assert cli.main([*args, "--expect-fingerprint", "0" * 16]) == 1
    out = capsys.readouterr().out
    assert "FAIL  tests untouched" in out and "no test case was run" in out
    assert ResultCache(tmp_path / ".fiden").count() == 0

    # one failing case of ten: no candidate could be accepted, so it is not run
    assert cli.main(args) == 3
    out = capsys.readouterr().out
    assert "INSUFFICIENT_EVIDENCE" in out and "The candidate was not run" in out
    assert json.loads((tmp_path / "g" / "gate.json").read_text())["verdict"] == "INSUFFICIENT_EVIDENCE"
    stored = sqlite3.connect(tmp_path / ".fiden" / "cache" / "runs.sqlite").execute("SELECT trace FROM runs")
    configs = {json.dumps(plain(json.loads(t)["meta"]["config"])) for (t,) in stored}
    assert configs == {'{"good": false}'}  # the base runs only

    assert cli.main([*args, "--run-anyway"]) == 3
    out = capsys.readouterr().out
    assert "INSUFFICIENT_EVIDENCE" in out and "latency / run" in out
    row = next(line for line in out.splitlines() if line.strip().startswith("c0 "))
    assert "0/1" in row and "1/1" in row and "▲ +100.0 pts" in row and "Improvement" in row


def _known_project(tmp_path, base=None, failing_test=1):
    """Every train/val case fails under the base config (so the estimate expects plenty of room), but
    only `failing_test` test cases do: only the base config's real test results show there is none."""
    fail: set[str] = set()
    cases = [fd.Case(f"c{i}", {"i": i, "q": f"case {i} " + "w" * i}, expected=i) for i in range(60)]

    def build(cfg):
        return lambda i, q: -1 if (f"c{i}" in fail and cfg["mode"] != "fix") else i

    p = fd.Project("known", build, base or {"mode": "base"}, cases, exact_match,
                   SearchSpace([Param("mode", ["base", "fix", "other"])]), code_version="t",
                   workdir=str(tmp_path))  # fmt: skip
    train, val, test = p.splits()
    fail.update(c.id for c in train + val)
    fail.update(c.id for c in test[:failing_test])
    return p


def test_optimize_reads_the_base_results_of_an_earlier_gate_on_the_same_test_set(tmp_path):
    p = _known_project(tmp_path)
    first = Optimizer(p, [SweepProposer()], verbose=False, preflight="stop").run()
    assert not first.stopped and first.gate.verdict == "INSUFFICIENT_EVIDENCE"  # the estimate let it search
    saved = GateLedger(tmp_path).base_results()
    assert len(saved) == 1 and set(next(iter(saved.values()))["scores"]) == set(first.test_ids)

    opt = Optimizer(p, [SweepProposer()], verbose=False, preflight="stop")
    report = opt.run()
    today = __import__("time").strftime("%Y-%m-%d")
    assert report.stopped.startswith("stopped before searching: the gate can't accept any change")
    assert f"based on the earlier gate run on {today}: the base config fails 1 of " in report.stopped
    assert "--anyway" in report.stopped and report.power.possible is False
    assert opt.evaluations == 0 and report.history == [] and report.gate is None  # not even the base ran
    from fiden.ship import render_report

    assert "Stopped without a verdict" in render_report(report)

    anyway = Optimizer(p, [SweepProposer()], verbose=False, preflight="warn").run()
    assert not anyway.stopped and any("WARNING: the gate can't accept" in m for m in anyway.messages)


def test_earlier_gate_results_apply_only_to_the_same_base_config_and_test_set(tmp_path):
    p = _known_project(tmp_path)
    Optimizer(p, [SweepProposer()], verbose=False).run()  # gates, saving the base config's test results
    other_base = _known_project(tmp_path, base={"mode": "other"})
    report = Optimizer(other_base, [SweepProposer()], verbose=False, preflight="stop").run()
    assert not report.stopped  # those results were the old base config's: estimated instead

    roomy = _known_project(tmp_path / "roomy", failing_test=12)
    Optimizer(roomy, [SweepProposer()], verbose=False).run()
    again = Optimizer(roomy, [SweepProposer()], verbose=False, preflight="stop").run()
    assert not again.stopped and again.gate.verdict == "ACCEPTED"
    assert any(m.startswith("power, from the gate run on ") for m in again.messages)


KNOWN_PY = """
import fiden as fd

FAIL = set()

def build(cfg):
    return lambda i: -1 if (f"c{i}" in FAIL and cfg["mode"] != "fix") else i

def exact(case, out, trace):
    return out == case.expected

def project():
    cases = [fd.Case(f"c{i}", {"i": i}, expected=i) for i in range(60)]
    p = fd.Project("known", build, {"mode": "base"}, cases, exact,
                   fd.SearchSpace([fd.Param("mode", ["base", "fix"])]), code_version="t")
    train, val, test = p.splits()
    FAIL.update(c.id for c in train + val)
    FAIL.add(test[0].id)
    return p
"""


def test_cli_optimize_stops_on_an_earlier_gate_of_the_same_test_set(tmp_path, monkeypatch, capsys):
    from fiden import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "known_proj.py").write_text(KNOWN_PY)
    (tmp_path / "cand.json").write_text('{"mode": "fix"}')
    # a gate whose only point is its base results (unchecked on validation: --skip-val-check)
    assert (
        cli.main(["gate", "known_proj.py:project", "--candidate", "cand.json", "--quiet", "--skip-val-check"])
        == 3
    )
    capsys.readouterr()
    assert GateLedger(tmp_path / ".fiden").base_results()

    assert cli.main(["optimize", "known_proj.py:project", "--quiet", "--out", "o"]) == 4
    out = capsys.readouterr().out
    assert (
        "stopped before searching: the gate can't accept any change (based on the earlier gate run on" in out
    )
    assert "test groups" in out and "(CLI: --anyway)" in out
    assert "Stopped without a verdict" in (tmp_path / "o" / "report.md").read_text()
    assert cli.main(["optimize", "known_proj.py:project", "--quiet", "--out", "o", "--anyway"]) == 0


def test_fiden_power_says_whether_a_gate_could_decide_from_earlier_runs_only(
    tmp_path, monkeypatch, capsys, example
):
    from example_support import importer

    from fiden.cli import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(
        "import dataclasses\n"
        + importer(example, "ex")
        + "project = dataclasses.replace(ex, base_config=dict(ex.base_config), guards=[])\n"
    )
    (tmp_path / "fiden.toml").write_text('project = "app.py:project"\n')
    assert main(["power"]) == 0
    assert "can the gate decide? unknown (split sizes)" in capsys.readouterr().out
    assert not (tmp_path / ".fiden" / "cache").exists()  # nothing ran
    (tmp_path / "c.json").write_text(json.dumps({"few_shot_k": 4}))
    assert main(["eval", "--split", "val", "--config", "c.json", "--quiet"]) == 0  # the val check first
    assert main(["gate", "--candidate", "c.json", "--quiet"]) == 0
    capsys.readouterr()
    assert main(["power"]) == 0
    assert "can the gate decide? yes (earlier gate)" in capsys.readouterr().out


def test_with_no_base_runs_the_summary_gives_the_noise_free_number_as_a_floor():
    """fiden 0.1 headlined the noise-free number ("the smallest gain it can certify is about +24
    points ... noise makes it larger"): on the calibration study's flaky agents the real one was about
    twice that. With nothing to read flakiness from, it is now called what it is: a floor."""
    from fiden.evals.power import Power, detectable_lift

    p = Power(groups=27, needed=5, fail_share=0.32, chance=0.96)
    lift = detectable_lift(27)
    assert 0.2 < lift < 0.3 and p.detectable == lift  # NFL's test split: only a ~+24-point change shows
    line = p.summary()
    assert f"the noise-free floor: a gain under +{lift * 100:.0f} points is not detected" in line
    assert "can certify" not in line and "twice" in line
    assert "floor" not in Power(groups=3, needed=None).summary()  # no number would do: said already


def _cached_test_project(tmp_path, cached: str = "all"):
    """The base config fails 1 in 10 train/val cases but every other test case: the train/val rate
    predicts far fewer test failures than its cached runs on the test split show."""
    fail: set[str] = set()
    cases = [fd.Case(f"c{i}", {"i": i, "q": f"case {i} " + "w" * i}, expected=i) for i in range(80)]

    def build(cfg):
        return lambda i, q: -1 if (f"c{i}" in fail and cfg["mode"] != "fix") else i

    p = fd.Project("cachedtest", build, {"mode": "base"}, cases, exact_match,
                   SearchSpace([Param("mode", ["base", "fix"])]), code_version="t",
                   workdir=str(tmp_path))  # fmt: skip
    train, val, test = p.splits()
    fail.update(c.id for c in (train + val)[::10])
    fail.update(c.id for c in test[::2])
    runtime = Optimizer(p, [], verbose=False)
    runtime.run_suite(p.primary, p.base_config, test if cached == "all" else test[: len(test) // 2])
    runtime.cache.close()
    return p, test


def test_the_power_line_reads_cached_base_runs_on_the_test_split(tmp_path):
    # τ-bench: 18% of test groups predicted to fail from train/val, 35.7% observed in cached test runs
    p, test = _cached_test_project(tmp_path)
    opt = Optimizer(p, [], verbose=False, preflight="warn")
    report = opt.run()
    line = next(m for m in report.messages if "test groups to improve" in m)
    failing = len(test[::2])
    assert f"the base config fails {failing} of them (its cached runs on the test split)" in line, line
    assert "train/val" not in line

    p, test = _cached_test_project(tmp_path / "half", cached="half")
    report = Optimizer(p, [], verbose=False, preflight="warn").run()
    line = next(m for m in report.messages if "test groups to improve" in m)
    assert f"of the {len(test) // 2} test groups it has cached runs on" in line, line


def test_pinned_splits_get_no_fractions_suggestion():
    cases = [fd.Case(f"c{i}", {"q": f"question number {i}"}, meta={"split": "train" if i < 30 else
                     ("val" if i < 35 else "test")}) for i in range(40)]  # fmt: skip
    s = split(cases, (0.6, 0.2, 0.2), salt="fiden", text=None)
    (warning,) = s.warnings()
    assert "val has 5 case groups" in warning and "fractions" not in warning.lower()
    assert "The cases pin their splits" in warning
    from fiden.evals.power import Power

    power = Power(groups=5, needed=5, fail_share=0.1, chance=0.0)
    assert "fractions" in power.advice(400) and "fractions" not in power.advice(400, pinned=True)
    assert "the cases pin their splits" in power.advice(400, pinned=True)


# -- three answers: better, worse (or not safe), can't tell ------------------------------------------------
def test_a_change_shown_worse_is_rejected_and_says_why():
    cases = _cases(20)
    base = dict.fromkeys((c.id for c in cases), 1.0)
    cand = {**base, **{f"c{i}": 0.0 for i in range(8)}}  # 8 worse, none better: p = 1/256
    r = gate(_run(base), _run(cand), cases)
    assert r.verdict == "REJECTED" and r.finding == "worse" and r.undecided is None
    assert r.harm and "CI upper bound" in r.harm[0] and r.to_dict()["harm"] == r.harm
    assert "inconclusive" not in r.to_dict()


def test_a_wide_interval_is_inconclusive_with_what_would_settle_it():
    """The AppWorld challenge gate's shape: a few groups each way, a CI wide across 0. REJECTED there
    said more than the evidence did."""
    cases = _cases(30)
    base = {c.id: (0.0 if i < 15 else 1.0) for i, c in enumerate(cases)}
    cand = {**base, **{f"c{i}": 1.0 for i in range(4)}, "c20": 0.0, "c21": 0.0}  # 4 better, 2 worse
    r = gate(_run(base), _run(cand), cases, effect=0.10)
    d = r.to_dict()
    assert r.verdict == "INCONCLUSIVE" and d["finding"] == "inconclusive" and not r.harm
    assert [c.name for c in r.checks if not c.passed] == ["test improvement"]  # p = 0.34: not shown better
    inc = d["inconclusive"]
    assert inc["kind"] == "evidence" and 0 < inc["smallest_gain"] < 1
    observed, effect = inc["groups_needed"]["observed"], inc["groups_needed"]["effect"]
    assert observed["to_show"] == "better" and observed["groups"] > 30
    assert effect["gain"] == 0.10 and effect["groups"] > 30
    assert inc["next_step"].startswith("add test cases") and d["reason"] == inc["why"]
    # the plan `fiden power --plan` makes, not the noise-free floor fiden 0.1 quoted
    assert "a gate on these 30 test groups detects a gain of about" in inc["why"]


def test_integrity_and_guards_still_reject_and_unscored_runs_stay_no_verdict():
    cases = _cases(10)
    base = {c.id: (0.0 if i < 6 else 1.0) for i, c in enumerate(cases)}
    tampered = gate(_run(base), _run(base), cases, expected_fingerprint="a", actual_fingerprint="b")
    assert tampered.verdict == "REJECTED" and tampered.finding == "worse"
    unscored = gate(_run(base), _run({k: v for k, v in base.items() if k != "c0"}), cases)
    assert unscored.verdict == "INCONCLUSIVE" and unscored.to_dict()["inconclusive"]["kind"] == "runs"


def test_the_reports_say_can_t_tell_and_what_would_settle_it():
    from fiden.compare import markdown, text
    from fiden.compare.model import build

    cases = _cases(30)
    base = {c.id: (0.0 if i < 15 else 1.0) for i, c in enumerate(cases)}
    cand = {**base, **{f"c{i}": 1.0 for i in range(4)}, "c20": 0.0, "c21": 0.0}
    comp = build({**gate(_run(base), _run(cand), cases).to_dict(), "summary": "s"}, project="p")
    md = markdown.report(comp)
    assert "⚠️ **INCONCLUSIVE (can't tell)**: not shown better, and not shown worse" in md
    assert "> **What would settle it:**" in md and ">  - next: add test cases" in md
    lines = text.summary(comp, width=200)
    assert lines[0].startswith("! INCONCLUSIVE (can't tell)") and any("to settle" in x for x in lines)


def test_many_groups_worse_is_not_harm_and_more_groups_would_settle_it():
    cases = _cases(30)
    base = {c.id: (0.0 if i < 15 else 1.0) for i, c in enumerate(cases)}
    cand = {**base, **{f"c{i}": 1.0 for i in range(6)}, **{f"c{i}": 0.0 for i in range(20, 24)}}
    r = gate(_run(base), _run(cand), cases)  # 6 better, 4 worse: not shown better, not shown worse
    assert "few regressions" not in {c.name for c in r.checks}
    assert r.verdict == "INCONCLUSIVE" and not r.harm
    # 13% of groups worse is no bar of its own: a test set this mix grows to would settle the gain
    k = r.undecided["groups_needed"]["observed"]["groups"]
    assert k is not None and k > 30 and "add test cases" in r.undecided["next_step"]


def test_error_counts_compare_only_the_cases_both_sides_ran():
    """An early-stopped gate ran the base on all 20 cases and the candidate on 10: its error table
    compared 20 base failures with 10 ("quality 20 → 10") as if the change had halved them."""
    from fiden.compare.markdown import report
    from fiden.compare.model import build

    cases = _cases(20)
    base = dict.fromkeys((c.id for c in cases), 0.0)
    cand = {f"c{i}": 0.0 for i in range(10)}
    r = gate(_run(base), _run(cand), cases)
    errors = r.to_dict()["errors"]
    assert errors["base"]["classes"] == errors["candidate"]["classes"] == {"quality": 10}
    assert errors["base"]["cases"] == 10
    comp = build({**r.to_dict(), "summary": "s"}, project="p")
    assert comp.error_rows[0][:3] == ("quality", 10, 10)
    assert "in runs per side, on the 10 cases both sides ran" in report(comp)
