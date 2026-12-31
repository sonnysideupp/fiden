"""The pytest plugin (fiden.pytest_plugin, loaded through its entry point) and fiden.testing: the
held-out gate as an assertion, per-case checks, options and the terminal summary. Every agent here
answers through a scripted LLM, so no model is called."""

import json
import re

import pytest

from fiden.project import load_project

# A scripted model that follows a casing rule when its instructions give one. The base config gives
# none, so it answers in lower case and fails every case; "Answer in uppercase." fixes every case.
PROJECT = """
import dataclasses
from pathlib import Path

import fiden as fd
from fiden.llm import ScriptedChat

HERE = Path(__file__).parent


def model(prompt):
    instructions, _, question = prompt.partition("\\n\\n")
    answer = question.split()[-1]
    return answer.upper() if "uppercase" in instructions else answer.lower()


def build(config):
    llm = ScriptedChat(model)

    @fd.tool
    def lookup(word):
        return {"word": word}

    def agent(question):
        lookup(question.split()[-1])
        return llm.complete([{"role": "user", "content": config["instructions"] + "\\n\\n" + question}])

    return agent


cases = [fd.Case(f"case-{i:02d}", {"question": f"w{i}a w{i}b w{i}c w{i}d Answer{i}"}, f"ANSWER{i}")
         for i in range(60)]


def exact(case, output, trace):
    ok = output == case.expected
    return fd.Score(float(ok), ok, None if ok else f"expected {case.expected!r}, got {output!r}")


def broken(case, output, trace):
    if int(case.id[-2:]) % 2:
        from fiden.errors import ScorerUnavailable

        raise ScorerUnavailable("the scorer's database is down")
    return exact(case, output, trace)


project = fd.Project("casing", build, {"instructions": "Answer briefly."}, cases, exact,
                     space=fd.SearchSpace([fd.Param("instructions", text=True)]),
                     workdir=str(HERE / ".fiden"), code_version="v1")
solved = dataclasses.replace(project, name="solved", base_config={"instructions": "Answer in uppercase."})
unscorable = dataclasses.replace(project, name="unscorable", scorer=broken)
"""

FIX = {"instructions": "Answer in uppercase."}


def _plugin_registered() -> bool:
    from importlib.metadata import entry_points

    return any(ep.value.startswith("fiden") for ep in entry_points(group="pytest11"))


def _run(pytester, *args):
    """Run the inner pytest with fiden's plugin, whether or not this environment's install
    registered its entry point (a stale editable install would not have)."""
    extra = () if _plugin_registered() else ("-p", "fiden.pytest_plugin")
    # the inner run has no pyproject.toml: the loop scope ours sets, or pytest-asyncio warns about it
    return pytester.runpytest(*extra, "-o", "asyncio_default_fixture_loop_scope=function", *args)


@pytest.fixture
def proj(pytester):
    pytester.makepyfile(fiden_project=PROJECT)
    return load_project(str(pytester.path / "fiden_project.py") + ":project")


def test_assert_gate_accepts_a_proven_fix_and_the_summary_prints_the_verdict_and_ci(pytester, proj):
    pytester.makepyfile(
        test_gate=f"""
import pytest

@pytest.mark.fiden_gate(project="fiden_project.py:project", design="paired-v1")
def test_fix(fiden_gate):
    report = fiden_gate({FIX!r})
    # paired-v1: the base runs, and the candidate's until the verdict was certain (exact early stopping)
    assert report.accepted and report.runs <= 2 * {len(proj.splits().test)}
    assert report.early.stopped and report.early.decision == "accept"
"""
    )
    r = _run(pytester)
    r.assert_outcomes(passed=1)
    out = r.stdout.str()
    n = len({c.group for c in proj.splits().test})
    assert re.search(r"=+ fiden gate =+\ntest_gate.py::test_fix\n  ACCEPTED: test 0\.0% -> 100\.0%, Δ \+1\.000, "
                     r"95% CI \[\+1\.000, \+1\.000\] over (\d+) case groups; \1 better, 0 worse "
                     rf"\(stopped early after \1 of {n} groups\)\n", out)  # fmt: skip
    assert "tests untouched: not checked by this gate (fingerprint " in out


def test_a_change_that_is_not_shown_better_fails_with_the_gates_reasons(pytester, proj):
    pytester.makepyfile(
        test_gate="""
import pytest

@pytest.mark.fiden_gate(project="fiden_project.py:project")
def test_nothing_changed(fiden_gate):
    fiden_gate({})
"""
    )
    r = _run(pytester)
    r.assert_outcomes(failed=1)
    out = r.stdout.str()
    assert "GateFailed: fiden gate on casing: INCONCLUSIVE: test 0.0% -> 0.0%, Δ +0.000" in out
    assert "  - test improvement: Δ +0.000 over 11 groups, one-sided 95% bounds [+0.000, +0.000]" in out
    assert "  - next: don't ship it as it is: it shows no gain on these test cases" in out
    assert "(not shown better or worse: what would settle it is above)" in out
    assert re.search(r"fiden gate =+\ntest_gate.py::test_nothing_changed\n  INCONCLUSIVE: ", out)


def test_insufficient_evidence_fails_unless_allowed_and_the_candidate_is_not_run(pytester, proj):
    pytester.makepyfile(
        test_gate="""
import pytest

# paired-v1 runs the base first (paired-v2 interleaves the arms: it decides before running only from
# stored base runs)
@pytest.mark.fiden_gate(project="fiden_project.py:solved", design="paired-v1")
def test_strict(fiden_gate):
    fiden_gate({"instructions": "Answer in uppercase!"})

@pytest.mark.fiden_gate(project="fiden_project.py:solved", allow_insufficient=True, design="paired-v1")
def test_allowed(fiden_gate):
    report = fiden_gate({"instructions": "Answer in uppercase!"})
    assert report.verdict == "INSUFFICIENT_EVIDENCE" and report.candidate_run is None
    assert report.runs == 0  # the base config's test runs are cached from test_strict; the candidate never ran
"""
    )
    r = _run(pytester)
    r.assert_outcomes(passed=1, failed=1)
    out = r.stdout.str()
    assert re.search(r"fiden gate on solved: INSUFFICIENT_EVIDENCE: the gate needs at least \d+ of \d+ test "
                     r"groups to improve.*; the candidate was not run\n", out)  # fmt: skip
    assert "  - on this test split no change could be accepted" in out
    assert "allow_insufficient=True lets it pass" in out


def test_max_runs_stops_a_gate_before_it_runs_anything_and_that_is_inconclusive(pytester, proj):
    pytester.makepyfile(
        test_gate=f"""
import pytest

@pytest.mark.fiden_gate(project="fiden_project.py:project")
def test_strict(fiden_gate):
    fiden_gate({FIX!r})

@pytest.mark.fiden_gate(project="fiden_project.py:project", allow_inconclusive=True)
def test_allowed(fiden_gate):
    report = fiden_gate({FIX!r})
    assert report.verdict == "INCONCLUSIVE" and report.stopped == "budget" and report.runs == 0
"""
    )
    r = _run(pytester, "--fiden-max-runs", "5")
    r.assert_outcomes(passed=1, failed=1)
    need = 2 * len(proj.splits().test)
    assert (
        f"INCONCLUSIVE: the gate needs {need} agent runs and max_runs is 5; nothing was run" in r.stdout.str()
    )
    _run(pytester, "-k", "strict", f"--fiden-max-runs={need}").assert_outcomes(passed=1)
    # cached results are free: once the gate has run, no cap stops it
    _run(pytester, "-k", "strict", "--fiden-max-runs=0").assert_outcomes(passed=1)


def test_test_cases_a_scorer_outage_kept_out_make_the_gate_inconclusive(pytester, proj):
    pytester.makepyfile(
        test_gate=f"""
import fiden as fd

def test_unscored():
    fd.assert_gate("fiden_project.py:unscorable", {FIX!r})
"""
    )
    r = _run(pytester)
    r.assert_outcomes(failed=1)
    out = r.stdout.str()
    assert "fiden gate on unscorable: INCONCLUSIVE" in out
    assert "- infra noise: cases kept out by a typed infra error" in out and "scorer_unavailable" in out
    assert "test_gate.py::test_unscored\n  INCONCLUSIVE: " in out  # filed under the test that ran it


def test_a_candidate_file_from_optimize_brings_its_fingerprint_and_a_changed_test_set_is_rejected(
    pytester, proj
):
    (pytester.path / "opt").mkdir()
    (pytester.path / "opt" / "config.json").write_text(json.dumps(FIX))
    (pytester.path / "opt" / "run.json").write_text(json.dumps({"fingerprint": "0123456789abcdef"}))
    pytester.makepyfile(
        test_gate="""
import fiden as fd

def test_tampered():
    fd.assert_gate("fiden_project.py:project", "opt/config.json")
"""
    )
    r = _run(pytester)
    r.assert_outcomes(failed=1)
    out = r.stdout.str()
    assert "GateFailed: fiden gate on casing: REJECTED: the tests changed; no test case was run" in out
    assert "  - the test cases, scorer or a guard suite differ" in out
    assert re.search(r"- tests untouched: fingerprint \w+ != 0123456789abcdef", out)


def test_fiden_case_runs_one_test_per_case_of_the_split_with_the_scorers_reason(pytester, proj):
    pytester.makepyfile(
        test_cases=f"""
import pytest
from fiden.testing import assert_case

@pytest.mark.fiden_case(project="fiden_project.py:project")
def test_base(fiden_case):
    assert_case(fiden_case)

@pytest.mark.fiden_case(project="fiden_project.py:project", split="val", config={FIX!r})
def test_fixed(fiden_case):
    assert fiden_case.passed and fiden_case.output == fiden_case.case.expected
    assert [s.name for s in fiden_case.trace.spans if s.kind == "tool"] == ["build.<locals>.lookup"]
"""
    )
    train, val = proj.splits().train, proj.splits().val
    r = _run(pytester, "-v")
    r.assert_outcomes(failed=len(train), passed=len(val))
    out = r.stdout.str()
    first = train[0]
    assert f"test_cases.py::test_base[{first.id}] FAILED" in out
    i = int(first.id[-2:])
    assert (
        f"CaseFailed: case {first.id} failed exact (score 0.00): expected 'ANSWER{i}', got 'answer{i}'" in out
    )
    assert re.search(rf"=+ fiden cases =+\n{len(val)} of {len(train) + len(val)} case checks passed: each is one "
                     r"output against one scorer, not a verdict on a change \(assert_gate is that\)", out)  # fmt: skip
    assert f"fiden_case = CaseRun({first.id}: failed exact, score 0.00, 1 trial(s))" in out
    assert "fiden gate" not in out


def test_fiden_case_with_a_deepeval_metric(pytester, proj, monkeypatch):
    from deepeval_fake import install

    install(monkeypatch)
    pytester.makepyfile(
        test_cases="""
import pytest
from deepeval_fake import ContainsMetric
from fiden.integrations.deepeval import metric_scorer
from fiden.testing import assert_case

@pytest.mark.fiden_case(project="fiden_project.py:project", split="test", scorer=metric_scorer(ContainsMetric()))
def test_contains(fiden_case):
    assert_case(fiden_case)
"""
    )
    r = _run(pytester)
    test = proj.splits().test
    r.assert_outcomes(failed=len(test))
    assert f"failed Contains (score 0.00): {test[0].inputs['question']}: missing 'ANSWER" in r.stdout.str()
    assert (pytester.path / ".fiden" / "verdicts.sqlite").exists()  # its verdicts cache with the project's


def test_the_project_comes_from_the_mark_the_option_the_ini_or_fiden_toml(pytester, proj):
    pytester.makepyfile(
        test_project="""
def test_which(fiden_project, request):
    assert fiden_project.name == request.config.getoption("expect")
"""
    )
    pytester.makeconftest("""
def pytest_addoption(parser):
    parser.addoption("--expect")
""")
    pytester.makefile(".toml", fiden='project = "fiden_project.py:unscorable"\n')
    _run(pytester, "--expect=unscorable").assert_outcomes(passed=1)
    pytester.makeini("[pytest]\nfiden_project = fiden_project.py:solved\n")
    _run(pytester, "--expect=solved").assert_outcomes(passed=1)
    _run(pytester, "--expect=casing", "--fiden-project=fiden_project.py:project").assert_outcomes(passed=1)


def test_gate_tests_are_marked_so_they_can_be_deselected_and_the_plugin_is_inert_otherwise(pytester, proj):
    if not _plugin_registered():
        pytest.skip("checks registration through the pytest11 entry point, which this install lacks")
    pytester.makepyfile(
        test_mixed=f"""
def test_gate(fiden_gate):
    fiden_gate({FIX!r})

def test_plain(request):
    assert request.config.pluginmanager.has_plugin("fiden")  # registered by its pytest11 entry point
"""
    )
    r = _run(pytester, "-m", "not fiden_gate", "--fiden-project=fiden_project.py:project")
    r.assert_outcomes(passed=1, deselected=1)
    assert "fiden gate" not in r.stdout.str() and "fiden cases" not in r.stdout.str()


def test_the_options_reach_assert_gate(pytester):
    pytester.makepyfile(
        test_options="""
from fiden import testing

def test_session():
    s = testing.session()
    assert (s.max_runs, s.wait) == (3, False)
    assert testing._usage_wait(s) is None

def test_tighter_cap_wins():
    assert testing._tighter(10, 3, None) == 3 and testing._tighter(None, None) is None
"""
    )
    _run(pytester, "--fiden-max-runs", "3", "--fiden-no-wait").assert_outcomes(passed=2)
    pytester.makepyfile(
        test_options="""
from fiden import testing

def test_defaults():
    s = testing.session()
    assert (s.max_runs, s.wait) == (None, True) and testing._usage_wait(s) is not None
"""
    )
    _run(pytester).assert_outcomes(passed=1)


def test_the_fiden_case_mark_needs_its_fixture(pytester, proj):
    pytester.makepyfile(
        test_bad="""
import pytest

@pytest.mark.fiden_case(project="fiden_project.py:project")
def test_case():
    pass
"""
    )
    r = _run(pytester)
    assert (
        r.ret != 0
        and "@pytest.mark.fiden_case needs a `fiden_case` argument" in r.stdout.str() + r.stderr.str()
    )
