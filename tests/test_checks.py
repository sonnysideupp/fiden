import json
import re

import pytest

import proofloop as pl
from proofloop.checks import Check, CheckSet, checks_only, with_checks
from proofloop.checks.ci import accept_failures, run_ci, update_baseline
from proofloop.checks.synth import Example, synthesize_checks
from proofloop.evals.gate import fingerprint
from proofloop.llm import ScriptedChat


def test_checks_are_validated_data_not_code():
    Check("ok", "regex_absent", {"pattern": r"\bO\(n\)"})
    for bad in (
        dict(kind="exec", params={}),  # unknown primitive
        dict(kind="regex_absent", params={"pattern": "(a+)+$"}),  # catastrophic backtracking
        dict(kind="regex_absent", params={"pattern": "x" * 301}),
        dict(kind="regex_absent", params={"pattern": "("}),
        dict(kind="max_chars", params={"limit": "10"}),
        dict(kind="max_chars", params={}),
        dict(kind="max_chars", params={"limit": 3, "code": "import os"}),
    ):
        with pytest.raises((ValueError, re.error)):
            Check("bad", **bad)


def test_with_checks_skips_the_judge_on_a_failed_check(tmp_path):
    calls = []

    def judge(case, output, trace):
        calls.append(output)
        return True

    checks = CheckSet(
        [Check("no-md", "regex_absent", {"pattern": r"\*\*"}), Check("short", "max_chars", {"limit": 40})]
    )
    scorer = with_checks(judge, checks)
    case = pl.Case("c", {})
    bad = scorer(case, "**Great**, that works")
    assert not bad.passed and "no-md" in bad.labels["check_failures"] and calls == []
    assert scorer(case, "Okay, walk me through it.").passed and calls == ["Okay, walk me through it."]
    checks.save(tmp_path / "c.json")
    assert CheckSet.load(tmp_path / "c.json").version == checks.version
    # editing the checks changes the tamper fingerprint, like editing the scorer would
    before = fingerprint([case], scorer)
    checks.checks[1].params["limit"] = 50
    assert fingerprint([case], scorer) != before


def _examples():
    good = [
        "Okay, walk me through your approach.",
        "Take your time.",
        "What would you try first?",
        "Go ahead when you're ready.",
        "Talk me through the edge cases you see.",
    ]
    bad = [
        "Exactly right, use a hash map.",
        "Exactly, that's the optimal approach.",
        "That's exactly correct, nice.",
        "Exactly! Two pointers it is.",
        "You're exactly right there.",
    ]
    ex = [Example(pl.Case(f"g{i}", {}), t, True) for i, t in enumerate(good)]
    ex += [Example(pl.Case(f"b{i}", {}), t, False, "confirms the answer") for i, t in enumerate(bad)]
    return ex


def test_synthesis_keeps_only_checks_that_validate():
    proposals = [
        {
            "id": "no-exactly",
            "kind": "regex_absent",
            "params": {"pattern": r"\bexactly\b"},
            "description": "confirms",
        },
        {"id": "too-broad", "kind": "regex_absent", "params": {"pattern": r"\byou\b"}},  # fires on passes
        {
            "id": "one-case",
            "kind": "contains_none",
            "params": {"phrases": ["Two pointers it is"]},
        },  # memorizes
        {"id": "evil", "kind": "python", "params": {"code": "import os"}},
        {"id": "redos", "kind": "regex_absent", "params": {"pattern": "(x+)+y"}},
    ]
    out = synthesize_checks(ScriptedChat(lambda prompt: json.dumps(proposals)), _examples(), "an interviewer")
    assert [c.id for c in out.accepted] == ["no-exactly"]
    assert out.accepted[0].origin == "synthesized" and out.accepted[0].evidence["caught_holdout"] >= 1
    reasons = dict((r["id"], why) for r, why in out.rejected)
    assert (
        "judged-pass" in reasons["too-broad"]
        and "invalid" in reasons["evil"]
        and "invalid" in reasons["redos"]
    )
    assert "held-out" in reasons["one-case"] or "catches" in reasons["one-case"]
    again = synthesize_checks(
        ScriptedChat(lambda prompt: json.dumps([dict(proposals[0], id="dup")])),
        _examples(),
        "an interviewer",
        CheckSet(out.accepted),
    )
    assert not again.accepted and "existing" in again.rejected[0][1]


def _project(tmp_path, flaky_cases=()):
    runs: dict[int, int] = {}

    def build(cfg):
        def run(i):
            runs[i] = runs.get(i, 0) + 1
            if cfg["mode"] == "regress" and i == 3:
                return "**bold**"
            if i in flaky_cases and runs[i] == 1:  # a bad sample once, fine on re-runs
                return "**bold**"
            if i == 0:
                return "**always bold**"  # a known, accepted failure
            return f"plain answer {i}"

        return run

    cases = [pl.Case(f"c{i}", {"i": i}) for i in range(6)]
    return pl.Project(
        "ci", build, {"mode": "base"}, cases, checks_only(CheckSet()), code_version="t", workdir=str(tmp_path)
    )


def test_ci_ratchet_blocks_only_new_reproducible_failures(tmp_path):
    checks = CheckSet([Check("no-md", "regex_absent", {"pattern": r"\*\*"})])
    p = _project(tmp_path)
    first = run_ci(p, checks, p.cases)
    assert [(c, k) for c, k, _ in first.new] == [("no-md", "c0")] and not first.passed
    accept_failures(checks, first)  # adopt the check with today's failures as the baseline
    assert checks.checks[0].known_failures == ["c0"]
    assert run_ci(p, checks, p.cases).passed
    regress = run_ci(p, checks, p.cases, {"mode": "regress"})
    assert [(c, k) for c, k, _ in regress.new] == [("no-md", "c3")]


def test_ci_does_not_fail_on_a_failure_that_does_not_reproduce(tmp_path):
    checks = CheckSet([Check("no-md", "regex_absent", {"pattern": r"\*\*"}, known_failures=["c0"])])
    p = _project(tmp_path, flaky_cases=(1, 2, 4, 5))
    result = run_ci(p, checks, p.cases)
    assert result.passed and result.flaky  # reported, not blocking


def test_ci_ratchet_tightens_when_a_known_failure_is_fixed(tmp_path):
    checks = CheckSet([Check("no-md", "regex_absent", {"pattern": r"\*\*"}, known_failures=["c0", "c2"])])
    p = _project(tmp_path)
    result = run_ci(p, checks, p.cases)
    assert result.fixed == [("no-md", "c2")]
    update_baseline(checks, result)
    assert checks.checks[0].known_failures == ["c0"]


def test_a_hand_edited_check_is_revalidated():
    from proofloop.checks.synth import validate_check

    good = Check("no-exactly", "regex_absent", {"pattern": r"\bexactly\b"}, origin="synthesized")
    assert validate_check(good, _examples()) is None and good.evidence["passes"] == 5
    widened = Check("no-exactly", "regex_absent", {"pattern": r"\b(exactly|you)\b"}, origin="synthesized")
    assert "judged-pass" in validate_check(widened, _examples())
