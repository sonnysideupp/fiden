import pytest

import fiden as fd
from fiden.evals import (
    Case,
    GatePolicy,
    RunResult,
    evaluate,
    expand,
    fingerprint,
    gate,
    near_duplicates,
    paired_compare,
    paraphrase,
    sign_test,
    split,
    substitute,
    wilson,
)
from fiden.evals.cases import cases_from_traces, load_cases, save_cases
from fiden.llm import ScriptedChat
from fiden.tracing.span import Trace


def test_sign_test_matches_exact_binomial():
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 5) == 1.0
    assert sign_test(10, 0) == pytest.approx(2 / 1024)
    assert sign_test(8, 2) == pytest.approx(2 * (1 + 10 + 45) / 1024)


def test_paired_compare_detects_improvement_and_groups_variants():
    base = {f"c{i}": 0.0 for i in range(30)}
    cand = {f"c{i}": 1.0 if i < 20 else 0.0 for i in range(30)}
    r = paired_compare(base, cand)
    assert r.n == 30 and r.wins == 20 and r.losses == 0
    assert r.ci_low > 0.4 and r.delta == pytest.approx(20 / 30)
    groups = {f"c{i}": "g0" for i in range(20)}  # 20 variants of one case = one unit of evidence
    g = paired_compare(base, cand, groups)
    assert g.n == 11 and g.wins == 1


def test_paired_compare_only_uses_shared_cases():
    assert paired_compare({"a": 1.0}, {"b": 1.0}).n == 0


def test_wilson_bounds():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.2 < hi < 0.35
    assert wilson(10, 10)[1] == pytest.approx(1.0)


def test_split_is_deterministic_and_keeps_variants_together():
    cases = [Case(f"c{i}", {"q": f"question number {i}"}) for i in range(300)]
    cases += [Case(f"c{i}~v", {"q": f"variant {i}"}, meta={"variant_of": f"c{i}"}) for i in range(300)]
    train, val, test = split(cases)
    assert tuple(split(cases)) == (train, val, test)
    groups = [{c.group for c in part} for part in (train, val, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert 140 < len(groups[0]) < 220 and 35 < len(groups[1]) < 85 and 35 < len(groups[2]) < 85


def test_split_is_stable_when_cases_are_added():
    cases = [Case(f"c{i}", {"q": f"question about topic {i} and nothing else"}) for i in range(100)]
    before = split(cases)
    more = cases + [Case(f"n{i}", {"q": f"a new question {i} on another subject"}) for i in range(100)]
    after = split(more)
    for name in ("train", "val", "test"):
        assert {c.id for c in before[name]} <= {c.id for c in after[name]}


def test_near_duplicates_share_a_split_and_a_group():
    base = "How many touchdown passes did the quarterback throw in the 2019 regular season for"
    cases = [Case(f"q{i}", {"q": f"{base} team {i}"}) for i in range(60)]  # near-copies of each other
    cases += [Case(f"u{i}", {"q": f"completely unrelated question {i} {'x' * i}"}) for i in range(60)]
    s = split(cases)
    sides = {name for name in ("train", "val", "test") if any(c.id.startswith("q") for c in s[name])}
    assert len(sides) == 1  # all 60 near-copies landed together
    assert len({c.group for part in s for c in part if c.id.startswith("q")}) == 1
    assert s.merged >= 59
    # without similarity merging they scatter
    loose = split(cases, text=None)
    assert len({n for n in ("train", "val", "test") if any(c.id.startswith("q") for c in loose[n])}) > 1


def test_training_copy_of_an_eval_case_is_dropped():
    text = "The candidate says their solution works and asks the interviewer to confirm it is right"
    cases = [
        Case("real", {"t": text}, meta={"split": "heldout"}),
        Case("gen-copy", {"t": text + " now"}, meta={"split": "train"}),
        Case(
            "gen-other",
            {"t": "A candidate is silent for a long time on a graph problem"},
            meta={"split": "train"},
        ),
    ]
    s = split(cases)
    assert [c.id for c in s.train] == ["gen-other"]
    assert s.excluded == [("gen-copy", "near-copy of a val/test case")]
    assert {c.id for c in s.val + s.test} == {"real"}


def test_near_duplicates_finds_every_close_pair():
    from fiden.evals.cases import similarity

    rng_words = [f"w{i}" for i in range(400)]
    texts = {f"t{i}": " ".join(rng_words[i : i + 40]) for i in range(0, 360, 3)}
    exact = {(a, b) for a in texts for b in texts if a < b and similarity(texts[a], texts[b]) >= 0.6}
    found = {(a, b) for a, b, _ in near_duplicates(texts, 0.6)}
    assert found == exact and exact


def test_cases_roundtrip(tmp_path):
    cs = [Case("a", {"q": "x"}, [1, 2], ["t"], {"m": 1})]
    save_cases(cs, tmp_path / "c.jsonl")
    assert load_cases(tmp_path / "c.jsonl") == cs


def test_cases_from_failed_traces():
    ok = Trace("t1", "run", {"__dict__": {"q": "a"}}, outcome={"passed": True})
    bad = Trace("t2", "run", {"__dict__": {"q": "b"}}, outcome={"passed": False, "expected": 3})
    (c,) = cases_from_traces([ok, bad])
    assert c.inputs == {"q": "b"} and c.expected == 3 and c.meta["source_trace"] == "t2"


def test_substitute_swaps_entities_consistently():
    case = Case(
        "q1",
        {"question": "How many wins did the Chicago Bears have? (CHI)"},
        "SELECT count(*) FROM games WHERE winner = 'CHI'",
    )
    pools = {"team": [["CHI", "Chicago Bears"], ["BUF", "Buffalo Bills"], ["DAL", "Dallas Cowboys"]]}
    variants = substitute(pools, per_case=2)(case)
    assert len(variants) == 2
    for v in variants:
        assert "CHI" not in v.inputs["question"] and "CHI" not in v.expected
        assert v.group == "q1" and "metamorphic" in v.tags
    by_team = {v.expected[-4:-1]: v for v in variants}
    assert set(by_team) == {"BUF", "DAL"}
    assert (
        "Buffalo Bills" in by_team["BUF"].inputs["question"] and "(BUF)" in by_team["BUF"].inputs["question"]
    )


def test_substitute_skips_ambiguous_cases_and_respects_word_boundaries():
    pools = {"team": [["CHI"], ["BUF"]]}
    assert substitute(pools)(Case("x", {"q": "CHI vs BUF"}, "")) == []
    assert substitute(pools)(Case("y", {"q": "CHIEFS"}, "")) == []


def test_paraphrase_keeps_expected():
    llm = ScriptedChat(["Count the active staff in Sales\n"])
    (v,) = paraphrase(llm, "question")(Case("a", {"question": "How many active employees in Sales?"}, 5))
    assert v.inputs["question"] == "Count the active staff in Sales" and v.expected == 5


def test_expand_dedupes():
    cs = [Case("a", {"q": "CHI"}, "CHI")]
    out = expand(cs, substitute({"t": [["CHI"], ["BUF"]]}), substitute({"t": [["CHI"], ["BUF"]]}))
    assert [c.id for c in out] == ["a", "a~t:BUF"]


def _run(scores: dict[str, float]) -> RunResult:
    return RunResult(
        {}, [Trace(k, "run", case_id=k, outcome={"score": v, "passed": v == 1.0}) for k, v in scores.items()]
    )


def test_gate_accepts_real_improvement_and_rejects_noise():
    cases = [Case(f"c{i}", {}) for i in range(40)]
    base = _run({c.id: 0.0 for c in cases})
    better = _run({c.id: 1.0 if i < 25 else 0.0 for i, c in enumerate(cases)})
    assert gate(base, better, cases).accepted
    noisy = _run({c.id: 1.0 if i in (1, 2) else 0.0 for i, c in enumerate(cases)})
    assert not gate(base, noisy, cases).accepted


def test_gate_rejects_regressions_guards_and_tampering():
    cases = [Case(f"c{i}", {}) for i in range(40)]
    base = _run({c.id: 1.0 if i >= 30 else 0.0 for i, c in enumerate(cases)})
    mixed = _run({c.id: 1.0 if i < 30 else 0.0 for i, c in enumerate(cases)})  # +30 / -10: a net gain
    res = gate(base, mixed, cases)  # one run a case: no case alone is shown worse, the gain is shown
    assert res.accepted and next(c for c in res.checks if c.name == "case regressions").passed

    better = _run({c.id: 1.0 for c in cases})
    g_cases = [Case(f"g{i}", {}) for i in range(30)]
    g_base, g_worse = _run({c.id: 1.0 for c in g_cases}), _run({c.id: 0.0 for c in g_cases})
    assert not gate(base, better, cases, guards={"e2e": (g_base, g_worse, g_cases)}).accepted

    def scorer(case, out, trace):
        return True

    fp = fingerprint(cases, scorer)
    tampered = [*cases[:-1], Case("c39", {"changed": True})]
    res = gate(base, better, tampered, expected_fingerprint=fp, scorer=scorer)
    assert not res.accepted and not next(c for c in res.checks if c.name == "tests untouched").passed


def _replayed(run: RunResult, hits: int, misses: int) -> RunResult:
    for t in run.traces:
        t.meta["replay"] = {"hits": hits, "misses": misses}
    return run


def test_runs_that_ran_live_leave_the_gate_without_a_verdict():
    """Replay fidelity must be at least 90%: a run where more calls ran live measured something other
    than the recorded cases, so the gate gives no verdict (not a rejection, not an acceptance)."""
    cases = [Case(f"c{i}", {}) for i in range(30)]
    base = _run({c.id: 0.0 for c in cases})
    assert GatePolicy().max_replay_miss_rate == 0.1

    clean = gate(base, _replayed(_run({c.id: 1.0 for c in cases}), 19, 1), cases)  # 5% ran live
    assert clean.verdict == "ACCEPTED" and clean.reason is None

    # 30% ran live: the old 50% floor accepted this; the gate is now INCONCLUSIVE, with the measured rate
    leaky = gate(base, _replayed(_run({c.id: 1.0 for c in cases}), 7, 3), cases)
    assert leaky.verdict == "INCONCLUSIVE" and leaky.inconclusive and not leaky.accepted
    fidelity = next(c for c in leaky.checks if c.name == "replay fidelity")
    assert not fidelity.passed and "candidate 30% (90 of 300)" in fidelity.detail
    assert (
        "replay fidelity must be at least 90%" in fidelity.detail
        and "30% replay miss rate" in fidelity.detail
    )
    assert leaky.reason.startswith("replay fidelity: ") and leaky.to_dict()["reason"] == leaky.reason

    worse = _run({c.id: 0.0 for c in cases})  # not better either: still no verdict, not REJECTED
    assert gate(base, _replayed(worse, 1, 3), cases).verdict == "INCONCLUSIVE"
    # a baseline that ran live is as untrustworthy as a candidate that did
    both = gate(_replayed(_run({c.id: 0.0 for c in cases}), 1, 1), _run({c.id: 1.0 for c in cases}), cases)
    assert both.verdict == "INCONCLUSIVE" and "base 50% (30 of 60)" in both.reason
    assert gate(base, _replayed(_run({c.id: 1.0 for c in cases}), 1, 3), cases,
                GatePolicy(max_replay_miss_rate=0.8)).accepted  # fmt: skip


def test_evaluate_records_scored_traces_and_crashes():
    def build(config):
        def target(x):
            if x == 0:
                raise ZeroDivisionError("zero")
            return config["k"] * x

        return target

    cases = [Case("a", {"x": 2}, 4), Case("b", {"x": 0}, 0)]
    res = evaluate(build, {"k": 2}, cases, lambda c, out, t: out == c.expected, trials=2)
    assert len(res.traces) == 4 and res.scores() == {"a": 1.0, "b": 0.0}
    crashed = [t for t in res.traces if t.case_id == "b"]
    assert all(t.error.startswith("ZeroDivisionError") and "crashed" in t.outcome["detail"] for t in crashed)


def test_evaluate_replays_cassettes_per_case():
    calls = []

    @fd.tool
    def fetch(x):
        calls.append(x)
        return x + 1

    with fd.trace() as rec:
        fetch(1)
    res = evaluate(
        lambda cfg: fetch,
        {},
        [Case("a", {"x": 1}, 2)],
        lambda c, o, t: o == c.expected,
        trials=3,
        cassettes={"a": fd.Cassette.from_trace(rec)},
    )
    assert calls == [1] and res.mean == 1.0  # each trial gets a fresh copy of the recording


def test_a_failing_scorer_is_retried_then_fails_the_output():
    calls = {"n": 0}

    def flaky(case, out, trace):
        calls["n"] += 1
        if case.id == "always" or calls["n"] == 1:
            raise ValueError("judge returned prose")
        return True

    cases = [Case("once", {"x": 1}), Case("always", {"x": 2}), Case("ok", {"x": 3})]
    res = evaluate(lambda cfg: lambda x: x, {}, cases, flaky)
    by = {t.case_id: t for t in res.traces}
    assert by["once"].passed is True  # retried and recovered
    # a scorer that raises on an output has failed it (it is how a SQL or JSON scorer says "malformed")
    assert by["always"].outcome["scorer_raised"] and by["always"].passed is False
    assert res.unscored == 0 and res.scores()["always"] == 0.0 and res.failures() == [by["always"]]


def test_paraphrases_merge_with_an_embedder():
    from fiden.evals.cases import semantic_duplicates

    # A toy embedder: texts about the same topic get the same direction, whatever their words.
    topics = {"wins": [1.0, 0.0, 0.0], "draft": [0.0, 1.0, 0.0], "weather": [0.0, 0.0, 1.0]}

    def embed(texts):
        return [next(v for k, v in topics.items() if k in t) for t in texts]

    texts = {"a": "how many wins did they get", "b": "victories count wins tally", "c": "who did they draft"}
    assert [(x, y) for x, y, _ in semantic_duplicates(texts, embed, 0.92)] == [("a", "b")]
    cases = [Case(k, {"q": v}) for k, v in texts.items()]
    cases += [Case(f"w{i}", {"q": f"weather report number {i} " + "z" * i}) for i in range(30)]
    s = split(cases, embed=embed)
    side = {n for n in ("train", "val", "test") for c in s[n] if c.id in ("a", "b")}
    assert len(side) == 1 and s.merged >= 1
