"""GEPA, the few-shot (MIPROv2-style) proposer, rule induction, and what every searching proposer may
see and spend."""

import json
import random
import textwrap

import pytest

from fiden import cli
from fiden.evals.runner import RunResult
from fiden.llm import ScriptedChat
from fiden.optimize import (
    Candidate,
    FewShotProposer,
    GEPAProposer,
    Optimizer,
    OptState,
    Param,
    ReflectiveProposer,
    SearchSpace,
    SweepProposer,
)
from fiden.optimize.engine import Evaluated
from fiden.optimize.fewshot import (
    Demo,
    apply_demos,
    bootstrap_demos,
    demo_half,
    render_demos,
    takes_demos,
)
from fiden.optimize.gepa import (
    EpochSampler,
    Member,
    front_weights,
    merge_configs,
    merge_pairs,
    merge_subsample,
    nearest_common_ancestor,
    pareto_fronts,
    remove_dominated,
    select_parent,
)
from fiden.optimize.rules import induce_rules
from fiden.optimize.text import EXAMPLES, RULES, block, strip_block, with_block
from fiden.tracing.span import Span, Trace

ACTIVE_RULE = "Headcount questions count only current staff: add status = 'active'."
ORDER_RULE = "For 'most recent', use ORDER BY hired DESC."


# -- Pareto selection ----------------------------------------------------------------------------
def test_pareto_fronts_and_dominated_candidates_are_pruned():
    ids = ["i1", "i2", "i3"]
    scores = [
        {"i1": 1.0, "i2": 1.0, "i3": 0.0},  # A: best on i1, i2
        {"i1": 0.0, "i2": 0.0, "i3": 1.0},  # B: best on i3 only, lower mean: kept
        {"i1": 1.0, "i2": 0.0, "i3": 0.0},  # C: best on i1, but A is too: dominated
    ]
    fronts = pareto_fronts(scores, ids)
    assert fronts == {"i1": {0, 2}, "i2": {0}, "i3": {1}}
    means = [2 / 3, 1 / 3, 1 / 3]
    assert remove_dominated(fronts, means) == {0, 1}
    assert front_weights(scores, ids) == {0: 2, 1: 1}


def test_identical_candidates_leave_one_survivor():
    scores = [{"a": 1.0, "b": 0.5}, {"a": 1.0, "b": 0.5}]
    assert len(front_weights(scores, ["a", "b"])) == 1


def test_parents_are_sampled_in_proportion_to_instances_won():
    scores = [{"i1": 1.0, "i2": 1.0, "i3": 0.0}, {"i1": 0.0, "i2": 0.0, "i3": 1.0}, {"i1": 0.5}]
    rng = random.Random(1)
    picks = [select_parent(scores, ["i1", "i2", "i3"], rng) for _ in range(3000)]
    assert 2 not in picks  # dominated: never a parent
    share = picks.count(0) / len(picks)
    assert 0.62 < share < 0.71  # 2 of the 3 instances


# -- merge ---------------------------------------------------------------------------------------
def test_merge_takes_each_lineages_own_change():
    anc = {"a": "A0", "b": "B0", "k": 1}
    left = {"a": "A1", "b": "B0", "k": 1}
    right = {"a": "A0", "b": "B1", "k": 2}
    rng = random.Random(0)
    assert merge_configs(anc, left, right, ["a", "b", "k"], None, rng) == {"a": "A1", "b": "B1", "k": 2}
    both = {"a": "A2", "b": "B1", "k": 1}  # both changed `a`: the better parent's value
    assert merge_configs(anc, left, both, ["a", "b"], True, rng)["a"] == "A1"
    assert merge_configs(anc, left, both, ["a", "b"], False, rng)["a"] == "A2"


def test_merge_pairs_need_different_lineages_and_different_changes():
    configs = [
        {"a": "0", "b": "0"},
        {"a": "1", "b": "0"},  # from 0: changed a
        {"a": "0", "b": "1"},  # from 0: changed b
        {"a": "1", "b": "1"},  # from 1: a descendant of 1, so never merged with it
        {"a": "2", "b": "0"},  # from 0: changed a, like 1 did (nothing to combine with 1)
    ]
    parents = [(), (0,), (0,), (1,), (0,)]
    means = [0.0, 0.5, 0.5, 0.6, 0.5]
    pairs = merge_pairs(configs, parents, means, {1, 2, 3, 4}, ["a", "b"])
    assert (1, 2, 0) in pairs and (2, 4, 0) in pairs
    assert not any({i, j} == {1, 3} for i, j, _ in pairs)
    assert (1, 4, 0) not in pairs  # 1 and 4 changed the same parameter, the other never stayed as base
    # an ancestor better than a descendant is no common ground
    assert merge_pairs(configs, parents, [0.9, 0.5, 0.5, 0.6, 0.5], {1, 2}, ["a", "b"]) == []


def test_merge_pairs_name_the_nearest_common_ancestor_only():
    """#2 and #3 both grew from #1, which grew from the seed #0: the merge base is #1, never #0 too (a
    merge against #0 would take #1's edit, which both sides share, as a change of one side)."""
    configs = [
        {"a": "0", "b": "0", "c": "0"},
        {"a": "1", "b": "0", "c": "0"},  # from 0: changed a
        {"a": "1", "b": "2", "c": "0"},  # from 1: changed b
        {"a": "1", "b": "0", "c": "3"},  # from 1: changed c
    ]
    parents = [(), (0,), (1,), (1,)]
    means = [0.3, 0.2, 0.5, 0.5]  # #1 scored below the seed, as in the crewAI run
    assert merge_pairs(configs, parents, means, {2, 3}, ["a", "b", "c"]) == [(2, 3, 1)]
    # with merges in the graph: 4 = merge(2, 3), 5 from 4, 6 from 3. 5 and 6 meet at 3, not 1 or 0
    parents += [(2, 3), (4,), (3,)]
    assert nearest_common_ancestor(parents, 5, 6) == 3
    assert nearest_common_ancestor(parents, 2, 3) == 1
    assert nearest_common_ancestor(parents, 0, 1) is None  # 0 has no ancestor


def test_merge_subsample_covers_where_each_parent_wins():
    si = {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0, "e": 1.0, "f": 0.0}
    sj = {"a": 0.0, "b": 0.0, "c": 1.0, "d": 1.0, "e": 1.0, "f": 0.0}
    sub = merge_subsample(si, sj, 5, random.Random(0))
    assert len(sub) == len(set(sub)) == 5
    assert {"a", "b"} <= set(sub) and {"c", "d"} <= set(sub)


def test_epoch_sampler_covers_every_case_each_epoch():
    s = EpochSampler(list("abcdefg"), 3, random.Random(0))
    first = s.next() + s.next()
    assert len(set(first)) == 6
    assert s.per_epoch == 3


# -- a stand-in for the engine's training access ------------------------------------------------
class FakeTrain:
    """Training cases where a case of kind k passes once text param `a` or `b` holds RULE_k."""

    def __init__(self, space, kinds=("x", "y", "z"), per=4, limit=None, val_runs=0):
        self.space = space
        self.cases = [
            type("C", (), {"id": f"{k}{i}", "group": f"{k}{i}"})() for k in kinds for i in range(per)
        ]
        self.ids = frozenset(c.id for c in self.cases)
        self.trials, self.used, self.limit, self.val_runs = 1, 0, limit, val_runs
        self.asked: list[str] = []
        self._seen: set = set()

    def runs(self, n):
        return n

    def affordable(self, runs, keep=0):
        return self.limit is None or self.used + runs + keep <= self.limit

    def remaining(self, keep=0):
        return None if self.limit is None else self.limit - self.used - keep

    def run(self, config, ids):
        ids = [i if isinstance(i, str) else i.id for i in ids]
        assert set(ids) <= self.ids, "not a training case"
        self.asked += ids
        key = json.dumps(config, sort_keys=True)
        fresh = [i for i in dict.fromkeys(ids) if (key, i) not in self._seen]
        self._seen.update((key, i) for i in fresh)
        self.used += len(fresh)  # like the engine's access: a (config, case) is paid for once
        traces = []
        for i in ids:
            ok = f"RULE_{i[0]}" in (config.get("a", "") + config.get("b", ""))
            traces.append(
                Trace(f"t-{i}", "agent", {"q": i}, "ok" if ok else "wrong", case_id=i,
                      outcome={"score": float(ok), "passed": ok, "detail": None if ok else f"needs RULE_{i[0]}"})
            )  # fmt: skip
        return RunResult(config, traces)

    def full(self, config):
        return self.run(config, [c.id for c in self.cases])


def _state(space, base, train):
    best = Evaluated(Candidate(dict(base), "base"), train.full(base))
    train.used = 0
    return OptState(space, dict(base), best, verbose=False, train=train)


TWO = SearchSpace([Param("a", text=True, component="writer"), Param("b", text=True, component="checker")])


def _rule_llm(rule_for):
    """An LLM that adds the rule a failing case's feedback asks for."""

    def reply(prompt):
        current = prompt.split("```\n", 1)[1].split("\n```", 1)[0]
        need = rule_for(prompt)
        return f"Rationale: add {need}\n```\n{current} {need}\n```"

    return reply


def test_gepa_accepts_only_a_minibatch_improvement():
    tr = FakeTrain(TWO)
    state = _state(TWO, {"a": "", "b": ""}, tr)
    useless = ScriptedChat(lambda p: "Rationale: reword\n```\nBe careful.\n```")
    g = GEPAProposer(useless, minibatch=3, max_iterations=4, merge=False)
    assert g.propose(state) == []
    assert len(g.pool) == 1 and g.stats["accepted"] == 0 and g.stats["rejected"] >= 1
    assert any("rejected" in m for m in state.messages)

    tr = FakeTrain(TWO)
    state = _state(TWO, {"a": "", "b": ""}, tr)

    def need(prompt):
        return "RULE_" + prompt.split("needs RULE_", 1)[1][0]

    g = GEPAProposer(ScriptedChat(_rule_llm(need)), minibatch=3, max_iterations=6, merge=False)
    out = g.propose(state)
    assert g.stats["accepted"] >= 1 and out
    assert all(c.origin == "gepa" and c.meta["op"] == "mutate" for c in out)
    for m in g.pool[1:]:  # each accepted child beat its parent on its minibatch, so its train mean is higher
        assert m.mean(g._pareto) > g.pool[m.parents[0]].mean(g._pareto)
    assert g.stats["rollouts"] == tr.used


def test_gepa_merges_two_lineages():
    tr = FakeTrain(TWO, kinds=("x", "y"))
    state = _state(TWO, {"a": "", "b": ""}, tr)
    g = GEPAProposer(ScriptedChat([]), merge=True)
    g._seed(state)
    g._add(tr, {"a": "RULE_x", "b": ""}, parents=(0,), op="mutate", component="a")
    g._add(tr, {"a": "", "b": "RULE_y"}, parents=(0,), op="mutate", component="b")
    assert set(front_weights([m.scores for m in g.pool], g._pareto)) == {1, 2}
    assert g._merge_step(state, [TWO["a"], TWO["b"]])
    merged = g.pool[-1]
    assert merged.op == "merge" and merged.parents == (1, 2)
    assert merged.config == {"a": "RULE_x", "b": "RULE_y"} and merged.mean(g._pareto) == 1.0
    assert g.stats["merges_accepted"] == 1
    out = g._finalists(state)
    assert out[0].config == merged.config and out[0].meta["op"] == "merge"
    # the merge's description is its own step, and its lineage covers both parents
    assert out[0].rationale.startswith("#3 merge of #1 and #2 (a, b)")
    assert "built on #1 edit a, #2 edit b" in out[0].rationale
    assert [x.split(" ", 1)[0] for x in out[0].meta["lineage"]] == ["#1", "#2", "#3"]


def test_gepa_finalists_each_describe_their_own_step():
    """Finalists down one lineage don't all read like its first mutation."""
    tr = FakeTrain(TWO, kinds=("x", "y"))
    state = _state(TWO, {"a": "", "b": ""}, tr)
    g = GEPAProposer(ScriptedChat([]), finalists=3)
    g._seed(state)
    g._add(tr, {"a": "RULE_x", "b": ""}, parents=(0,), op="mutate", component="a", rationale="add x")
    g._add(tr, {"a": "RULE_x", "b": "RULE_y"}, parents=(1,), op="mutate", component="b", rationale="add y")
    out = g._finalists(state)
    assert [c.meta["pool_index"] for c in out] == [2, 1]
    assert out[0].rationale == "#2 edit b: add y; built on #1 edit a"
    assert out[1].rationale == "#1 edit a: add x"
    assert out[0].meta["lineage"] == ["#1 edit a: add x", "#2 edit b: add y"]


class Conflicting(FakeTrain):
    """Both text params set at once break every case: a merge here is worse than either parent."""

    def run(self, config, ids):
        result = super().run(config, ids)
        if config.get("a") and config.get("b"):
            for t in result.traces:
                t.outcome = {"score": 0.0, "passed": False, "detail": "conflict"}
        return result


def test_gepa_rejects_a_merge_worse_than_its_better_parent():
    tr = Conflicting(TWO, kinds=("x", "y"))
    state = _state(TWO, {"a": "", "b": ""}, tr)
    g = GEPAProposer(ScriptedChat([]))
    g._seed(state)
    g._add(tr, {"a": "RULE_x", "b": ""}, parents=(0,), op="mutate", component="a")
    g._add(tr, {"a": "", "b": "RULE_y"}, parents=(0,), op="mutate", component="b")
    used = tr.used
    assert g._merge_step(state, [TWO["a"], TWO["b"]])
    assert len(g.pool) == 3 and g.stats["merges_tried"] == 1 and g.stats["merges_accepted"] == 0
    assert tr.used - used <= g.merge_k  # only the subsample ran, not the whole Pareto set
    assert any("merge #1 + #2" in m and m.endswith("rejected") for m in state.messages)


def test_gepa_budget_counts_every_rollout_and_keeps_validation_runs():
    tr = FakeTrain(TWO, limit=40, val_runs=5)
    state = _state(TWO, {"a": "", "b": ""}, tr)

    def need(prompt):
        return "RULE_" + prompt.split("needs RULE_", 1)[1][0]

    g = GEPAProposer(ScriptedChat(_rule_llm(need)), minibatch=3, finalists=2)
    g.propose(state)
    assert tr.used <= 40 - 5  # at least one finalist's validation is kept back
    assert g.stats["rollouts"] == tr.used
    assert any("budget" in m for m in state.messages)


SHORT = SearchSpace([Param("a", text=True, max_chars=200), Param("b", text=True, max_chars=200)])


def test_gepa_tells_the_model_the_length_limit_and_shortens_an_over_long_rewrite():
    prompts: list[str] = []

    def reply(prompt):
        prompts.append(prompt)
        need = "RULE_" + prompt.split("needs RULE_", 1)[1][0] if "needs RULE_" in prompt else "RULE_x"
        if prompt.startswith("This instruction"):  # the shorten call
            return f"```\nAlways {need}.\n```"
        return f"Rationale: add {need}\n```\n{'Be thorough. ' * 30}{need}\n```"  # 370 chars

    tr = FakeTrain(SHORT, kinds=("x",))
    state = _state(SHORT, {"a": "Start.", "b": ""}, tr)
    g = GEPAProposer(ScriptedChat(reply), max_iterations=1, merge=False, params=["a"])
    out = g.propose(state)
    assert "at most 200 characters long (the current one is 6)" in prompts[0]
    assert (
        prompts[1].startswith("This instruction (the `a` parameter")
        and "at most 180 characters" in prompts[1]
    )
    assert g.stats["shortened"] == 1 and g.stats["too_long"] == 0
    assert out and out[0].config["a"] == "Always RULE_x."
    assert any("shortened to 14" in m for m in state.messages)


def test_gepa_drops_a_rewrite_that_stays_too_long():
    calls: list[str] = []

    def reply(prompt):
        calls.append(prompt)
        return "Rationale: r\n```\n" + "x" * 300 + "\n```"

    tr = FakeTrain(SHORT, kinds=("x",))
    state = _state(SHORT, {"a": "Start.", "b": ""}, tr)
    g = GEPAProposer(ScriptedChat(reply), max_iterations=1, merge=False, params=["a"])
    assert g.propose(state) == []
    assert len(calls) == 2  # one reflection, one shorten attempt, no more
    assert g.stats["too_long"] == 1 and g.stats["proposed"] == 0 and tr.used == 0
    assert any("still 300; dropped" in m for m in state.messages)


def test_the_space_summary_states_each_text_limit():
    assert "- a (text, at most 200 chars)" in SHORT.describe()


def test_gepa_max_rollouts_caps_its_own_spend():
    tr = FakeTrain(TWO)
    state = _state(TWO, {"a": "", "b": ""}, tr)

    def need(prompt):
        return "RULE_" + prompt.split("needs RULE_", 1)[1][0]

    g = GEPAProposer(ScriptedChat(_rule_llm(need)), minibatch=3, max_rollouts=10)
    g.propose(state)
    assert g.stats["rollouts"] <= 10


def test_gepa_targeted_components_follow_the_failing_span():
    from fiden.optimize.text import implicated

    t = Trace("t", "agent", {}, None, case_id="x0", outcome={"passed": False},
              spans=[Span("s1", None, "checker step", "llm", error="ValueError: bad")])  # fmt: skip
    assert implicated([TWO["a"], TWO["b"]], [t]).name == "b"
    assert implicated([TWO["a"], TWO["b"]], []) is None


def test_gepa_stops_when_the_model_budget_is_spent():
    from fiden.errors import Unavailable

    class Spent:
        def complete(self, messages, **kw):
            raise Unavailable("budget: 0 model calls used (budget.llm_calls)")

    tr = FakeTrain(TWO)
    state = _state(TWO, {"a": "", "b": ""}, tr)
    g = GEPAProposer(Spent(), max_iterations=50)
    assert g.propose(state) == []
    assert g.stats["iterations"] == 1 and any("model budget spent" in m for m in state.messages)


def test_gepa_rules_mode_writes_a_rules_block():
    tr = FakeTrain(TWO, kinds=("x",))
    state = _state(TWO, {"a": "Base text.", "b": ""}, tr)
    llm = ScriptedChat(lambda p: json.dumps({"rules": ["Always RULE_x."], "rationale": "x"}))
    g = GEPAProposer(llm, rules=True, max_iterations=2, merge=False, params=["a"])
    out = g.propose(state)
    assert out and out[0].config["a"].startswith("Base text.")
    assert block(out[0].config["a"], RULES) == "Rules:\n1. Always RULE_x."


# -- rule induction ------------------------------------------------------------------------------
def test_blocks_are_replaced_not_stacked_and_strip_exactly():
    t = with_block("Do the task.", RULES, "Rules:\n1. one")
    t2 = with_block(t, RULES, "Rules:\n1. two")
    assert t2.count("[fiden:rules]") == 1 and "two" in t2 and "one" not in t2
    assert strip_block(t2, RULES) == "Do the task."
    assert with_block(t2, RULES, "") == "Do the task."
    both = with_block(t2, EXAMPLES, "Examples")
    assert strip_block(both, EXAMPLES) == t2
    assert with_block("", EXAMPLES, "x") == "[fiden:examples]\nx\n[/fiden:examples]"  # no leading blank lines


def test_induce_rules_reads_failure_clusters():
    from fiden.cluster import cluster_failures

    fails = [
        Trace(f"t{i}", "agent", {"q": i}, "x", case_id=f"c{i}", outcome={"passed": False, "score": 0.0,
              "detail": "counted terminated staff"})
        for i in range(3)
    ]  # fmt: skip
    seen = []

    def reply(prompt):
        seen.append(prompt)
        return json.dumps({"rules": ["Count only active staff.", "Use SQLite syntax."], "rationale": "r"})

    text, why = induce_rules(ScriptedChat(reply), cluster_failures(fails), "instructions", "Write SQL.")
    assert "counted terminated staff" in seen[0]
    assert (
        text
        == "Write SQL.\n\n[fiden:rules]\nRules:\n1. Count only active staff.\n2. Use SQLite syntax.\n[/fiden:rules]"
    )
    assert why == "r"


def test_rules_the_model_numbered_itself_are_numbered_once():
    """A model shown "Rules:\n1. ..." tends to number its reply too; that rendered as "1. 1. ..."."""
    from fiden.cluster import cluster_failures

    fails = [Trace(f"t{i}", "agent", {"q": i}, "x", case_id=f"c{i}",
                   outcome={"passed": False, "score": 0.0, "detail": "wrong"}) for i in range(2)]  # fmt: skip
    current = with_block("Write SQL.", RULES, "Rules:\n1. Count only active staff.")
    numbered = [
        "1. Count only active staff.",
        "2) Use SQLite syntax.",
        "Rule 3: Order by hired.",
        "- Be brief.",
    ]
    llm = ScriptedChat([json.dumps({"rules": numbered, "rationale": "r"})])
    text, _ = induce_rules(llm, cluster_failures(fails), "instructions", current)
    assert block(text, RULES) == (
        "Rules:\n1. Count only active staff.\n2. Use SQLite syntax.\n3. Order by hired.\n4. Be brief."
    )
    kept = ["2024 rules apply.", "3.5 is the cap."]  # a number that starts a rule's text is not a list mark
    text, _ = induce_rules(ScriptedChat([json.dumps({"rules": kept})]), cluster_failures(fails), "i", "W")
    assert block(text, RULES) == "Rules:\n1. 2024 rules apply.\n2. 3.5 is the cap."


def test_reflect_with_rules_adds_a_rules_candidate(tiny):
    tiny.base_config = {**tiny.base_config, "few_shot_k": 0, "max_attempts": 2}

    def reply(prompt):
        if "numbered rules" in prompt:
            return json.dumps({"rules": [ACTIVE_RULE], "rationale": "counts"})
        return "[]"

    report = Optimizer(
        tiny, [ReflectiveProposer(ScriptedChat(reply), rules=True)], rounds=1, verbose=False
    ).run()
    assert ACTIVE_RULE in report.best_config["instructions"]
    assert "[fiden:rules]" in report.best_config["instructions"]
    assert report.history[1].candidate.meta == {"op": "rules"}


# -- few-shot ------------------------------------------------------------------------------------
def _trace(cid, passed=True, **outcome):
    o = {"score": float(passed), "passed": passed, **outcome}
    return Trace(f"t-{cid}", "agent", {"question": f"q {cid}"}, [[cid]], case_id=cid, outcome=o,
                 spans=[Span("s", None, "generate", "llm", output=f"SELECT {cid}")])  # fmt: skip


def test_demos_come_from_passing_runs_only():
    traces = [
        _trace("ok1"),
        _trace("ok1"),  # a second trial of the same case: one demo
        _trace("bad", passed=False),
        _trace("crash"),
        _trace("unscored", scorer_error=True),
        _trace("notrun", unavailable=True),
        _trace("heldout"),  # passing, but not an allowed (training, demo-half) case
        _trace("ok2"),
    ]
    traces[3].error = "boom"
    traces[4].outcome["passed"] = None
    demos = bootstrap_demos(traces, {"ok1", "ok2", "bad", "crash", "unscored", "notrun"})
    assert [d.case_id for d in demos] == ["ok1", "ok2"]
    assert demos[0].excerpt == "llm:generate -> SELECT ok1" and "q ok1" in demos[0].input
    assert bootstrap_demos(traces, {"ok1"}, excerpt=False)[0].excerpt == ""


def test_demo_excerpts_name_a_span_kind_once():
    t = Trace("t", "agent", {"q": 1}, "done", case_id="c1", outcome={"score": 1.0, "passed": True},
              spans=[Span("s1", None, "llm:Senior Support Representative", "llm", output="drafted"),
                     Span("s2", None, "search_docs", "tool", output="page")])  # fmt: skip
    demo = bootstrap_demos([t], {"c1"})[0]
    assert demo.excerpt == "llm:Senior Support Representative -> drafted | tool:search_docs -> page"
    assert "llm:llm:" not in demo.excerpt


def test_demos_go_only_into_instruction_like_params():
    space = SearchSpace(
        [
            Param("support_role", text=True),  # "You are {role}": an identity, never demos
            Param("support_goal", text=True),  # short, but a goal: instruction-like
            Param("qa_backstory", text=True),  # no telling word: by length
            Param("notes", text=True),
            Param("agentName", text=True, demos=True),  # declared: allowed whatever its name
            Param("task_description", text=True, demos=False),  # declared: never
            Param("reviewer_role", text=True),
            Param("reviewer_role__examples", text=True),  # a holder: the agent placed them
        ]
    )
    base = {"support_role": "Senior Support Representative", "support_goal": "Help.", "qa_backstory": "x" * 250,
            "notes": "short", "agentName": "Bob", "task_description": "y" * 500, "reviewer_role": "QA"}  # fmt: skip
    targets = [p for p in space.params if not p.name.endswith("__examples")]  # a holder is no target
    allowed = {p.name for p in targets if takes_demos(space, p, base, 200)}
    assert allowed == {"support_goal", "qa_backstory", "agentName", "reviewer_role"}
    assert not takes_demos(space, space["notes"], base, 200)
    assert takes_demos(space, space["notes"], base, 5)  # the threshold is the proposer's min_demo_chars


def test_fewshot_never_puts_demos_in_a_role():
    space = SearchSpace([Param("a", text=True, demos=True), Param("writer_role", text=True)])
    tr = FakeTrain(space, kinds=("x", "y"), per=6)
    state = _state(space, {"a": "RULE_x", "b": "", "writer_role": "SQL writer"}, tr)
    built: list[dict] = []
    real = tr.run

    def spy(config, ids):
        built.append(config)
        return real(config, ids)

    tr.run = spy
    FewShotProposer(None, n_demo_sets=3).propose(state)
    assert any("[fiden:examples]" in c["a"] for c in built), "demos still go into `a`"
    assert all(c["writer_role"] == "SQL writer" for c in built)
    assert any("no demos in writer_role" in m for m in state.messages)


def test_fewshot_keeps_back_the_runs_to_finish_and_validate_every_finalist():
    """The search keeps back, for each finalist, its runs on the rest of train and its validation: so
    both finalists are run on all of train and leave their validation runs in budget."""
    space = SearchSpace([Param("a", text=True, demos=True), Param("b", text=True, demos=True)])

    def variants(prompt):
        return json.dumps(["RULE_x RULE_y", "RULE_y", "RULE_z RULE_x"])

    for limit in (60, 80, 100, 140):
        tr = FakeTrain(space, kinds=("x", "y", "z"), per=4, limit=limit, val_runs=6)
        state = _state(space, {"a": "", "b": ""}, tr)
        out = FewShotProposer(ScriptedChat(variants), n_instructions=3, minibatch=2, finalists=2).propose(
            state
        )
        assert tr.used + len(out) * tr.val_runs <= limit
        for c in out:  # each finalist was run on every training case: the engine won't race it again
            key = json.dumps(c.config, sort_keys=True)
            assert all((key, i) in tr._seen for i in tr.ids), limit
    assert len(out) == 2


def test_demos_are_inserted_reversibly():
    p = Param("instructions", text=True, max_chars=400)
    space = SearchSpace([p])
    demos = [Demo("c1", "q1", "a1", "s1"), Demo("c2", "q2", "a2")]
    cfg = apply_demos({"instructions": "Write SQL."}, p, "Write SQL.", demos, space)
    text = cfg["instructions"]
    assert text.startswith("Write SQL.\n\n[fiden:examples]\nExamples of correct runs:")
    assert "Input: q1\nSteps: s1\nOutput: a1" in text and text.endswith("[/fiden:examples]")
    assert strip_block(text, EXAMPLES) == "Write SQL."
    again = apply_demos(cfg, p, text, demos[:1], space)["instructions"]  # replaces, never stacks
    assert again.count("[fiden:examples]") == 1 and "q2" not in again
    tight = Param(
        "instructions", text=True, max_chars=len(with_block("Write SQL.", EXAMPLES, render_demos(demos[:1])))
    )
    assert "q2" not in apply_demos({}, tight, "Write SQL.", demos, SearchSpace([tight]))["instructions"]


def test_demos_go_to_an_examples_param_when_the_space_has_one():
    space = SearchSpace([Param("instructions", text=True), Param("instructions__examples", text=True)])
    cfg = apply_demos({"instructions": "Write SQL.", "instructions__examples": ""}, space["instructions"],
                      "Write SQL.", [Demo("c1", "q1", "a1")], space)  # fmt: skip
    assert cfg["instructions"] == "Write SQL." and "Input: q1" in cfg["instructions__examples"]


def test_demo_half_keeps_groups_apart():
    cases = [type("C", (), {"id": f"c{i}", "group": f"g{i // 2}"})() for i in range(12)]
    demo_ids, search_ids = demo_half(cases)
    assert demo_ids and search_ids and not (demo_ids & set(search_ids))
    by_group = {c.id: c.group for c in cases}
    assert not ({by_group[i] for i in demo_ids} & {by_group[i] for i in search_ids})


def _fewshot_llm(seen):
    def reply(prompt):
        seen.append(prompt)
        return json.dumps(["You write SQLite queries. " + ACTIVE_RULE, "Be concise.", "You are an analyst."])

    return reply


def test_fewshot_end_to_end(tiny):
    seen: list[str] = []
    prop = FewShotProposer(ScriptedChat(_fewshot_llm(seen)), n_instructions=3)
    report = Optimizer(tiny, [prop], rounds=2, verbose=False).run()
    assert report.gate is not None and report.gate.accepted
    assert ACTIVE_RULE in report.best_config["instructions"]
    assert report.history[1].candidate.origin == "fewshot"
    assert report.cost["by_proposer"]["fewshot"]["search"] > 0
    assert report.proposers["fewshot"]["searches"]
    assert "Each must be at most 8000 characters long (the current one is 44)" in seen[0]
    search = report.proposers["fewshot"]["searches"][0]
    # every scored combination is recorded with what it changed and its score on each rung
    assert len(search["scored"]) == search["tried"]
    assert {"instructions", "demos", "scores", "finalist"} <= set(search["scored"][0])
    kinds = {x["kind"] for x in search["ingredients"]}
    assert "neither" in kinds and kinds & {"instructions only", "both"}  # the reference always runs
    from fiden.ship import render_report

    text = render_report(report)
    assert "## Few-shot search" in text and "| neither |" in text and "Every combination scored" in text
    assert "(finalist)" in text and "successive halving: " in text
    with_demos = [r for x in report.proposers["fewshot"]["searches"] for r in x["scored"] if r["demos"]]
    if with_demos:  # a demo set is named, so two combinations with different demos don't look alike
        (name, (j, n)), *_ = with_demos[0]["demos"].items()
        assert f"`{name}` set {j}: {n}" in text
    held = {c.inputs["question"] for c in tiny.cases if c.id in report.val_ids + report.test_ids}
    train = {c.inputs["question"] for c in tiny.cases if c.id in report.train_ids}
    assert not any(q in p for p in seen for q in held - train)


def test_fewshot_demos_never_come_from_validation_or_test(tiny, monkeypatch):
    """Every config the search builds holds demos of training cases only, from the demo half."""
    from fiden.optimize.engine import TrainAccess

    built: list[dict] = []
    real = TrainAccess.run

    def spy(self, config, cases):
        built.append(config)
        return real(self, config, cases)

    monkeypatch.setattr(TrainAccess, "run", spy)
    tiny.base_config = {**tiny.base_config, "few_shot_k": 0, "max_attempts": 2}  # some pass, some fail
    prop = FewShotProposer(None, n_demo_sets=4, max_demos=3)
    report = Optimizer(tiny, [prop], rounds=1, verbose=False).run()
    questions = {c.id: c.inputs["question"] for c in tiny.cases}
    held = set(report.val_ids + report.test_ids)
    texts = [c["instructions"] for c in built]
    with_demos = [t for t in texts if "[fiden:examples]" in t]
    assert with_demos, "the search should have tried demo sets"
    train_cases = [c for c in tiny.cases if c.id in report.train_ids]
    demo_ids, search_ids = demo_half(train_cases)
    for t in with_demos:
        assert not any(questions[h] in t for h in held)
        shown = {cid for cid in report.train_ids if questions[cid] in t}
        assert shown and shown <= demo_ids  # never a search-half case: it would be scored on itself


# -- what proposers may see ----------------------------------------------------------------------
class Spy:
    name = "spy"

    def __init__(self):
        self.states = []

    def propose(self, state):
        self.states.append(state)
        return [Candidate({**state.best.config, "instructions": "x " + ACTIVE_RULE}, "spy", "rule")]


def test_no_validation_or_test_trace_reaches_a_proposer(tiny):
    spy = Spy()
    report = Optimizer(tiny, [spy], rounds=2, verbose=False).run()
    held = set(report.val_ids) | set(report.test_ids)
    assert len(spy.states) == 2  # round 2 saw a new best, chosen on validation
    for st in spy.states:
        seen = [st.best, *st.history]
        assert all(e.val is None and e.vs_parent_val is None for e in seen)
        ids = {t.case_id for e in seen for t in e.result.traces}
        assert ids and not (ids & held)
        assert st.train.ids == frozenset(report.train_ids)
        with pytest.raises(ValueError, match="not training cases"):
            st.train.run(st.best.config, [report.val_ids[0]])
        with pytest.raises(ValueError, match="not training cases"):
            st.train.run(st.best.config, [report.test_ids[0]])
    # the engine's own state still has validation results
    assert all(e.val is not None for e in report.history[:1])


def test_the_report_lists_a_searching_proposers_own_steps(tiny):
    from fiden.ship import render_report

    class Found:
        name = "gepa"

        def propose(self, state):
            cfg = {**state.best.config, "instructions": "x " + ACTIVE_RULE}
            lineage = ["#1 edit instructions: count active staff", "#2 edit instructions: tighten"]
            return [Candidate(cfg, "gepa", "#2 edit instructions: tighten; built on #1 edit instructions",
                              state.best.key, {"lineage": lineage})]  # fmt: skip

    text = render_report(Optimizer(tiny, [Found()], rounds=1, verbose=False, simplify=False).run())
    found = text.split("How it was found:", 1)[1]
    assert "1. \\[gepa\\] #2 edit instructions: tighten; built on #1 edit instructions" in found
    assert "   - #1 edit instructions: count active staff\n   - #2 edit instructions: tighten" in found


def _reflection(prompt: str, n: int) -> str:
    """A GEPA reply like a reflection model's: a rule for the failures this minibatch shows, else a new
    note (a fixed reply would repeat itself, and GEPA skips an edit it has tried)."""
    current = prompt.split("```\n", 1)[1].split("\n```", 1)[0]
    runs = prompt.split("```", 2)[2].lower()
    add = [r for r, hint in ((ACTIVE_RULE, "count("), (ORDER_RULE, "order by hired")) if hint in runs]
    add = [r for r in add if r not in current] or [f"Check each query ({n})."]
    return f"Rationale: fix\n```\n{current} {' '.join(add)}\n```"


def test_gepa_end_to_end_sees_only_training_cases(tiny):
    seen: list[str] = []

    def reply(prompt):
        seen.append(prompt)
        return _reflection(prompt, len(seen))

    report = Optimizer(
        tiny, [GEPAProposer(ScriptedChat(reply), max_iterations=8)], rounds=2, verbose=False
    ).run()
    assert report.gate is not None and report.gate.accepted
    assert ACTIVE_RULE in report.best_config["instructions"]
    held = {c.inputs["question"] for c in tiny.cases if c.id in report.val_ids + report.test_ids}
    train = {c.inputs["question"] for c in tiny.cases if c.id in report.train_ids}
    assert seen and not any(q in p for p in seen for q in held - train)
    gepa = [e for e in report.history if e.candidate.origin == "gepa"]
    assert gepa and all(e.candidate.meta["lineage"] for e in gepa)
    assert "race" not in report.cost["by_proposer"]["gepa"]  # its train results were reused
    assert report.proposers["gepa"]["accepted"] >= 1


def test_budget_holds_with_a_searching_proposer(tiny):
    calls = []

    def reply(prompt):
        calls.append(prompt)
        return _reflection(prompt, len(calls))

    opt = Optimizer(tiny, [GEPAProposer(ScriptedChat(reply))], rounds=3, verbose=False, max_runs=150)
    report = opt.run()
    assert opt.evaluations <= 150
    spent = report.cost["by_proposer"]
    assert sum(sum(v.values()) for v in spent.values()) == opt.evaluations == report.cost["runs"]
    assert report.gate is not None  # the gate's runs were kept
    assert spent["gepa"]["search"] == report.proposers["gepa"]["rollouts"]


def test_runs_are_attributed_to_their_proposer(tiny):
    report = Optimizer(tiny, [SweepProposer()], rounds=2, verbose=False).run()
    spent = report.cost["by_proposer"]
    assert set(spent) >= {"base", "sweep", "gate"}
    assert set(spent["sweep"]) <= {"race", "val"}
    assert sum(sum(v.values()) for v in spent.values()) == report.cost["runs"]


# -- the CLI -------------------------------------------------------------------------------------
def test_make_proposers_by_name():
    llm = ScriptedChat([])
    made = cli.make_proposers("sweep,reflect,gepa,fewshot", llm, rules=True, seed=3)
    assert [p.name for p in made] == ["sweep", "reflect", "gepa", "fewshot"]
    assert made[1].rules and made[2].rules
    assert [p.name for p in cli.make_proposers("fewshot", None)] == ["fewshot"]  # demos need no model
    for bad, why in (("gepa", "needs --llm"), ("reflect", "needs --llm"), ("nope", "unknown proposer"),
                     ("sweep,sweep", "twice")):  # fmt: skip
        with pytest.raises(SystemExit, match=why):
            cli.make_proposers(bad, None)


def test_cli_runs_each_optimizer_alone_under_one_budget(tmp_path, monkeypatch):
    from conftest import EXAMPLE

    monkeypatch.chdir(tmp_path)
    (tmp_path / "scripted.py").write_text(
        textwrap.dedent(
            f"""
            import json
            from fiden.llm import ScriptedChat

            RULE = {ACTIVE_RULE!r}

            def reply(prompt):
                if "```" in prompt and "within ``` blocks" in prompt:
                    current = prompt.split("```\\n", 1)[1].split("\\n```", 1)[0]
                    return "Rationale: r\\n```\\n" + current + " " + RULE + "\\n```"
                return json.dumps(["You write SQLite queries. " + RULE])

            def make():
                return ScriptedChat(reply)
            """
        )
    )
    project = f"{EXAMPLE / 'project.py'}:project"
    for name in ("gepa", "fewshot", "sweep"):
        out = tmp_path / name
        code = cli.main(["optimize", project, "--proposers", name, "--llm", "scripted.py:make",
                         "--max-runs", "300", "--rounds", "5", "--out", str(out), "--quiet", "--anyway"])  # fmt: skip
        assert code == 0
        run = json.loads((out / "run.json").read_text())
        assert run["cost"]["runs"] <= 300
        assert {h["origin"] for h in run["history"]} <= {"base", name, "simplify"}
        assert name in run["cost"]["by_proposer"]
        assert "runs charged by proposer:" in (out / "report.md").read_text()


def test_cli_estimate_names_the_searching_proposers(tmp_path, monkeypatch, capsys):
    from conftest import EXAMPLE

    monkeypatch.chdir(tmp_path)
    (tmp_path / "scripted.py").write_text(
        "from fiden.llm import ScriptedChat\n\ndef make():\n    return ScriptedChat([])\n"
    )
    project = f"{EXAMPLE / 'project.py'}:project"
    assert (
        cli.main(
            [
                "optimize",
                project,
                "--proposers",
                "sweep,gepa,fewshot",
                "--llm",
                "scripted.py:make",
                "--estimate",
            ]
        )
        == 0
    )
    assert "gepa, fewshot search on train" in capsys.readouterr().out


def test_member_mean_ignores_unscored_instances():
    m = Member(0, {}, RunResult({}), scores={"a": 1.0, "b": 0.0})
    assert m.mean(["a", "b", "c"]) == 0.5
