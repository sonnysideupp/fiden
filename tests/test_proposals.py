"""A proposed text is the text itself: never a placeholder for it, never an accidental drastic cut.

In a real run the optimizer model answered with `<EXISTING system_prompt verbatim, with this bullet
added at the end ...>` instead of the 15.4k-char prompt, and fiden raced the 991-char placeholder. The
reflective proposer now asks for edits that fiden applies to the current text, and every proposer
(reflect, its rules, GEPA, few-shot instruction variants) passes what it would race through
`vet_text`, logging what it rejects and why."""

import json

import pytest
from test_optimizers import FakeTrain, _state

from fiden.llm import ScriptedChat
from fiden.optimize import FewShotProposer, GEPAProposer, Optimizer, Param, ReflectiveProposer, SearchSpace
from fiden.optimize.text import apply_edits, vet_text

ACTIVE_RULE = "Headcount questions count only current staff: add status = 'active'."
# a long instruction, as real system prompts are (the tiny agent ignores everything but its rules)
LONG = "You write SQLite queries for an HR database.\n" + "\n".join(
    f"- Guideline {i}: keep the query readable, select only the columns asked for." for i in range(24)
)
PLACEHOLDER = "<EXISTING instructions verbatim, with this bullet added at the end>\n- " + ACTIVE_RULE


def test_vet_text_catches_placeholders_and_unintended_cuts():
    assert len(LONG) > 1000
    assert "placeholder" in vet_text(LONG, PLACEHOLDER)
    for meta in ("[rest of the prompt unchanged]", "... (same as before)", "Same as the current prompt.",
                 "Keep the existing system_prompt verbatim, then add the rule.",
                 "The remainder stays unchanged."):  # fmt: skip
        assert "placeholder" in (vet_text("Do the task.", f"{meta}\n{ACTIVE_RULE}") or ""), meta
    # wording the original already has is not a placeholder: `<question>` tags, "quote it verbatim"
    own = "Answer the <question> below. Quote the user's text verbatim. The rest of the form is unchanged."
    assert vet_text(own, own + " " + ACTIVE_RULE) is None
    assert vet_text(LONG, LONG + "\n- " + ACTIVE_RULE) is None

    cut = LONG[:400]
    assert "shrinks the text from" in vet_text(LONG, cut, "count active staff")
    assert vet_text(LONG, cut, "shorten the prompt: the guidelines repeat each other") is None
    assert vet_text("Short.", "", "anything") is None  # short texts may change freely


def test_edits_apply_to_the_current_text_or_fail_loudly():
    assert apply_edits("A.\nB.", [{"append": "C."}]) == "A.\nB.\nC."
    assert apply_edits("", {"append": "C."}) == "C."
    assert apply_edits("A.\nB.", [{"replace": "B.", "with": "B2."}, {"append": "C."}]) == "A.\nB2.\nC."
    assert apply_edits("A. B.", [{"replace": " B.", "with": ""}]) == "A."
    with pytest.raises(ValueError, match="is not in"):
        apply_edits("A.", [{"replace": "Z.", "with": "Y."}])
    with pytest.raises(ValueError, match="occurs 2 times"):
        apply_edits("A. A.", [{"replace": "A.", "with": "Y."}])
    with pytest.raises(ValueError, match="unknown edit"):
        apply_edits("A.", [{"insert": "x"}])


def _long_tiny(tiny):
    tiny.base_config = {**tiny.base_config, "instructions": LONG, "few_shot_k": 0, "max_attempts": 2}
    return tiny


def test_reflect_rejects_a_placeholder_and_races_the_edit_instead(tiny):
    tiny = _long_tiny(tiny)
    prompts = []

    def reply(prompt):
        prompts.append(prompt)
        return json.dumps([
            {"changes": {"instructions": PLACEHOLDER}, "targets": "counts", "rationale": "add a bullet"},
            {"changes": {"instructions": LONG[:300] + "\n- " + ACTIVE_RULE}, "rationale": "count active only"},
            {"edits": {"instructions": [{"append": "- " + ACTIVE_RULE}]}, "targets": "counts",
             "rationale": "count active staff only"},
        ])  # fmt: skip

    report = Optimizer(tiny, [ReflectiveProposer(ScriptedChat(reply))], rounds=1, verbose=False).run()
    log = "\n".join(report.messages)
    assert "reflect: rejected proposal: instructions looks like a placeholder, not the text itself: " in log
    assert "'<EXISTING instructions verbatim, with this bullet added at the end>'" in log
    assert "reflect: rejected proposal: instructions shrinks the text from 1,858 to 371 chars" in log
    assert "reflect: 1 usable of 3 proposed" in log
    raced = [e.candidate for e in report.history[1:]]
    assert len(raced) == 1 and raced[0].meta["edits"] == ["instructions"]
    assert raced[0].config["instructions"] == LONG + "\n- " + ACTIVE_RULE  # the prompt kept, the rule added
    assert '"edits"' in prompts[0] and "never write a" in prompts[0]


def test_reflect_logs_an_edit_it_cannot_apply(tiny):
    tiny = _long_tiny(tiny)
    llm = ScriptedChat([json.dumps([
        {"edits": {"instructions": [{"replace": "not in the prompt", "with": ACTIVE_RULE}]}},
        {"edits": {"few_shot_k": [{"append": "4"}]}},
    ])])  # fmt: skip
    report = Optimizer(tiny, [ReflectiveProposer(llm)], rounds=1, verbose=False).run()
    log = "\n".join(report.messages)
    assert "edit of instructions can't be applied (the span to replace is not in the current text" in log
    assert "few_shot_k is not a text parameter, so it takes no edits" in log
    assert len(report.history) == 1  # nothing raced


def test_reflect_rules_are_vetted_too(tiny):
    tiny = _long_tiny(tiny)

    def reply(prompt):
        if "numbered rules" in prompt:
            return json.dumps({"rules": ["<existing rules verbatim>", ACTIVE_RULE]})
        return "[]"

    report = Optimizer(tiny, [ReflectiveProposer(ScriptedChat(reply), rules=True)], rounds=1,
                       verbose=False).run()  # fmt: skip
    assert any(m.startswith("reflect: rejected rules for instructions: looks like a placeholder")
               for m in report.messages)  # fmt: skip
    assert len(report.history) == 1


def test_reflect_counts_rule_candidates_apart_from_its_own_proposals(tiny):
    tiny = _long_tiny(tiny)

    def reply(prompt):
        if "numbered rules" in prompt:
            return json.dumps({"rules": ["Count active staff only."]})
        return json.dumps(
            [{"edits": {"instructions": [{"append": "- " + ACTIVE_RULE}]}, "rationale": "active"}]
        )

    report = Optimizer(tiny, [ReflectiveProposer(ScriptedChat(reply), rules=True)], rounds=1,
                       verbose=False).run()  # fmt: skip
    line = next(m for m in report.messages if m.startswith("reflect: ") and "usable of" in m)
    assert line == "reflect: 1 usable of 1 proposed, plus 1 from failure rules"


SPACE = SearchSpace([Param("a", text=True, max_chars=20_000), Param("b", text=True)])
BASE_A = "Base. " + "Keep answers grounded in the tool results. " * 40  # 1,726 chars


def test_gepa_rejects_a_placeholder_rewrite():
    tr = FakeTrain(SPACE, kinds=("x",))
    state = _state(SPACE, {"a": BASE_A, "b": ""}, tr)
    reply = (
        "Rationale: add the rule\n```\n<EXISTING instruction verbatim, plus this line>\nAlways RULE_x.\n```"
    )
    g = GEPAProposer(ScriptedChat(lambda p: reply), max_iterations=1, merge=False, params=["a"])
    assert g.propose(state) == []
    assert g.stats["vetoed"] == 1 and g.stats["proposed"] == 0 and tr.used == 0  # never raced
    assert any(m.startswith("gepa: rejected an edit of a: looks like a placeholder") for m in state.messages)


def test_gepa_keeps_a_cut_it_says_it_means():
    tr = FakeTrain(SPACE, kinds=("x",))
    for rationale, vetoed in (("add the rule", 1), ("condense the repeated guidance, add the rule", 0)):
        reply = f"Rationale: {rationale}\n```\nBe grounded. Always RULE_x.\n```"
        g = GEPAProposer(ScriptedChat(lambda p, r=reply: r), max_iterations=1, merge=False, params=["a"])
        g.propose(_state(SPACE, {"a": BASE_A, "b": ""}, tr))
        assert g.stats["vetoed"] == vetoed, rationale


def test_fewshot_drops_placeholder_instruction_variants():
    tr = FakeTrain(SPACE, kinds=("x", "y"), per=6)
    state = _state(SPACE, {"a": BASE_A, "b": ""}, tr)
    variants = ["<CURRENT instruction verbatim> plus RULE_x", "Be grounded. RULE_y", BASE_A[:300] + " RULE_x"]
    prop = FewShotProposer(ScriptedChat([json.dumps(variants)]), n_instructions=3)
    out = prop._instructions(state, SPACE["a"], BASE_A)
    # variant 2 is written under the "clear and concise" tip: a cut is what it was asked for; variant 3
    # ("informative and descriptive") lost most of the text by accident
    assert out == [BASE_A, "Be grounded. RULE_y"]
    log = "\n".join(state.messages)
    assert "fewshot: dropped instruction variant 1 for a: looks like a placeholder" in log
    assert "fewshot: dropped instruction variant 3 for a: shrinks the text from 1,726 to 307 chars" in log
