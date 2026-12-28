"""The report lists the specific claims a change adds to a prompt, for a reviewer to check."""

import json

from fiden.optimize import Candidate, Optimizer
from fiden.optimize.text import EXAMPLES, with_block
from fiden.ship import render_report, write_outputs
from fiden.ship.claims import markers, new_claims, sentences

RULE = "Headcount questions count only current staff: add status = 'active'."


def test_sentences_that_name_something_checkable_are_listed():
    old = "You answer support tickets. Be polite."
    new = (
        "You answer support tickets. Be polite. `crewai reset-memories` has flags such as `-m`.\n"
        "- Always cite the docs page and re-check the answer.\n"
        "- Call crew.kickoff() with max_rpm set to 10; see https://docs.crewai.com/en/concepts/crews.\n"
        "2. Settings live in ~/.crewai/config.yaml and LLMConfig, e.g. a memoryStore."
    )
    claims = new_claims({"goal": old}, {"goal": new})
    assert [c.markers for c in claims] == [
        ["`crewai reset-memories`", "`-m`"],
        ["crew.kickoff()", "max_rpm", "10", "https://docs.crewai.com/en/concepts/crews"],
        ["~/.crewai/config.yaml", "LLMConfig", "memoryStore"],
    ]
    assert all(c.param == "goal" for c in claims)
    # an unchanged sentence, and an added one with nothing specific in it, are not listed
    assert not any("Be polite" in c.sentence or "cite the docs" in c.sentence for c in claims)


def test_prose_is_not_mistaken_for_flags_or_numbers():
    assert markers("Re-run the step, e.g. once more, and don't guess.") == []
    assert sentences("1. First rule.\n- Second rule. Third one.\n```\n") == [
        "First rule.",
        "Second rule.",
        "Third one.",
    ]


def test_demo_blocks_and_unchanged_params_are_left_out():
    demos = "Examples of correct runs:\n\nInput: crewai test -n 3\nOutput: ran `crewai test`"
    base = {"a": "Write SQL.", "b": "Use --strict.", "k": 2}
    best = {
        "a": with_block("Write SQL.", EXAMPLES, demos),
        "b": "Use --strict.",
        "k": 3,
        "x__examples": demos,
    }
    assert new_claims(base, best) == []


class Adds:
    name = "fixed"

    def __init__(self, text):
        self.text = text

    def propose(self, state):
        return [
            Candidate({**state.best.config, "instructions": self.text}, self.name, "fixed", state.best.key)
        ]


def test_the_report_has_a_claims_section(tiny, tmp_path):
    text = f"You write SQLite queries for an HR database. {RULE} Filter with `status = 'active'` in 1 query."
    report = Optimizer(tiny, [Adds(text)], rounds=1, verbose=False, simplify=False).run()
    assert report.improved
    md = render_report(report)
    section = md.split("### New factual claims introduced by this change", 1)[1].split("\n## ", 1)[0]
    assert (
        "- `instructions`: “Filter with \\`status = 'active'\\` in 1 query.” (`status = 'active'`, `1`)"
        in section
    )
    assert RULE not in section  # nothing specific in it
    run = json.loads(write_outputs(report, tmp_path / "out")["run"].read_text())
    assert run["claims"] == [
        {"param": "instructions", "sentence": "Filter with `status = 'active'` in 1 query.",
         "markers": ["`status = 'active'`", "1"]}
    ]  # fmt: skip


def test_the_report_says_when_there_is_nothing_to_check(tiny):
    report = Optimizer(
        tiny, [Adds(f"You write SQLite queries for an HR database. {RULE}")], rounds=1, verbose=False
    ).run()
    assert report.improved
    assert "No sentence this change adds names a specific" in render_report(report)
