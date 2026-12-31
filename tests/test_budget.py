import importlib

import pytest

import fiden as fd
from fiden.budget import Budget, BudgetChat
from fiden.errors import Unavailable
from fiden.llm import ScriptedChat
from fiden.optimize.engine import Optimizer
from fiden.optimize.proposers import SweepProposer
from fiden.redact import RedactingChat

llm_mod = importlib.import_module("fiden.llm")


def test_adapters_report_tokens_and_the_budget_prices_them(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    reply = {
        "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 1000, "output_tokens": 200},
    }
    monkeypatch.setattr(llm_mod, "_post", lambda *a, **k: reply)
    chat = llm_mod.AnthropicChat()
    budget = Budget(llm_usd=0.01, price_input=3.0, price_output=15.0)
    b = BudgetChat(chat, budget)
    assert b.complete([{"role": "user", "content": "hi"}]) == "ok"
    assert chat.usage["input_tokens"] == 1000 and budget.output_tokens == 200 and not budget.estimated
    assert budget.usd == pytest.approx(0.006)
    b.complete([{"role": "user", "content": "hi"}])  # $0.012: past the cap only after this call
    with pytest.raises(Unavailable, match="budget"):
        b.complete([{"role": "user", "content": "hi"}])
    assert budget.calls == 2 and "$0.01" in budget.summary()


def test_tokens_are_estimated_when_an_adapter_reports_none():
    budget = Budget(llm_calls=1)
    b = BudgetChat(ScriptedChat(lambda p: "x" * 400), budget)
    b.complete([{"role": "user", "content": "y" * 800}])
    assert (budget.input_tokens, budget.output_tokens) == (200, 100) and budget.estimated
    assert "partly estimated" in budget.summary()
    with pytest.raises(Unavailable, match="1 model calls"):
        b.complete([{"role": "user", "content": "again"}])


class _PlanChat(ScriptedChat):
    """A Claude Code-like adapter: on a plan, reporting a list-price cost for each call."""

    billed_per_token = False

    def last_usage(self):
        return (1000, 50, 0.05)


def test_plan_calls_are_counted_but_not_billed_or_charged_to_llm_usd():
    budget = Budget(llm_usd=0.01, price_input=3.0, price_output=15.0)
    b = BudgetChat(
        RedactingChat(_PlanChat(lambda p: "ok"), ["email"]), budget
    )  # through the privacy filter too
    for _ in range(3):  # $0.15 at list price: past llm_usd, were it billed
        b.complete([{"role": "user", "content": "hi"}])
    assert budget.calls == budget.plan_calls == 3 and budget.usd == 0.0
    assert budget.plan_list_usd == pytest.approx(0.15)
    assert budget.summary() == ("spent: 3 model calls (on the Claude plan: not billed per token, they count toward "
                                "the plan's usage limits), 3,150 tokens")  # fmt: skip
    BudgetChat(ScriptedChat(lambda p: "x" * 400), budget).complete([{"role": "user", "content": "y" * 800}])
    assert "4 model calls (3 of them on the Claude plan:" in budget.summary()
    assert budget.summary().endswith(", $0.00 billed")  # the priced call, billed; the plan's are not


def test_claude_code_is_on_the_plan():
    assert llm_mod.ClaudeCodeChat.billed_per_token is False
    assert getattr(llm_mod.AnthropicChat, "billed_per_token", True) is True


def _project():
    def build(cfg):
        return lambda q: {"answer": "a" if cfg["k"] >= 2 else "b"}

    def exact(case, out, trace):
        return fd.Score(float(out["answer"] == case.expected), out["answer"] == case.expected)

    cases = [fd.Case(f"c{i}", {"q": f"question {i} about {i * 13}"}, "a") for i in range(60)]
    space = fd.SearchSpace([fd.Param("k", [0, 1, 2, 3])])
    return fd.Project("budgeted", build, {"k": 0}, cases, exact, space)


def test_optimizer_stays_within_its_run_budget_and_keeps_the_gate(tmp_path):
    p = _project()
    p.workdir = tmp_path
    est = Optimizer(p, [SweepProposer()], cache=False, verbose=False).estimate()
    assert est["max_total"] == est["base"] * (1 + est["max_candidates"]) + est["simplify"] + est["gate"]
    with pytest.raises(ValueError, match="too small"):
        Optimizer(p, [SweepProposer()], cache=False, verbose=False, max_runs=est["base"]).run()
    # a candidate costs at most train + val once (validating and completing a win run each val case once):
    # one per_candidate of room is exactly one candidate, not two
    cap = est["base"] + est["gate"] + est["per_candidate"]
    opt = Optimizer(p, [SweepProposer()], cache=False, verbose=False, max_runs=cap)
    report = opt.run()
    assert opt.evaluations <= cap
    assert any("budget: stopping the search" in line and "needs up to" in line for line in report.messages)
    tried = [h for h in report.history if h.candidate.origin != "base"]
    assert len(tried) == 1


def test_a_budget_that_evaluates_no_candidate_says_so_and_names_the_cap_that_would(tmp_path):
    p = _project()
    p.workdir = tmp_path
    est = Optimizer(p, [SweepProposer()], cache=False, verbose=False).estimate()
    cap = est["base"] + est["gate"] + est["per_candidate"] - 1
    report = Optimizer(p, [SweepProposer()], cache=False, verbose=False, max_runs=cap).run()
    assert [h for h in report.history if h.candidate.origin != "base"] == []
    line = next(m for m in report.messages if "no candidate was evaluated" in m)
    assert f"--max-runs {cap + 1}" in line
    assert not any("no candidate beat the base config" in m for m in report.messages)


def test_cli_estimate_and_budget_settings(tmp_path, monkeypatch, capsys):
    from fiden import cli, settings

    monkeypatch.chdir(tmp_path)
    (tmp_path / "fiden.toml").write_text("[budget]\nllm_calls = 5\nbogus = 1\n")
    with pytest.raises(ValueError, match=r"unknown key 'bogus' in \[budget\]"):
        settings.load()
    (tmp_path / "fiden.toml").write_text("[budget]\nllm_calls = 5\nprice = { input = 3, output = 15 }\n")
    s = settings.load()
    assert s.budget_llm_calls == 5 and s.budget_price == {"input": 3.0, "output": 15.0}
    monkeypatch.setattr(cli.optimize, "_project", lambda a: _project())
    assert cli.main(["optimize", "--estimate"]) == 0
    out = capsys.readouterr().out
    assert "at most" in out and "gate (test+guards)" in out


def test_a_base_with_no_training_failures_says_so_instead_of_blaming_the_budget(tmp_path):
    # τ-bench: with zero training failures and a large --max-runs, fiden said "the budget ran out
    # before the first one (--max-runs 12 would evaluate one)"
    from fiden.optimize.proposers import ReflectiveProposer

    p = _project()
    p.workdir = tmp_path
    p.base_config = {"k": 2}  # passes every case
    llm = ScriptedChat(lambda prompt: pytest.fail("nothing to reflect on: no model call"))
    report = Optimizer(p, [ReflectiveProposer(llm)], cache=False, verbose=False, max_runs=10_000).run()
    line = next(m for m in report.messages if "no candidate was evaluated" in m)
    assert line == (
        "no candidate was evaluated: the current best has no training failures for the proposers to learn "
        "from, so nothing was proposed"
    )
    assert not any("budget" in m for m in report.messages)
