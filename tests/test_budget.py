import importlib

import pytest

import fiden as fd
from fiden.budget import Budget, BudgetChat
from fiden.errors import Unavailable
from fiden.llm import ScriptedChat
from fiden.optimize.engine import Optimizer
from fiden.optimize.proposers import SweepProposer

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
    cap = est["base"] + est["gate"] + 2 * est["per_candidate"]  # room for exactly one candidate
    opt = Optimizer(p, [SweepProposer()], cache=False, verbose=False, max_runs=cap)
    report = opt.run()
    assert opt.evaluations <= cap
    assert any("budget: stopping the search" in line for line in report.messages)
    tried = [h for h in report.history if h.candidate.origin != "base"]
    assert len(tried) == 1


def test_cli_estimate_and_budget_settings(tmp_path, monkeypatch, capsys):
    from fiden import cli, settings

    monkeypatch.chdir(tmp_path)
    (tmp_path / "fiden.toml").write_text("[budget]\nllm_calls = 5\nbogus = 1\n")
    with pytest.raises(ValueError, match=r"unknown \[budget\] keys"):
        settings.load()
    (tmp_path / "fiden.toml").write_text("[budget]\nllm_calls = 5\nprice = { input = 3, output = 15 }\n")
    s = settings.load()
    assert s.budget_llm_calls == 5 and s.budget_price == {"input": 3.0, "output": 15.0}
    monkeypatch.setattr(cli.optimize, "_project", lambda a: _project())
    assert cli.main(["optimize", "--estimate"]) == 0
    out = capsys.readouterr().out
    assert "at most" in out and "gate (test+guards)" in out
