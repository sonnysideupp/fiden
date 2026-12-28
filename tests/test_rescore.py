"""`fiden rescore`: the current scorer on recorded runs; scorer versions on outcomes; TraceStore paths."""

import json

import fiden as fd
from fiden.cli import main
from fiden.evals.rescore import rescore
from fiden.evals.runner import evaluate, scorer_version
from fiden.tracing.store import TraceStore

PROJECT_PY = """
import fiden as fd

STRICT = {strict}

def build(cfg):
    return lambda q: {{"answer": q.upper()}}

def score(case, out, trace):
    ok = out["answer"].startswith("A") if STRICT else bool(out["answer"])
    return fd.Score(float(ok), ok, "strict" if STRICT else "lenient")

def project():
    cases = [fd.Case(c, {{"q": c}}) for c in ("apple", "banana", "avocado")]
    return fd.Project("p", build, {{}}, cases, score, fd.SearchSpace([]))
"""


def test_outcomes_carry_the_scorer_version():
    cases = [fd.Case("a", {"x": 1})]

    def scorer(case, out, trace):
        return out == 1

    (t,) = evaluate(lambda cfg: lambda x: x, {}, cases, scorer).traces
    assert t.outcome["scorer"] == scorer_version(scorer) and len(t.outcome["scorer"]) == 12


def test_rescore_rejudges_outputs_and_leaves_crashes_and_unknown_cases():
    cases = [fd.Case("a", {"x": 1}), fd.Case("b", {"x": 2}), fd.Case("c", {"x": 3})]

    def build(cfg):
        def run(x):
            if x == 3:
                raise RuntimeError("boom")
            return {"n": x}

        return run

    traces = evaluate(build, {}, cases, lambda c, o, t: True).traces
    assert [t.passed for t in traces] == [True, True, False]

    def strict(case, out, trace):  # reads the decoded output, as at run time
        return fd.Score(float(out["n"] == 2), out["n"] == 2, f"n={out['n']}")

    r = rescore(traces, cases[1:], strict)
    assert r.stale == 2 and r.skipped == {"no such case": 1, "crashed": 1}
    assert r.changed == [] and traces[1].outcome["detail"] == "n=2"
    r = rescore(traces, cases, strict)
    assert [(t.case_id, b, a) for t, b, a in r.changed] == [("a", True, False)]
    assert r.pass_rate(before=True) == 2 / 3 and r.pass_rate() == 1 / 3
    assert r.stale == 1  # case b was already scored by this version


def test_cli_rescore_writes_a_new_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "rs_proj.py").write_text(PROJECT_PY.format(strict=False))
    assert (
        main(
            [
                "eval",
                "rs_proj:project",
                "--split",
                "all",
                "--spend-test-look",
                "--traces",
                "runs.jsonl",
                "--quiet",
                "--no-cache",
            ]
        )
        == 0
    )
    (tmp_path / "rs_proj.py").write_text(PROJECT_PY.format(strict=True))
    import importlib
    import sys

    sys.modules.pop("rs_proj", None)
    importlib.invalidate_caches()
    capsys.readouterr()
    assert main(["rescore", "rs_proj:project", "runs.jsonl"]) == 0
    out = capsys.readouterr().out
    assert "pass rate 100.0% -> 66.7%, 1 verdicts changed" in out and "banana: pass -> fail" in out
    assert "3 outcomes had been scored by another scorer version" in out
    rescored = TraceStore(tmp_path / "runs.rescored.jsonl").load()
    assert [t.passed for t in rescored] == [True, False, True]
    try:
        main(["rescore", "rs_proj:project", "runs.jsonl"])
        raise AssertionError("overwrote an existing output")
    except SystemExit as e:
        assert "exists" in str(e)


def test_trace_store_paths_and_header_lines(tmp_path):
    tmp = TraceStore(tmp_path / "x.jsonl.tmp")
    assert tmp.path == tmp_path / "x.jsonl.tmp"
    assert TraceStore(tmp_path / "runs").path == tmp_path / "runs" / "traces.jsonl"
    cache = tmp_path / "cache.jsonl"
    t = fd.tracing.Trace("t1", "run", case_id="a")
    cache.write_text(json.dumps({"config": {"k": 1}, "cases": 3}) + "\n" + json.dumps(t.to_dict()) + "\n")
    assert [x.trace_id for x in TraceStore(cache).load()] == ["t1"]
