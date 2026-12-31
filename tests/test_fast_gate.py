"""A fast gate: cached base runs reused across gates and optimizers, runs and scoring pipelined under
per-provider limits, the candidate's test groups stopped once the verdict is certain, and a timing
breakdown in every report. Scripted agents and judges only.

Most gates here are paired-v1's: the base phase first, then the candidate stopped early. paired-v2
(the default) interleaves both arms and runs every group, and a re-gate on fresh runs after it has
no alpha left."""

import dataclasses
import json
import threading
import time
import urllib.error

import pytest

import fiden as fd
from fiden import concurrency
from fiden.actions import run_gate
from fiden.evals.gate import GateLedger, project_fingerprint
from fiden.evals.runner import evaluate
from fiden.evals.timing import lines
from fiden.llm import ScriptedChat
from fiden.optimize import Optimizer, ResultCache
from fiden.tracing.span import Trace

V1 = "paired-v1"  # the design these gates are about

CALLS: list[dict] = []


def build(config):
    def agent(q: str, i: int) -> str:
        CALLS.append(dict(config))
        if config.get("good") and not (config.get("bad_on") and i in config["bad_on"]):
            return "right"
        return "right" if i % 7 == 0 else "wrong"

    return agent


def exact(case, output, trace=None):
    return output == "right"


def make_project(tmp_path, n=30, guards=(), trials=1, **kw):
    cases = [fd.Case(f"c{i}", {"q": f"question {i} of {i * 13}", "i": i}) for i in range(n)]
    space = fd.SearchSpace([fd.Param("good", [False, True]), fd.Param("bad_on", [None, (1, 2)])])
    return fd.Project("fast", build, {"good": False, "bad_on": None}, cases, exact, space,
                      fractions=(0.0, 0.0, 1.0), workdir=str(tmp_path / ".fiden"), code_version="v1",
                      trials=trials, guards=list(guards), **kw)  # fmt: skip


@pytest.fixture(autouse=True)
def _clear():
    CALLS.clear()
    concurrency.reset()
    yield
    concurrency.reset()


def test_a_gate_reuses_the_base_runs_any_earlier_gate_made(tmp_path):
    p = make_project(tmp_path)
    first = run_gate(p, {"good": True}, early_stop="off", design=V1)
    assert first.verdict == "ACCEPTED" and first.runs == 60 and first.cached == 0
    CALLS.clear()
    second = run_gate(p, {"good": True, "bad_on": (1, 2)}, early_stop="off", design=V1)
    assert all(c["good"] for c in CALLS)  # not one base run was made again
    base = second.timing["phases"][0]
    assert base["name"] == "gate: base" and base["runs_made"] == 0 and base["runs_reused"] == 30
    assert second.runs == 30 and second.cached == 30
    assert second.to_dict()["timing"]["total"]["runs_reused"] == 30


def test_an_optimizer_and_a_gate_share_runs_and_the_cache_survives_adding_a_case(tmp_path):
    p = make_project(tmp_path)
    Optimizer(p, [], verbose=False, progress=False).run_suite(p.primary, p.base_config, p.splits().test)
    CALLS.clear()
    run_gate(p, {"good": True}, early_stop="off")
    assert not [c for c in CALLS if not c["good"]]
    bigger = make_project(tmp_path, n=31)  # one more case: only it runs on the base config
    CALLS.clear()
    Optimizer(bigger, [], verbose=False, progress=False).run_suite(bigger.primary, bigger.base_config)
    assert [bigger.base_config] == CALLS


def test_the_cache_key_is_the_run_not_the_case_list(tmp_path):
    p = make_project(tmp_path, trials=2)
    cache = ResultCache(p.workdir)
    case = p.cases[0]
    keys = cache.keys(p, p.primary, p.base_config, [case], 2)
    assert len(set(keys.values())) == 2  # one per trial
    other = dataclasses.replace(p, code_version="v2")
    assert cache.keys(other, other.primary, other.base_config, [case], 2) != keys  # code version
    assert cache.keys(p, p.primary, {"good": True, "bad_on": None}, [case], 2) != keys  # config
    judged = dataclasses.replace(p, scorer=lambda c, o, t=None: o == "right")
    assert cache.keys(judged, judged.primary, judged.base_config, [case], 2) != keys  # scorer


def test_runs_that_did_not_happen_are_not_cached(tmp_path):
    p = make_project(tmp_path, n=3)
    cache = ResultCache(p.workdir)
    keys = cache.keys(p, p.primary, p.base_config, p.cases, 1)
    traces = [Trace(f"t{i}", "run", case_id=c.id, meta={"trial": 0},
                    outcome={"unavailable": True} if i == 0 else {"score": 1.0, "passed": True})
              for i, c in enumerate(p.cases)]  # fmt: skip
    assert cache.store(keys, traces) == 2
    hits, _ = cache.lookup(p, p.primary, p.base_config, p.cases)
    assert sorted(cid for cid, _ in hits) == ["c1", "c2"]


def test_results_cached_by_an_earlier_fiden_are_read_and_kept(tmp_path):
    p = make_project(tmp_path, n=4)
    cache = ResultCache(p.workdir)
    traces = [Trace(f"old{c.id}", "run", case_id=c.id, meta={"trial": 0}, outcome={"score": 1.0, "passed": True})
              for c in p.cases]  # fmt: skip
    cache.root.mkdir(parents=True)
    old = cache.root / f"{cache.legacy_key(p, p.primary, p.base_config, p.cases, 1)}.jsonl"
    old.write_text("\n".join([json.dumps(p.base_config)] + [json.dumps(t.to_dict()) for t in traces]) + "\n")
    opt = Optimizer(p, [], verbose=False, progress=False)
    result = opt.run_suite(p.primary, p.base_config, p.cases)
    assert (
        not CALLS and opt.reused == 4 and [t.trace_id for t in result.traces] == [t.trace_id for t in traces]
    )
    assert ResultCache(p.workdir).missing(p, p.primary, p.base_config, p.cases[:2]) == 0  # now per run


def test_cached_runs_are_charged_once_per_optimization(tmp_path):
    p = make_project(tmp_path, n=6)
    Optimizer(p, [], verbose=False, progress=False).run_suite(p.primary, p.base_config)
    opt = Optimizer(p, [], verbose=False, progress=False)
    opt.run_suite(p.primary, p.base_config)
    opt.run_suite(p.primary, p.base_config, p.cases[:3])
    assert opt.reused == 6 and opt.evaluations == 0 and opt.charged == 6


def test_the_gate_stops_once_its_verdict_is_certain_and_it_is_the_full_gates_verdict(tmp_path):
    p = make_project(tmp_path, n=40)
    full = run_gate(p, {"good": True}, early_stop="off", design=V1)
    CALLS.clear()
    early = run_gate(make_project(tmp_path / "b", n=40), {"good": True}, design=V1)  # its default: exact
    assert early.verdict == full.verdict == "ACCEPTED"
    assert early.early.stopped and early.early.decision == "accept" and early.early.mode == "exact"
    assert len([c for c in CALLS if c["good"]]) == early.early.groups_run < 40
    assert "stopped after" in next(c.detail for c in early.checks if c.name == "test improvement")
    assert early.to_dict()["early_stop"]["groups_run"] == early.early.groups_run


def test_a_gate_that_could_not_pass_skips_the_rest_and_the_guards(tmp_path):
    guard = fd.Suite("e2e", [fd.Case(f"g{i}", {"q": "g", "i": i}) for i in range(5)], exact)
    p = make_project(tmp_path, n=40, guards=[guard])
    CALLS.clear()
    run = run_gate(p, {"good": False, "bad_on": (1, 2)}, design=V1)
    # it could not pass, but the groups it ran do not show it worse: can't tell, not rejected
    assert run.verdict == "INCONCLUSIVE" and run.early.decision == "reject" and run.result.undecided
    assert "could not pass on this test set" in run.result.undecided["why"]
    assert not [c for c in CALLS if c.get("bad_on") and len(CALLS) > 40 + run.early.groups_run]
    assert run.not_run >= 2 * 5 and "gate: guards" not in [ph["name"] for ph in run.timing["phases"]]
    assert any(c.name == "guards" and "not run" in c.detail for c in run.checks)
    looks = GateLedger(tmp_path / ".fiden").looks()
    assert [x["fingerprint"] for x in looks] == [project_fingerprint(p)]  # one look, however many batches


def test_sequential_mode_stops_on_clear_evidence_and_reports_its_boundary(tmp_path):
    p = make_project(tmp_path, n=60)
    run = run_gate(p, {"good": True}, early_stop="sequential", design=V1)
    assert run.verdict == "ACCEPTED" and run.early.mode == "sequential" and run.early.stopped
    assert run.early.looks[-1].boundary is not None and run.early.alpha_spent <= 0.05
    assert run.early.groups_run < 60


def test_max_runs_counts_what_the_early_stop_will_actually_need(tmp_path):
    p = make_project(tmp_path, n=40)
    first = run_gate(p, {"good": True}, design=V1)
    assert first.early.stopped
    again = run_gate(p, {"good": True}, max_runs=0, design=V1)  # every run it needs is cached
    assert again.verdict == "ACCEPTED" and again.runs == 0


def test_the_optimizers_gate_is_run_gate(tmp_path):
    p = make_project(tmp_path, n=40)
    p.fractions = (0.3, 0.3, 0.4)
    report = Optimizer(p, [fd.SweepProposer()], verbose=False, progress=False, preflight="off",
                       design=V1).run()  # fmt: skip
    assert report.gate is not None and report.gate.early is not None
    phases = [ph["name"] for ph in report.cost["timing"]["phases"]]
    assert phases[0] == "base (train + val)" and "gate: base" in phases and "gate: candidate" in phases


def test_runs_and_scoring_overlap_as_a_pipeline():
    """A run that finishes goes to the scorers and its worker starts the next run at once. With one
    agent worker, the first run's scorer waits until the next run is under way, which only a pipeline
    lets happen (run-then-score would wait for it in vain). Events, not wall time: never flaky."""
    cases = [fd.Case(f"c{i}", {"i": i}) for i in range(8)]
    started_while_scoring = threading.Event()
    scoring = threading.Event()
    overlapped = []

    def slow_score(case, output, trace=None):
        if case.id == "c0":
            scoring.set()
            overlapped.append(started_while_scoring.wait(timeout=30))
        return True

    def target_of(config):
        def agent(i):
            if i == 1 and scoring.wait(timeout=30):  # the next run, while the first is being scored
                started_while_scoring.set()
            return i

        return agent

    r = evaluate(target_of, {}, cases, slow_score, workers=1, score_workers=2)
    assert [t.case_id for t in r.traces] == [c.id for c in cases]  # in job order
    assert overlapped == [True]  # a run started while the first run was being scored
    assert r.stats["agent_s"] > 0 and r.stats["score_s"] > 0
    serial = evaluate(target_of, {}, cases[:2], lambda case, output, trace=None: True)  # one worker
    assert serial.stats["peak_runs"] == 1


def test_one_worker_runs_everything_in_the_calling_thread():
    seen = set()

    def target_of(config):
        def agent(i):
            seen.add(threading.get_ident())
            return i

        return agent

    def score(case, output, trace=None):
        seen.add(threading.get_ident())
        return True

    evaluate(target_of, {}, [fd.Case(f"c{i}", {"i": i}) for i in range(4)], score)
    assert seen == {threading.get_ident()}  # a target or scorer that is not thread-safe stays safe


def test_provider_limits_halve_on_a_rate_limit_and_grow_back():
    lim = concurrency.AdaptiveLimit("x", 8)
    lim.throttled()
    lim.throttled()
    assert lim.limit == 2 and lim.throttles == 2
    for _ in range(2):
        lim.succeeded()
    assert lim.limit == 3
    for _ in range(100):
        lim.succeeded()
    assert lim.limit == 8
    lim.limit = 1
    order = []

    def call(k):
        with lim:
            order.append(("in", k))
            time.sleep(0.02)
            order.append(("out", k))

    threads = [threading.Thread(target=call, args=(k,)) for k in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(order[i][0] == "in" and order[i + 1] == ("out", order[i][1]) for i in range(0, 6, 2))
    assert lim.peak == 1


def test_provider_defaults_env_and_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("FIDEN_CLAUDE_CODE_WORKERS", "2")
    monkeypatch.setenv("FIDEN_CONCURRENCY_ANTHROPIC", "5")
    assert concurrency.provider_limit("claude-code").maximum == 2
    assert concurrency.provider_limit("anthropic").maximum == 5
    assert (
        concurrency.provider_limit("openai").maximum == 16
        and concurrency.provider_limit("local").maximum == 8
    )
    concurrency.configure({"openai": 3, "claude-code": 9, "runs": 4})
    assert concurrency.provider_limit("openai").maximum == 3
    assert concurrency.provider_limit("claude-code").maximum == 2  # the environment wins over the file
    (tmp_path / "fiden.toml").write_text("[concurrency]\nruns = 4\nlocal = 2\n")
    from fiden import settings

    st = settings.load(path=tmp_path / "fiden.toml")
    assert st.concurrency == {"runs": 4, "local": 2}
    (tmp_path / "bad.toml").write_text("[concurrency]\nruns = 0\n")
    with pytest.raises(ValueError, match="concurrency"):
        settings.load(path=tmp_path / "bad.toml")


def test_a_local_server_takes_the_local_limit_and_a_429_shrinks_it(monkeypatch):
    from fiden.llm import OpenAICompatChat

    chat = OpenAICompatChat("m", "http://localhost:8080/v1")
    assert chat.provider == "local" and OpenAICompatChat("m").provider == "openai"
    llm = __import__("sys").modules["fiden.llm"]
    calls = []

    def urlopen(req, timeout=None):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down", {}, None)

        class R:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": "hi"}}], "usage": {}}).encode()

        return R()

    monkeypatch.setattr(llm, "safe_urlopen", urlopen)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert chat.complete([{"role": "user", "content": "x"}]) == "hi"
    lim = concurrency.provider_limit("local")
    assert lim.throttles == 1 and lim.calls == 2


def test_judge_calls_made_and_cached_are_in_the_timing(tmp_path):
    judge = fd.llm_judge(ScriptedChat(['{"reasoning": "ok", "verdict": "pass", "confidence": 0.9}'] * 50),
                         rubric="says right")  # fmt: skip
    p = dataclasses.replace(make_project(tmp_path, n=6), scorer=judge)
    opt = Optimizer(p, [], verbose=False, progress=False, cache=False)
    with opt.timing.phase("first"):
        opt.run_suite(p.primary, p.base_config)
    with opt.timing.phase("again"):
        opt.run_suite(p.primary, p.base_config)
    first, again = opt.timing.phases["first"], opt.timing.phases["again"]
    assert first.judge_made == 6 and first.judge_cached == 0
    assert again.judge_made == 0 and again.judge_cached == 6  # same outputs: the verdict cache answers


def test_cli_gate_prints_where_the_time_went(tmp_path, monkeypatch, capsys):
    from fiden import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "fast_proj.py").write_text(
        "import fiden as fd\n"
        "def build(config):\n"
        "    return lambda i: 'right' if config['good'] or i % 7 == 0 else 'wrong'\n"
        "def project():\n"
        "    cases = [fd.Case(f'c{i}', {'i': i}) for i in range(40)]\n"
        "    return fd.Project('p', build, {'good': False}, cases, lambda c, o, t=None: o == 'right',\n"
        "                      fd.SearchSpace([fd.Param('good', [False, True])]), fractions=(0.0, 0.0, 1.0),\n"
        "                      code_version='v1')\n"
    )
    (tmp_path / "cand.json").write_text('{"good": true}')
    args = [
        "gate",
        "fast_proj.py:project",
        "--candidate",
        "cand.json",
        "--quiet",
        "--out",
        "g",
        "--design",
        V1,
    ]
    assert cli.main([*args, "--sequential", "--concurrency", "3"]) == 0
    out = capsys.readouterr().out
    assert (
        "STOP  stopped after" in out and "TIME  gate: base:" in out and "40 runs (40 made, 0 reused)" in out
    )
    saved = json.loads((tmp_path / "g" / "gate.json").read_text())
    assert saved["early_stop"]["mode"] == "sequential" and saved["timing"]["phases"]
    assert cli.main([*args, "--no-early-stop"]) == 0
    out = capsys.readouterr().out
    assert "STOP" not in out and "40 runs (0 made, 40 reused)" in out
    with pytest.raises(SystemExit):
        cli.main([*args, "--sequential", "--no-early-stop"])
    assert GateLedger(tmp_path / ".fiden").base_results()  # the base results were kept for preflight


def test_raising_trials_reuses_the_trials_already_made_whatever_the_project_is_called(tmp_path):
    p = make_project(tmp_path)
    first = run_gate(p, {"good": True}, early_stop="off", design=V1)
    assert first.runs == 60 and first.cached == 0
    CALLS.clear()
    more = run_gate(p, {"good": True}, early_stop="off", trials=3, design=V1)
    assert more.cached == 60 and more.runs == 120  # trial 0 of both sides reused; trials 1-2 made
    assert len(CALLS) == 120
    renamed = dataclasses.replace(make_project(tmp_path, trials=3), name="fast-stratified")
    CALLS.clear()
    again = run_gate(
        renamed, {"good": True}, early_stop="off", design=V1
    )  # the name is not the config or the cases
    assert again.cached == 180 and again.runs == 0 and CALLS == []


def test_a_gate_says_why_earlier_runs_of_the_same_configs_were_not_reused(tmp_path):
    p = make_project(tmp_path)
    run_gate(p, {"good": True}, early_stop="off", design=V1)
    moved = dataclasses.replace(p, code_version="v2")
    again = run_gate(moved, {"good": True}, early_stop="off", trials=2, design=V1)
    total = again.timing["total"]
    assert total["runs_made"] == 120 and total["runs_reused"] == 0
    assert total["stale"] == {"code version v1, now v2": 60}
    line = next(x for x in lines(again.timing) if x.startswith("gate: base"))
    assert "30 runs made before were not reused: code version v1, now v2" in line
    CALLS.clear()
    third = run_gate(moved, {"good": True}, early_stop="off", trials=2, design=V1)
    assert third.cached == 120 and not third.timing["total"]["stale"]


def test_runs_not_reused_across_many_code_versions_read_as_one_count(tmp_path):
    """A search over code versions listed "N runs made before were not reused: code version a, now b"
    once per pair of versions, four times on one line of the tau report. Now: one count."""
    p = make_project(tmp_path)
    run_gate(p, {"good": True}, early_stop="off", trials=2, design=V1)  # v1: trials 0 and 1
    run_gate(
        dataclasses.replace(p, code_version="v2"), {"good": True}, early_stop="off", design=V1
    )  # v2: trial 0
    third = run_gate(dataclasses.replace(p, code_version="v3"), {"good": True}, early_stop="off", trials=2,
                     design=V1)  # fmt: skip
    assert third.timing["total"]["stale"] == {"code version v1, now v3": 60, "code version v2, now v3": 60}
    total = next(x for x in lines(third.timing) if x.startswith("total"))
    assert "120 runs made before were not reused (code version changed 2 times)" in total
    assert total.count("not reused") == 1


def strict(case, output, trace=None):  # a fixed judge: stricter on half the cases
    return output == "right" and case.inputs["i"] % 2 == 0


def test_after_a_scorer_change_the_stored_runs_are_scored_again_not_made_again(tmp_path):
    # HOF: a judge that never saw the case's own musts was fixed; making every run again would cost
    # hundreds of agent runs whose outputs do not depend on the judge at all
    p = make_project(tmp_path)
    run_gate(p, {"good": True}, early_stop="off", design=V1)
    CALLS.clear()
    fixed = dataclasses.replace(p, scorer=strict)
    again = run_gate(fixed, {"good": True}, early_stop="off", design=V1)
    total = again.timing["total"]
    assert CALLS == [] and total["runs_made"] == 0 and total["runs_rescored"] == 60
    assert not total["stale"]
    line = next(x for x in lines(again.timing) if x.startswith("gate: base"))
    assert "30 of them re-scored after a scorer change" in line
    fresh = run_gate(dataclasses.replace(make_project(tmp_path / "fresh"), scorer=strict), {"good": True},
                     early_stop="off", design=V1)  # fmt: skip

    def verdicts(g):
        return sorted((t.case_id, t.passed) for r in (g.base_run, g.candidate_run) for t in r.traces)

    assert verdicts(again) == verdicts(fresh) and again.verdict == fresh.verdict  # as if made with it
    CALLS.clear()
    third = run_gate(fixed, {"good": True}, early_stop="off", design=V1)
    assert CALLS == [] and third.cached == 60 and third.timing["total"]["runs_rescored"] == 0
