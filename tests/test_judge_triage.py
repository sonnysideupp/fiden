import random

from fiden.judge.triage import Plan, Votes, agreement, human_pass_rate, load_votes, make_plan, run_reference
from fiden.tracing.span import Trace


def _t(i, passed):
    return Trace(f"t{i}", "run", inputs={"q": i}, output=f"answer {i}", outcome={"passed": passed})


def test_the_reference_judge_breaks_split_votes_and_resumes(tmp_path):
    calls = []

    def grade(t):
        calls.append(t.trace_id)
        n = calls.count(t.trace_id)
        return (t.trace_id == "t0") or (t.trace_id == "t1" and n == 2), "r"

    traces = [_t(0, True), _t(1, True)]
    votes = run_reference(traces, grade, tmp_path / "ref.jsonl", samples=2, tiebreak=1, workers=1)
    assert votes["t0"].verdicts == [True, True]
    assert votes["t1"].verdicts == [False, True, False] and votes["t1"].majority is False
    before = len(calls)
    run_reference(traces, grade, tmp_path / "ref.jsonl", workers=1)  # resumed: nothing asked again
    assert len(calls) == before and load_votes(tmp_path / "ref.jsonl")["t1"].split


def test_disputed_outputs_are_oversampled_and_weighted():
    traces = [_t(i, True) for i in range(100)]
    votes = {
        f"t{i}": Votes(f"t{i}", "", [i >= 10, i >= 10]) for i in range(100)
    }  # first 10 disagree with prod
    plan = make_plan(traces, votes, n=20, disputed_share=0.5, checks={"t50": False})
    assert plan.strata == {"disputed": 11, "agreed": 89}
    d = [i for i in plan.items if i.stratum == "disputed"]
    assert len(d) == 10 and abs(d[0].weight - 11 / 10) < 1e-9
    assert all(abs(i.weight - 89 / 10) < 1e-9 for i in plan.items if i.stratum == "agreed")


def test_the_weighted_estimate_is_unbiased_for_all_outputs_despite_oversampling():
    rng = random.Random(0)
    n_out, est = 2000, []
    truth_h = {f"t{i}": rng.random() < 0.7 for i in range(n_out)}
    disputed = {f"t{i}" for i in range(n_out) if rng.random() < 0.15}
    # the grader is right 95% of the time on agreed outputs and 50% on disputed ones
    grader = {
        k: (h if rng.random() < (0.5 if k in disputed else 0.95) else not h) for k, h in truth_h.items()
    }
    true_agree = sum(grader[k] == truth_h[k] for k in truth_h) / n_out
    for seed in range(200):
        r = random.Random(seed)
        dis, agr = sorted(disputed), sorted(set(truth_h) - disputed)
        from fiden.judge.triage import PlanItem

        items = [PlanItem(k, k, "disputed", len(dis) / 20) for k in r.sample(dis, 20)]
        items += [PlanItem(k, k, "agreed", len(agr) / 10) for k in r.sample(agr, 10)]
        plan = Plan(items, {"disputed": len(dis), "agreed": len(agr)})
        est.append(agreement(plan, truth_h, grader, "g").value)
    assert abs(sum(est) / len(est) - true_agree) < 0.01  # a naive mean of the 30 labels would be far lower
    assert human_pass_rate(plan, truth_h)[0] > 0.5


def test_review_serves_the_plan_and_tags_labels_with_their_stratum(tmp_path):
    from fiden import settings
    from fiden.judge import LabelStore
    from fiden.judge.triage import PlanItem, key_of
    from fiden.review import App
    from fiden.tracing.store import TraceStore

    traces = [_t(i, True) for i in range(5)]
    TraceStore(tmp_path / "traces.jsonl").save_all(traces)
    (tmp_path / "fiden.toml").write_text('traces = "traces.jsonl"\nlabels = "labels.jsonl"\nworkdir = "wd"\n')
    s = settings.load(tmp_path)
    Plan([PlanItem("t3", key_of(traces[3]), "disputed", 2.0)], {"disputed": 2, "agreed": 3}).save(
        tmp_path / "wd" / "label_plan.json"
    )
    r = App(s)
    assert [x["trace_id"] for x in r.label_queue(n=0)] == ["t3"]  # the plan is served whole, whatever n
    r.add_label({"trace_id": "t3", "passed": False})
    assert next(iter(LabelStore(tmp_path / "labels.jsonl").load().values())).sampled == "triage:disputed"
    assert r.label_queue() == []


def test_the_random_label_queue_never_loads_the_whole_trace_store(tmp_path, monkeypatch):
    from fiden import settings
    from fiden.review import App, TraceIndex
    from fiden.tracing.store import TraceStore

    TraceStore(tmp_path / "traces.jsonl").save_all([_t(i, i % 3 != 0 or None) for i in range(60)])
    (tmp_path / "fiden.toml").write_text('traces = "traces.jsonl"\nlabels = "labels.jsonl"\n')
    monkeypatch.setattr(TraceIndex, "all", lambda self: (_ for _ in ()).throw(AssertionError("loaded all")))
    q = App(settings.load(tmp_path)).label_queue(10, seed=1)
    assert len(q) == 10 and len({x["trace_id"] for x in q}) == 10
