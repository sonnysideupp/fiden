"""Component-level testing in a two-agent pipeline: a planner LLM feeds a writer. The writer is
optimized with the planner's recorded output held fixed (replayed), and the end-to-end pipeline is a
guard, so a writer fix that only works on recorded plans cannot pass."""

import proofloop as pl
from proofloop.evals import Case
from proofloop.optimize import Optimizer, Param, SearchSpace, SweepProposer


class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.planner_calls = 0

    @pl.llm(name="planner")
    def plan(self, task: str) -> list[str]:
        self.planner_calls += 1
        return task.split()  # the "plan" is the words of the task

    @pl.component(name="writer")
    def write(self, steps: list[str]) -> str:
        sep = self.cfg["sep"]
        words = [s.upper() for s in steps] if self.cfg["upper"] else steps
        return sep.join(words)

    @pl.agent
    def run(self, task: str) -> str:
        return self.write(self.plan(task))


TASKS = [f"step{i} go now" for i in range(40)]


def expected(task):
    return "-".join(w.upper() for w in task.split())


def test_component_optimization_with_replayed_upstream(tmp_path):
    # Record production traces of the end-to-end pipeline with the current config.
    base = {"sep": " ", "upper": False}
    recorded = {}
    for i, task in enumerate(TASKS):
        with pl.trace(inputs={"task": task}) as t:
            Pipeline(base).run(task)
        recorded[f"c{i}"] = t
    cases = [Case(f"c{i}", {"task": t}, expected(t)) for i, t in enumerate(TASKS)]
    cassettes = {cid: pl.Cassette.from_trace(t, include={"planner"}) for cid, t in recorded.items()}

    planners = []

    def build(cfg):
        p = Pipeline(cfg)
        planners.append(p)
        return p.run

    def scorer(case, output, trace):
        assert trace.find(name="planner")[0].replay == "hit"  # upstream really was replayed
        return 0.5 * ("-" in output) + 0.5 * output.isupper()  # partial credit per property

    e2e = pl.Suite("end-to-end (live planner)", cases[:20], lambda c, o, t: o == c.expected)
    project = pl.Project(
        "pipeline",
        build,
        base,
        cases,
        scorer,
        SearchSpace(
            [
                Param("sep", [" ", "-", ","], component="writer"),
                Param("upper", [False, True], component="writer"),
            ]
        ),
        guards=[e2e],
        cassettes=cassettes,
        replay={"planner"},  # primary suite: the writer is tested on the planner's recorded output
        code_version="test",
        workdir=str(tmp_path),
    )
    report = Optimizer(project, [SweepProposer()], rounds=3, verbose=False).run()

    assert report.best_config == {"sep": "-", "upper": True}
    assert report.gate.accepted
    assert "end-to-end (live planner)" in report.guards
    live = sum(p.planner_calls for p in planners)
    assert live > 0  # the guard ran the planner for real ...
    assert live == 20 * 2  # ... and only the guard did: base + best on 20 end-to-end cases
