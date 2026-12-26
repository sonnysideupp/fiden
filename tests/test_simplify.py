"""After the search, changed params that don't earn their place are reverted before the gate."""

import proofloop as pl
from proofloop.evals import exact_match
from proofloop.optimize import Candidate, Optimizer, Param, SearchSpace


class Propose:
    """Proposes one fixed config in round 1."""

    name = "fixed"

    def __init__(self, cfg):
        self.cfg = cfg

    def propose(self, state):
        return [Candidate({**state.best.config, **self.cfg}, self.name, "fixed proposal", state.best.key)]


def _project(tmp_path):
    """`a` fixes cases with i % 4 == 1, `b` those with i % 4 == 3; `notes` does nothing."""
    cases = [pl.Case(f"c{i}", {"i": i, "q": f"case {i} " + "w" * i}, expected=i) for i in range(80)]

    def build(cfg):
        def run(i, q):
            ok = i % 2 == 0 or (i % 4 == 1 and cfg["a"]) or (i % 4 == 3 and cfg["b"])
            return i if ok else -1

        return run

    return pl.Project(
        "simplify",
        build,
        {"a": False, "b": False, "notes": ""},
        cases,
        exact_match,
        SearchSpace([Param("a", [False, True]), Param("b", [False, True]), Param("notes", text=True)]),
        code_version="t",
        workdir=str(tmp_path),
    )


def test_a_change_that_does_nothing_is_reverted(tmp_path):
    proposal = {"a": True, "notes": "Always double-check the answer."}
    report = Optimizer(_project(tmp_path), [Propose(proposal)], rounds=1, verbose=False).run()
    assert report.best_config == {"a": True, "b": False, "notes": ""}
    assert report.gate.accepted
    assert any("revert notes" in m and "not needed" in m for m in report.messages)
    assert any(e.candidate.origin == "simplify" for e in report.history)


def test_parts_that_each_help_are_all_kept(tmp_path):
    report = Optimizer(_project(tmp_path), [Propose({"a": True, "b": True})], rounds=1, verbose=False).run()
    assert report.best_config == {"a": True, "b": True, "notes": ""}
    assert sum("kept the change" in m for m in report.messages) == 2


def test_never_reverts_to_the_base_config(tmp_path):
    report = Optimizer(_project(tmp_path), [Propose({"a": True})], rounds=1, verbose=False).run()
    assert report.best_config == {"a": True, "b": False, "notes": ""}
    assert not any(m.startswith("simplify") for m in report.messages)


def test_can_be_turned_off(tmp_path):
    proposal = {"a": True, "notes": "Always double-check the answer."}
    opt = Optimizer(_project(tmp_path), [Propose(proposal)], rounds=1, verbose=False, simplify=False)
    assert opt.run().best_config == {"a": True, "b": False, "notes": proposal["notes"]}
