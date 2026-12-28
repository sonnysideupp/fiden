"""A case's split never changes once anything has run on it (`fiden.evals.cases.split`, `recorded`):
adding a near-duplicate that merges groups used to rehash the group and could move a test case into
train."""

from pathlib import Path

import fiden as fd
from fiden.evals.cases import assignments, split

TOPICS = ["refund", "shipping", "invoice", "password", "warranty", "coupon", "address", "upgrade"]


def _cases(n=60):
    return [fd.Case(f"m{i:03d}", {"q": f"question {i}: how do I handle a {TOPICS[i % 8]} for order {i * 7919}?"})
            for i in range(n)]  # fmt: skip


def _near_copy(c: fd.Case, new_id: str) -> fd.Case:
    return fd.Case(new_id, {"q": c.inputs["q"] + " thanks"})


def test_the_pure_split_moves_a_test_case_when_a_near_copy_merges_its_group():
    """The bug the records fix: without them, the unit's hash key is its smallest group id, and a new
    near-copy with a smaller id changes it."""
    cases = _cases()
    before = split(cases)
    moved = 0
    for c in before.test:
        after = split([*cases, _near_copy(c, "a-" + c.id)])
        moved += c.id in {x.id for x in after.train}
    assert moved > 0


def test_recorded_splits_reproduce_the_split_exactly_when_nothing_changed():
    cases = [*_cases(), *(_near_copy(c, f"z{c.id}") for c in _cases()[:6])]  # some merged groups
    first = split(cases)
    again = split(cases, recorded=assignments(first))
    for name in ("train", "val", "test"):  # the same cases, meta and all: the run cache keys on them
        assert [c.to_dict() for c in again[name]] == [c.to_dict() for c in first[name]]


def test_no_recorded_test_case_ever_moves_when_near_duplicates_are_added():
    cases = _cases()
    first = split(cases)
    recorded = assignments(first)
    for c in first.test:
        grown = [*cases, _near_copy(c, "a-" + c.id)]
        after = split(grown, recorded=recorded)
        assert assignments(after)[c.id] == recorded[c.id]  # same split, same group
        assert ("a-" + c.id) in {x.id for x in after.test}  # the copy joins its split
        assert all(assignments(after)[k] == v for k, v in recorded.items())


def test_a_new_case_bridging_recorded_cases_on_two_splits_is_left_out():
    cases = _cases()
    first = split(cases)
    recorded = assignments(first)
    t, tr = first.test[0], first.train[0]
    both = fd.Case("a-both", {"q": "bridge"})
    same = {t.id, tr.id, both.id}  # the new case reads as a near-copy of both (and they of each other)
    after = split([*cases, both], recorded=recorded, text=lambda c: "SAME" if c.id in same else c.inputs["q"])
    assert all(assignments(after)[k] == v for k, v in recorded.items())
    assert both.id not in assignments(after) and both.id in dict(after.excluded)


def test_a_pin_moves_a_recorded_case_only_between_val_and_test():
    cases = _cases()
    first = split(cases)
    recorded = assignments(first)
    t = first.test[0]
    repinned = [fd.Case(c.id, c.inputs, meta={"split": "train"}) if c.id == t.id else c for c in cases]
    assert assignments(split(repinned, recorded=recorded))[t.id][0] == "test"  # never into train
    to_val = [fd.Case(c.id, c.inputs, meta={"split": "val"}) if c.id == t.id else c for c in cases]
    assert assignments(split(to_val, recorded=recorded))[t.id][0] == "val"


def test_a_project_records_its_split_once_it_runs_and_keeps_it(tmp_path):
    cases = _cases()

    def project(cs):
        return fd.Project("rec", lambda cfg: lambda q: "ok", {}, cs, lambda c, o, t: True,
                          workdir=str(Path(tmp_path) / ".fiden"))  # fmt: skip

    p = project(cases)
    before = {c.id for c in p.splits().test}
    assert not (Path(tmp_path) / ".fiden" / "cache" / "runs.sqlite").exists()  # nothing ran: nothing kept
    from fiden.evals.runtime import EvalRuntime

    EvalRuntime(p).run_suite(p.primary, {}, p.splits().val[:2])
    moved_before_records = 0
    for c in p.splits().test:
        grown = project([*cases, _near_copy(c, "a-" + c.id)])
        after = grown.splits()
        assert c.id in {x.id for x in after.test}
        moved_before_records += c.id not in {x.id for x in split(grown.cases).test}
    assert {c.id for c in p.splits().test} == before
    assert moved_before_records > 0  # the records are what kept them
