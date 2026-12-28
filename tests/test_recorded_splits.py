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


def _store_project(tmp_path, cases):
    return fd.Project("rec", lambda cfg: lambda q: "ok", {}, cases, lambda c, o, t: True,
                      workdir=str(Path(tmp_path) / ".fiden"))  # fmt: skip


def test_runs_without_the_result_cache_record_the_split_too(tmp_path):
    """A split assignment is evidence, not a cached result: `--no-cache` records it as well."""
    from fiden.actions import run_eval
    from fiden.evals.cases import scheme
    from fiden.evals.evidence import EvidenceStore

    cases = _cases()
    p = _store_project(tmp_path, cases)
    run_eval(p, None, "val", cache=False)
    kept = EvidenceStore(p.workdir).split_records(scheme(p.split_salt, p.fractions))
    assert kept == assignments(p.splits())  # every case's split, not only the ones that ran
    for c in p.splits().test:  # so a near-copy added later moves nothing, cache or not
        grown = _store_project(tmp_path, [*cases, _near_copy(c, "a-" + c.id)])
        assert c.id in {x.id for x in grown.splits().test}


def test_reading_the_split_writes_nothing(tmp_path):
    p = _store_project(tmp_path, _cases())
    (Path(tmp_path) / ".fiden").mkdir()
    p.splits()
    assert not (Path(tmp_path) / ".fiden" / "cache").exists()


def test_a_run_whose_split_cannot_be_recorded_is_refused(tmp_path, capsys):
    """A read-only store: fiden says so and runs nothing, rather than run on a split it can't keep."""
    import os
    import stat

    import pytest

    from fiden import cli
    from fiden.errors import SplitsNotRecorded
    from fiden.evals.runtime import EvalRuntime

    p = _store_project(tmp_path, _cases())
    EvalRuntime(p, cache=False).run_suite(p.primary, {}, p.splits().val[:1])  # the store exists now
    db = Path(p.workdir) / "cache" / "runs.sqlite"
    added = _store_project(tmp_path, [*_cases(), fd.Case("new-1", {"q": "a question nobody asked before"})])
    os.chmod(db, stat.S_IRUSR)
    try:
        ran = []
        added.build = lambda cfg: lambda q: ran.append(q) or "ok"
        with pytest.raises(SplitsNotRecorded, match="cannot (read|record) the split"):
            EvalRuntime(added, cache=False).run_suite(added.primary, {}, added.cases)
        assert not ran
        (Path(tmp_path) / "proj.py").write_text(
            "import fiden as fd\n"
            f"cases = [fd.Case(f'n{{i}}', {{'q': f'fresh question {{i}} on {{i * 31}}'}}) for i in range(10)]\n"
            f"project = fd.Project('rec', lambda cfg: lambda q: 'ok', {{}}, cases, lambda c, o, t: True, "
            f"workdir={str(Path(p.workdir))!r})\n"
        )
        code = cli.run(["eval", str(Path(tmp_path) / "proj.py") + ":project", "--no-cache"])
        assert code == 64 and "the split of rec's cases" in capsys.readouterr().err
    finally:
        os.chmod(db, stat.S_IRUSR | stat.S_IWUSR)
