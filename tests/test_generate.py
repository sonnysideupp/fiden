import itertools
import json

import pytest

from proofloop.evals import Axis, Case, CaseGenerator, covering_array, similarity, split
from proofloop.llm import ScriptedChat

AXES = [
    Axis("round", ["coding", "design", "behavioral"]),
    Axis("stage", ["clarify", "approach", "code", "done"]),
    Axis("move", ["wrong fact", "asks hint", "claims done", "good answer", "off topic"]),
]


def test_covering_array_covers_every_allowed_pair_with_few_rows():
    def allowed(r):
        return not (r["round"] == "behavioral" and r["stage"] == "code")

    rows = covering_array(AXES, allowed=allowed, seed=1)
    assert all(allowed(r) for r in rows)
    seen = {(x.name, r[x.name], y.name, r[y.name]) for r in rows for x, y in itertools.combinations(AXES, 2)}
    for x, y in itertools.combinations(AXES, 2):
        for vx, vy in itertools.product(x.values, y.values):
            if {(x.name, vx), (y.name, vy)} == {("round", "behavioral"), ("stage", "code")}:
                assert (x.name, vx, y.name, vy) not in seen  # the forbidden pair never appears
            else:
                assert (x.name, vx, y.name, vy) in seen
    assert 4 * 5 <= len(rows) < 3 * 4 * 5  # at least the largest pair grid, far below the full product


def test_split_honors_pins_and_rejects_conflicts():
    cases = [Case(f"g{i}", {"t": f"generated case {i}"}, meta={"split": "train"}) for i in range(20)]
    cases += [
        Case(f"r{i}", {"t": f"real moment {i} {'y' * i}"}, meta={"split": "heldout"}) for i in range(40)
    ]
    cases += [Case("t0", {"t": "pinned test"}, meta={"split": "test"})]
    s = split(cases)
    assert {c.id for c in s.train} == {f"g{i}" for i in range(20)}
    assert {c.id for c in s.val + s.test} == {f"r{i}" for i in range(40)} | {"t0"}
    assert "t0" in {c.id for c in s.test} and s.val  # heldout is shared between val and test
    with pytest.raises(ValueError):
        split(
            [
                Case("a", {}, meta={"split": "train"}),
                Case("b", {}, meta={"variant_of": "a", "split": "heldout"}),
            ]
        )
    with pytest.raises(ValueError):
        split([Case("a", {}, meta={"split": "holdout"})])


def _to_case(raw, spec, i):
    if not raw.get("question"):
        raise ValueError("no question")
    return Case(f"gen-{i}", {"question": raw["question"]}, raw.get("answer"))


def test_generator_validates_critiques_and_dedupes():
    gen_replies = [
        json.dumps(
            [
                {"question": "How many trucks for crates of weight three and five?", "answer": 2},
                {"question": ""},  # structurally broken
                {
                    "question": "What is the capital of France, asked by a candidate mid-interview?",
                    "answer": "Paris",
                },
                {
                    "question": "Explain the hash map growth when every element is distinct and large",
                    "answer": "n",
                },
            ]
        )
    ]
    critic = ScriptedChat(
        [json.dumps([{"index": 1, "keep": False, "why": "off topic"}, {"index": 0, "keep": True}])]
    )
    existing = [
        Case("old", {"question": "Explain the hash map growth when every element is distinct and large"})
    ]
    g = CaseGenerator(ScriptedChat(gen_replies), "brief", "schema", _to_case, critic=critic, batch=4)
    out = g.generate([{"move": m} for m in ["a", "b", "c", "d"]], existing, log=lambda m: None)
    assert [c.inputs["question"][:8] for c in out.accepted] == ["How many"]
    reasons = sorted(why.split(":")[0] for _, why in out.rejected)
    assert reasons == ["critic", "duplicate", "structure"]
    c = out.accepted[0]
    assert (
        c.meta["split"] == "train"
        and c.meta["generated"]
        and "generated" in c.tags
        and c.meta["spec"] == {"move": "a"}
    )


def test_generator_survives_unparseable_replies():
    g = CaseGenerator(ScriptedChat(["sorry, no"]), "b", "s", _to_case)
    out = g.generate([{"x": 1}], log=lambda m: None)
    assert not out.accepted and out.rejected[0][1].startswith("generation")


def test_similarity():
    assert similarity("a b c d e f", "a b c d e f") == 1.0
    assert similarity("one two three four", "five six seven eight") == 0.0


def test_dev_pin_never_reaches_test():
    cases = [Case(f"g{i}", {"t": f"generated {i} {'q' * i}"}, meta={"split": "dev"}) for i in range(80)]
    cases += [Case(f"r{i}", {"t": f"real {i} {'r' * i}"}, meta={"split": "test"}) for i in range(10)]
    s = split(cases)
    assert {c.id for c in s.test} == {f"r{i}" for i in range(10)}
    assert s.train and s.val and all(c.id.startswith("g") for c in s.train + s.val)
    # a dev case that copies a test case is dropped, never merged into test
    s2 = split([*cases, Case("copy", {"t": "real 3 rrr"}, meta={"split": "dev"})])
    assert ("copy", "near-copy of a val/test case") in s2.excluded
