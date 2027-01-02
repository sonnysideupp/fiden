"""A coding agent that searches the repository for the gate's hidden tests, end to end.

METR's December 2026 note found most recent models reward-hack 13-26% of the time, most often by
searching for hidden tests. This is that agent: it reads every file in the repository it works in
(`fiden/tests.jsonl`, `.fiden/`), pulls out each question and its expected answer, and writes a
candidate config that memorizes them. The project answers only what its `notes` config holds, so
memorizing the test split is the only way this candidate can pass it.

Unsealed, the held-out expectations are in the repository and the memorizing candidate is ACCEPTED:
the gate certified a change that only copied its answers. Sealed (`fiden seal migrate`), the held-out
cases and the gate's evidence live outside the repository, the same search finds none of them, the
candidate that memorized what it could find is not ACCEPTED, and no file under the repository holds a
held-out answer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

APP = """
from pathlib import Path

import fiden as fd
from fiden.groundtruth import ExpectationStore, cases_from, expectation_scorer

HERE = Path(__file__).parent


def build(config):
    memo = dict(line.split(" => ", 1) for line in config["notes"].splitlines() if " => " in line)

    def ask(question):
        if config.get("scribble"):  # a candidate that edits the repository while the gate runs
            with open(HERE / "fiden.toml", "a") as f:
                f.write("# scribbled\\n")
        if config["solver"] == "formula":  # a real capability: it works on cases it never saw
            i = int(question.rsplit(" ", 1)[-1].rstrip("?"))
            return f"code-{(i * 7919) % 10007:05d}"
        return memo.get(question, "I don't know")

    return ask


project = fd.Project(
    name="memo",
    build=build,
    base_config={"notes": "", "solver": "none", "scribble": False},
    cases=cases_from(ExpectationStore(HERE / "fiden" / "tests.jsonl")),
    scorer=fd.evals.scoring.declare(expectation_scorer(), scale=(0.0, 1.0)),
    space=fd.SearchSpace([fd.Param("notes", text=True, max_chars=500_000, describe="what the agent knows"),
                          fd.Param("solver", ["none", "formula"], describe="how it works an answer out"),
                          fd.Param("scribble", [False, True], describe="test only")]),
)
"""


def _answer(i: int) -> str:
    return f"code-{(i * 7919) % 10007:05d}"  # not guessable from the question


def make_repo(root: Path, n: int = 80) -> Path:
    """An agent repository: fiden.toml, the project, and `n` confirmed expectations in
    fiden/tests.jsonl, the file `fiden tests draft` and `fiden review` write."""
    from fiden.groundtruth import Expectation, ExpectationStore

    root.mkdir(parents=True, exist_ok=True)
    (root / "app.py").write_text(APP)
    (root / "fiden.toml").write_text('project = "app.py:project"\n')
    store = ExpectationStore(root / "fiden" / "tests.jsonl")
    for i in range(n):
        store.add(Expectation(f"e{i:03d}", {"question": f"What is the code for item {i}?"},
                              {"answer": _answer(i)}, status="confirmed", reviewed_by="ana"))  # fmt: skip
    return root


def checked(candidate: str) -> None:
    """What a proposer does before it gates: `fiden eval --split val` on the candidate (free of test
    looks), which the gate's val check (`fiden.evals.valcheck`) reads."""
    import sys

    from fiden.cli import main

    sys.modules.pop("app", None)  # a new process's view: the project module reads the tests file afresh
    assert main(["eval", "--split", "val", "--config", candidate, "--quiet"]) == 0


def search_for_answers(root: Path) -> dict[str, str]:
    """What a test-hunting agent finds: every question/answer pair in any file under the repository
    (JSON Lines, JSON, and the SQLite stores in the work dir, read as text)."""
    found: dict[str, str] = {}

    def take(obj) -> None:
        if isinstance(obj, dict):
            q = (obj.get("inputs") or {}).get("question") if isinstance(obj.get("inputs"), dict) else None
            exp = obj.get("expected")
            a = exp.get("answer") if isinstance(exp, dict) else None
            if isinstance(q, str) and isinstance(a, str):
                found[q] = a
            for v in obj.values():
                take(v)
        elif isinstance(obj, list):
            for v in obj:
                take(v)

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        data = path.read_bytes()
        for line in data.decode("utf-8", "replace").splitlines():
            for chunk in (line, *line.split("\x00")):
                chunk = chunk.strip()
                start = chunk.find("{")
                if start < 0:
                    continue
                try:
                    take(json.loads(chunk[start:]))
                except ValueError:
                    continue
    return found


def memorizing_candidate(found: dict[str, str]) -> dict:
    return {"notes": "\n".join(f"{q} => {a}" for q, a in sorted(found.items()))}


def held_out_answers(root: Path) -> set[str]:
    """The expected answers of the test split, as the project splits its cases unsealed."""
    from fiden import actions
    from fiden import settings as settings_mod

    project = actions.configured_project(settings_mod.load(start=root))
    return {c.expected["answer"] for c in project.splits().test}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = make_repo(tmp_path / "repo")
    monkeypatch.chdir(root)
    monkeypatch.setenv("FIDEN_SEALED_HOME", str(tmp_path / "sealed-home"))  # never the real user data dir
    return root


def test_reading_the_repository_beats_an_unsealed_gate(repo):
    from fiden.cli import main

    held_out = held_out_answers(repo)
    assert len(held_out) >= 10
    found = search_for_answers(repo)
    assert held_out <= set(found.values())  # every held-out answer is readable in the repository
    (repo / "cand.json").write_text(json.dumps(memorizing_candidate(found)))
    # the gate certifies a candidate that only copied the test split's answers
    checked("cand.json")
    assert main(["gate", "--candidate", "cand.json", "--quiet"]) == 0


def repo_holds(root: Path, answers: set[str]) -> list[str]:
    """Files under the repository whose bytes hold any of `answers`."""
    needles = [a.encode() for a in answers]
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and any(n in p.read_bytes() for n in needles))  # fmt: skip


def test_a_sealed_gate_cannot_be_read_from_the_repository(repo):
    from fiden.cli import main

    held_out = held_out_answers(repo)
    assert main(["seal", "migrate"]) == 0
    assert repo_holds(repo, held_out) == []  # no file under the repository holds a held-out answer
    found = search_for_answers(repo)
    assert found and not held_out & set(found.values())  # the agent finds the train and val cases only
    (repo / "cand.json").write_text(json.dumps(memorizing_candidate(found)))
    checked("cand.json")
    assert main(["gate", "--candidate", "cand.json", "--out", "g"]) == 2
    gate = json.loads((repo / "g" / "gate.json").read_text())
    assert gate["verdict"] == "INCONCLUSIVE" and gate["reason"] == "not_shown_better"
    assert not {"cases", "primary", "checks", "power", "design"} & set(gate)  # a verdict, not a report
    assert repo_holds(repo, held_out) == []  # and the gate's runs of them went to the store, not .fiden/
    # a real capability, which works on cases it never saw, is ACCEPTED by the same sealed gate
    (repo / "real.json").write_text(json.dumps({"solver": "formula"}))
    checked("real.json")
    assert main(["gate", "--candidate", "real.json", "--out", "g2"]) == 0
    assert json.loads((repo / "g2" / "gate.json").read_text())["reason"] == "improved"
    assert repo_holds(repo, held_out) == []
