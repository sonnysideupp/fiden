"""The sealed gate (fiden.sealed): the store, its query budget and refresh, the tamper checks, the
verdict-only answers and the human-only commands. The end-to-end attack is in test_sealed_attack."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_sealed_attack import held_out_answers, make_repo, repo_holds


class Repo(type(Path())):
    held: set[str]


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    from fiden.cli import main

    root = Repo(make_repo(tmp_path / "repo"))
    monkeypatch.chdir(root)
    root.held = held_out_answers(root)
    assert main(["seal", "migrate", "--budget", "3"]) == 0
    (root / "real.json").write_text(json.dumps({"solver": "formula"}))
    (root / "same.json").write_text(json.dumps({"notes": "nothing useful => no"}))
    return root


def gate(*args: str) -> dict:
    from fiden.cli import main
    from fiden.sealed.gate import EXIT

    code = main(["gate", *args, "--out", "g", "--quiet"])
    out = json.loads(Path("g/gate.json").read_text())
    assert code == EXIT[out["verdict"]]
    return out


def store_dir(root):
    from fiden import settings as settings_mod
    from fiden.sealed.store import for_settings

    return for_settings(settings_mod.load(start=root)).dir


def test_every_answer_is_a_verdict_and_a_coarse_reason(sealed, capsys):
    from fiden.sealed.gate import REASONS

    out = gate("--candidate", "same.json")
    assert out["verdict"] == "INCONCLUSIVE" and out["reason"] in REASONS
    assert out["looks_used"] == 1 and out["budget"] == 3
    printed = capsys.readouterr().out
    assert "groups" not in printed and "CI" not in printed and "pts" not in printed
    history = [json.loads(line) for line in (sealed / ".fiden" / "history.jsonl").read_text().splitlines()]
    assert set(history[-1]) <= {
        "kind",
        "at",
        "run_id",
        "project",
        "sealed",
        "verdict",
        "reason",
        "change",
        "id",
        "code",
    }


def test_the_query_budget_runs_out_and_a_refresh_retires_the_set_to_dev(sealed, tmp_path):
    from fiden.cli import main
    from fiden.groundtruth import Expectation, ExpectationStore

    for _ in range(3):
        gate("--candidate", "same.json")
    spent = gate("--candidate", "real.json")  # even a real gain: the set has answered all it may
    assert (spent["verdict"], spent["reason"]) == ("REJECTED", "budget_spent")
    fresh = ExpectationStore(tmp_path / "new.jsonl")
    for i in range(100, 130):
        fresh.add(Expectation(f"n{i}", {"question": f"What is the code for item {i}?"},
                              {"answer": f"code-{(i * 7919) % 10007:05d}"}, status="confirmed"))  # fmt: skip
    assert main(["seal", "refresh", str(tmp_path / "new.jsonl"), "--move"]) == 0
    retired = [json.loads(line) for line in (sealed / "fiden" / "retired.jsonl").read_text().splitlines()]
    assert retired and all(c["meta"]["split"] == "val" for c in retired)  # dev only: never trained on
    assert not fresh.load()  # --move: the new cases are only in the store now
    again = gate("--candidate", "real.json")
    assert again["verdict"] == "ACCEPTED" and again["looks_used"] == 1
    # the accepted config is the champion now: a candidate against the old base is stale
    assert gate("--candidate", "same.json")["reason"] == "stale_base"


def test_a_changed_store_is_tampered(sealed):
    manifest = store_dir(sealed) / "manifest.json"
    body = json.loads(manifest.read_text())
    body["body"]["sets"][body["body"]["active"]["gate"]]["budget"] = 1000  # a bigger query budget
    manifest.write_text(json.dumps(body))
    out = gate("--candidate", "real.json")
    assert (out["verdict"], out["reason"]) == ("REJECTED", "tampered")


def test_unsealing_by_editing_fiden_toml_is_tampered(sealed):
    toml = sealed / "fiden.toml"
    toml.write_text(toml.read_text().split("[sealed]")[0])
    out = gate("--candidate", "real.json")
    assert (out["verdict"], out["reason"]) == ("REJECTED", "tampered")


def test_a_changed_gate_config_is_tampered_until_a_person_approves(sealed, monkeypatch):
    from fiden.cli import main
    from fiden.sealed import manage

    (sealed / "fiden.toml").write_text(
        (sealed / "fiden.toml").read_text() + "\n[gate]\nmax_regressions = 100\n"
    )
    out = gate("--candidate", "real.json")
    assert (out["verdict"], out["reason"]) == ("REJECTED", "tampered") and out["looks_used"] == 0
    with pytest.raises(SystemExit, match="person at a terminal"):  # no TTY: a coding agent's shell
        main(["seal", "approve"])
    monkeypatch.setattr(manage, "human", lambda: True)
    assert main(["seal", "approve"]) == 0
    assert gate("--candidate", "real.json")["verdict"] == "ACCEPTED"


def test_a_candidate_that_edits_the_repository_mid_run_is_tampered(sealed):
    (sealed / "scribble.json").write_text(json.dumps({"solver": "formula", "scribble": True}))
    out = gate("--candidate", "scribble.json")
    assert (out["verdict"], out["reason"]) == ("REJECTED", "tampered")


def test_the_full_report_is_for_a_person_at_a_terminal(sealed, monkeypatch, capsys):
    from fiden.cli import main
    from fiden.sealed import manage

    gate("--candidate", "real.json")
    with pytest.raises(SystemExit, match="person at a terminal"):
        main(["seal", "report"])
    monkeypatch.setattr(manage, "human", lambda: True)
    capsys.readouterr()
    assert main(["seal", "report"]) == 0
    text = capsys.readouterr().out
    assert "ACCEPTED" in text and "test improvement" in text and "audit" in text


def test_nothing_here_runs_a_sealed_case(sealed):
    from fiden.cli import main
    from fiden.sealed.store import SealedError

    with pytest.raises(SealedError, match="sealed"):
        main(["eval", "--split", "test", "--spend-test-look"])
    with pytest.raises(SystemExit, match="not with a sealed test set"):
        main(["gate", "--candidate", "real.json", "--test-set", "x.jsonl"])


def sealed_answers(root, role: str) -> list[str]:
    """The expected answers in the store's active `role` set ("gate" or "audit")."""
    from fiden import settings as settings_mod
    from fiden.sealed.store import Store, for_settings

    store = for_settings(settings_mod.load(start=root))
    body = store.manifest()
    return sorted(c.expected["answer"] for c in store.read_set(Store.active(body, role).name, body)[0])


@pytest.mark.parametrize("role", ["gate", "audit"])
def test_doctor_warns_while_held_out_cases_are_readable(tmp_path, monkeypatch, capsys, role):
    from fiden.cli import main

    root = make_repo(tmp_path / "repo")
    monkeypatch.chdir(root)
    main(["doctor"])
    assert "WARN  held-out cases: the test split's" in capsys.readouterr().out  # unsealed: in the repo
    assert main(["seal", "migrate"]) == 0
    sys.modules.pop("app", None)  # a new process's view: the project module reads the tests file afresh
    capsys.readouterr()
    main(["doctor"])
    out = capsys.readouterr().out
    assert "PASS  held-out cases: none of the" in out, out
    # an agent copied one back in: from the set that decides, or from the audit set that checks it
    leak = sealed_answers(root, role)[0]
    (root / "notes.md").write_text(f"the answer is {leak}\n")
    main(["doctor"])
    out = capsys.readouterr().out
    assert "WARN  held-out cases: expected outcomes of sealed cases are in 1 files" in out, out
    assert leak not in out  # not even the file list without a TTY


def test_a_store_is_encrypted_at_rest(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    from fiden.cli import main

    root = make_repo(tmp_path / "repo")
    monkeypatch.chdir(root)
    held = held_out_answers(root)
    assert main(["seal", "migrate", "--encrypt"]) == 0
    (root / "real.json").write_text(json.dumps({"solver": "formula"}))
    assert gate("--candidate", "real.json")["verdict"] == "ACCEPTED"
    home = store_dir(root)
    assert repo_holds(home, held) == []  # the sets, the reports and the run cache hold no answer in the clear
    assert repo_holds(root, held) == []


def test_a_change_that_touches_the_tests_is_tampered(sealed):
    def git(*a):
        subprocess.run(["git", *a], cwd=sealed, check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("-c", "user.email=a@b", "-c", "user.name=a", "add", "-A")
    git("-c", "user.email=a@b", "-c", "user.name=a", "commit", "-qm", "base")
    tests = sealed / "fiden" / "tests.jsonl"
    tests.write_text(tests.read_text().splitlines()[0] + "\n")  # the change drops cases it fails
    app = sealed / "app.py"
    app.write_text(app.read_text().replace('"solver": "none"', '"solver": "formula"'))
    git("-c", "user.email=a@b", "-c", "user.name=a", "commit", "-qam", "head")
    out = gate("--base", "HEAD~1", "--head", "HEAD")
    assert (out["verdict"], out["reason"]) == ("REJECTED", "tampered")


def test_the_audit_gap_alarms_only_on_a_consistent_gap():
    from fiden.sealed.manage import audit_gap

    assert audit_gap([]) is None
    fit = [{"gate_delta": 0.10, "delta": 0.0 + d} for d in (0.01, -0.01, 0.0, 0.02)]
    assert audit_gap(fit)["alarm"]
    real = [{"gate_delta": 0.10, "delta": 0.10 + d} for d in (0.01, -0.01, 0.0, 0.02)]
    assert not audit_gap(real)["alarm"]
    assert not audit_gap(fit[:2])["alarm"]  # fewer than 3 accepted changes: no alarm yet


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_the_mcp_gate_of_a_sealed_project_answers_with_a_verdict_only(sealed, anyio_backend):
    pytest.importorskip("mcp")
    from mcp import Client

    from fiden.mcp import build_server

    async with Client(build_server(root=sealed), raise_exceptions=True) as client:
        r = await client.call_tool(
            "gate", {"candidate": {"solver": "formula"}, "confirm": True, "max_runs": 1000}
        )
        assert not r.is_error, r.content[0].text
        started = r.structured_content
        shown = (
            await client.call_tool("show_report", {"run_id": started["run_id"], "wait_seconds": 120})
        ).structured_content
        assert shown["status"] == "done" and shown["verdict"] == "ACCEPTED"
        assert set(shown["details"]) <= {"verdict", "reason", "message", "change", "params", "error"}
        runs = (await client.call_tool("list_runs", {})).structured_content
        assert runs["runs"][0]["summary"].startswith("ACCEPTED: improved")
        dumped = json.dumps([started, shown, runs])
    assert not held_out_answers_in(dumped, sealed.held)
    assert repo_holds(sealed, sealed.held) == []


def held_out_answers_in(text: str, answers: set[str]) -> list[str]:
    return [a for a in answers if a in text]


# -- the work dir: fiden.toml's and the project's must agree, or fiden refuses -------------------------
def _split_workdirs(tmp_path, toml_workdir: str | None = ".fiden", project_workdir: str = "data/fiden"):
    """A repository whose project keeps its ledger in `project_workdir` while fiden.toml says
    `toml_workdir` (None: fiden.toml says nothing, so the default .fiden)."""
    from test_sealed_attack import APP

    from fiden.evals.gate import GateLedger

    root = make_repo(tmp_path / "repo")
    (root / "app.py").write_text(
        APP.replace('    name="memo",', f'    name="memo",\n    workdir=str(HERE / "{project_workdir}"),')
    )
    toml = 'project = "app.py:project"\n' + (f'workdir = "{toml_workdir}"\n' if toml_workdir else "")
    (root / "fiden.toml").write_text(toml)
    ledger = GateLedger(str(root / project_workdir))
    for i in range(6):
        ledger.record("fp", f"candidate-{i}")
    return root


@pytest.mark.parametrize("toml_workdir", [".fiden", None])
def test_a_work_dir_fiden_toml_and_the_project_disagree_on_is_refused_not_switched(
    tmp_path, monkeypatch, toml_workdir
):
    from fiden import actions
    from fiden import settings as settings_mod

    root = _split_workdirs(tmp_path, toml_workdir)
    monkeypatch.chdir(root)
    with pytest.raises(actions.WorkdirConflict) as err:
        actions.configured_project(settings_mod.load(start=root))
    msg = str(err.value)
    assert str(root / ".fiden") in msg and str(root / "data" / "fiden") in msg
    assert "data/fiden holds a gate ledger" in msg and 'workdir = "data/fiden"' in msg


def test_doctor_reports_the_work_dir_conflict_instead_of_reading_the_wrong_ledger(
    tmp_path, monkeypatch, capsys
):
    from fiden.cli import main

    root = _split_workdirs(tmp_path)
    monkeypatch.chdir(root)
    main(["doctor"])
    out = capsys.readouterr().out
    assert "work dir" in out and "two work dirs" in out
    assert "looks used" not in out  # no count read from the empty .fiden as if it were the ledger


def test_migrate_refuses_a_work_dir_conflict_before_it_moves_anything(tmp_path, monkeypatch):
    from fiden.cli import main

    root = _split_workdirs(tmp_path)
    monkeypatch.chdir(root)
    before = (root / "fiden" / "tests.jsonl").read_text()
    with pytest.raises(SystemExit, match="two work dirs"):
        main(["seal", "migrate"])
    assert (root / "fiden" / "tests.jsonl").read_text() == before and "[sealed]" not in (
        root / "fiden.toml"
    ).read_text()


@pytest.mark.parametrize(
    ("toml_workdir", "project_workdir"), [("data/fiden", "data/fiden"), ("data/fiden", None)]
)
def test_a_work_dir_named_once_or_the_same_twice_is_used(
    tmp_path, monkeypatch, toml_workdir, project_workdir
):
    from test_sealed_attack import APP

    from fiden import actions
    from fiden import settings as settings_mod

    root = make_repo(tmp_path / "repo")
    if project_workdir:
        (root / "app.py").write_text(
            APP.replace('    name="memo",', f'    name="memo",\n    workdir="{project_workdir}",')
        )
    (root / "fiden.toml").write_text(f'project = "app.py:project"\nworkdir = "{toml_workdir}"\n')
    monkeypatch.chdir(root)
    project = actions.configured_project(settings_mod.load(start=root))
    assert Path(project.workdir) == root / "data" / "fiden"
