"""The sealed gate (fiden.sealed): the store, its query budget and refresh, the tamper checks, the
verdict-only answers and the human-only commands. The end-to-end attack is in test_sealed_attack."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_sealed_attack import checked, held_out_answers, make_repo, repo_holds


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
    for candidate in ("real.json", "same.json"):  # on val first, as the gate's val check asks
        checked(candidate)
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
    # the retired cases are validation cases now: a val result from before the refresh no longer counts
    with pytest.raises(SystemExit, match="no recorded validation result"):
        main(["gate", "--candidate", "real.json", "--quiet"])
    for candidate in ("real.json", "same.json"):
        checked(candidate)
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
    # gated unchecked (its val run would scribble before the gate): the override, on the record
    out = gate("--candidate", "scribble.json", "--skip-val-check")
    assert (out["verdict"], out["reason"]) == ("REJECTED", "tampered")
    assert out["val_check"] == {"status": "missing", "skipped": True, "base": out["val_check"]["base"]}


def test_the_full_report_is_for_a_person_at_a_terminal(sealed, monkeypatch, capsys):
    from fiden.cli import main
    from fiden.sealed import manage

    gate("--candidate", "real.json")
    with pytest.raises(SystemExit, match="person at a terminal") as refused:
        main(["seal", "report"])
    # where to run it instead, and that an agent's shell (Claude Code's `!` prefix too) is not a terminal
    assert "in a separate terminal window" in str(refused.value) and "Claude Code's `!` prefix" in str(
        refused.value
    )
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
    checked("real.json")
    assert gate("--candidate", "real.json")["verdict"] == "ACCEPTED"
    home = store_dir(root)
    assert repo_holds(home, held) == []  # the sets, the reports and the run cache hold no answer in the clear
    assert repo_holds(root, held) == []


def test_a_store_sealed_in_the_clear_is_encrypted_in_place_with_the_command_status_gives(sealed, monkeypatch,
                                                                                         capsys):  # fmt: skip
    pytest.importorskip("cryptography")
    from fiden import settings as settings_mod
    from fiden.cli import main
    from fiden.sealed import manage, store

    assert gate("--candidate", "real.json")["verdict"] == "ACCEPTED"  # a report, and runs in the work dir
    home = store_dir(sealed)
    assert repo_holds(home, sealed.held)  # in the clear
    capsys.readouterr()
    assert main(["seal", "status"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    # cryptography is installed: no install step, the exact command
    assert first.endswith("(not encrypted: encrypt it in place with `fiden seal migrate --encrypt`)"), first
    with monkeypatch.context() as mp:  # without it: the install step first, then the same command
        mp.setattr(store, "can_encrypt", lambda: False)
        note = manage.encryption_note({"encrypted": False})
        assert "fiden[seal]" in note and note.endswith(
            "then `fiden seal migrate --encrypt` encrypts it in place"
        )
    with pytest.raises(SystemExit, match="sealed already"):
        main(["seal", "migrate", "--encrypt", "--budget", "5"])  # a policy is set when first sealed
    # interrupted after the manifest commits: the next run finishes the job
    real = store.os.replace

    def dies(src, dst):
        if str(src).endswith(".encrypting"):
            raise KeyboardInterrupt
        return real(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(store.os, "replace", dies)
        with pytest.raises(KeyboardInterrupt):
            main(["seal", "migrate", "--encrypt"])
    assert list(home.glob("*/*.encrypting"))
    assert main(["seal", "migrate", "--encrypt"]) == 0
    assert "encrypted sealed store" in capsys.readouterr().out
    assert (
        not list(home.glob("*/*.encrypting"))
        and not (home / "work").exists()
        and (home / "work.bin").is_file()
    )
    assert repo_holds(home, sealed.held) == []  # sets, reports and the work dir: none in the clear now
    assert all(
        f.read_bytes().startswith(b"FSE1") for f in [*home.glob("sets/*.bin"), *home.glob("reports/*.bin")]
    )
    assert main(["seal", "migrate", "--encrypt"]) == 0 and "encrypted already" in capsys.readouterr().out
    assert store.for_settings(settings_mod.load(start=sealed)).manifest()["encrypted"] is True
    # and it still judges, and the person's report from before reads
    checked("same.json")
    assert gate("--candidate", "same.json")["reason"] == "stale_base"
    monkeypatch.setattr(manage, "human", lambda: True)
    capsys.readouterr()
    assert (
        main(
            [
                "seal",
                "report",
                next(
                    g["run"] for g in store.for_settings(settings_mod.load(start=sealed)).manifest()["gates"]
                ),
            ]
        )
        == 0
    )
    assert "ACCEPTED" in capsys.readouterr().out
    assert repo_holds(home, sealed.held) == []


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

    checked("real.json")  # {"solver": "formula"}: on val first, as the gate's val check asks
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
        assert set(shown["details"]) <= {
            "verdict",
            "reason",
            "message",
            "change",
            "params",
            "error",
            "val_check",
        }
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


# -- migrate purges held-out runs from every fiden cache in the work dir ------------------------------
def test_migrate_moves_held_out_runs_out_of_the_sandbox_and_every_work_dir_file(tmp_path, monkeypatch):
    from test_sealed_attack import repo_holds

    from fiden import actions
    from fiden import settings as settings_mod
    from fiden.cli import main
    from fiden.evals.runner import evaluate
    from fiden.sandbox import Sandbox
    from fiden.sealed.store import for_settings

    root = make_repo(tmp_path / "repo")
    monkeypatch.chdir(root)
    held = held_out_answers(root)
    project = actions.configured_project(settings_mod.load(start=root))
    test_ids = {c.id for c in project.splits().test}
    # production traffic of every case, answered: the sandbox built from it holds the held-out answers
    prod = evaluate(
        project.build, {**project.base_config, "solver": "formula"}, project.cases, project.scorer
    ).traces
    sb = Sandbox(root / ".fiden" / "sandbox")
    sb.add(prod)
    sb.save()
    (root / ".fiden" / "gate-old").mkdir()
    (root / ".fiden" / "gate-old" / "report.html").write_text(
        f"<td>{sorted(held)[0]}</td>"
    )  # an unsealed gate's report
    assert repo_holds(root, held)
    assert main(["seal", "migrate"]) == 0
    assert repo_holds(root, held) == []
    kept = [
        json.loads(line)["case_id"]
        for line in (root / ".fiden" / "sandbox" / "runs.jsonl").read_text().splitlines()
    ]
    assert kept and not set(kept) & test_ids  # the train and val runs stay, the held-out ones left
    assert (
        not {v["case"] for v in Sandbox(root / ".fiden" / "sandbox").manifest["traces"].values()} & test_ids
    )
    work = for_settings(settings_mod.load(start=root)).workdir
    moved = [
        json.loads(line)["case_id"] for line in (work / "sandbox" / "runs.jsonl").read_text().splitlines()
    ]
    assert set(moved) == test_ids & {t.case_id for t in prod}
    assert (work / "from-workdir" / ".fiden" / "gate-old" / "report.html").exists()


# -- leaks: scanned whole, everywhere an agent could read them -----------------------------------------
def test_the_leak_scan_reads_large_files_sqlite_and_escaped_json_and_says_what_it_read(tmp_path):
    import os
    import sqlite3

    from fiden.evals.cases import Case
    from fiden.sealed import leaks

    answer = 'say "yes" - café'
    found = leaks.needles([Case("c", {}, {"answer": answer})])
    d = tmp_path / "d"
    d.mkdir()
    (d / "big.log").write_bytes(b"x" * (25 << 20) + answer.encode())  # over the old 20 MB limit
    split = leaks.CHUNK - 4  # the answer straddles two chunks
    (d / "split.bin").write_bytes(b"y" * split + answer.encode() + b"z" * 10)
    con = sqlite3.connect(d / "runs.sqlite")
    con.execute("CREATE TABLE runs (trace TEXT)")
    con.execute("INSERT INTO runs VALUES (?)", (json.dumps({"expected": {"answer": answer}}),))
    con.commit()
    con.close()
    (d / "transcript.jsonl").write_text(
        json.dumps({"tool_result": json.dumps({"answer": answer})}) + "\n"
    )  # twice escaped
    (d / "clean.txt").write_text("nothing here")
    locked = d / "locked.txt"
    locked.write_text(answer)
    os.chmod(locked, 0)
    try:
        sc = leaks.scan([d], found, relative_to=d)
    finally:
        os.chmod(locked, 0o600)
    assert sc.hits == ["big.log", "runs.sqlite", "split.bin", "transcript.jsonl"]
    if os.geteuid() != 0:
        assert sc.unreadable == ["locked.txt"] and "1 could not be read (locked.txt)" in sc.summary()
    assert sc.files == 5 and sc.bytes > 25 << 20 and "MB" in sc.summary()


def test_deny_rules_are_absolute_or_home_relative_never_project_anchored(tmp_path, monkeypatch):
    from fiden.sealed import leaks

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home" / ".claude" / "projects").mkdir(parents=True)
    assert leaks.deny_rule(tmp_path / "home" / ".claude" / "projects") == "Read(~/.claude/projects/**)"
    assert leaks.deny_rule(Path("/opt/sealed")) == "Read(//opt/sealed/**)"
    assert leaks.claude_code_key(Path("/Users/a/my_repo.v2")) == "-Users-a-my-repo-v2"


def _transcripts(home: Path, root: Path, answer: str) -> None:
    """A Claude Code session and a Codex session in `root` that read a held-out answer, and a Codex
    session in another repository that did too (not this repository's)."""
    from fiden.sealed import leaks

    cc = home / ".claude" / "projects" / leaks.claude_code_key(root.resolve())
    cc.mkdir(parents=True)
    (cc / "s1.jsonl").write_text(
        json.dumps({"type": "user", "content": f"the tests file says {answer}"}) + "\n"
    )
    day = home / ".codex" / "sessions" / "2027" / "01" / "01"
    day.mkdir(parents=True)
    for name, cwd in (("rollout-a.jsonl", str(root.resolve())), ("rollout-b.jsonl", "/elsewhere")):
        meta = {"type": "session_meta", "payload": {"cwd": cwd}}
        (day / name).write_text(json.dumps(meta) + "\n" + json.dumps({"output": answer}) + "\n")


def test_doctor_finds_held_out_answers_in_coding_agent_transcripts(sealed, tmp_path, monkeypatch, capsys):
    from fiden.cli import main

    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    _transcripts(home, sealed, sorted(sealed.held)[0])
    (sealed / ".claude").mkdir()
    evals = tmp_path / "eval-runs"  # an eval harness's own run dir, outside the repository
    evals.mkdir()
    (evals / "suite_meta.json").write_text(json.dumps({"c": {"expected": sorted(sealed.held)[1]}}))
    with open(sealed / "fiden.toml", "a") as f:
        f.write(f'scan = ["{evals}"]\n')  # (fiden.toml ends in its [sealed] table)
    main(["doctor"])
    out = capsys.readouterr().out
    assert "agent transcripts: expected outcomes of sealed cases are in coding agents' transcripts" in out
    assert "Claude Code: 1 files; Codex: 1 files" in out  # the other repository's session is not this one's
    assert "WARN  agent access: Claude Code may read what holds held-out answers" in out
    held_line = next(line for line in out.splitlines() if "held-out cases:" in line)
    assert "expected outcomes of sealed cases are in 1 files" in held_line and "(read " in held_line
    assert f"[sealed] scan: {evals}" in (main(["seal", "status"]) or capsys.readouterr().out)


def test_seal_status_and_setup_deny_the_store_and_the_transcripts(sealed, tmp_path, monkeypatch, capsys):
    from fiden.cli import main
    from fiden.sealed.store import home as sealed_home

    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    _transcripts(home, sealed, "nothing held out")
    store_rule = f"Read(/{sealed_home().as_posix()}/**)"
    assert main(["seal", "status"]) == 0
    out = capsys.readouterr().out
    assert (
        json.dumps(store_rule) in out
        and '"Read(~/.claude/projects/**)"' in out
        and '"Read(~/.codex/sessions/**)"' in out
    )
    settings = sealed / ".claude" / "settings.local.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"permissions": {"deny": ["Read(./.env)"]}, "model": "x"}))
    assert main(["setup", "--agent", "claude-code", "--no-skills", "--no-mcp"]) == 0
    out = capsys.readouterr().out
    assert "deny" in out and store_rule in out  # what it wrote, printed
    deny = json.loads(settings.read_text())["permissions"]["deny"]
    assert deny[0] == "Read(./.env)" and store_rule in deny and "Read(~/.claude/projects/**)" in deny
    assert json.loads(settings.read_text())["model"] == "x"
    assert main(["setup", "--agent", "claude-code", "--no-skills", "--no-mcp"]) == 0
    assert "unchanged" in capsys.readouterr().out
    main(["doctor"])
    assert "PASS  agent access: Claude Code is denied reading" in capsys.readouterr().out
    assert main(["setup", "--agent", "claude-code", "--no-skills", "--no-mcp", "--uninstall"]) == 0
    assert json.loads(settings.read_text())["permissions"]["deny"] == ["Read(./.env)"]
