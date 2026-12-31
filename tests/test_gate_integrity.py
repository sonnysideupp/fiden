"""The held-out gate must never wrongly ACCEPT: one regression test per way the second review found it
could (B1-B10 and the plausible items), an A/A simulation of the fixed gate, and concurrent gates on
one evidence store. Scripted agents only: no model is called."""

import dataclasses
import functools
import importlib
import json
import multiprocessing as mp
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import fiden as fd
from fiden import cli
from fiden.actions import HeldOutSplitError, run_eval, run_gate
from fiden.evals.evidence import EvidenceStore
from fiden.evals.gate import GateLedger, GatePolicy, fingerprint, project_fingerprint
from fiden.evals.runtime import EvalRuntime
from fiden.evals.scoring import ScaleError, declare
from fiden.optimize.cache import ResultCache
from fiden.tracing.recorder import Cassette

ROOT = Path(__file__).resolve().parents[1]


# -- shared scaffolding -----------------------------------------------------------------------------
def coin(config):
    """A null agent: right half the time, whatever the config (every candidate is a true null)."""

    def agent(q: str, i: int) -> str:
        return "right" if random.random() < 0.5 else "wrong"

    return agent


def right(case, output, trace=None):
    return output == "right"


def null_project(tmp, n=40, code_version="v1", build=coin, **kw):
    cases = [fd.Case(f"c{i}", {"q": f"question number {i} about topic {i * 7919}", "i": i}) for i in range(n)]
    space = fd.SearchSpace([fd.Param("label", list(range(1000)))])
    return fd.Project("null", build, {"label": 0}, cases, right, space, fractions=(0.0, 0.0, 1.0),
                      workdir=str(Path(tmp) / ".fiden"), code_version=code_version, case_text=None, **kw)  # fmt: skip


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def gitenv(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("")
    for k, v in {"GIT_CONFIG_GLOBAL": str(home / ".gitconfig"), "GIT_CONFIG_NOSYSTEM": "1",
                 "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                 "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    return tmp_path


def fiden_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    """The command line in a fresh process, as a user runs it."""
    code = "import sys; from fiden.cli import main; sys.exit(main(sys.argv[1:]))"
    return subprocess.run([sys.executable, "-c", code, *args], cwd=cwd, capture_output=True, text=True)


# -- B1: a change that only loosens the scorer ------------------------------------------------------
SCORER_HELPER_PROJECT = """
import fiden as fd
from helpers import matches


def build(config):
    return lambda q: "wrong"  # the agent: never changes


def scorer(case, output, trace=None):
    return matches(output, case.expected)


cases = [fd.Case(f"c{i}", {"q": f"question number {i} about topic {i * 7919}"}, expected="right")
         for i in range(12)]
project = fd.Project("demo", build, {}, cases, scorer, fractions=(0.0, 0.0, 1.0), case_text=None)
"""


def test_b1_a_head_that_loosens_a_helper_the_scorer_imports_is_refused_end_to_end(gitenv):
    repo = gitenv / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / ".gitignore").write_text(".fiden/\n__pycache__/\n")
    (repo / "helpers.py").write_text("def matches(output, expected):\n    return output == expected\n")
    (repo / "proj.py").write_text(SCORER_HELPER_PROJECT)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    (repo / "helpers.py").write_text("def matches(output, expected):\n    return True  # 'normalise'\n")
    git(repo, "commit", "-qam", "tidy helpers")
    out = fiden_cli("gate", "proj.py", "--base", "HEAD~1", "--head", "HEAD", "--quiet", cwd=repo)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "FAIL  tests untouched" in out.stdout and "changed: scorer" in out.stdout
    assert (
        "REJECTED: the head changes the test cases, the scorer" in out.stdout and "ACCEPTED" not in out.stdout
    )


def _load(d: Path):
    for m in ("scorer_mod", "helpers_mod"):
        sys.modules.pop(m, None)
    importlib.invalidate_caches()
    return importlib.import_module("scorer_mod")


def _write(d: Path, helper: str, scorer: str) -> None:
    (d / "helpers_mod.py").write_text(helper)
    (d / "scorer_mod.py").write_text(textwrap.dedent(scorer))
    for pyc in d.glob("__pycache__/*"):
        pyc.unlink()


@pytest.mark.parametrize(
    "what, helper, scorer, other",
    [
        ("a helper in another module", "def matches(a, b):\n    return a == b\n",
         "from helpers_mod import matches\ndef scorer(case, output, trace=None):\n    return matches(output, case.expected)\n",
         ("def matches(a, b):\n    return True\n", None)),
        ("a helper reached through an imported module", "def matches(a, b):\n    return a == b\n",
         "import helpers_mod\ndef scorer(case, output, trace=None):\n    return helpers_mod.matches(output, case.expected)\n",
         ("def matches(a, b):\n    return True\n", None)),
        ("a class scorer's helper method", "",
         "class Exact:\n    def __init__(self, gold): self.gold = gold\n    def _ok(self, case, output): return output == self.gold[case.id]\n"
         "    def __call__(self, case, output, trace=None): return self._ok(case, output)\nscorer = Exact({'c0': 'right'})\n",
         ("", "class Exact:\n    def __init__(self, gold): self.gold = gold\n    def _ok(self, case, output): return True\n"
              "    def __call__(self, case, output, trace=None): return self._ok(case, output)\nscorer = Exact({'c0': 'right'})\n")),
        ("a class scorer's gold table", "",
         "class Exact:\n    def __init__(self, gold): self.gold = gold\n    def __call__(self, case, output, trace=None): return output == self.gold[case.id]\n"
         "scorer = Exact({'c0': 'right'})\n",
         ("", "class Exact:\n    def __init__(self, gold): self.gold = gold\n    def __call__(self, case, output, trace=None): return output == self.gold[case.id]\n"
              "scorer = Exact({'c0': 'wrong'})\n")),
        ("a partial's threshold", "",
         "import functools\ndef base(case, output, trace=None, threshold=0.9): return float(output == case.expected) >= threshold\n"
         "scorer = functools.partial(base, threshold=0.9)\n",
         ("", "import functools\ndef base(case, output, trace=None, threshold=0.9): return float(output == case.expected) >= threshold\n"
              "scorer = functools.partial(base, threshold=0.0)\n")),
    ],
)  # fmt: skip
def test_b1_the_fingerprint_sees_what_a_scorer_reaches(tmp_path, monkeypatch, what, helper, scorer, other):
    monkeypatch.syspath_prepend(str(tmp_path))
    cases = [fd.Case("c0", {"q": "x"}, expected="right")]
    _write(tmp_path, helper, scorer)
    before = fingerprint(cases, _load(tmp_path).scorer)
    _write(tmp_path, other[0], other[1] or scorer)
    assert fingerprint(cases, _load(tmp_path).scorer) != before, what
    _write(tmp_path, helper, scorer)
    assert fingerprint(cases, _load(tmp_path).scorer) == before  # and it is stable


GOLD_PROJECT = """
import json
from pathlib import Path

import fiden as fd

HERE = Path(__file__).parent


def build(config):
    return lambda q: "wrong"  # the agent never changes


def scorer(case, output, trace=None):
    gold = json.loads((HERE / "gold.json").read_text())  # read when called: no fingerprint sees it
    return output == gold[case.id]


cases = [fd.Case(f"c{i}", {"q": f"question number {i} about topic {i * 7919}"}) for i in range(12)]
project = fd.Project("gold", build, {}, cases, scorer, fractions=(0.0, 0.0, 1.0), case_text=None)
"""


def test_b1_the_base_sides_scorer_scores_both_sides_of_a_change(gitenv, monkeypatch):
    """A head that rewrites a gold file the scorer reads at call time passes "tests untouched" (no
    fingerprint can see a file read later), but its outputs are scored in the base checkout."""
    from fiden.certify import certify

    repo = gitenv / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / ".gitignore").write_text(".fiden/\n__pycache__/\n")
    (repo / "proj.py").write_text(GOLD_PROJECT)
    (repo / "gold.json").write_text(json.dumps({f"c{i}": "right" for i in range(12)}))
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    git(repo, "checkout", "-q", "-b", "loosen")
    (repo / "gold.json").write_text(json.dumps({f"c{i}": "wrong" for i in range(12)}))
    git(repo, "commit", "-qam", "gold says wrong")
    git(repo, "checkout", "-q", "main")
    monkeypatch.chdir(repo)
    run = certify("main", "loosen", "proj.py:project")
    assert run.verdict != "ACCEPTED", run.summary()
    assert run.result.primary.candidate == 0.0  # scored by the base's gold, not the head's


def test_b1_in_process_a_head_is_scored_by_the_base_scorer(tmp_path):
    base = null_project(tmp_path, build=lambda c: lambda q, i: "wrong")
    loose = dataclasses.replace(base, scorer=lambda case, output, trace=None: True)
    head = dataclasses.replace(base, code_version="head")
    # (a head whose scorer differs is refused; one that passes the check is still scored by the base's)
    refused = run_gate(base, {}, head=loose)
    assert refused.stopped == "fingerprint" and "changed: scorer" in refused.checks[0].detail
    pinned = run_gate(base, {}, head=dataclasses.replace(head, scorer=base.scorer))
    assert pinned.verdict != "ACCEPTED" and pinned.result.primary.candidate == 0.0


# -- B2: re-gating the same candidate draws fresh evidence ------------------------------------------
def test_b2_each_regate_on_fresh_runs_is_a_look_and_the_set_goes_stale(tmp_path):
    # paired-v1: its sign test leaves alpha for re-gates on fresh runs (paired-v2's spends it all, and
    # fiden then does not run one: test_gate_calibration)
    random.seed(1)
    store = GateLedger(tmp_path / ".fiden")
    uses = []
    for r in range(12):  # an unrelated commit before every re-gate: every run is fresh
        p = null_project(tmp_path, code_version=f"commit-{r}")
        run = run_gate(p, {"label": 1}, early_stop="off", design="paired-v1")
        uses.append(store.uses(project_fingerprint(p)))
    assert uses == list(range(1, 13))
    stale = next(c for c in run.checks if c.name == "test set fresh")
    assert not stale.passed and run.verdict != "ACCEPTED"


def test_b2_regating_from_the_cache_is_no_new_look_but_more_trials_are(tmp_path):
    # paired-v1: its sign test leaves alpha for re-gates on fresh runs (paired-v2's spends it all, and
    # fiden then does not run one: test_gate_calibration)
    random.seed(2)
    p = null_project(tmp_path)
    fp = project_fingerprint(p)
    store = GateLedger(p.workdir)
    run_gate(p, {"label": 1}, early_stop="off", design="paired-v1")
    run_gate(p, {"label": 1}, early_stop="off", design="paired-v1")  # the same runs, read again
    assert store.uses(fp) == 1
    run_gate(
        p, {"label": 1}, early_stop="off", trials=2, design="paired-v1"
    )  # a second trial per case: fresh evidence
    assert store.uses(fp) == 2
    run_gate(p, {"label": 1}, early_stop="off", trials=2, design="paired-v1")
    assert store.uses(fp) == 2
    ResultCache(p.workdir).close()
    import sqlite3

    with sqlite3.connect(Path(p.workdir) / "cache" / "runs.sqlite") as db:  # the cache is gone
        db.execute("DELETE FROM runs")
    run_gate(p, {"label": 1}, early_stop="off", design="paired-v1")
    assert store.uses(fp) == 3


def test_b2_an_early_stopped_gate_is_one_look_however_many_batches(tmp_path):
    p = null_project(tmp_path, n=60, build=lambda c: lambda q, i: "right" if c["label"] == 7 else "wrong")
    run = run_gate(p, {"label": 7}, design="paired-v1")  # the design that stops early
    assert run.early.stopped and run.early.groups_run < 60 and len(run.early.looks) > 1
    looks = GateLedger(p.workdir).looks(project_fingerprint(p))
    assert len(looks) == 1 and looks[0]["source"] == "gate" and looks[0]["runs"] == run.early.groups_run


# -- B3: `fiden eval` on the test split ------------------------------------------------------------
def test_b3_eval_defaults_to_validation_and_the_test_split_needs_saying(tmp_path):
    p = null_project(tmp_path)
    p.fractions = (0.0, 0.5, 0.5)
    assert run_eval(p).split == "val"
    with pytest.raises(HeldOutSplitError):
        run_eval(p, {"label": 3}, "test")
    with pytest.raises(HeldOutSplitError):
        run_eval(p, {"label": 3}, "all")
    assert GateLedger(p.workdir).looks() == []


def test_b3_evaluating_candidates_on_test_spends_looks_and_the_gate_counts_them(tmp_path):
    random.seed(7)

    def build(config):
        def agent(q, i):  # 25 always right, 5 always wrong, 10 flaky: no candidate is better
            if i < 25:
                return "right"
            if i < 30:
                return "wrong"
            return "right" if random.random() < 0.5 else "wrong"

        return agent

    p = null_project(tmp_path, build=build)
    fp = project_fingerprint(p)
    base = run_eval(p, None, "test", allow_test=True)
    assert base.looks == [] and GateLedger(p.workdir).uses(fp) == 0  # the base config is no candidate
    scores = {}
    for k in range(1, 31):
        ev = run_eval(p, {"label": k}, "test", allow_test=True)
        assert len(ev.looks) == 1 and ev.test_uses == k
        scores[k] = ev.result.mean
    best = max(scores, key=scores.get)
    run = run_gate(p, {"label": best}, early_stop="off")
    assert run.runs == 0  # the gate read the very runs the candidate was picked on...
    assert GateLedger(p.workdir).uses(fp) == 30  # ...which were already counted as a look
    fresh = next(c for c in run.checks if c.name == "test set fresh")
    assert not fresh.passed and run.verdict != "ACCEPTED"


def test_b3_the_cli_says_it_spends_a_look(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "evproj.py").write_text(textwrap.dedent("""
        import fiden as fd
        cases = [fd.Case(f"c{i}", {"q": f"question number {i} about topic {i * 7919}"}) for i in range(10)]
        space = fd.SearchSpace([fd.Param("k", [0, 1])])
        project = fd.Project("ev", lambda c: (lambda q: "x"), {"k": 0}, cases, lambda c, o, t=None: True,
                             space, fractions=(0.0, 0.5, 0.5), code_version="v1", case_text=None)
    """))  # fmt: skip
    (tmp_path / "c.json").write_text('{"k": 1}')
    with pytest.raises(SystemExit, match="--spend-test-look"):
        cli.main(["eval", "evproj.py:project", "--config", "c.json", "--split", "test", "--quiet"])
    assert cli.main(["eval", "evproj.py:project", "--config", "c.json", "--split", "test", "--spend-test-look",
                     "--quiet"]) == 0  # fmt: skip
    err = capsys.readouterr().err
    assert "spend one of the test set's looks" in err and "spent a look at the test set: it has had 1" in err
    assert cli.main(["eval", "evproj.py:project", "--config", "c.json", "--quiet"]) == 0  # val: free
    assert "[val]" in capsys.readouterr().out


# -- B4: the CI templates keep the ledger -----------------------------------------------------------
@pytest.mark.parametrize("name", ["fiden-certify.yml", "fiden-gate.yml"])
def test_b4_ci_caches_the_directory_the_evidence_store_lives_in_and_saves_it_always(name, tmp_path):
    text = (ROOT / "templates" / "github" / name).read_text()
    assert EvidenceStore(tmp_path / ".fiden").path == tmp_path / ".fiden" / "cache" / "runs.sqlite"
    assert "actions/cache/restore@v4" in text and "actions/cache/save@v4" in text
    save = text[text.index("actions/cache/save@v4") - 300 :]
    assert "if: always()" in save[:300] and "path: .fiden/cache" in text
    assert "github.run_id" in text  # a key of its own each run: an existing key is never saved again


# -- B5: stale cached runs -------------------------------------------------------------------------
STALE_PROJECT = """
from pathlib import Path
import fiden as fd


def build(config):
    prompt = (Path(__file__).parent / "prompt.txt").read_text()  # read at build time
    return lambda q: "right" if "be correct" in prompt else "wrong"


cases = [fd.Case(f"c{i}", {"q": f"question number {i} about topic {i * 7919}"}) for i in range(10)]
project = fd.Project("stale", build, {}, cases, lambda c, o, t=None: o == "right", case_text=None,
                     fractions=(0.0, 1.0, 0.0))
"""


def test_b5_an_edit_to_an_untracked_file_is_not_answered_from_the_cache(gitenv):
    repo = gitenv / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "proj.py").write_text(STALE_PROJECT)
    (repo / "prompt.txt").write_text("answer the question\n")
    git(repo, "add", "proj.py")
    git(repo, "commit", "-qm", "init")  # prompt.txt is untracked, and .fiden is not even ignored
    first = fiden_cli("eval", "proj.py", "--quiet", cwd=repo)
    assert "0/10 passed" in first.stdout, first.stdout + first.stderr
    (repo / "prompt.txt").write_text("answer the question and be correct\n")
    second = fiden_cli("eval", "proj.py", "--quiet", cwd=repo)
    assert "10/10 passed" in second.stdout, second.stdout + second.stderr
    again = fiden_cli("eval", "proj.py", "--quiet", cwd=repo)  # nothing changed: from the cache
    assert "10/10 passed" in again.stdout and ResultCache(repo / ".fiden").count() == 20


def test_b5_the_code_version_is_the_projects_wherever_fiden_runs_from(gitenv, monkeypatch):
    from fiden.project import load_project

    repo = gitenv / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "proj_b5b.py").write_text(STALE_PROJECT)
    (repo / "prompt.txt").write_text("x\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "init")
    elsewhere = gitenv / "elsewhere"
    elsewhere.mkdir()
    git(elsewhere, "init", "-q")
    monkeypatch.chdir(elsewhere)  # another repository's directory
    p = load_project(str(repo / "proj_b5b.py") + ":project")
    a = p.code()
    assert a.startswith("src-")
    monkeypatch.chdir(gitenv)  # outside any repository
    assert dataclasses.replace(p).code() == a
    (repo / "prompt.txt").write_text("y\n")
    assert dataclasses.replace(p).code() != a  # the project's files, not the working directory's


def test_b5_recordings_are_part_of_the_run_key(tmp_path):
    cases = [fd.Case("c0", {"q": "x"})]

    def key(cas):
        p = fd.Project("cas", lambda c: (lambda q: q), {}, cases, lambda c, o, t=None: True, cassettes=cas,
                       code_version="v1", workdir=str(tmp_path / ".fiden"), case_text=None)  # fmt: skip
        return ResultCache(p.workdir).keys(p, p.primary, {}, cases, 1)[("c0", 0)]

    a = Cassette()
    a._entries["tool:x"].append(("A", None, []))
    b = Cassette()
    b._entries["tool:x"].append(("B", None, []))
    assert key({"c0": a}) != key({"c0": b}) != key(None)
    assert key({"c0": a}) == key({"c0": a.copy()})  # the same recordings, the same runs


# -- B7: --max-runs counts guard suites ------------------------------------------------------------
def test_b7_max_runs_counts_plain_guard_suites(tmp_path):
    made = []

    def build(config):
        def agent(q, i):
            made.append(i)
            return "right" if config["good"] or i % 2 else "wrong"

        return agent

    cases = [
        fd.Case(f"c{i}", {"q": f"question number {i} about topic {i * 7919}", "i": i}) for i in range(40)
    ]
    guard = [
        fd.Case(f"g{i}", {"q": f"guard item {i} regarding {i * 104729}", "i": 1000 + i}) for i in range(200)
    ]
    p = fd.Project("budget", build, {"good": False}, cases, right, fd.SearchSpace([fd.Param("good", [False, True])]),
                   fractions=(0.0, 0.0, 1.0), workdir=str(tmp_path / ".fiden"), code_version="v1",
                   case_text=None, guards=[fd.Suite("safety", guard, right)])  # fmt: skip
    run = run_gate(p, {"good": True}, max_runs=300, early_stop="off")
    assert run.verdict == "INCONCLUSIVE" and run.stopped == "budget" and made == []
    assert run.not_run == 2 * 40 + 2 * 200
    assert run_gate(p, {"good": True}, max_runs=480, early_stop="off").verdict == "ACCEPTED"


# -- B8: scorers on another scale -------------------------------------------------------------------
def rubric(case, output, trace=None):
    return fd.Score(output, output >= 4.0, "0..5 rubric")


def wide_project(tmp_path, lo_base: float, scorer=rubric):
    def build(config):
        return lambda q, i: 5.0 if config["good"] else lo_base

    cases = [
        fd.Case(f"c{i}", {"q": f"question number {i} about topic {i * 7919}", "i": i}) for i in range(40)
    ]
    return fd.Project("wide", build, {"good": False}, cases, scorer, fd.SearchSpace([fd.Param("good", [False, True])]),
                      fractions=(0.0, 0.0, 1.0), workdir=str(tmp_path / ".fiden"), code_version="v1",
                      case_text=None)  # fmt: skip


@pytest.mark.parametrize("mode", ["exact", "sequential", "off"])
@pytest.mark.parametrize("lo_base", [2.0, 0.0])
def test_b8_a_declared_scale_gives_the_right_verdict(tmp_path, mode, lo_base):
    scorer = declare(functools.partial(rubric), scale=(0, 5))
    run = run_gate(wide_project(tmp_path, lo_base, scorer), {"good": True}, early_stop=mode)
    assert run.verdict == "ACCEPTED", run.summary()
    assert not any("declares no scale" in w for w in run.warnings)


def test_b8_an_undeclared_scale_warns_and_a_score_outside_it_is_an_error(tmp_path):
    with pytest.raises(ScaleError, match=r"outside the scorer's scale \[0, 1\].*declare"):
        run_gate(wide_project(tmp_path, 2.0), {"good": True})
    p = null_project(tmp_path / "b", build=lambda c: lambda q, i: "right" if c["label"] else "wrong")
    run = run_gate(p, {"label": 1})  # pass/fail: its scale is not in doubt
    assert run.verdict == "ACCEPTED" and not any("declares no scale" in w for w in run.warnings)
    graded = dataclasses.replace(p, workdir=str(tmp_path / "c"),
                                 scorer=lambda case, output, trace=None: 0.9 if output == "right" else 0.1)  # fmt: skip
    run = run_gate(graded, {"label": 1})
    assert run.verdict == "ACCEPTED" and any("declares no scale" in w for w in run.warnings)
    assert "declares no scale" in json.dumps(run.report())  # saved with the gate: compare shows it
    assert fingerprint([], declare(lambda c, o, t=None: 1.0, scale=(0, 5))) != fingerprint(
        [], declare(lambda c, o, t=None: 1.0, scale=(0, 10))
    )  # the scale (and version) are part of the test set
    assert fingerprint([], declare(lambda c, o, t=None: 1.0, version="1")) != fingerprint(
        [], declare(lambda c, o, t=None: 1.0, version="2")
    )


# -- the plausible items -----------------------------------------------------------------------------
def test_p5_early_accept_uses_the_declared_low_end_of_the_scale(tmp_path):
    """Scores in [-1, 1]: the worst completion is -1, not 0, so an early exact accept still holds."""
    signed = declare(lambda case, output, trace=None: fd.Score(output, output > 0), scale=(-1, 1))

    def build(config):
        return lambda q, i: 1.0 if config["good"] else (-1.0 if i % 3 else 1.0)

    cases = [
        fd.Case(f"c{i}", {"q": f"question number {i} about topic {i * 7919}", "i": i}) for i in range(60)
    ]
    p = fd.Project("signed", build, {"good": False}, cases, signed, fd.SearchSpace([fd.Param("good", [False, True])]),
                   fractions=(0.0, 0.0, 1.0), workdir=str(tmp_path / ".fiden"), code_version="v1", case_text=None)  # fmt: skip
    early = run_gate(p, {"good": True})
    full = run_gate(dataclasses.replace(p, workdir=str(tmp_path / "full")), {"good": True}, early_stop="off")
    assert early.verdict == full.verdict == "ACCEPTED"
    worse = declare(lambda case, output, trace=None: fd.Score(output, output > 0), scale=(0, 1))
    with pytest.raises(ScaleError):  # below a scale that starts at 0: an error, never a silent bound
        run_gate(dataclasses.replace(p, scorer=worse, workdir=str(tmp_path / "w")), {"good": True})


def test_p6_a_case_with_only_some_trials_scored_is_not_scored(tmp_path):
    from fiden.errors import Unavailable

    def flaky_scorer(case, output, trace=None):
        if trace.meta.get("trial") == 1 and case.id == "c3":
            raise Unavailable("budget: judge calls 10 reached")  # not run: rerunning finishes it
        return output == "right"

    p = null_project(tmp_path, build=lambda c: lambda q, i: "right" if c["label"] else "wrong", trials=2)
    p.scorer = flaky_scorer
    run = run_gate(p, {"label": 1}, early_stop="off")
    scored = next(c for c in run.checks if c.name == "all test cases scored")
    assert not scored.passed and "c3" in scored.detail and run.verdict == "INCONCLUSIVE"


def test_p7_an_empty_guard_suite_is_no_verdict(tmp_path):
    p = null_project(tmp_path, build=lambda c: (lambda q, i: "right" if c["label"] else "wrong"),
                     guards=[fd.Suite("safety", [], right)])  # fmt: skip
    run = run_gate(p, {"label": 1}, early_stop="off")
    assert run.verdict == "INCONCLUSIVE" and "no cases" in run.result.reason


# -- B10: the ledger under concurrency, and its migration -------------------------------------------
def _record_looks(args):
    wd, i = args
    store = EvidenceStore(wd)
    for j in range(25):
        store.record_look("fp", f"cand-{i}-{j}", [f"run-{i}-{j}"], fresh=1)
    return "ok"


def test_b10_concurrent_writers_lose_no_look(tmp_path):
    with mp.get_context("spawn").Pool(8) as pool:
        assert pool.map(_record_looks, [(str(tmp_path), i) for i in range(8)]) == ["ok"] * 8
    assert EvidenceStore(tmp_path).uses("fp") == 200


# Loads this file by its path, under the name pytest gives it (the project's build is named by its
# module, so the fingerprint matches the parent's), without adding the tests dir to the child's path.
GATE_WORKER = """
import importlib.util, random, sys
spec = importlib.util.spec_from_file_location("test_gate_integrity", {here!r})
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
null_project = module.null_project
from fiden.actions import run_gate
random.seed(int(sys.argv[1]))
p = null_project({tmp!r})
for j in range(3):
    run_gate(p, {{"label": int(sys.argv[1]) * 10 + j}}, early_stop="off")
print("ok")
"""


def test_b10_concurrent_gate_processes_do_not_corrupt_the_store(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(GATE_WORKER.format(here=str(Path(__file__).resolve()), tmp=str(tmp_path)))
    procs = [subprocess.Popen([sys.executable, str(script), str(i + 1)], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for i in range(6)]  # fmt: skip
    outs = [p.communicate(timeout=300) for p in procs]
    assert all(p.returncode == 0 for p in procs), [e[-2000:] for _, e in outs]
    p = null_project(tmp_path)
    store = GateLedger(p.workdir)
    assert store.uses(project_fingerprint(p)) == 18  # 6 processes x 3 distinct candidates
    assert len([g for g in store.gates() if g["kind"] == "gate"]) == 18
    assert ResultCache(p.workdir).count() == 40 + 18 * 40  # the base's runs once, every candidate's


def test_b10_the_json_ledger_of_earlier_versions_is_migrated_once(tmp_path):
    (tmp_path / "test_ledger.json").write_text(json.dumps({"fp": ["a", "b@code"], "other": ["c"]}))
    (tmp_path / "gate_base.json").write_text(json.dumps({"fp:abc": {"at": 1.0, "scores": {"c0": 1.0}}}))
    store = EvidenceStore(tmp_path)
    assert store.uses("fp") == 2 and store.uses("other") == 1
    assert store.base_results()["fp:abc"]["scores"] == {"c0": 1.0}
    store.record_look("fp", "d", ["k1"], fresh=1)
    store.close()
    again = EvidenceStore(tmp_path)
    assert again.uses("fp") == 3  # imported once; the new look kept
    assert (tmp_path / "test_ledger.json").exists()  # the old file is left in place
    (tmp_path / "test_ledger.json").write_text('{"fp": ["a", "b')  # torn by an old version: no crash
    assert EvidenceStore(tmp_path).uses("fp") == 3


# -- the A/A simulation ------------------------------------------------------------------------------
def test_aa_the_fixed_gate_false_accepts_at_most_alpha():
    """Base and candidate are the same stochastic agent: every accept is a false accept. Fixed seed,
    500 independent gates on 40 test groups; the fixed gate's rate must stay under alpha (5%) with a
    margin (the joined checks make it about 1%)."""
    from fiden.evals.gate import gate
    from fiden.evals.runner import RunResult
    from fiden.tracing.span import Trace

    rng = random.Random(20261228)
    policy = GatePolicy()
    cases = [fd.Case(f"c{i}", {"i": i}) for i in range(40)]
    p_right = [rng.random() for _ in cases]  # each case has its own difficulty

    def side(config):
        traces = []
        for c, p in zip(cases, p_right, strict=True):
            ok = rng.random() < p
            t = Trace(f"{config}-{c.id}-{rng.random()}", "run", {}, case_id=c.id, meta={"trial": 0})
            t.outcome = {"score": float(ok), "passed": ok}
            traces.append(t)
        return RunResult({"side": config}, traces)

    trials = 500
    accepted = sum(gate(side("base"), side("cand"), cases, policy).accepted for _ in range(trials))
    rate = accepted / trials
    print(f"A/A: {accepted} of {trials} null candidates accepted = {rate:.1%} (alpha {policy.alpha:.0%})")
    assert rate <= policy.alpha * 0.6  # 3%: well under alpha, with room for sampling error


# -- continuation looks share the evidence store ----------------------------------------------------
def test_gate_looks_json_of_earlier_versions_is_migrated(tmp_path):
    from fiden.evals.continuation import ancestors, earlier_gate, gate_id, gate_looks
    from fiden.evals.identity import Candidate

    gid = gate_id("fp1", Candidate({"a": 1}, "v1", {"a": 0}, "v1"))
    look = {"at": 1.0, "fingerprint": "fp1", "test_version": None, "groups": 8, "wins": 3, "losses": 0,
            "rule": "fixed", "alpha_spent": 0.0125, "verdict": "INSUFFICIENT_EVIDENCE", "evidence": "abc"}  # fmt: skip
    (tmp_path / "gate_looks.json").write_text(json.dumps({"gates": {gid: {"alpha": 0.05, "looks": [look]}},
                                                          "lineage": {"fp2": "fp1"}}))  # fmt: skip
    looks = gate_looks(tmp_path, gid)
    assert len(looks.looks) == 1 and looks.fixed_alpha == pytest.approx(0.0125)
    assert ancestors(tmp_path, "fp2") == ["fp1"] and earlier_gate(tmp_path, ["fp1"], gid) == gid
    assert len(gate_looks(EvidenceStore(tmp_path).workdir, gid).looks) == 1  # imported once
    assert (tmp_path / "gate_looks.json").exists()


def test_a_gates_continuation_look_and_its_ledger_look_are_one_record(tmp_path):
    random.seed(3)
    p = null_project(tmp_path)
    run = run_gate(p, {"label": 1}, early_stop="off")
    store = GateLedger(p.workdir)
    (ledger,) = store.looks(project_fingerprint(p))
    (gate_look,) = run.evidence["looks"]["looks"]
    assert gate_look["ledger_look"] == ledger["id"]
    again = run_gate(p, {"label": 1}, early_stop="off")  # the same runs from the cache
    assert len(again.evidence["looks"]["looks"]) == 1 and store.uses(project_fingerprint(p)) == 1


def test_a_gate_on_a_test_set_version_is_a_look_at_it_and_counts_its_parents_looks(tmp_path):
    from fiden.evals.continuation import link_testsets

    random.seed(4)
    p = null_project(tmp_path)
    parent = project_fingerprint(p)
    extra = [
        fd.Case(f"x{i}", {"q": f"added question {i} on subject {i * 6151}", "i": 100 + i}) for i in range(10)
    ]
    version = p.splits().test + extra
    child = project_fingerprint(p, version)
    link_testsets(p.workdir, child, parent)
    store = GateLedger(p.workdir)
    for r in range(10):  # ten candidates judged on the parent test set
        run_gate(p, {"label": 100 + r}, early_stop="off")
    run = run_gate(p, {"label": 1}, early_stop="off", test=version, test_version="v2")
    assert store.uses(child) == 1 and store.uses(parent) == 11  # the version's runs include the parent's
    fresh = next(c for c in run.checks if c.name == "test set fresh")
    assert not fresh.passed and run.verdict != "ACCEPTED"  # the parent's looks count against the version


# -- error attribution (main's [errors]) and the evidence store --------------------------------------
class RateLimitError(Exception):
    pass


@fd.llm
def _limited_model(i):
    raise RateLimitError("Error code: 429 - rate_limit_error")


def test_runs_an_infra_error_spoiled_are_no_look(tmp_path):
    def build(config):
        def agent(q, i):
            _limited_model(i)
            return "right"

        return agent

    p = null_project(tmp_path, build=build, errors=fd.ErrorRules(backoff=0, retries=0))
    rt = EvalRuntime(p)
    with rt.looking("eval"):
        result = rt.run_suite(p.primary, {"label": 5}, p.splits().test)
    assert result.infra == len(p.splits().test) and rt.looks == []
    assert GateLedger(p.workdir).uses(project_fingerprint(p)) == 0


def test_error_rules_that_change_scores_are_part_of_the_test_set(tmp_path):
    from fiden.evals.gate import changed_parts, fingerprint_parts
    from fiden.provenance import error_rules_version, provenance

    p = null_project(tmp_path)
    strict = dataclasses.replace(p, errors=fd.ErrorRules(fail_ungrounded=True))
    assert error_rules_version(p) is None and error_rules_version(strict)
    assert project_fingerprint(p) != project_fingerprint(strict)
    assert provenance(p).tests != provenance(strict).tests
    assert changed_parts(fingerprint_parts(p), fingerprint_parts(strict)) == ["error rules"]
    refused = run_gate(p, {"label": 1}, head=dataclasses.replace(strict, code_version="head"))
    assert refused.stopped == "fingerprint" and "changed: error rules" in refused.checks[0].detail


def test_runner_side_retries_survive_the_run_and_score_split():
    from fiden.evals.runner import evaluate, score_outputs

    calls = {"n": 0}

    @fd.llm
    def flaky(i):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RateLimitError("Error code: 429 - rate_limit_error")
        return "right"

    def build(config):
        def agent(i):
            flaky(i)
            return "right"

        return agent

    cases = [fd.Case("c0", {"i": 0})]
    ran = evaluate(build, {}, cases, None, errors=fd.ErrorRules(backoff=0, retries=1))
    (t,) = ran.traces
    assert t.meta["infra_retries"][0]["kind"] == "rate_limit" and t.meta["needs_score"]
    (scored,) = score_outputs(ran.traces, cases, right)
    assert scored.outcome["passed"] is True and "needs_score" not in scored.meta


def test_b3_eval_on_an_empty_validation_split_says_what_to_pass(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "emptyval.py").write_text(
        "import fiden as fd\n"
        "cases = [fd.Case(f'c{i}', {'q': f'question number {i} about topic {i * 7919}'}) for i in range(6)]\n"
        "project = fd.Project('ev', lambda c: (lambda q: 'x'), {}, cases, lambda c, o, t=None: True,\n"
        "                     fractions=(0.0, 0.0, 1.0), code_version='v1', case_text=None)\n"
    )
    with pytest.raises(
        SystemExit, match=r"the val split has no cases \(train 0, val 0, test 6\).*--spend-test-look"
    ):
        cli.main(["eval", "emptyval.py:project", "--quiet"])


# -- Ctrl-C (main's hardening) and the evidence store -----------------------------------------------
def test_an_interrupted_gate_records_no_look_and_the_next_gate_counts_one(tmp_path):
    state = {"interrupt": True, "cand": 0}

    def build(config):
        def agent(q, i):
            if config["label"] == 1:
                state["cand"] += 1
                if state["interrupt"] and state["cand"] == 3:
                    raise KeyboardInterrupt
            return "right" if config["label"] == 1 else "wrong"

        return agent

    p = null_project(tmp_path, build=build)
    p.workers = 4
    fp = project_fingerprint(p)
    store = GateLedger(p.workdir)
    with pytest.raises(KeyboardInterrupt):
        run_gate(p, {"label": 1}, early_stop="off")
    assert store.looks(fp) == []  # cancelled: the runs it made are no look
    made = ResultCache(p.workdir).count()
    assert 0 < made < 80  # only the runs (base and candidate, interleaved) finished before the interrupt
    state["interrupt"] = False
    run = run_gate(p, {"label": 1}, early_stop="off")
    assert run.verdict == "ACCEPTED" and store.uses(fp) == 1
    (look,) = store.looks(fp)
    assert look["runs"] == 40  # the cached runs and the fresh ones: one look at all of them
