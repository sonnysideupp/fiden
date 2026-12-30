"""A toy agent with a code-level bug, in a git repository: what the code proposer's tests (and its
smoke run with the real Claude Code CLI) optimize.

The agent answers "which team wins game N?" with the winner, TEAM<N> (a scripted model, no model
call). Before answering, a gate in `gates.py` decides whether the question is too vague to
answer: it asks a clarifying question for every question that mentions "tonight". About half of
the cases do, so the base commit fails about half of them. No configuration parameter reaches the
gate: the `instructions` prompt only goes to the model, and the gate runs first. The fix is in code:
the gate should not fire on a question that is otherwise answerable."""

from __future__ import annotations

import subprocess
from pathlib import Path

PROJECT = """
from pathlib import Path

import fiden as fd

HERE = Path(__file__).parent


def build(config):
    from agent import make  # imported at run time: the run must see this checkout's agent

    return make(config)


cases = [fd.Case(f"case-{i:02d}", {"question": f"Which team wins game {i}{' tonight' if i % 2 else ''}?"},
                 f"TEAM{i}")
         for i in range(N_CASES)]


def exact(case, output, trace):
    ok = output == case.expected
    return fd.Score(float(ok), ok, None if ok else f"expected {case.expected!r}, got {output!r}")


exact.scale = (0.0, 1.0)

space = fd.SearchSpace([fd.Param("instructions", text=True, describe="the model's instructions")])
project = fd.Project("sports", build, {"instructions": "Name the winning team."}, cases, exact,
                     space=space, workers=8, workdir=str(HERE / ".fiden"))
"""

AGENT = '''
import re

import fiden as fd

from gates import needs_clarification


@fd.llm
def model(instructions, question):
    """A scripted model that knows every game's winner: TEAM<n> for game <n>."""
    found = re.search(r"game (\\d+)", question)
    return f"TEAM{found.group(1)}" if found else "I don't know."


def make(config):
    def agent(question):
        if needs_clarification(question):
            return "Could you clarify what you mean? Which game are you asking about?"
        return model(config["instructions"], question)

    return agent
'''

GATES = '''
import fiden as fd

VAGUE = ("tonight",)


@fd.component
def needs_clarification(question: str) -> bool:
    """Whether a question is too vague to answer without asking the user first."""
    q = question.lower()
    return any(word in q for word in VAGUE)
'''

FIXED_GATES = '''
import fiden as fd


@fd.component
def needs_clarification(question: str) -> bool:
    """Whether a question is too vague to answer without asking the user first: only when it is
    empty. A time word ("tonight") does not make a question vague when it names what to answer."""
    return not question.strip()
'''

TOML = """project = "fiden_project.py:project"
workdir = ".fiden"

[optimize.code]
editable = ["gates.py"]
model = "{model}"
"""


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def make_repo(root: Path, model: str, n_cases: int = 80, editable: str = '["gates.py"]') -> Path:
    """The toy project, committed in a new git repository at `root`; returns the repository."""
    root.mkdir(parents=True)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "fiden tests")  # CI runners have no git identity
    git(root, "config", "user.email", "tests@fiden.invalid")
    (root / ".gitignore").write_text(".fiden/\n__pycache__/\n")
    (root / "fiden_project.py").write_text(PROJECT.replace("N_CASES", str(n_cases)))
    (root / "agent.py").write_text(AGENT)
    (root / "gates.py").write_text(GATES)
    (root / "fiden.toml").write_text(TOML.format(model=model).replace('["gates.py"]', editable))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "base")
    return root
