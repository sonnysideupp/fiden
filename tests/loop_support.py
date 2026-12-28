"""Shared by the loop and worker tests: the example SQL agent as a git-tracked app whose config
lives in agent_config.json, production traffic, and a scripted model."""

import json
import subprocess

import fiden as fd
from fiden import settings
from fiden.loop import Loop, LoopPolicy
from fiden.tracing.store import TraceStore

APP = """
import dataclasses, json, pathlib
{importer}
here = pathlib.Path(__file__).parent
cfg = here / "agent_config.json"
project = dataclasses.replace(
    example,
    base_config=json.loads(cfg.read_text()) if cfg.exists() else example.base_config,
    workdir=str(here / ".fiden"),
)
"""


def model(prompt: str) -> str:
    if "Put each run in one failure type" in prompt:
        n = prompt.count("## Run ")
        known = "type:wrong-filter" in prompt
        return json.dumps([{"run": i, "type": "type:wrong-filter"} if known else
                           {"run": i, "new": "wrong filter", "description": "Filters the wrong rows."}
                           for i in range(n)])  # fmt: skip
    if "share one failure signature" in prompt:
        return json.dumps(
            {"label": "misspelled column", "description": "Queries a column that does not exist."}
        )
    return json.dumps(
        {"expected": {"facts": ["x"]}, "confidence": 0.9}
    )  # drafter; reflect gets nothing useful


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def make_app(tmp_path, monkeypatch, example):
    """`example`: the `example` fixture's copy of the example project, which app.py loads."""
    from example_support import importer

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(APP.format(importer=importer(example)))
    (tmp_path / "agent_config.json").write_text(json.dumps({"instructions": "You write SQLite queries for an "
        "HR database.", "few_shot_k": 0, "max_attempts": 1}, indent=2) + "\n")  # fmt: skip
    (tmp_path / ".gitignore").write_text(".fiden/\n__pycache__/\ntraces.jsonl\nfiden/\n")
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "-c", "user.email=t@example.com", "-c", "user.name=t", "add", ".")
    git(tmp_path, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "start")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "t")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "t@example.com")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "t")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "t@example.com")
    st = settings.Settings(root=tmp_path, project=str(tmp_path / "app.py") + ":project",
                           traces=tmp_path / "traces.jsonl", tests=tmp_path / "fiden" / "tests.jsonl",
                           labels=tmp_path / "fiden" / "labels.jsonl", workdir=tmp_path / ".fiden")  # fmt: skip
    return tmp_path, st


def production(st, n=None, unscored=False):
    """Run the agent on the example's cases as if they were live traffic, appending traces."""
    from fiden.project import load_project

    p = load_project(st.project, fresh=True)
    cases = p.cases[:n] if n else p.cases
    if unscored:
        for t in fd.evaluate(p.build, p.base_config, cases, lambda c, o, t: True).traces:
            t.outcome = {}
            TraceStore(st.traces).save(t)
        return
    fd.evaluate(p.build, p.base_config, cases, p.scorer, store=TraceStore(st.traces))


def loop_for(st, llm=None, policy=None, shipper=None, **kw):
    from fiden.project import load_project

    return Loop(st, lambda: load_project(st.project, fresh=True), llm, policy or LoopPolicy(min_confirmed=6),
                shipper, **kw)  # fmt: skip
