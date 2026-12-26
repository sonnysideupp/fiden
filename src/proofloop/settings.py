"""`proofloop.toml`: one file that says where everything for a project lives, so commands need no paths.

    project = "app.py:project"         # the Project (module:attr or file.py:attr)
    traces = "traces/prod.jsonl"         # production traces to draft tests from and to label
    tests = "proofloop/tests.jsonl"      # drafted and confirmed expected outcomes
    labels = "proofloop/labels.jsonl"    # human pass/fail labels on judged outputs
    checks = "proofloop_checks.json"     # deterministic checks
    workdir = ".proofloop"               # caches, gate ledger, run history

    [draft]
    llm = "anthropic:claude-sonnet-5-5"
    brief_file = "docs/agent_policy.md"  # or brief = "..."
    blind = false

    [review]
    port = 8765
    by = "your-name"

Paths are relative to the file. Commands look for it in the current directory and its parents;
explicit command-line arguments always win."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

FILENAME = "proofloop.toml"

TEMPLATE = """# proofloop project file. Paths are relative to this file.
project = "app.py:project"
traces = "traces/prod.jsonl"
tests = "proofloop/tests.jsonl"
labels = "proofloop/labels.jsonl"
checks = "proofloop_checks.json"
workdir = ".proofloop"
# Output keys that carry the answer (a grader's reward, the expected actions): kept from reviewers
# and drafters, who would otherwise just copy them.
# redact = ["reward", "expected_actions"]

[draft]
llm = "anthropic:claude-sonnet-5-5"
# brief_file = "docs/agent_policy.md"
blind = false

[review]
port = 8765
by = "{by}"
"""


@dataclass
class Settings:
    root: Path = field(default_factory=Path.cwd)
    project: str | None = None
    traces: Path | None = None
    tests: Path = Path("proofloop/tests.jsonl")
    labels: Path = Path("proofloop/labels.jsonl")
    checks: Path = Path("proofloop_checks.json")
    workdir: Path = Path(".proofloop")
    draft_llm: str | None = None
    draft_brief: str = ""
    draft_blind: bool = False
    review_port: int = 8765
    review_by: str = "human"
    redact: tuple[str, ...] = ()  # output keys people and drafters must not see (e.g. a grader's answer key)
    path: Path | None = None  # the file these came from, if any

    @property
    def history(self) -> Path:
        return self.workdir / "history.jsonl"


def find(start: str | Path | None = None) -> Path | None:
    here = Path(start or Path.cwd()).resolve()
    for d in (here, *here.parents):
        if (d / FILENAME).is_file():
            return d / FILENAME
    return None


def load(start: str | Path | None = None, path: str | Path | None = None) -> Settings:
    """Settings from `path`, or from the nearest proofloop.toml; defaults when there is none."""
    file = Path(path) if path else find(start)
    if file is None:
        root = Path(start or Path.cwd()).resolve()
        s = Settings(root=root)
        s.tests, s.labels, s.checks, s.workdir = (root / p for p in (s.tests, s.labels, s.checks, s.workdir))
        return s
    data = tomllib.loads(file.read_text())
    root = file.parent.resolve()
    known = {"project", "traces", "tests", "labels", "checks", "workdir", "redact", "draft", "review"}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"{file}: unknown keys {sorted(unknown)}")

    def rel(key: str, default: str | None) -> Path | None:
        value = data.get(key, default)
        return None if value is None else (root / value).resolve()

    draft, review = data.get("draft", {}), data.get("review", {})
    redact = data.get("redact", [])
    if not isinstance(redact, list) or not all(isinstance(k, str) for k in redact):
        raise ValueError(f"{file}: redact must be a list of output keys")
    brief = draft.get("brief", "")
    if draft.get("brief_file"):
        brief = (root / draft["brief_file"]).read_text()
    project = data.get("project")
    if project:  # a file path in `file.py:attr` is relative to the settings file too
        target, sep, attr = project.partition(":")
        if target.endswith(".py"):
            project = str((root / target).resolve()) + sep + attr
    return Settings(
        root=root,
        project=project,
        traces=rel("traces", None),
        tests=rel("tests", "proofloop/tests.jsonl"),
        labels=rel("labels", "proofloop/labels.jsonl"),
        checks=rel("checks", "proofloop_checks.json"),
        workdir=rel("workdir", ".proofloop"),
        draft_llm=draft.get("llm"),
        draft_brief=brief,
        draft_blind=bool(draft.get("blind", False)),
        review_port=int(review.get("port", 8765)),
        review_by=str(review.get("by", "human")),
        redact=tuple(redact),
        path=file,
    )
