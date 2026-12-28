"""`fiden init --auto`: read an agent's repository and write its fiden project.

1. Find how the agent is built (which framework, from its imports) and pick that template.
2. Collect the files that matter (where the agent, its prompt, model and tools are defined), with
   secrets masked and .env files, keys and build output never read.
3. A model fills in the template: build(), the config the agent runs with today (its prompt and settings,
   copied exactly), what a fix may change, a rubric. If the agent hardcodes those values, it also writes
   a patch that makes the agent read them from agent_config.json, so a fix can reach production.
4. Check the result the way fiden will use it: the project loads, its config matches its search space,
   the patch applies. On failure the model gets the error and tries again (twice at most).

Nothing in the agent's code is changed: the patch is written next to it for a person to review and
apply."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from fiden.llm import ChatModel, extract_json
from fiden.templates import TEMPLATES, render

SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".fiden", "dist", "build",
             ".mypy_cache", ".pytest_cache", ".ruff_cache", "site-packages", ".tox", ".idea", ".vscode"}  # fmt: skip
SECRET_FILE = re.compile(r"(^\.env|\.pem$|\.key$|secret|credential|\.p12$|id_rsa)", re.I)
SOURCE = {".py", ".toml", ".yaml", ".yml", ".json", ".md", ".txt", ".cfg", ".ini"}
SECRET_VALUE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{16,}|sk-ant-[A-Za-z0-9_\-]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|"
    r"xox[abprs]-[A-Za-z0-9\-]{10,}|AIza[0-9A-Za-z_\-]{30,}|fdw_[A-Za-z0-9_\-]{10,}|"
    r"eyJ[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})"
)
SECRET_ASSIGN = re.compile(
    r"""((?:api[_-]?key|token|secret|password|passwd)\w*\s*[:=]\s*)(["'])[^"'\n]{6,}\2""", re.I
)

FRAMEWORKS = [  # (template, import patterns), checked in order
    ("claude-agent-sdk", [r"^\s*(from|import)\s+claude_agent_sdk"]),
    ("openai-agents", [r"^\s*from\s+agents\s+import\s+.*\b(Agent|Runner)\b"]),
    ("langgraph", [r"^\s*(from|import)\s+(langgraph|langchain)"]),
]
AGENT_HINTS = re.compile(
    r"(system_prompt|instructions\s*=|SYSTEM|prompt|@tool|function_tool|tools\s*=|messages\.create|"
    r"chat\.completions|ChatAnthropic|ChatOpenAI|create_agent|create_react_agent|Runner\.run|query\(|"
    r"temperature|top_k|max_tokens|model\s*=|[\"'](instructions|system|prompt|model)[\"']\s*:|__main__)"
)


def mask(text: str) -> str:
    text = SECRET_VALUE.sub("[secret]", text)
    return SECRET_ASSIGN.sub(lambda m: f"{m.group(1)}{m.group(2)}[secret]{m.group(2)}", text)


def repo_files(root: Path) -> list[Path]:
    try:  # what git tracks, when it is a repo: skips ignored output and local files
        out = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True).stdout  # noqa: S607 - git/claude from PATH, as the user's shell finds them
        paths = [root / p for p in out.splitlines()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        paths = [p for p in root.rglob("*") if p.is_file()]
    keep = []
    for p in paths:
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or SECRET_FILE.search(p.name):
            continue
        if p.suffix in SOURCE and p.is_file() and p.stat().st_size <= 200_000:
            keep.append(p)
    return sorted(keep)


def detect(root: Path, files: list[Path]) -> str:
    texts = {p: p.read_text(errors="replace") for p in files if p.suffix == ".py"}
    for template, patterns in FRAMEWORKS:
        if any(re.search(pat, t, re.M) for t in texts.values() for pat in patterns):
            return template
    web = r"^\s*(from|import)\s+(fastapi|flask|starlette|django)"
    llm = r"(anthropic|openai|litellm|messages\.create|chat\.completions)"
    if any(re.search(web, t, re.M) and re.search(llm, t) for t in texts.values()):
        return "http"
    return "function"


def context(root: Path, files: list[Path], budget: int = 80_000) -> str:
    """The files that matter most, whole, within `budget` characters; the rest by name."""

    def weight(p: Path) -> float:
        if p.suffix != ".py":
            return 0.5 if p.name in ("README.md", "pyproject.toml", "requirements.txt") else 0.0
        text = p.read_text(errors="replace")
        hits = len(AGENT_HINTS.findall(text))
        test = "test" in p.name or "tests" in p.parts
        # every Python file counts (an entry point may hold the config in a plain dict); the hints
        # decide the order, so the agent's own files come first when not everything fits
        return (0.1 + hits) / (1 + len(text) / 4000) * (0.3 if test else 1.0)

    ranked = sorted(files, key=weight, reverse=True)
    parts, used = [], 0
    for p in ranked:
        if weight(p) <= 0:
            break
        text = mask(p.read_text(errors="replace"))
        if used + len(text) > budget:
            continue
        parts.append(f'<file path="{p.relative_to(root)}">\n{text}\n</file>')
        used += len(text)
    listing = "\n".join(str(p.relative_to(root)) for p in files[:400])
    return f"<files>\n{listing}\n</files>\n\n" + "\n\n".join(parts)


INSTRUCTIONS = """You set up fiden, a tool that improves an AI agent, for the repository below. fiden
needs a project file. Here is the template for this agent's framework ({template}):

<template>
{body}
</template>

Fill it in for this repository and reply with one JSON object:
{{
  "project_py": "the complete fiden_project.py",
  "agent_config": {{...}},
  "edits": [{{"path": "file relative to the repository root", "old": "exact text in it", "new": "its replacement"}}],
  "notes": ["what a person should check or finish, one line each"]
}}

Rules:
- agent_config is the config the agent runs with TODAY: copy its system prompt / instructions, model
  name and settings exactly as they are in the code (do not improve them). fiden_project.py reads it
  from agent_config.json; every key in SPACE must be a key of agent_config.
- build(config) must run the real agent from this repository with that config. Import from the
  repository's own modules; do not reimplement the agent. run()'s parameters are the agent entry
  point's inputs (traced production runs become test cases with those inputs).
- Wrap the agent's tool functions with fd.tool where the template says, if you can do it from
  fiden_project.py without editing the agent.
- SPACE: the system prompt as a text Param; model and numeric settings the agent actually has as choice
  Params, with today's value among the choices. Nothing the agent does not read from config.
- RUBRIC: what a good run of THIS agent does, from its prompt and docs, specific and checkable.
- If the agent hardcodes values that are in agent_config, "edits" change the agent to read them from
  agent_config.json (path relative to the agent's file, or from an env var), keeping behavior identical.
  Each "old" is copied exactly from the file (whitespace included) and occurs in it exactly once;
  keep edits minimal. If the agent already reads its config from a file, point CONFIG_FILE there and
  leave "edits" empty.
- Never put secrets in any output. Never edit tests or the repository's own evaluation code.
- Keep the template's comments that still apply; remove the TODOs you completed.

<repository>
{repo}
</repository>"""


CHECK = """
import json, sys
from fiden.project import load_project
p = load_project(sys.argv[1])
p.space.validate(p.base_config, p.base_config)
missing = [n for n in p.space.names if n not in p.base_config]
print(json.dumps({"name": p.name, "cases": len(p.cases), "params": p.space.names, "missing": missing}))
"""


@dataclass
class Setup:
    template: str
    project_py: str
    agent_config: dict
    edits: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    patch: str | None = None  # the edits as a unified diff, made by fiden (models write bad diffs)
    warnings: list[str] = field(default_factory=list)
    checked: dict = field(default_factory=dict)


def diff(root: Path, edits: list[dict]) -> str | None:
    """The edits as one git-style unified diff. Raises ValueError naming an edit that does not fit."""
    import difflib

    if not edits:
        return None
    if not isinstance(edits, list):
        raise ValueError("edits must be a list")
    changed: dict[str, tuple[str, str]] = {}
    for i, e in enumerate(edits):
        if not isinstance(e, dict) or not all(isinstance(e.get(k), str) for k in ("path", "old", "new")):
            raise ValueError(f"edit {i}: needs path, old and new as strings")
        path = (root / e["path"]).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"edit {i}: {e['path']} is not a file in the repository")
        rel = str(path.relative_to(root))
        before, now = changed.get(rel, (path.read_text(), path.read_text()))
        n = now.count(e["old"])
        if n != 1:
            raise ValueError(f"edit {i}: its old text occurs {n} times in {rel} (it must be exactly once, "
                             "copied exactly, whitespace included)")  # fmt: skip
        changed[rel] = (before, now.replace(e["old"], e["new"], 1))
    out = []
    for rel, (before, after) in changed.items():
        out += difflib.unified_diff(before.splitlines(True), after.splitlines(True), f"a/{rel}", f"b/{rel}")
    return "".join(out) or None


def copied(root: Path, files: list[Path], config: dict) -> list[str]:
    """Long text values in agent_config that appear nowhere in the code: invented, not copied."""
    corpus = "\n".join(p.read_text(errors="replace") for p in files if p.suffix == ".py")
    flat = re.sub(r"\s+", " ", corpus)
    return [k for k, v in config.items()
            if isinstance(v, str) and len(v) > 24 and v not in corpus and re.sub(r"\s+", " ", v) not in flat]  # fmt: skip


def check(root: Path, setup: Setup, python: str = sys.executable) -> dict:
    """Load the project the way fiden will (in a separate process: the agent's imports run), and check
    the patch applies. Raises ValueError with what went wrong."""
    try:
        ast.parse(setup.project_py)
    except SyntaxError as exc:
        raise ValueError(f"fiden_project.py does not parse: {exc}") from exc
    if not isinstance(setup.agent_config, dict) or not setup.agent_config:
        raise ValueError("agent_config must be a non-empty JSON object")
    setup.patch = diff(root, setup.edits)
    if setup.patch and (root / ".git").exists():
        r = subprocess.run(["git", "apply", "--check", "-"], cwd=root, input=setup.patch, capture_output=True,  # noqa: S607 - git/claude from PATH, as the user's shell finds them
                           text=True)  # fmt: skip
        if r.returncode:  # pragma: no cover - diff() builds it from the files themselves
            raise ValueError(f"the edits do not apply: {r.stderr.strip()[:1500]}")
    import tempfile

    with tempfile.TemporaryDirectory(prefix="fiden-setup-", dir=root) as tmp:
        stage = Path(tmp)  # the project's paths are relative to its file: stage it next to the repo's code
        (stage / "fiden_project.py").write_text(setup.project_py)
        (stage / "agent_config.json").write_text(json.dumps(setup.agent_config, indent=2))
        env_path = f"{root}{':' + str(root / 'src') if (root / 'src').is_dir() else ''}"
        r = subprocess.run([python, "-c", CHECK, str(stage / "fiden_project.py") + ":project"], cwd=root,  # noqa: S603 - argument list, no shell; the program is fiden's own choice
                           capture_output=True, text=True, timeout=180,
                           env={**os.environ, "PYTHONPATH": env_path})  # fmt: skip
    if r.returncode:
        raise ValueError(f"fiden_project.py does not load:\n{r.stderr.strip()[-3000:]}")
    got = json.loads(r.stdout.strip().splitlines()[-1])
    if got["missing"]:
        raise ValueError(f"SPACE names keys that agent_config does not have: {got['missing']}")
    return got


def setup(
    root: Path,
    llm: ChatModel,
    name: str | None = None,
    template: str | None = None,
    tries: int = 3,
    log: Callable[[str], None] = print,
    python: str = sys.executable,
) -> Setup:
    root = root.resolve()
    files = repo_files(root)
    template = template or detect(root, files)
    name = name or root.name
    log(f"{len(files)} files; this looks like {TEMPLATES[template]} ({template})")
    prompt = INSTRUCTIONS.format(template=template, body=render(template, name), repo=context(root, files))
    messages = [{"role": "user", "content": prompt}]
    last = None
    for attempt in range(tries):
        reply = llm.complete(messages)
        try:
            data = extract_json(reply)
            if not isinstance(data, dict) or not isinstance(data.get("project_py"), str):
                raise ValueError("the reply needs a JSON object with project_py")
            s = Setup(template, data["project_py"], data.get("agent_config") or {}, data.get("edits") or [],
                      [str(n) for n in data.get("notes") or []])  # fmt: skip
            if SECRET_VALUE.search(s.project_py + json.dumps(s.agent_config) + json.dumps(s.edits)):
                raise ValueError("the output contains something that looks like a secret: remove it")
            s.checked = check(root, s, python)
            invented = copied(root, files, s.agent_config) if isinstance(s.agent_config, dict) else []
            if invented and attempt + 1 < tries:
                raise ValueError(f"agent_config {invented} do not appear in the code: copy the values the agent "
                                 "runs with today exactly (or, if the code builds them, say so in notes)")  # fmt: skip
            s.warnings += [
                f"agent_config[{k!r}] is not in the code word for word: check it" for k in invented
            ]
            cfg = root / "agent_config.json"
            if cfg.exists():
                try:
                    if json.loads(cfg.read_text()) != s.agent_config:
                        s.warnings.append("agent_config.json exists and was kept; it differs from what the code "
                                          "runs with today (see the notes)")  # fmt: skip
                except json.JSONDecodeError:
                    s.warnings.append("agent_config.json exists but is not JSON: fix it")
            return s
        except ValueError as exc:
            last = exc
            log(
                f"attempt {attempt + 1}: {str(exc).splitlines()[0][:200]}"
                + ("; fixing" if attempt + 1 < tries else "")
            )
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"That did not work:\n{exc}\n\nFix it and reply with the "
                          "whole JSON object again."}]  # fmt: skip
    raise ValueError(f"could not set up a working project: {last}")


def write(root: Path, s: Setup, force: bool = False) -> list[str]:
    """Write the files; never overwrite an existing agent_config.json or (without force) project."""
    root = root.resolve()
    wrote = []
    proj = root / "fiden_project.py"
    if proj.exists() and not force:
        raise FileExistsError(f"{proj} exists (use --force to overwrite)")
    proj.write_text(s.project_py if s.project_py.endswith("\n") else s.project_py + "\n")
    wrote.append(proj.name)
    cfg = root / "agent_config.json"
    if not cfg.exists():
        cfg.write_text(json.dumps(s.agent_config, indent=2) + "\n")
        wrote.append(cfg.name)
    if s.patch:
        (root / "fiden").mkdir(exist_ok=True)
        (root / "fiden" / "wire-config.patch").write_text(
            s.patch if s.patch.endswith("\n") else s.patch + "\n"
        )
        wrote.append("fiden/wire-config.patch")
    return wrote
