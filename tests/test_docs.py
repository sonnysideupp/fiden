"""The docs stay true to the code: the CLI reference is the parser, every page is in the site's nav,
every link between pages resolves (to the page and the heading), and the README, which PyPI shows,
links nowhere relative."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = sorted(p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md"))


def _outside_code(text: str) -> str:
    return re.sub(r"```.*?```|`[^`\n]*`", "", text, flags=re.S)


def _anchors(text: str) -> set[str]:
    """The heading ids mkdocs (toc) and GitHub give a page's headings."""
    out, fence = set(), False
    for line in text.splitlines():
        if line.startswith("```"):
            fence = not fence
        m = None if fence else re.match(r"^#+ (.+)$", line)
        if m:
            words = re.sub(r"[^\w\- ]", "", m.group(1).strip().lower().replace("`", ""))
            out.add(words.replace(" ", "-"))
    return out


def test_the_cli_reference_is_generated_from_the_parser():
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_cli_reference.py"), "--check"],
                            capture_output=True, text=True)  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_cli_reference_lists_every_command():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gen_cli_reference", ROOT / "scripts" / "gen_cli_reference.py"
    )
    gen_cli_reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_cli_reference)
    page = (DOCS / "reference" / "cli.md").read_text()
    for name in gen_cli_reference._subcommands(gen_cli_reference._parser()):
        assert f"\n## fiden {name}\n" in page


def test_every_page_is_in_the_nav():
    nav = (ROOT / "mkdocs.yml").read_text().split("\nnav:", 1)[1]
    listed = set(re.findall(r":\s+(\S+\.md)\s*$", nav, flags=re.M))
    assert listed == set(PAGES), f"not in nav: {set(PAGES) - listed}; missing pages: {listed - set(PAGES)}"


@pytest.mark.parametrize("page", PAGES)
def test_links_between_pages_resolve(page):
    path = DOCS / page
    text = _outside_code(path.read_text())
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        file, _, anchor = target.partition("#")
        dest = (path.parent / file).resolve() if file else path
        assert dest.is_file(), f"{page}: {target} is no file"
        assert dest.is_relative_to(DOCS), f"{page}: {target} leaves docs/ (link to GitHub instead)"
        if anchor:
            assert anchor in _anchors(dest.read_text()), f"{page}: {target}: no such heading"


def test_the_readme_and_llms_txt_link_only_absolute_urls():
    for name in ("README.md", "llms.txt"):
        text = _outside_code((ROOT / name).read_text())
        relative = [t for t in re.findall(r"\]\(([^)\s]+)\)", text) if not t.startswith(("https://", "#"))]
        assert relative == [], (
            f"{name} (shown on PyPI and fetched by agents) links relative paths: {relative}"
        )


def test_llms_txt_lists_every_page_that_exists():
    text = (ROOT / "llms.txt").read_text()
    linked = set(re.findall(r"/main/docs/(\S+?\.md)\)", text))
    assert linked == set(PAGES), f"llms.txt misses {set(PAGES) - linked}, or lists gone {linked - set(PAGES)}"


def test_the_version_has_one_source():
    import tomllib

    import fiden

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert "version" not in project and project["dynamic"] == ["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+([ab]\d+|rc\d+)?", fiden.__version__)


def test_the_typescript_sdk_ships_at_the_python_packages_version():
    # the two are released together (RELEASING.md), so one version bump must move both
    import json

    import fiden

    package = json.loads((ROOT / "sdks" / "typescript" / "package.json").read_text())
    lock = json.loads((ROOT / "sdks" / "typescript" / "package-lock.json").read_text())
    assert package["version"] == lock["version"] == lock["packages"][""]["version"] == fiden.__version__
    source = (ROOT / "sdks" / "typescript" / "src" / "version.ts").read_text()
    assert f'export const VERSION = "{fiden.__version__}";' in source


# -- the quickstart runs as written ------------------------------------------------------------------
def _quickstart_files(text: str) -> dict[str, str]:
    """The files the quickstart has the reader write: a python block whose first line is `# NAME`, a
    json block named by the last `file.json` mentioned just before it."""
    files = {}
    for m in re.finditer(r"```(\w+)\n(.*?)```", text, re.S):
        lang, body = m.group(1), m.group(2)
        if lang == "python" and body.startswith("# ") and body.split("\n", 1)[0].endswith(".py"):
            name, rest = body.split("\n", 1)
            files[name[2:]] = rest
        elif lang == "json":
            named = re.findall(r"`([\w.-]+\.json)`", text[: m.start()].rstrip().rsplit("\n\n", 1)[-1])
            assert named, "a json block in the quickstart must say which file it is"
            files[named[-1]] = body
    return files


def _quickstart_commands(text: str) -> list[list[str]]:
    out = []
    for body in re.findall(r"```bash\n(.*?)```", text, re.S):
        for line in body.splitlines():
            for part in line.split("#", 1)[0].split("&&"):  # `a && b`: a, then b
                command = part.split()
                if not command or command[0] == "pip":  # fiden is installed already
                    continue
                program = [sys.executable] if command[0] == "python" else [sys.executable, "-m", "fiden.cli"]
                out.append(program + command[1:])
    return out


def test_the_python_quickstart_runs_as_written(tmp_path):
    # its project had no search space, so its last step failed ("'instructions' is not an optimizable
    # parameter"), and its recording snippet used names it never defined
    text = (DOCS / "quickstart" / "python.md").read_text()
    files = _quickstart_files(text)
    assert set(files) == {"agent.py", "record.py", "fiden_project.py", "my_change.json"}
    for name, body in files.items():
        (tmp_path / name).write_text(body)
    commands = _quickstart_commands(text)
    assert commands[-1][3] == "gate"  # [python, -m, fiden.cli, gate, ...]
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
    for command in commands:
        out = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, (
            f"{' '.join(command[1:])}: exit {out.returncode}\n{out.stdout}\n{out.stderr}"
        )
    assert "ACCEPTED" in out.stdout  # the gate, as the page says


_GRAPH = """from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    messages: list


def respond(state: State):
    return {"messages": [*state["messages"], ("assistant", "Order 4 is on its way.")]}


g = StateGraph(State)
g.add_node("respond", respond)
g.add_edge(START, "respond")
g.add_edge("respond", END)
graph = g.compile()
"""


def _bash_blocks(text: str) -> list[list[list[str]]]:
    return [
        _quickstart_commands(f"```bash\n{body}```") for body in re.findall(r"```bash\n(.*?)```", text, re.S)
    ]


def test_the_langgraph_quickstart_runs_as_written(tmp_path, monkeypatch):
    # its recording snippet called fd.trace without a store, so nothing was written and `fiden start
    # --traces .fiden/traces.jsonl` found no file; the extra lacked the SQLite checkpointer, so the
    # snippet warned that checkpoints were kept in memory
    import tomllib

    extra = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"][
        "langgraph"
    ]
    assert any(r.startswith("langgraph-checkpoint-sqlite") for r in extra)  # what `fl.checkpointer` needs
    pytest.importorskip("langgraph")
    text = (DOCS / "quickstart" / "langgraph.md").read_text()
    files = _quickstart_files(text)
    assert set(files) == {"record.py"}
    (tmp_path / "my_agent").mkdir()
    (tmp_path / "my_agent" / "__init__.py").write_text("")
    (tmp_path / "my_agent" / "graph.py").write_text(_GRAPH)  # the reader's compiled graph
    (tmp_path / "record.py").write_text(files["record.py"])
    setup, record, gate = _bash_blocks(text)
    env = {**__import__("os").environ, "PYTHONPATH": f"{ROOT / 'src'}:{tmp_path}"}
    for command in setup + record:  # offline: no model is called before the tests are drafted
        out = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, (
            f"{' '.join(command[1:])}: exit {out.returncode}\n{out.stdout}\n{out.stderr}"
        )
        assert "kept in memory" not in out.stderr  # the langgraph extra brings the SQLite checkpointer
    assert "2 traces from traces/prod.jsonl" in out.stdout  # fiden start read what record.py wrote
    assert (tmp_path / ".fiden" / "checkpoints.sqlite").is_file()
    from fiden.cli._parser import build

    parser = build()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "config.json").write_text("{}")  # what `fiden optimize --out out` writes first
    for command in gate:  # these call the judge model: every one is a command and flags fiden has
        parser.parse_args(command[3:])
        assert command[3] in ("tests", "review", "eval", "optimize", "gate")


def test_init_from_langgraph_names_a_next_step_that_finds_something(tmp_path):
    # it said `fiden eval --traces runs.jsonl` first, which finds no case in a project with none yet
    pytest.importorskip("langgraph")
    (tmp_path / "my_agent").mkdir()
    (tmp_path / "my_agent" / "__init__.py").write_text("")
    (tmp_path / "my_agent" / "graph.py").write_text(_GRAPH)
    env = {**__import__("os").environ, "PYTHONPATH": f"{ROOT / 'src'}:{tmp_path}"}
    out = subprocess.run([sys.executable, "-m", "fiden.cli", "init", "--from-langgraph", "my_agent.graph:graph"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)  # fmt: skip
    assert out.returncode == 0, out.stderr
    steps = out.stdout.split("Next:", 1)[1]
    assert 'store=fd.TraceStore("traces/prod.jsonl")' in steps  # where fiden.toml says traces go
    assert steps.index("fiden start --traces traces/prod.jsonl") < steps.index("fiden tests draft") < steps.index(
        "fiden eval")  # fmt: skip
    assert "--traces runs.jsonl" not in steps


@pytest.mark.parametrize("page", sorted(p.name for p in (DOCS / "quickstart").glob("*.md")))
def test_every_command_a_quickstart_names_is_one_fiden_has(page, tmp_path, monkeypatch):
    # a quickstart that names a command or flag fiden does not have sends the reader nowhere
    import shlex

    from fiden.cli._parser import build

    text = (DOCS / "quickstart" / page).read_text()
    shell = "\n".join(re.findall(r"```bash\n(.*?)```", text, re.S))
    named = [part.strip().removesuffix("&").strip()[len("fiden ") :] for line in shell.splitlines()
             for part in line.split("#", 1)[0].split("&&") if part.strip().startswith("fiden ")]  # fmt: skip
    named += re.findall(r"`fiden ([^`]+)`", re.sub(r"```.*?```", "", text, flags=re.S))
    monkeypatch.chdir(tmp_path)
    for name in (
        "my_change.json",
        "baseline.csv",
        "candidate.csv",
        "out/config.json",
        "traces/prod.jsonl",
        "fiden_project.py",
        "fixed.json",
    ):  # files earlier steps make
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("{}")
    for line in named:
        try:
            build().parse_args(shlex.split(line))
        except SystemExit as exc:
            raise AssertionError(f"{page}: `fiden {line}` is not a fiden command line") from exc


def test_the_python_versions_ci_tests_are_the_ones_the_package_claims():
    import tomllib

    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    claimed = sorted(
        c.rsplit(" ", 1)[-1]
        for c in meta["classifiers"]
        if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)
    )
    ci = re.search(r"python: \[([^\]]*)\]", (ROOT / ".github" / "workflows" / "ci.yml").read_text()).group(1)
    assert sorted(re.findall(r'"(3\.\d+)"', ci)) == claimed and "3.14" in claimed
    assert meta["urls"]["Homepage"].startswith("https://github.com/")  # fiden.ai served a 503


def test_messages_fiden_prints_name_no_git_install():
    hits = [p for p in (ROOT / "src").rglob("*.py") if "git+https://github.com/sonnysideupp" in p.read_text()]
    assert hits == []  # pip install 'fiden[EXTRA]' works once released; the docs say how before then


def test_the_sdist_ships_every_top_level_document():
    # SECURITY.md, CONTRIBUTING.md and CODE_OF_CONDUCT.md were left out of the source distribution
    import tomllib

    include = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"][
        "sdist"
    ]
    missing = sorted({p.name for p in ROOT.glob("*.md")} - set(include["include"]))
    assert not missing, f"not in the sdist: {missing}"
