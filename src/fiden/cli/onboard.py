"""`fiden start`, `fiden doctor`, `fiden verify` (from `fiden.onboard.cli`) and `fiden init`."""

from __future__ import annotations

from pathlib import Path

from fiden import settings as settings_mod
from fiden.cli._common import _private, _settings, make_llm

NEXT_STEPS = """
Next:
  1. Fill in the TODOs in fiden_project.py (or check what --auto wrote).
  2. Trace production: once at startup  fd.configure(store="traces/prod.jsonl"),  and @fd.agent on
     the entry point (or point `traces` in fiden.toml at an import: fiden import --help).
  3. fiden eval                score today's config on the tests
     fiden loop --once         one run of the improvement loop on the traces
     fiden review              confirm drafted tests, see the dashboard"""


def _shown(path: Path) -> str:
    """`path` as the reader would type it here: relative to the working directory when it is under it."""
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _write_toml(path: Path, by: str) -> None:
    text = settings_mod.template(by)
    text = text.replace('project = "app.py:project"', 'project = "fiden_project.py:project"', 1)
    text = text.replace('# config_file = "agent_config.json"', 'config_file = "agent_config.json"', 1)
    path.write_text(text)


def cmd_init(a) -> int:
    import getpass

    from fiden.templates import TEMPLATES, config, render

    path = Path(settings_mod.FILENAME)
    if a.list:
        for name, what in TEMPLATES.items():
            print(f"  {name:<18} {what}")
        return 0
    if a.from_langgraph:
        return _init_from_langgraph(a, path)
    if not a.template and not a.auto:
        if path.exists() and not a.force:
            raise SystemExit(f"fiden init: {path} already exists (use --force to overwrite)")
        path.write_text(settings_mod.template(getpass.getuser()))
        print(f"wrote {path}. Set `project` and `traces` in it, or start from a template:\n"
              "  fiden init --template function     (fiden init --list for all; --auto reads your repo)")  # fmt: skip
        return 0
    project_file = Path("fiden_project.py")
    if project_file.exists() and not a.force:
        raise SystemExit(f"fiden init: {project_file} already exists (use --force to overwrite)")
    name = a.name or Path.cwd().name
    wrote = []
    if a.auto:
        from fiden import setup_agent

        spec = a.llm or (_settings(a).draft_llm if path.exists() else None)
        llm = _private(make_llm(spec), a) if spec else None
        if llm is None:
            raise SystemExit(
                "--auto needs a model: --llm claude-code:sonnet (or anthropic:<model>, fiden:setup)"
            )
        print("reading the repository to set up fiden (nothing in it is changed)...")
        try:
            s = setup_agent.setup(Path.cwd(), llm, name=a.name, template=a.template)
        except ValueError as exc:
            raise SystemExit(f"{exc}\nStart from a template instead: fiden init --template <name>") from exc
        wrote = setup_agent.write(Path.cwd(), s, force=a.force)
        print(f"template: {s.template}; the project loads, with {len(s.checked.get('params', []))} things a fix may "
              f"change: {', '.join(s.checked.get('params', []))}")  # fmt: skip
        for w in s.warnings:
            print(f"  WARNING: {w}")
        for n in s.notes:
            print(f"  check: {n}")
        if s.patch:
            print("Your agent hardcodes its config. fiden/wire-config.patch makes it read agent_config.json, so "
                  "fixes reach production. Review it, then: git apply fiden/wire-config.patch")  # fmt: skip
    else:
        project_file.write_text(render(a.template, name))
        wrote.append(str(project_file))
        cfg = Path("agent_config.json")
        if not cfg.exists():
            cfg.write_text(config(a.template))
            wrote.append(str(cfg))
    if not path.exists():
        _write_toml(path, getpass.getuser())
        wrote.append(str(path))
    print("wrote " + ", ".join(wrote) + NEXT_STEPS)
    return 0


def _init_from_langgraph(a, path: Path) -> int:
    import getpass
    import json

    from fiden.integrations import langgraph

    project_file = Path("fiden_project.py")
    if project_file.exists() and not a.force:
        raise SystemExit(f"fiden init: {project_file} already exists (use --force to overwrite)")
    try:
        made = langgraph.init_files(a.from_langgraph, a.name or Path.cwd().name)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        raise SystemExit(f"fiden: --from-langgraph {a.from_langgraph}: {exc}") from exc
    wrote, kept = [], []
    for name, text in made.items():
        target = Path(name)
        if name == "agent_config.json" and target.exists() and not a.force:  # add the keys it lacks
            old = json.loads(target.read_text())
            new = {**json.loads(text), **old}
            if new != old:
                target.write_text(json.dumps(new, indent=2) + "\n")
                wrote.append(f"{name} (added {', '.join(k for k in new if k not in old)})")
            continue
        if name == "BEHAVIOR.md" and target.exists() and not a.force:
            kept.append(name)
            continue
        target.write_text(text)
        wrote.append(name)
    if not path.exists():
        _write_toml(path, getpass.getuser())
        wrote.append(str(path))
    params = [k for k in json.loads(made["agent_config.json"]) if k != "unused"]
    print("wrote " + ", ".join(wrote) + (f"; kept your {', '.join(kept)}" if kept else ""))
    print(f"params found in the graph's nodes: {', '.join(params) or 'none (add your own in SPACE)'}")
    try:
        import langgraph.checkpoint.sqlite  # noqa: F401
    except ImportError:
        print("  note: pip install langgraph-checkpoint-sqlite, so per-node tests can fork from checkpoints "
              "recorded by an earlier process (without it they are kept in memory)")  # fmt: skip
    try:  # where production runs go: the traces file fiden.toml names, as the rest of fiden reads it
        traces = settings_mod.load(path=path).traces
    except (ValueError, OSError):
        traces = None
    where = _shown(traces) if traces is not None else "traces/prod.jsonl"
    print(f"""Next:
  1. Fill in the TODOs in fiden_project.py (the rubric) and BEHAVIOR.md.
  2. Record runs: wrap each graph.invoke in fd.trace(..., store=fd.TraceStore("{where}"))
     (docs/quickstart/langgraph.md has the snippet)
  3. fiden start --traces {where}     a first verdict on them: failure types, power, replay
  4. fiden tests draft --traces {where} && fiden review
                                        tests from those runs (or write SEED cases by hand)
  5. fiden eval --traces .fiden/runs.jsonl    score today's config on them; tool I/O is recorded
  6. fiden blame --traces .fiden/runs.jsonl   which node caused each failure
     fiden optimize --component NODE --component-traces .fiden/runs.jsonl
                                        one node at a time, forked from the checkpoint before it""")
    return 0


def register(sub) -> None:
    from fiden.onboard.cli import add_parsers as add_onboard_parsers

    add_onboard_parsers(sub)  # start, doctor, verify: the first commands a new user runs
    from fiden.onboard.agents import register as add_setup_parser

    add_setup_parser(sub)  # setup: fiden's skills and MCP server for coding agents

    p = sub.add_parser(
        "init", help="set up fiden here: fiden.toml, and a project from a template or your repo"
    )
    p.add_argument("--template", choices=["function", "http", "openai-agents", "langgraph", "claude-agent-sdk"],
                   help="write fiden_project.py from this template (fiden init --list)")  # fmt: skip
    p.add_argument("--auto", action="store_true", help="read this repository and write a working project")
    p.add_argument("--from-langgraph", metavar="MODULE:GRAPH",
                   help="wrap this compiled LangGraph graph: nodes as components, tool I/O recorded, "
                        "its prompts and models as params")  # fmt: skip
    p.add_argument("--list", action="store_true", help="the templates")
    p.add_argument("--name", help="the project's name (default: this directory's)")
    p.add_argument("--llm", help="the model --auto uses (e.g. claude-code:sonnet)")
    p.add_argument("--max-llm-calls", type=int, help="model calls --auto may make")
    p.add_argument("--max-llm-usd", type=float, help="model spend --auto may make, in USD")
    p.add_argument("--force", action="store_true", help="overwrite files that already exist")
    p.set_defaults(fn=cmd_init)
