"""`fiden setup`: skills and MCP entries for coding agents, merged into their files, never clobbered.

Every test runs in a temporary project and a temporary HOME: nothing here reads or writes the
developer's own ~/.claude, ~/.codex, ~/.cursor or ~/.config."""

import json
import subprocess
import tomllib
from pathlib import Path

import pytest

from fiden.onboard import agents
from fiden.onboard.agents import Env, Plan, json_entry, owned, run, toml_entry

ALL = ["claude-code", "codex", "cursor", "opencode"]


@pytest.fixture
def env(tmp_path, monkeypatch):
    home, root = tmp_path / "home", tmp_path / "repo"
    home.mkdir()
    root.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    return Env(root=root, home=home, environ={}, which=lambda _name: None, stamp="t0")


def statuses(changes):
    return {
        (c.what, c.path.name if c.what == "mcp" else c.path.name): c.status.split(" (")[0] for c in changes
    }


def test_project_setup_writes_every_agents_files_once_and_again_changes_nothing(env):
    changes = run(Plan(ALL), env)
    assert {c.status for c in changes} == {"added"}
    r = env.root
    for name in agents.SKILLS:
        assert (
            r / ".claude" / "skills" / name / "SKILL.md"
        ).is_file()  # Claude Code, and Cursor and OpenCode
        assert (r / ".agents" / "skills" / name / "SKILL.md").is_file()  # Codex
        assert (r / ".opencode" / "commands" / f"{name}.md").is_file()  # OpenCode's slash commands
        assert not (r / ".cursor" / "skills").exists()  # Cursor reads .claude/skills: no third copy
    assert json.loads((r / ".mcp.json").read_text()) == {
        "mcpServers": {"fiden": {"type": "stdio", "command": "fiden", "args": ["mcp"]}}
    }
    assert json.loads((r / ".cursor" / "mcp.json").read_text())["mcpServers"]["fiden"]["command"] == "fiden"
    assert tomllib.loads((r / ".codex" / "config.toml").read_text()) == {
        "mcp_servers": {"fiden": {"command": "fiden", "args": ["mcp"]}}
    }
    oc = json.loads((r / "opencode.json").read_text())
    assert oc["mcp"]["servers"]["fiden"] == {"type": "local", "command": ["fiden", "mcp"], "disabled": False}
    # the skill's frontmatter names it as its folder, as Cursor requires
    text = (r / ".claude" / "skills" / "fiden-instrument" / "SKILL.md").read_text()
    assert text.startswith("---\nname: fiden-instrument\ndescription: ")
    snapshot = {p: p.read_bytes() for p in r.rglob("*") if p.is_file()}
    again = run(Plan(ALL), env)
    assert {c.status for c in again} == {"unchanged"}
    assert {p: p.read_bytes() for p in r.rglob("*") if p.is_file()} == snapshot
    assert not (r / ".fiden" / "backups").exists()  # nothing existed before, nothing to back up


def test_existing_configs_keep_every_byte_but_fidens_entry_and_are_backed_up(env):
    r = env.root
    mcp = '{\n    "mcpServers": {"other": {"command": "npx", "args": ["x"]}},\n    "keep": [1, 2]\n}\n'
    (r / ".mcp.json").write_text(mcp)
    jsonc = (
        '{\n  // the team\'s servers\n  "$schema": "https://opencode.ai/config.json",\n'
        '  "mcp": {\n    "servers": {\n      "docs": {"type": "remote", "url": "https://x"}, /* trailing */\n    },\n  },\n}\n'
    )
    (r / "opencode.jsonc").write_text(jsonc)
    (r / ".codex").mkdir()
    toml = 'model = "gpt-5"  # pinned\n\n[mcp_servers.docs]\ncommand = "docs-mcp"\n\n[profiles.fast]\nmodel = "x"\n'
    (r / ".codex" / "config.toml").write_text(toml)
    changes = run(Plan(["claude-code", "codex", "opencode"], skills=False), env)
    assert all(c.status.startswith("added (backup: .fiden/backups/t0/") for c in changes), changes
    new = (r / ".mcp.json").read_text()
    assert new.startswith('{\n    "mcpServers": {"other": {"command": "npx", "args": ["x"]}, "fiden": {')
    assert new.endswith('},\n    "keep": [1, 2]\n}\n')
    assert json.loads(new)["mcpServers"]["fiden"]["args"] == ["mcp"]
    oc = (r / "opencode.jsonc").read_text()  # comments and trailing commas kept, fiden's member added
    assert "// the team's servers" in oc and "/* trailing */" in oc and '"fiden": {' in oc
    assert agents._loads(oc)["mcp"]["servers"].keys() == {"docs", "fiden"}
    t = (r / ".codex" / "config.toml").read_text()
    assert t.startswith(toml) and "[mcp_servers.fiden]" in t
    assert tomllib.loads(t)["profiles"] == {"fast": {"model": "x"}}
    assert (r / ".fiden" / "backups" / "t0" / ".mcp.json").read_text() == mcp
    # and uninstall puts each file back exactly as it was
    removed = run(Plan(["claude-code", "codex", "opencode"], skills=False, uninstall=True), env)
    assert [c.status.split(" (")[0] for c in removed] == ["removed"] * 3
    assert (r / ".mcp.json").read_text() == mcp
    assert (r / "opencode.jsonc").read_text() == jsonc
    assert (r / ".codex" / "config.toml").read_text() == toml


def test_an_entry_or_skill_named_fiden_that_fiden_did_not_write_is_kept(env):
    r = env.root
    (r / ".mcp.json").write_text(json.dumps({"mcpServers": {"fiden": {"command": "my-fiden-fork"}}}))
    mine = r / ".claude" / "skills" / "fiden"
    mine.mkdir(parents=True)
    (mine / "SKILL.md").write_text("---\nname: fiden\ndescription: my own\n---\n")
    changes = run(Plan(["claude-code"]), env)
    by = {c.path.name: c for c in changes}
    assert by[".mcp.json"].status == "kept" and "--force" in by[".mcp.json"].note
    assert by["fiden"].status == "kept" and (mine / "SKILL.md").read_text().endswith("my own\n---\n")
    assert by["fiden-instrument"].status == "added"
    assert run(Plan(["claude-code"], uninstall=True), env)[2].status == "kept"  # not removed either
    forced = {c.path.name: c.status for c in run(Plan(["claude-code"], force=True), env)}
    assert forced["fiden"] == "updated" and forced[".mcp.json"].startswith("updated")


def test_a_skill_the_user_edited_survives_reinstall_and_uninstall(env):
    run(Plan(["claude-code"], mcp=False), env)
    skill = env.root / ".claude" / "skills" / "fiden" / "SKILL.md"
    skill.write_text(skill.read_text() + "\nOur team's notes.\n")
    assert {c.path.name: c.status for c in run(Plan(["claude-code"], mcp=False), env)}["fiden"] == "kept"
    out = {c.path.name: c for c in run(Plan(["claude-code"], mcp=False, uninstall=True), env)}
    assert out["fiden"].status == "kept" and "edited" in out["fiden"].note
    assert out["fiden-instrument"].status == "removed"
    assert skill.read_text().endswith("Our team's notes.\n")


def test_uninstall_deletes_the_files_fiden_created_and_nothing_else(env):
    run(Plan(ALL), env)
    (env.root / ".claude" / "settings.json").write_text("{}")  # the user's
    run(Plan(ALL, uninstall=True), env)
    left = sorted(str(p.relative_to(env.root)) for p in env.root.rglob("*") if p.is_file())
    assert left == [".claude/settings.json"]


def test_dry_run_changes_nothing(env):
    changes = run(Plan(ALL, dry_run=True), env)
    assert {c.status for c in changes} == {"added"}
    assert list(env.root.iterdir()) == []


def test_global_setup_uses_each_agents_home_and_fidens_full_path(env):
    env.which = lambda name: "/opt/fiden/bin/fiden" if name == "fiden" else None
    env.environ = {"XDG_CONFIG_HOME": str(env.home / "xdg"), "CODEX_HOME": str(env.home / "codex")}
    run(Plan(ALL, glob=True), env)
    h = env.home
    assert (
        json.loads((h / ".claude.json").read_text())["mcpServers"]["fiden"]["command"]
        == "/opt/fiden/bin/fiden"
    )
    assert tomllib.loads((h / "codex" / "config.toml").read_text())["mcp_servers"]["fiden"]["command"] == (
        "/opt/fiden/bin/fiden"
    )
    assert (h / ".cursor" / "mcp.json").is_file() and (h / "xdg" / "opencode" / "opencode.json").is_file()
    assert (h / ".claude" / "skills" / "fiden" / "SKILL.md").is_file()
    assert (h / ".agents" / "skills" / "fiden" / "SKILL.md").is_file()
    assert (h / "xdg" / "opencode" / "commands" / "fiden-setup.md").is_file()
    assert list(env.root.iterdir()) == []


def test_claude_codes_user_scope_goes_through_its_cli_when_it_is_installed(env):
    (env.home / ".claude.json").write_text(json.dumps({"numStartups": 3, "mcpServers": {}}))
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    env.which = lambda name: "/bin/claude" if name == "claude" else None
    env.run = fake_run
    c = agents._claude_user_mcp(
        {"type": "stdio", "command": "fiden", "args": ["mcp"]}, Plan(["claude-code"]), env, set()
    )
    assert c.status == "added" and calls == [
        [
            "/bin/claude",
            "mcp",
            "add-json",
            "--scope",
            "user",
            "fiden",
            '{"type": "stdio", "command": "fiden", "args": ["mcp"]}',
        ]
    ]
    assert json.loads((env.home / ".claude.json").read_text()) == {
        "numStartups": 3,
        "mcpServers": {},
    }  # untouched


def test_opencode_1_configs_keep_their_layout(env):
    (env.root / "opencode.json").write_text(
        json.dumps({"mcp": {"docs": {"type": "remote", "url": "https://x"}}})
    )
    run(Plan(["opencode"], skills=False), env)
    doc = json.loads((env.root / "opencode.json").read_text())
    assert doc["mcp"]["fiden"] == {"type": "local", "command": ["fiden", "mcp"], "enabled": True}


def test_a_file_fiden_cannot_read_is_left_alone_with_the_snippet_to_add(env):
    (env.root / ".mcp.json").write_text("{ not json")
    (c,) = run(Plan(["claude-code"], skills=False), env)
    assert c.status == "manual" and '"fiden"' in c.snippet
    assert (env.root / ".mcp.json").read_text() == "{ not json"


@pytest.mark.parametrize(
    "entry",
    [
        {"command": "fiden", "args": ["mcp"]},
        {"command": "/home/u/.local/bin/fiden", "args": ["mcp"]},
        {"command": "uv", "args": ["run", "fiden", "mcp"]},
        {"type": "local", "command": ["uvx", "--from", "fiden", "fiden", "mcp"]},
    ],
)
def test_ownership_is_running_fiden_mcp(entry):
    assert owned(entry)


def test_other_servers_are_not_fidens():
    assert not owned({"command": "npx", "args": ["fiden-mcp"]}) and not owned({"command": "fiden"})


def test_toml_edits_replace_fidens_table_and_its_subtables_only(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(
        '[mcp_servers.fiden]\ncommand = "fiden"\nargs = ["mcp"]\n\n[mcp_servers.fiden.env]\nA = "1"\n\n[x]\ny = 1\n'
    )
    new, status = toml_entry(p, ("mcp_servers", "fiden"), {"command": "/abs/fiden", "args": ["mcp"]})
    assert (
        status == "updated"
        and new == '[mcp_servers.fiden]\ncommand = "/abs/fiden"\nargs = ["mcp"]\n\n[x]\ny = 1\n'
    )
    p.write_text('mcp_servers.fiden = { command = "fiden", args = ["mcp"] }\n')  # inline: not edited as text
    with pytest.raises(agents.Unsafe, match="inline or dotted"):
        toml_entry(p, ("mcp_servers", "fiden"), {"command": "x", "args": ["mcp"]})


def test_json_edit_of_an_empty_object_and_a_missing_table(tmp_path):
    p = tmp_path / "mcp.json"
    p.write_text("{}\n")
    new, _ = json_entry(p, ("mcpServers",), {"command": "fiden", "args": ["mcp"]})
    assert json.loads(new) == {"mcpServers": {"fiden": {"command": "fiden", "args": ["mcp"]}}}
    p.write_text('{"a": 1}')
    new, _ = json_entry(p, ("mcp", "servers"), {"command": ["fiden", "mcp"]})
    assert new.startswith('{"a": 1, "mcp": {') and json.loads(new)["mcp"]["servers"]["fiden"]["command"] == [
        "fiden",
        "mcp",
    ]


def test_the_cli_detects_agents_and_reports(tmp_path, monkeypatch, capsys):
    from fiden import cli

    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", str(tmp_path / "nobin"))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["setup"]) == 0
    out = capsys.readouterr().out
    assert "set up Codex for this project" in out and "$fiden-instrument" in out
    assert (tmp_path / ".codex" / "config.toml").is_file() and (
        tmp_path / ".agents" / "skills" / "fiden"
    ).is_dir()
    monkeypatch.setenv("HOME", str(tmp_path / "empty"))
    (tmp_path / ".codex" / "config.toml").unlink()
    (tmp_path / ".codex").rmdir()
    assert cli.main(["setup"]) == 1 and "no coding agent found" in capsys.readouterr().out
    assert Path(tmp_path / ".agents").is_dir()  # the earlier run's skills: untouched


@pytest.mark.parametrize(
    ("flags", "says", "never"),
    [
        ([], ["/fiden-instrument", "/fiden-setup", "approve the project's MCP server (.mcp.json)"], []),
        (["--no-mcp"], ["/fiden-instrument", "Without fiden's MCP server"], [".mcp.json", "mcp extra"]),
        (["--no-skills"], ["fiden's MCP tools", "approve the project's MCP server (.mcp.json)"],
         ["/fiden-instrument", "/fiden-setup"]),
    ],
)  # fmt: skip
def test_next_steps_name_only_what_was_set_up(tmp_path, monkeypatch, capsys, flags, says, never):
    from fiden import cli

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["setup", "--agent", "claude-code", *flags]) == 0
    out = capsys.readouterr().out.split("Next, in your coding agent", 1)[1]
    assert all(s in out for s in says), out
    assert not any(s in out for s in never), out


def test_setup_with_nothing_to_set_up_says_so_and_changes_nothing(tmp_path, monkeypatch, capsys):
    from fiden import cli

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    assert cli.run(["setup", "--agent", "claude-code", "--no-skills", "--no-mcp"]) == 64
    out, err = capsys.readouterr()
    assert "nothing to do: --no-skills and --no-mcp" in err and "Next" not in out + err
    assert not (tmp_path / ".claude").exists() and not (tmp_path / ".mcp.json").exists()


@pytest.mark.parametrize("name", agents.SKILLS)
def test_each_skill_is_valid_for_every_agent_and_its_commands_parse(name, capsys, tmp_path, monkeypatch):
    """Agent Skills' rules (name = folder, lowercase-hyphen, a description of at most 1024
    characters), and every `fiden ...` command the skill tells an agent to run exists with those flags."""
    import re
    import shlex

    from fiden.cli._parser import build

    text = (agents.skills_source() / name / "SKILL.md").read_text()
    front = text.split("---\n")[1]
    fields = dict(line.split(": ", 1) for line in front.strip().splitlines())
    assert fields["name"] == name and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
    assert 50 < len(fields["description"]) <= 1024
    parser = build()
    shell, fence = [], None  # lines of ```bash (or bare ```) blocks
    for line in text.splitlines():
        if line.startswith("```"):
            fence = None if fence is not None else line[3:].strip()
        elif fence in ("", "bash"):
            shell.append(line)
    commands = [ln.split("#")[0].strip() for ln in shell if ln.strip().startswith("fiden ")]
    commands += re.findall(r"`(fiden [^`]+)`", text)
    assert commands
    for cmd in commands:
        placeholder = re.compile(r"^(<.*>|[A-Z_]+(=.*)?|\.\.\.)$")
        argv = ["x" if placeholder.match(a) else a for a in shlex.split(cmd)[1:]]
        monkeypatch.chdir(tmp_path)
        for a in argv:  # the files a command names exist (argparse checks some)
            if re.search(r"\.(jsonl|json|csv|md)$", a):
                (tmp_path / a).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / a).touch()
        try:
            parser.parse_args(argv)
        except SystemExit as exc:
            if exc.code == 0 or (len(argv) == 1 and "are required" in capsys.readouterr().err):
                continue  # --version; or prose naming a command ("`fiden show` prints the run")
            pytest.fail(f"{name}: `{cmd}` does not parse ({exc.code}): {capsys.readouterr().err[-300:]}")
