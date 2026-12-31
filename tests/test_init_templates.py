"""fiden init: templates that load and run, --auto on a small repo (scripted model), and the hosted
fiden: models (fake server)."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import fiden as fd
from fiden import setup_agent
from fiden.errors import Unavailable
from fiden.llm import ScriptedChat, make_llm
from fiden.project import load_project
from fiden.templates import TEMPLATES, render

FIDEN = [sys.executable, "-m", "fiden.cli"]


def run_cli(cwd, *args, **kw):
    return subprocess.run([*FIDEN, *args], cwd=cwd, capture_output=True, text=True, **kw)


@pytest.fixture(autouse=True)
def _generated_projects_leave_nothing_behind():
    """A generated project is loaded in this process: what it puts on sys.path (its folder) and in
    sys.modules (fiden_project, billing_agent) is put back after each test."""
    path = list(sys.path)
    names = ("fiden_project", "billing_agent", "billing_agnet")
    before = {n: sys.modules[n] for n in names if n in sys.modules}
    yield
    sys.path[:] = path
    for n in names:
        sys.modules.pop(n, None)
    sys.modules.update(before)


@pytest.mark.parametrize("template", list(TEMPLATES))
def test_every_template_renders_to_valid_python_with_the_name_filled_in(template):
    import ast

    text = render(template, "support-bot")
    ast.parse(text)
    assert '"support-bot"' in text and "$name" not in text and "$template" not in text


def test_init_template_writes_a_project_that_loads_and_runs_once_filled_in(tmp_path):
    r = run_cli(tmp_path, "init", "--template", "function", "--name", "bot")
    assert r.returncode == 0, r.stderr
    assert {"fiden_project.py", "agent_config.json", "fiden.toml"} <= {p.name for p in tmp_path.iterdir()}
    toml = (tmp_path / "fiden.toml").read_text()
    assert 'project = "fiden_project.py:project"' in toml and '\nconfig_file = "agent_config.json"' in toml
    (tmp_path / "agent_config.json").write_text(json.dumps({"instructions": "Be brief.", "model": "m1"}))
    src = (tmp_path / "fiden_project.py").read_text()
    src = src.replace('        raise NotImplementedError("fiden_project.py: call your agent in build()")',
                      '        return f"{config[\'instructions\']} {question}"')  # fmt: skip
    src = src.replace('JUDGE = "claude-code:haiku"', "from fiden.llm import ScriptedChat\nJUDGE = ScriptedChat("
                      "lambda p: '{\"reasoning\": \"ok\", \"verdict\": \"pass\", \"confidence\": 0.9}')")  # fmt: skip
    src = src.replace("SEED: list[fd.Case] = [", 'SEED: list[fd.Case] = [fd.Case("hi", {"question": "hi"}),')
    (tmp_path / "fiden_project.py").write_text(src)
    p = load_project(str(tmp_path / "fiden_project.py") + ":project", fresh=True)
    res = fd.evaluate(p.build, p.base_config, p.cases, p.scorer)
    assert res.traces[0].output == "Be brief. hi" and res.pass_rate == 1.0
    assert run_cli(tmp_path, "init", "--template", "http").returncode == 64  # never overwrites


def test_the_http_template_sends_the_config_and_records_the_steps_the_agent_reports(tmp_path, monkeypatch):
    got = []

    class Agent(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):  # noqa: N802
            got.append(
                (
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                    self.headers["X-Fiden-Test"],
                )
            )
            body = json.dumps({"output": "Order o1 is on its way.",
                               "steps": [{"tool": "lookup_order", "input": {"id": "o1"}, "output": {"status": "shipped"}}]})  # fmt: skip
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Agent)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("AGENT_URL", f"http://127.0.0.1:{srv.server_address[1]}/agent")
    monkeypatch.setenv("FIDEN_TEST_SECRET", "s3")
    try:
        (tmp_path / "agent_config.json").write_text(json.dumps({"instructions": "x", "model": "m"}))
        (tmp_path / "fiden_project.py").write_text(render("http", "svc"))
        p = load_project(str(tmp_path / "fiden_project.py") + ":project", fresh=True)
        with fd.trace("run", {"question": "where is o1?"}) as t:
            out = p.build(p.base_config)(question="where is o1?")
    finally:
        srv.shutdown()
    assert out == "Order o1 is on its way."
    assert got[0] == (
        {"input": {"question": "where is o1?"}, "config": {"instructions": "x", "model": "m"}},
        "s3",
    )
    assert [(s.kind, s.name) for s in t.spans] == [("tool", "lookup_order")]


AGENT_PY = '''import os
SYSTEM = "You answer billing questions for Acme. Never promise refunds."
MODEL = "claude-haiku-5-5"
API_KEY = "sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAA"

def lookup_invoice(invoice_id: str) -> dict:
    """Find an invoice."""
    return {"id": invoice_id, "total": 42}

def answer(question: str, system: str = SYSTEM, model: str = MODEL) -> str:
    return f"[{model}] {system[:10]} {question} {lookup_invoice('i1')['total']}"
'''

GOOD = {
    "project_py": render("function", "billing").replace(
        "# from my_agent import answer", "import sys\nsys.path.insert(0, str(Path(__file__).parent))\n"
        "import billing_agent\nbilling_agent.lookup_invoice = fd.tool(billing_agent.lookup_invoice)",
    ).replace('        raise NotImplementedError("fiden_project.py: call your agent in build()")',
              '        return billing_agent.answer(question, system=config["instructions"], model=config["model"])'),
    "agent_config": {"instructions": "You answer billing questions for Acme. Never promise refunds.",
                     "model": "claude-haiku-5-5"},
    "edits": [],
    "notes": ["RUBRIC still needs your words"],
}  # fmt: skip


def repo(tmp_path):
    (tmp_path / "billing_agent.py").write_text(AGENT_PY)
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=sk-ant-api03-BBBBBBBBBBBBBBBBBBBBBBBBBBB\n")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "billing_agent.py"], cwd=tmp_path, check=True)
    return tmp_path


def test_auto_reads_the_repo_without_secrets_and_repairs_a_project_that_does_not_load(tmp_path):
    root = repo(tmp_path)
    broken = {
        **GOOD,
        "project_py": GOOD["project_py"].replace("import billing_agent", "import billing_agnet"),
    }
    llm = ScriptedChat([json.dumps(broken), json.dumps(GOOD)])
    s = setup_agent.setup(root, llm, name="billing", log=lambda m: None)
    first = llm.calls[0][0]["content"]
    assert s.template == "function" and s.checked["params"] == ["instructions", "model"]
    assert setup_agent.write(root, s) == ["fiden_project.py", "agent_config.json"]
    p = load_project(str(root / "fiden_project.py") + ":project", fresh=True)
    assert p.build(p.base_config)(question="total?").endswith("total? 42")
    seen = setup_agent.context(root, setup_agent.repo_files(root))
    assert "billing_agent.py" in seen and "AAAAAAAA" not in seen and ".env" not in seen
    assert "BBBBBBBB" not in first and "AAAAAAAA" not in first and "billing_agent.py" in first


def test_auto_rejects_secrets_edits_that_do_not_fit_and_invented_config_then_makes_the_patch(tmp_path):
    root = repo(tmp_path)
    leaky = {**GOOD, "agent_config": {**GOOD["agent_config"], "key": "sk-ant-api03-CCCCCCCCCCCCCCCCCCCCCC"}}
    misfit = {**GOOD, "edits": [{"path": "billing_agent.py", "old": "SYSTEM = 'nope'", "new": "x"}]}
    invented = {
        **GOOD,
        "agent_config": {**GOOD["agent_config"], "instructions": "You are a helpful billing bot."},
    }
    wired = {**GOOD, "edits": [{"path": "billing_agent.py", "old": 'MODEL = "claude-haiku-5-5"\n',
             "new": 'import json\nMODEL = json.load(open("agent_config.json"))["model"]\n'}]}  # fmt: skip
    llm = ScriptedChat([json.dumps(leaky), json.dumps(misfit), json.dumps(invented), json.dumps(wired)])
    msgs = []
    s = setup_agent.setup(root, llm, log=msgs.append, tries=4)
    assert "secret" in msgs[1] and "occurs 0 times" in msgs[2] and "do not appear in the code" in msgs[3]
    assert (
        s.patch.startswith("--- a/billing_agent.py\n+++ b/billing_agent.py")
        and "+MODEL = json.load" in s.patch
    )
    assert setup_agent.write(root, s) == ["fiden_project.py", "agent_config.json", "fiden/wire-config.patch"]
    subprocess.run(["git", "apply", "--check", "fiden/wire-config.patch"], cwd=root, check=True)
    assert 'MODEL = "claude-haiku-5-5"' in (root / "billing_agent.py").read_text()  # not applied


def test_detects_the_framework_from_imports(tmp_path):
    cases = {"from claude_agent_sdk import query\n": "claude-agent-sdk",
             "from agents import Agent, Runner\n": "openai-agents",
             "from langchain.agents import create_agent\n": "langgraph",
             "from fastapi import FastAPI\nimport anthropic\n": "http", "def f(): pass\n": "function"}  # fmt: skip
    for i, (src, want) in enumerate(cases.items()):
        d = tmp_path / str(i)
        d.mkdir()
        (d / "app.py").write_text(src)
        assert setup_agent.detect(d, setup_agent.repo_files(d)) == want


class FakeFidenAPI:
    def __init__(self, credit=True):
        self.calls, fake = [], self
        self.credit = credit

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                self._send(200, {"version": "judge-2027-01"})

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.calls.append((self.headers["Authorization"], body))
                if self.headers["Authorization"] != "Bearer fdk_test":
                    return self._send(401, {"error": "unknown key"})
                if not fake.credit:
                    return self._send(402, {"error": "out of credit"})
                self._send(200, {"text": '{"reasoning": "fine", "verdict": "pass", "confidence": 0.8}',
                                 "usage": {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.001},
                                 "version": "judge-2027-01"})  # fmt: skip

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_fiden_models_call_the_hosted_api_with_the_key_and_out_of_credit_stops_cleanly(monkeypatch, tmp_path):
    api = FakeFidenAPI()
    monkeypatch.setenv("FIDEN_API_URL", api.url)
    monkeypatch.delenv("FIDEN_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="needs FIDEN_API_KEY"):
        make_llm("fiden:judge")
    monkeypatch.setenv("FIDEN_API_KEY", "fdk_test")
    judge = fd.llm_judge("fiden:judge", "Answers the question.")
    judge.bind_workdir(tmp_path)
    case = fd.Case("c", {"q": "hi"})
    assert judge(case, "hello").passed and judge(case, "hello").passed
    assert judge.stats == {"judged": 1, "cached": 1} and api.calls[0][1]["model"] == "judge"
    assert judge.llm.usage["calls"] == 1 and judge.llm.version == "judge-2027-01"
    api.credit = False
    with pytest.raises(Unavailable, match="out of credit"):
        make_llm("fiden:proposer").complete([{"role": "user", "content": "x"}])
    monkeypatch.setenv("FIDEN_API_KEY", "fdk_wrong")
    with pytest.raises(RuntimeError, match="was refused"):
        make_llm("fiden:judge").complete([{"role": "user", "content": "x"}])
    api.server.shutdown()


def test_context_includes_an_entry_point_with_no_agent_keywords(tmp_path):
    (tmp_path / "main.py").write_text('CONFIG = {"instructions": "Be kind.", "k": 2}\nprint(CONFIG)\n')
    (tmp_path / "util.py").write_text("def add(a, b):\n    return a + b\n")
    seen = setup_agent.context(tmp_path, setup_agent.repo_files(tmp_path))
    assert '<file path="main.py">' in seen and '<file path="util.py">' in seen


@pytest.mark.parametrize("template", list(TEMPLATES))
def test_a_rendered_template_has_at_most_two_blank_lines_in_a_row(template):
    text = render(template, "x")
    assert "\n\n\n\n" not in text  # the function template had three blank lines before "# -- scoring"
    assert not text.startswith("\n") and text.endswith("\n") and not text.endswith("\n\n")


@pytest.mark.parametrize(
    "env, claude, expected",
    [
        ({"ANTHROPIC_API_KEY": "sk-ant-test"}, False, 'llm = "anthropic:claude-sonnet-5-5"'),
        ({}, True, 'llm = "claude-code:sonnet"'),
        ({}, False, '# llm = "anthropic:claude-sonnet-5-5"'),
    ],
)
def test_init_names_a_draft_model_doctor_finds_usable_or_none(tmp_path, env, claude, expected):
    # it always wrote anthropic:claude-sonnet-5-5, and `fiden doctor` then failed on ANTHROPIC_API_KEY on a
    # machine with only Claude Code
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if claude:
        (bin_dir / "claude").write_text("#!/bin/sh\nexit 0\n")
        (bin_dir / "claude").chmod(0o755)
    import os

    base = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "FIDEN_API_KEY")
    }
    full_env = {**base, **env, "PATH": f"{bin_dir}{os.pathsep}{os.path.dirname(sys.executable)}"}
    project = tmp_path / "p"
    project.mkdir()
    assert run_cli(project, "init", "--template", "function", env=full_env).returncode == 0
    draft = (project / "fiden.toml").read_text().split("[draft]\n", 1)[1].splitlines()[0]
    assert draft.startswith(expected)
    doctor = run_cli(project, "doctor", "--json", env=full_env)
    models = next(c for c in json.loads(doctor.stdout)["checks"] if c["name"] == "models")
    assert models["status"] != "FAIL", models
