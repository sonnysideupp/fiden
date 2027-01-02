"""Post-training as a change: training rows from train-split runs only (and the split-leak guard),
the training backend seam (a fake trainer; no real training here), local models served on loopback
(a fake OpenAI-compatible server), and the gate on a fine-tuned model."""

import json
import subprocess
import textwrap

import pytest
import train_support as ts

from fiden.cli import main
from fiden.evals import Case
from fiden.evals.cases import Splits
from fiden.exit_codes import USAGE
from fiden.tracing.store import TraceStore
from fiden.train import backends, data, local

PROJECT = """
import train_support as ts
from pathlib import Path

project = ts.project(Path(__file__).parent / ".fiden")
"""

JUDGE = """
import json
from fiden.llm import ScriptedChat

def reply(prompt):
    if "Write 3 to 7 criteria" in prompt:
        return "- Sends the reply itself, never review notes"
    ok = "NOTES" not in prompt.split("<reply>")[1]
    return json.dumps({"reasoning": "r", "verdict": "pass" if ok else "fail",
                       "problem": "" if ok else "review notes in the reply", "confidence": 0.9})

def make(spec=""):
    return ScriptedChat(reply)
"""


@pytest.fixture(autouse=True)
def plenty_of_disk(monkeypatch):
    """`fiden train run` refuses a nearly full disk; the fake trainer writes a few bytes, so these
    tests must not depend on how full this machine's disk is (one test sets it to nearly full)."""
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(100e9, 50e9, 50e9))


COMPONENT = ["--component", "reviewer", "--component-traces", "runs.jsonl", "--judge", "judge.py:make"]


@pytest.fixture
def crew(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FIDEN_MODELS", raising=False)
    (tmp_path / "proj.py").write_text(PROJECT)
    (tmp_path / "judge.py").write_text(textwrap.dedent(JUDGE))
    p = ts.project(tmp_path / ".fiden")
    TraceStore(tmp_path / "runs.jsonl").save_all(ts.record(p))
    server = ts.FakeOpenAIServer()
    ts.FakeLocalServer.url, ts.FakeLocalServer.started = server.url, []
    monkeypatch.setattr(local, "SERVER_FACTORY", ts.FakeLocalServer)
    backends.register_trainer("fake", ts.FakeTrainer)
    yield p, server
    local.stop_servers()
    server.close()


def _ids(p, *names):
    s = p.splits()
    return {c.id for n in names for c in s[n]}


# -- the split guard --------------------------------------------------------------------------------
def _splits():
    mk = lambda i, g, src=None: Case(i, {}, meta={"group": g, **({"source_case": src} if src else {})})  # noqa: E731
    return Splits([mk("a", "g1", "s1"), mk("b", "g2", "s2"), mk("c", "g9", "s9")],
                  [mk("v", "g3", "s3")], [mk("t", "g4", "s4"), mk("u", "g9", "s5")])  # fmt: skip


def test_only_train_cases_pass_the_guard():
    guard = data.TrainOnly(_splits())
    assert guard.check(_splits().train[0]).id == "a"
    for case in (_splits().val[0], _splits().test[0]):
        with pytest.raises(data.SplitLeak, match="not a training case"):
            guard.check(case)
    # a training case that shares a group with a test case (a near-duplicate) is refused too
    with pytest.raises(data.SplitLeak, match="group 'g9'"):
        guard.check(_splits().train[2])


def test_a_component_case_from_a_test_run_is_refused_even_if_pinned_to_train():
    source = Splits([Case("s1", {}), Case("s2", {})], [Case("s3", {})], [Case("s4", {})])
    guard = data.TrainOnly(_splits(), source)
    sneaky = Case("a", {}, meta={"group": "g1", "source_case": "s4"})  # in train, but from a test case
    with pytest.raises(data.SplitLeak, match="comes from 's4'"):
        guard.check(sneaky)
    outside = Case("a", {}, meta={"group": "g1", "source_case": "elsewhere"})
    with pytest.raises(data.SplitLeak, match="not a training case"):
        guard.check(outside)


def test_collect_refuses_runs_of_held_out_cases(crew):
    p, _ = crew
    splits = p.splits()
    guard = data.TrainOnly(splits)
    runs = ts.record(p)
    with pytest.raises(data.SplitLeak):
        data.collect([("passing", runs)], splits.train, guard, "reviewer")
    train_ids = _ids(p, "train")
    rows = data.collect(
        [("passing", [t for t in runs if t.case_id in train_ids])], splits.train, guard, "reviewer"
    )
    assert rows and {r.case for r in rows} <= train_ids


def test_export_cannot_be_asked_for_another_split(crew, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["train", "export", "proj.py:project", "--split", "test", "--out", "d", *COMPONENT])
    assert exc.value.code == USAGE and "invalid choice: 'test'" in capsys.readouterr().err


# -- export ------------------------------------------------------------------------------------------
def test_sft_export_holds_train_cases_only_with_teacher_rows_and_a_manifest(crew, tmp_path, capsys):
    p, server = crew
    assert main(["train", "export", "proj.py:project", *COMPONENT, "--teacher", "reviewer_model=strong",
                 "--out", "sft", "--quiet"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "teacher sample 1: 30/30 of 30 train cases pass" in out
    manifest = json.loads((tmp_path / "sft" / "manifest.json").read_text())
    held = _ids(p, "val", "test")
    assert set(manifest["source_cases"]) <= _ids(p, "train") and not set(manifest["source_cases"]) & held
    assert all("/reviewer/" in c for c in manifest["cases"])
    assert manifest["teacher"]["config"] == {"reviewer_model": "strong"}
    # the base config's passing calls say exactly what the teacher says here: duplicates are dropped
    assert manifest["by_origin"] == {"teacher": 30}
    assert manifest["split"] == "train" and manifest["split_fingerprint"]
    rows = [json.loads(x) for x in (tmp_path / "sft" / "train.jsonl").read_text().splitlines()]
    rows += [json.loads(x) for x in (tmp_path / "sft" / "valid.jsonl").read_text().splitlines()]
    assert (
        len(rows) == manifest["rows"]["train"] + manifest["rows"]["valid"] and manifest["rows"]["valid"] >= 1
    )
    first = rows[0]["messages"]
    assert [m["role"] for m in first] == ["system", "user", "assistant"]
    assert "DRAFT: answer:" in first[1]["content"] and "NOTES" not in first[2]["content"]
    assert not server.requests  # exporting never calls a local model


def test_passing_base_runs_count_and_the_teacher_fills_only_what_is_short(crew, tmp_path, capsys):
    p, _ = crew
    assert main(["train", "export", "proj.py:project", *COMPONENT, "--teacher", "reviewer_model=strong",
                 "--teacher-samples", "2", "--min-per-case", "2", "--out", "sft", "--quiet"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    # plain and hard tickets already pass the component judge on the base config: the second pass
    # goes only to the picky ones, which have one passing call (the teacher's) of the two wanted
    picky = sum(1 for c in p.splits().train if "picky" in c.inputs["question"])
    assert f"teacher sample 2: {picky}/{picky} of {picky} train cases pass" in out
    manifest = json.loads((tmp_path / "sft" / "manifest.json").read_text())
    assert manifest["teacher"]["runs_made"] == 30 + picky


def test_dpo_pairs_a_passing_and_a_failing_output_of_one_prompt(crew, tmp_path, capsys):
    assert main(["train", "export", "proj.py:project", *COMPONENT, "--teacher", "reviewer_model=strong",
                 "--format", "dpo", "--out", "dpo", "--quiet"]) == 0  # fmt: skip
    rows = [
        json.loads(x)
        for f in ("train.jsonl", "valid.jsonl")
        for x in (tmp_path / "dpo" / f).read_text().splitlines()
    ]
    assert rows and all(set(r) == {"prompt", "chosen", "rejected"} for r in rows)
    assert all("NOTES" in r["rejected"] and "NOTES" not in r["chosen"] for r in rows)
    assert all("picky" in r["prompt"][-1]["content"] for r in rows)  # only picky tickets fail at base


def test_a_changed_data_file_is_refused(crew, tmp_path, capsys):
    main(
        [
            "train",
            "export",
            "proj.py:project",
            *COMPONENT,
            "--teacher",
            "reviewer_model=strong",
            "--out",
            "sft",
            "--quiet",
        ]
    )
    (tmp_path / "sft" / "train.jsonl").write_text('{"messages": []}\n')
    with pytest.raises(ValueError, match="changed since it was exported"):
        data.load_manifest(tmp_path / "sft")


def test_rows_leave_out_replayed_and_nested_component_calls():
    from fiden.tracing.span import Span, Trace

    t = Trace("t1", "x", {}, spans=[
        Span("r", None, "qa", "agent", {}),
        Span("l1", "r", "llm", "llm", {"messages": [{"role": "user", "content": "hi"}]}, output="yo", start=1),
        Span("n", "r", "support", "agent", {}),
        Span("l2", "n", "llm", "llm", {"messages": [{"role": "user", "content": "delegated"}]}, output="no", start=2),
        Span("l3", "r", "llm", "llm", {"messages": [{"role": "tool", "content": [{"text": "obs"}]}]}, output="ok", start=3),
    ])  # fmt: skip
    t.spans[3].attrs = {}
    calls = data.model_calls(t, t.spans[0], "qa")
    assert [s.span_id for s in calls] == ["l1", "l3"]
    assert data.chat_messages(calls[1].inputs) == [{"role": "user", "content": "obs"}]


# -- the training backend ----------------------------------------------------------------------------
def _job(tmp_path, **kw):
    (tmp_path / "d").mkdir(exist_ok=True)
    return backends.TrainJob("mlx-community/Qwen3-8B-4bit", str(tmp_path / "d"), **kw)


def test_mlx_trainer_runs_the_worker_and_reads_its_events(tmp_path):
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        if cmd[1] == "-c":
            return subprocess.CompletedProcess(cmd, 0)
        out = tmp_path / "out"
        (out / "adapters").mkdir(parents=True, exist_ok=True)
        (out / "adapters" / "adapters.safetensors").write_bytes(b"w")
        events = [{"event": "train", "iteration": 10, "train_loss": 1.5, "peak_memory": 11.2, "trained_tokens": 9000},
                  {"event": "val", "iteration": 20, "val_loss": 1.1},
                  {"event": "train", "iteration": 20, "train_loss": 0.9, "peak_memory": 12.7, "trained_tokens": 18000},
                  {"event": "done", "examples": 64}]  # fmt: skip
        (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        return subprocess.CompletedProcess(cmd, 0)

    trainer = backends.MLXTrainer(python="/py", run=run)
    got = trainer.train(_job(tmp_path, iters=20, rank=8), tmp_path / "out")
    cmd = seen[-1]
    assert cmd[:2] == ["/py", str(backends.WORKER)] and "--mask-prompt" in cmd and "--grad-checkpoint" in cmd
    assert (
        cmd[cmd.index("--iters") + 1] == "20" and json.loads(cmd[cmd.index("--lora-json") + 1])["rank"] == 8
    )
    assert got.meta["steps"] == 20 and got.meta["peak_memory_gb"] == 12.7 and got.meta["examples"] == 64
    assert got.meta["val_loss"] == [[20, 1.1]] and got.adapter_path.endswith("adapters")


def test_mlx_trainer_says_what_is_missing(tmp_path):
    fail = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1)  # noqa: E731
    with pytest.raises(RuntimeError, match="cannot import mlx_lm"):
        backends.MLXTrainer(python="/py", run=fail).train(_job(tmp_path), tmp_path / "out")
    with pytest.raises(ValueError, match="SFT only"):
        backends.MLXTrainer(python="/py", run=fail).train(_job(tmp_path, method="dpo"), tmp_path / "out")
    with pytest.raises(ValueError, match="no training backend 'unsloth'"):
        backends.make_trainer("unsloth")


# -- local models --------------------------------------------------------------------------------------
def test_local_specs_are_loopback_only_and_pinned(tmp_path):
    for url in ("http://10.0.0.5:8080/v1", "https://api.openai.com/v1", "http://example.com/v1"):
        with pytest.raises(ValueError, match="served on this machine"):
            local.parse_spec(f"local:m@{url}")
    assert local.parse_spec("local:m@http://127.0.0.1:9/v1") == ("m", None, "http://127.0.0.1:9/v1")
    assert local.parse_spec("local:m@http://localhost:9/v1/")[2] == "http://localhost:9/v1"
    adapter = tmp_path / "a"
    adapter.mkdir()
    (adapter / "adapters.safetensors").write_bytes(b"v1")
    m = local.register_model("m", "base/x", str(adapter), where=tmp_path / "models")
    assert local.resolve(m.spec, tmp_path / "models").digest == m.digest
    (adapter / "adapters.safetensors").write_bytes(b"v2")
    local.register_model("m", "base/x", str(adapter), where=tmp_path / "models")
    with pytest.raises(ValueError, match="retrained or re-registered"):
        local.resolve(m.spec, tmp_path / "models")
    with pytest.raises(ValueError, match="no local model 'nope'"):
        local.resolve("local:nope", tmp_path / "models")


def test_a_retrained_adapter_never_reuses_cached_runs(crew, tmp_path):
    """The result cache and a gate's identity key a local model on its weights' digest, whether the
    config pins it (local:m@digest) or not (local:m): retraining makes it a different config."""
    from fiden.evals.continuation import gate_id
    from fiden.optimize.cache import ResultCache
    from fiden.provenance import config_identity

    p, _ = crew
    adapter = tmp_path / "a"
    adapter.mkdir()
    (adapter / "adapters.safetensors").write_bytes(b"v1")
    v1 = local.register_model("m", "base/x", str(adapter))
    cache = ResultCache(tmp_path / ".fiden")

    def key(value):
        return cache.prefix(p, p.primary, {**p.base_config, "reviewer_model": value})

    assert config_identity({"a": ["local:m"], "b": 1}) == {"a": [v1.spec], "b": 1}
    assert key("local:m") == key(v1.spec)  # the same weights, named either way
    before = key("local:m")
    from fiden.evals.identity import Candidate

    def gid_of():
        return gate_id("fp", Candidate({"reviewer_model": "local:m"}, "v", p.base_config, "v"))

    gid = gid_of()
    (adapter / "adapters.safetensors").write_bytes(b"v2")  # retrained in place, then registered
    v2 = local.register_model("m", "base/x", str(adapter))
    assert v2.digest != v1.digest
    assert key("local:m") != before and key("local:m") == key(v2.spec)
    assert gid_of() != gid
    assert key(v1.spec) != key(v2.spec)  # an old pin stays its own (it fails when it runs)
    assert config_identity("local:m@http://127.0.0.1:9/v1") == "local:m@http://127.0.0.1:9/v1"


def test_a_local_model_is_keyed_on_the_weights_served_and_refuses_bytes_it_was_not_registered_with(
    crew, tmp_path
):
    """Adapter bytes replaced on disk without registering again: the cache key follows the bytes, and
    nothing runs on them until they are registered (`check_weights`). Registered again, a model gets
    its own server, and serve options other than the default are part of its identity."""
    import os

    from fiden.provenance import config_identity

    adapter = tmp_path / "w"
    adapter.mkdir()
    (adapter / "adapters.safetensors").write_bytes(b"one")
    v1 = local.register_model("w", "base/x", str(adapter))
    assert local.identity("local:w") == v1.spec
    local.ensure_server(v1)
    local.ensure_server(v1)  # reused
    assert ts.FakeLocalServer.started.count("w") == 1
    (adapter / "adapters.safetensors").write_bytes(b"two!")  # replaced in place, not registered
    os.utime(adapter / "adapters.safetensors", ns=(1, 1))
    assert local.identity("local:w") != v1.spec and local.identity("local:w").endswith("!unregistered")
    with pytest.raises(ValueError, match="changed on disk since it was registered"):
        local.resolve("local:w")
    with pytest.raises(ValueError, match="changed on disk"):
        local.ensure_server(v1)  # the running server would answer with weights nobody registered
    v2 = local.register_model("w", "base/x", str(adapter))
    local.ensure_server(v2)
    assert ts.FakeLocalServer.started.count("w") == 2  # the new weights get a server of their own
    thinking = local.register_model(
        "w", "base/x", str(adapter), serve={"chat_template_args": {"enable_thinking": True}}
    )
    assert config_identity("local:w") != v2.spec and config_identity("local:w").startswith(thinking.spec)


def test_a_model_named_by_its_server_url_is_never_cached_or_certified(crew, tmp_path, capsys):
    """fiden can't see the weights behind local:NAME@URL: its runs are neither stored nor read, the
    gate says so in one line, each test run is fresh evidence, and the training-data check is
    UNVERIFIED, so the gate is INCONCLUSIVE (never ACCEPTED) unless the model is trusted by flag."""
    import sqlite3

    from fiden.evals.evidence import EvidenceStore
    from fiden.exit_codes import INCONCLUSIVE

    p, server = crew
    spec = f"local:handmade@{server.url}"
    (tmp_path / "cand.json").write_text(json.dumps({"reviewer_model": spec}))
    gate = ["gate", "proj.py:project", "--candidate", "cand.json", *COMPONENT, "--quiet", "--out", "gate"]
    db = tmp_path / ".fiden" / "cache" / "runs.sqlite"

    def stored() -> int:
        with sqlite3.connect(db) as conn:
            return conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]

    assert main(gate) == INCONCLUSIVE
    out = capsys.readouterr().out
    assert (
        f"NOTE  {spec}: fiden can't see the weights behind a server URL, so its runs are never cached" in out
    )
    assert (
        f"UNVERIFIED training data held out: {spec}: served at a URL, so its training data can't be checked"
        in out
    )
    lines = out.splitlines()
    assert any(line.startswith("INCONCLUSIVE: training data held out:") and "fiden train register" in line
               and "--trust-unverified-model" in line for line in lines), lines[-5:]  # fmt: skip
    assert lines[-1].startswith("NEXT  register the local model") and "--trust-unverified-model" in lines[-1]
    first, after_first = len(server.requests), stored()
    assert first > 0
    saved = json.loads((tmp_path / "gate" / "gate.json").read_text())
    assert saved["verdict"] == "INCONCLUSIVE"
    held = next(c for c in saved["checks"] if c["name"] == "training data held out")
    assert held["status"] == "unverified" and held["passed"] is False
    md = (tmp_path / "gate" / "report.md").read_text()
    assert "⚠️ unverified: **training data held out**" in md and "could not check what it was trained on" in md
    fp = saved["evidence"]["fingerprint"]
    looks = EvidenceStore(tmp_path / ".fiden").looks(fp)
    assert looks[-1]["detail"]["made"] > 0 and looks[-1]["detail"]["read"] == 0

    # trusted: the candidate's runs are made again (the base's are reused), nothing is stored, and the
    # check passes as trusted, not verified, in the terminal, gate.json and the report
    assert main([*gate[:-2], "--out", "gate2", "--trust-unverified-model"]) == 0
    out = capsys.readouterr().out
    assert (
        "TRUSTED training data held out:" in out and "trusted, not verified (--trust-unverified-model)" in out
    )
    assert any(line.startswith("ACCEPTED") for line in out.splitlines())
    assert len(server.requests) >= 2 * first and stored() == after_first
    saved = json.loads((tmp_path / "gate2" / "gate.json").read_text())
    held = next(c for c in saved["checks"] if c["name"] == "training data held out")
    assert saved["verdict"] == "ACCEPTED" and held["status"] == "trusted" and held["passed"] is True
    assert saved["models"][0]["verified"] is False and saved["models"][0]["trusted"] is True
    assert "☑️ trusted, not verified:" in (tmp_path / "gate2" / "report.md").read_text()
    again = EvidenceStore(tmp_path / ".fiden").looks(fp)
    assert len(again) == len(looks) + 1 and again[-1]["detail"]["made"] == looks[-1]["detail"]["made"]
    assert again[-1]["runs"] == looks[-1]["runs"]  # every run new to the store: none counted before


def test_an_unverified_check_blocks_only_acceptance():
    """UNVERIFIED turns what would be ACCEPTED into INCONCLUSIVE; a candidate that is worse is still
    REJECTED, and one the split can't judge still INSUFFICIENT_EVIDENCE."""
    import fiden as fd
    from fiden.evals.gate import Check, gate

    cases = [fd.Case(f"c{i}", {"q": i}) for i in range(20)]

    def run(good: bool):
        return fd.evaluate(lambda cfg: lambda q: q % 2 == 0 or cfg["good"], {"good": good}, cases,
                           lambda c, out, t: bool(out))  # fmt: skip

    unverified = Check("training data held out", False, "x: can't be checked", status="unverified")
    better = gate(run(False), run(True), cases, extra_checks=[unverified])
    assert better.verdict == "INCONCLUSIVE" and "training data held out: x: can't be checked" in better.reason
    assert gate(run(False), run(True), cases).verdict == "ACCEPTED"
    worse = gate(run(True), run(False), cases, extra_checks=[unverified])
    assert worse.verdict == "REJECTED"
    trusted = Check("training data held out", True, "x: trusted", status="trusted")
    assert gate(run(False), run(True), cases, extra_checks=[trusted]).verdict == "ACCEPTED"
    assert trusted.label == "TRUSTED" and unverified.label == "UNVERIFIED"
    assert unverified.to_dict()["status"] == "unverified" and "status" not in Check("a", True, "d").to_dict()


def test_serve_command_turns_thinking_off_and_binds_loopback(tmp_path):
    m = local.register_model("m", "mlx-community/Qwen3-8B-4bit", where=tmp_path)
    cmd = local.serve_command(m, 8123, python="/py")
    assert cmd[:4] == ["/py", "-m", "mlx_lm", "server"]
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1" and "--adapter-path" not in cmd
    assert json.loads(cmd[cmd.index("--chat-template-args") + 1]) == {"enable_thinking": False}


def test_local_chat_strips_thinking_sends_no_key_and_notes_usage_on_the_trace(crew, monkeypatch):
    from fiden.llm import label, make_llm
    from fiden.tracing.recorder import trace

    _, server = crew
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-leave")
    local.register_model("base", "mlx-community/Qwen3-8B-4bit")
    chat = make_llm("local:base")
    assert label(chat) == "local:base"
    with trace(inputs={}) as t:
        reply = chat.complete([{"role": "user", "content": "DRAFT: answer: w1"}])
    assert reply == "answer: w1" and server.requests[0]["auth"] is None
    assert server.requests[0]["body"]["model"] == "default_model"
    assert t.meta["local_models"]["local:base"]["output_tokens"] == 8 and chat.usage["cost_usd"] == 0
    assert ts.FakeLocalServer.started == ["base"]
    make_llm("local:base").complete([{"role": "user", "content": "x"}])
    assert ts.FakeLocalServer.started == ["base"]  # one server per base + adapter, shared


def test_a_server_that_went_away_leaves_the_run_unscored(tmp_path):
    from fiden.errors import Unavailable

    port = local.free_port()
    chat = local.LocalChat(f"local:m@http://127.0.0.1:{port}/v1", where=tmp_path)
    with pytest.raises(Unavailable, match="did not answer"):
        chat.complete([{"role": "user", "content": "x"}])


def test_local_model_calls_never_follow_a_redirect(tmp_path):
    """Loopback-only holds whatever the server answers: a redirect, even to another loopback port
    (standing in for anywhere else), is refused, and the target never sees the request."""
    target = ts.FakeOpenAIServer()
    redirector = ts.FakeOpenAIServer(redirect_to=target.url)
    try:
        chat = local.LocalChat(f"local:m@{redirector.url}", where=tmp_path)
        with pytest.raises(RuntimeError, match="HTTP 307"):
            chat.complete([{"role": "user", "content": "DRAFT: hi"}])
        assert not local._alive(redirector.url)  # the health check doesn't follow one either
        assert redirector.requests == [{"redirected": "/v1/chat/completions"}, {"redirected": "/v1/models"}]
        assert target.requests == []
        # the shared opener still follows redirects for everything else (credentials dropped across origins)
        from fiden.tracing.http_api import safe_urlopen

        with safe_urlopen(redirector.url + "/models", timeout=5) as resp:
            assert resp.status == 200 and resp.url == target.url + "/models"
    finally:
        redirector.close()
        target.close()


def test_strip_think():
    assert local.strip_think("<think>\nhmm\n</think>\n\nFinal Answer: hi") == "Final Answer: hi"
    assert local.strip_think("<think> still going") == ""
    assert local.strip_think("plain") == "plain"


# -- train, then gate ------------------------------------------------------------------------------------
def _train(capsys):
    assert main(["train", "export", "proj.py:project", *COMPONENT, "--teacher", "reviewer_model=strong",
                 "--out", "sft", "--quiet"]) == 0  # fmt: skip
    assert main(["train", "run", "--data", "sft", "--base", "mlx-community/Qwen3-8B-4bit", "--name", "rev",
                 "--backend", "fake", "--iters", "30"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    spec = next(line.split()[1] for line in out.splitlines() if line.startswith("model: "))
    return spec


def test_a_fine_tuned_model_is_gated_like_any_change(crew, tmp_path, capsys):
    p, server = crew
    spec = _train(capsys)
    assert spec.startswith("local:rev@")
    model = local.load_model("rev")
    assert model.training["data"]["teacher"]["config"] == {"reviewer_model": "strong"}
    assert model.training["job"]["iters"] == 30 and model.training["metrics"]["peak_memory_gb"] == 9.5
    (tmp_path / "cand.json").write_text(json.dumps({"reviewer_model": spec}))
    code = main(["gate", "proj.py:project", "--candidate", "cand.json", *COMPONENT,
                 "--out", "gate"])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and "ACCEPTED" in out
    assert "PASS  training data held out:" in out and "none is a validation or test case" in out
    assert "PASS  guard: end-to-end" in out
    # the comparison report shows the model and what serving it cost: terminal, report.md, report.html
    flat = " ".join(out.split())
    assert (
        f"model reviewer_model = {spec}: mlx-community/Qwen3-8B-4bit + LoRA (mlx, rank 16, 30 steps" in flat
    )
    gate = json.loads((tmp_path / "gate" / "gate.json").read_text())
    ran = gate["primary"]["n"]  # the test runs it made: one per group
    assert (
        f"local test: {spec}: {ran} calls in {ran} runs" in flat
        and "API cost $0.00" in flat
        and "tok/s generated" in flat
    )
    md = (tmp_path / "gate" / "report.md").read_text()
    from fiden.compare.markdown import Text

    md_spec = Text()(spec)  # markdown defuses the @ (no GitHub mention)
    assert "## Models in this change" in md and f"- **reviewer_model** = {md_spec}: mlx-community/" in md
    assert f"  - test: {md_spec}: {ran} calls" in md and f"  - guard: end-to-end: {md_spec}: 20 calls" in md
    html = (tmp_path / "gate" / "report.html").read_text()
    assert "Models in this change" in html and "API cost $0.00 (served on this machine)" in html
    assert gate["models"][0]["training"]["data"]["split"] == "train"
    assert (
        gate["local_usage"]["test"][spec]["calls"] == ran
        and gate["local_usage"]["test"][spec]["api_usd"] == 0
    )
    assert all(r["auth"] is None for r in server.requests)


def test_a_model_trained_on_test_cases_is_rejected_before_any_run(crew, tmp_path, capsys):
    p, server = crew
    spec = _train(capsys)
    path = tmp_path / ".fiden" / "models" / "rev" / "model.json"
    record = json.loads(path.read_text())
    test_case = sorted(_ids(p, "test"))[0]
    record["training"]["data"]["source_cases"].append(test_case)  # as if the rows had held a test case
    path.write_text(json.dumps(record))
    (tmp_path / "cand.json").write_text(json.dumps({"reviewer_model": spec}))
    code = main(["gate", "proj.py:project", "--candidate", "cand.json", *COMPONENT, "--quiet"])
    out = capsys.readouterr().out
    assert (
        code == 1
        and f"FAIL  training data held out: {spec} was trained on held-out cases: {test_case}" in out
    )
    assert "REJECTED" in out and not server.requests
    assert f"MODEL reviewer_model = {spec}: mlx-community/Qwen3-8B-4bit + LoRA" in out


def test_a_base_open_model_is_a_change_too(crew, tmp_path, capsys):
    assert main(["train", "register", "qwen", "--base", "mlx-community/Qwen3-8B-4bit"]) == 0
    spec = capsys.readouterr().out.split()[1]
    (tmp_path / "cand.json").write_text(json.dumps({"reviewer_model": spec}))
    code = main(["gate", "proj.py:project", "--candidate", "cand.json", *COMPONENT])
    out = capsys.readouterr().out
    assert (
        code == 0 and "PASS  training data held out: " + spec + ": no training record (a base model)" in out
    )
    assert main(["train", "models"]) == 0 and spec in capsys.readouterr().out


def test_an_adapter_registered_by_hand_is_unverified_not_a_base_model(crew, tmp_path, capsys):
    """An adapter fiden did not train has no record of its training data: it may have been trained on
    the test cases, so the check is UNVERIFIED (the gate is INCONCLUSIVE, never ACCEPTED) until the
    user trusts it by flag, as for a model served at a URL. It was passed as "a base model"."""
    from fiden.exit_codes import INCONCLUSIVE

    adapter = tmp_path / "mine"
    adapter.mkdir()
    (adapter / "adapters.safetensors").write_bytes(b"trained somewhere else")
    assert main(["train", "register", "hand", "--base", "mlx-community/Qwen3-8B-4bit",
                 "--adapter", str(adapter)]) == 0  # fmt: skip
    spec = capsys.readouterr().out.split()[1]
    (tmp_path / "cand.json").write_text(json.dumps({"reviewer_model": spec}))
    gate = ["gate", "proj.py:project", "--candidate", "cand.json", *COMPONENT, "--out", "gate"]
    assert main(gate) == INCONCLUSIVE
    out = capsys.readouterr().out
    assert "a base model" not in out
    assert (
        f"UNVERIFIED training data held out: {spec}: an adapter with no training record, so what it was "
        "trained on can't be checked" in out
    )
    assert out.splitlines()[-1].startswith("NEXT  train the adapter with fiden train run")
    held = next(
        c
        for c in json.loads((tmp_path / "gate" / "gate.json").read_text())["checks"]
        if c["name"] == "training data held out"
    )
    assert held["status"] == "unverified" and held["passed"] is False

    assert main([*gate[:-2], "--out", "gate2", "--trust-unverified-model"]) == 0
    out = capsys.readouterr().out
    assert "TRUSTED training data held out:" in out and "trusted, not verified" in out


def test_training_refusals_exit_64_and_a_failed_run_exits_70(crew, tmp_path, capsys, monkeypatch):
    """Through `fiden.cli:run`, the real entry point: a refusal (configuration or environment) is a
    usage error; a run that started and failed is 70 with a one-line reason, never a verdict code."""
    import shutil
    from collections import namedtuple

    from fiden.cli import run
    from fiden.exit_codes import INTERNAL

    assert main(["train", "export", "proj.py:project", *COMPONENT, "--teacher", "reviewer_model=strong",
                 "--out", "sft", "--quiet"]) == 0  # fmt: skip
    capsys.readouterr()
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(100e9, 98e9, 2e9))
    args = ["train", "run", "--data", "sft", "--base", "b", "--name", "rev", "--backend", "fake"]
    assert run(args) == USAGE and "only 2.0 GB free" in capsys.readouterr().err
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(100e9, 50e9, 50e9))

    # no Python with mlx-lm: refused before anything is written
    mlx = [
        "train",
        "run",
        "--data",
        "sft",
        "--base",
        "b",
        "--name",
        "rev",
        "--python",
        str(tmp_path / "no-python"),
    ]
    assert run(mlx) == USAGE and "point $FIDEN_MLX_PYTHON (or --python)" in capsys.readouterr().err
    assert not (tmp_path / ".fiden" / "models" / "rev").exists()
    assert (
        run([*args[:-2], "--backend", "nope"]) == USAGE
        and "no training backend 'nope'" in capsys.readouterr().err
    )

    def broken(self, job, out):
        raise backends.TrainingFailed(
            "mlx_lm training failed (exit -15); its log: x/train.log\nTraceback ...\nOOM"
        )

    monkeypatch.setattr(ts.FakeTrainer, "train", broken)
    assert run(args) == INTERNAL
    err = capsys.readouterr().err
    assert err == "fiden: training failed: mlx_lm training failed (exit -15); its log: x/train.log\n"
    with pytest.raises(ValueError, match="no local model 'rev'"):  # nothing registered
        local.load_model("rev")
