"""The TypeScript examples, offline. Each is traced two ways: with fiden's SDK (`node agent.ts`) and
with OpenTelemetry (`node agent-otel.ts`). What each sent to `fiden collect`, recorded in
recorded/sdk.json and recorded/otel.json, reads into the runs, failures and graph the docs show. With
node and the example's packages installed (and the SDK built), the example itself runs into a live
collector too."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
from pathlib import Path

import pytest

from fiden.cluster import cluster_failures
from fiden.graph import graph_of
from fiden.tracing.collector import Collector, serve
from fiden.tracing.sources.otlp import from_otlp

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CASES = {
    # (example, how it is traced): (runs, failed, the failure's signature, the run's name, components in the graph)
    ("typescript-ai-sdk", "sdk"): (10, 4, "tool:lookupOrder Error: order <n> not found", "support-agent",
                                   {"support-agent", "scripted-model", "lookupOrder"}),
    ("typescript-ai-sdk", "otel"): (10, 4, "tool:lookupOrder error: order <n> not found", "support-agent",
                                    {"support-agent", "chat scripted-model", "lookupOrder"}),
    ("typescript-openai-agents", "sdk"): (6, 2, "tool:refund_policy error: Error running tool (non-fatal)",
                                          "refund-agent", {"refund-agent", "llm", "refund_policy"}),
    ("typescript-openai-agents", "otel"): (6, 2, "tool:refund_policy error: Error running tool (non-fatal)",
                                           "refund-agent", {"refund-agent", "generation", "refund_policy"}),
}  # fmt: skip
SCRIPT = {"sdk": "agent.ts", "otel": "agent-otel.ts"}
IDS = [f"{example}-{how}" for example, how in CASES]


def _check(traces, case):
    runs, failed, signature, name, components = CASES[case]
    assert len(traces) == runs
    assert {t.name for t in traces} == {name}
    assert sum(t.passed is False for t in traces) == failed
    groups = cluster_failures(traces)
    assert len(groups) == 1 and groups[0].key.startswith(signature), [g.key for g in groups]
    assert components <= {n.name for n in graph_of(traces).nodes.values()}


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_the_recorded_export_reads_into_runs_failures_and_a_graph(case):
    example, how = case
    doc = json.loads((EXAMPLES / example / "recorded" / f"{how}.json").read_text())
    _check(from_otlp(doc, feedback="thumbs"), case)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_the_example_runs_into_fiden_collect(case, tmp_path):
    example, how = case
    if shutil.which("node") is None or not (EXAMPLES / example / "node_modules" / "fiden" / "dist").is_dir():
        pytest.skip(
            "needs node, the example's packages (npm ci in the example) and the SDK built (sdks/typescript)"
        )
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    got, stop, ready = [], threading.Event(), threading.Event()
    c = Collector(got.append, grace=0.2, feedback="thumbs")
    threading.Thread(target=serve, args=(c, "127.0.0.1", port),
                     kwargs={"on_ready": lambda _u: ready.set(), "stop": stop}, daemon=True).start()  # fmt: skip
    assert ready.wait(10)
    try:
        url = f"http://127.0.0.1:{port}"
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "FIDEN_ENDPOINT": url,
            "OTEL_EXPORTER_OTLP_ENDPOINT": url,
        }
        r = subprocess.run(["node", SCRIPT[how]], cwd=EXAMPLES / example, env=env, capture_output=True,
                           text=True, timeout=120)  # fmt: skip
        assert r.returncode == 0, r.stderr
    finally:
        c.flush(force=True)
        stop.set()
    _check(got, case)


def test_show_failed_reads_the_feedback_when_collect_recorded_no_verdicts(tmp_path, capsys):
    """`fiden collect` without --feedback keeps the thumbs as a score; `fiden show --failed` decides
    from it as `fiden start` does, instead of printing nothing."""
    from fiden.cli import run
    from fiden.tracing.store import TraceStore

    doc = json.loads((EXAMPLES / "typescript-ai-sdk" / "recorded" / "otel.json").read_text())
    traces = from_otlp(doc)
    assert all(t.passed is None for t in traces)
    TraceStore(tmp_path / "t.jsonl").save_all(traces)
    assert run(["show", str(tmp_path / "t.jsonl"), "--failed", "--limit", "9"]) == 0
    out = capsys.readouterr().out
    assert out.count("verdict: FAIL (thumbs = 0)") == 4 and "PASS" not in out
