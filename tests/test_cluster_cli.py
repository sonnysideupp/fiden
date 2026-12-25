import json

from proofloop.cli import main
from proofloop.cluster import cluster_failures, normalize, signature
from proofloop.llm import ScriptedChat, extract_json
from proofloop.tracing.span import Span, Trace
from proofloop.tracing.store import TraceStore


def _t(tid, spans=(), detail=None, error=None):
    return Trace(
        tid, "run", case_id=tid, spans=list(spans), error=error, outcome={"passed": False, "detail": detail}
    )


def test_normalize_masks_literals_and_numbers():
    assert normalize("no column 'foo' at 12 (id deadbeef12)") == "no column <lit> at <n> (id <id>)"


def test_signature_uses_final_error_not_recovered_ones():
    recovered = _t(
        "a",
        [Span("1", None, "db", "tool", error="UndefinedColumn: x"), Span("2", None, "db", "tool")],
        "wrong rows",
    )
    final = _t("b", [Span("1", None, "db", "tool", error="UndefinedColumn: column 'y' missing")])
    assert signature(recovered).startswith("wrong:")
    assert signature(final) == "tool:db UndefinedColumn: column <lit> missing"
    assert signature(_t("c", error="KeyError: 'q'")) == "crash: KeyError: <lit>"


def test_cluster_groups_and_llm_merges():
    traces = [_t(f"a{i}", detail=f"expected {i} rows") for i in range(3)] + [
        _t("b", detail="timeout after 5s")
    ]
    traces.append(Trace("ok", "run", outcome={"passed": True}))
    clusters = cluster_failures(traces)
    assert [c.size for c in clusters] == [3, 1]
    llm = ScriptedChat(['```json\n[{"groups": [0, 1], "label": "slow or wrong", "description": "d"}]\n```'])
    (merged,) = cluster_failures(traces, llm)
    assert merged.size == 4 and merged.label == "slow or wrong" and len(merged.keys) == 2


def test_cluster_survives_bad_llm_output():
    traces = [_t("a", detail="x"), _t("b", detail="y")]
    assert len(cluster_failures(traces, ScriptedChat(["no json here"]))) == 2


def test_extract_json():
    assert extract_json('Sure! {"a": [1, 2]} thanks') == {"a": [1, 2]}


SPEC = "examples/tiny_sql_agent/project.py:project"


def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    from pathlib import Path

    import project as tiny_project

    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    tiny_project.project.workdir = str(tmp_path / "wd")
    traces = tmp_path / "t.jsonl"
    assert main(["eval", SPEC, "--traces", str(traces)]) == 0
    assert "passed" in capsys.readouterr().out and len(TraceStore(traces).load()) == 48

    assert main(["clusters", str(traces)]) == 0
    assert "failure types" in capsys.readouterr().out
    assert main(["show", str(traces), "--failed", "--limit", "1"]) == 0
    assert "verdict: FAIL" in capsys.readouterr().out
    assert main(["otlp", str(traces), str(tmp_path / "o.json")]) == 0
    otlp = json.loads((tmp_path / "o.json").read_text())
    assert otlp["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"]

    out = tmp_path / "opt"
    assert main(["optimize", SPEC, "--rounds", "3", "--out", str(out)]) == 0
    assert (out / "report.md").exists()
    assert main(["gate", SPEC, "--candidate", str(out / "config.json")]) == 0
    assert "ACCEPTED" in capsys.readouterr().out
    base = tmp_path / "base.json"
    base.write_text(json.dumps(tiny_project.BASE))
    assert main(["gate", SPEC, "--candidate", str(base)]) == 1
