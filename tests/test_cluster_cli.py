import json

from fiden.cli import main
from fiden.cluster import cluster_failures, normalize, signature
from fiden.llm import ScriptedChat, extract_json
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore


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
    assert main(["eval", SPEC, "--split", "all", "--spend-test-look", "--traces", str(traces)]) == 0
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


def _run(tid, passed, spans, detail=None, label=None):
    outcome = {"passed": passed, "detail": detail}
    if label:
        outcome["labels"] = {"failure": label}
    return Trace(tid, "run", case_id=tid, spans=list(spans), outcome=outcome)


def _steps(first_error=True):
    """A smolagents-like run: Step 1 fails to parse and is re-prompted, Step 2 goes on."""
    agent = Span("a", None, "agent", "agent")
    s1 = Span("s1", "a", "Step 1", "component", error="AgentParsingError: bad blob" if first_error else None)
    s2 = Span("s2", "a", "Step 2", "component")
    return [agent, s1, s2]


def test_a_recovered_step_error_is_not_the_cause():
    t = _run("f", False, _steps(), detail="said unknown")
    assert signature(t) == "wrong: said unknown"  # Step 2 under the same agent: recovered


def test_errors_passing_runs_share_are_not_causes():
    from fiden.cluster import Contrasts

    def final_parse_error(tid, passed, detail=None):
        return _run(
            tid, passed, [Span("x", None, "Step 4", "component", error="AgentParsingError: z")], detail
        )

    traces = [final_parse_error(f"p{i}", True) for i in range(6)]
    traces += [final_parse_error("f1", False, "said unknown"), final_parse_error("f2", False, "said unknown")]
    c = Contrasts(traces)
    assert c.routine("error component:Step <n> AgentParsingError")
    assert signature(traces[-1], c) == "wrong: said unknown"
    assert signature(traces[-1]).startswith("component:Step <n> AgentParsingError")  # no contrast: as before


def test_a_distinctive_tool_output_groups_failures_with_different_details():
    def faq(tid, passed, answer, detail=None):
        return _run(tid, passed, [Span("t", None, "faq_lookup", "tool", output=answer)], detail)

    traces = [faq(f"p{i}", True, f"Answer {i}: bags are free") for i in range(8)]
    traces += [faq("p9", True, "I don't know the answer.")]
    traces += [faq(f"f{i}", False, "I don't know the answer.", detail=f"missing fact /{w}/")
               for i, w in enumerate(["free", "4", "legroom", "rows"])]  # fmt: skip
    (c,) = cluster_failures(traces)
    assert c.size == 4 and c.key.startswith("after: tool faq_lookup returned")
    assert c.evidence == [
        'tool faq_lookup returned "I don\'t know the answer.": in 4/4 failing runs, 1/9 passing'
    ]
    assert c.to_dict()["example"].startswith("missing fact /")


def test_near_identical_labels_merge_without_a_model():
    labels = [
        "Reply includes internal QA notes, not sendable as-is",
        "Includes internal QA notes; not sendable as-is",
        "Reply includes internal QA review note, not sendable",
        "Omits the default model",
    ]
    traces = [_run(f"f{i}", False, [], label=lab) for i, lab in enumerate(labels)]
    clusters = cluster_failures(traces)
    assert [c.size for c in clusters] == [3, 1]


def test_labeler_sees_contrast_and_routine_patterns():
    traces = [_run(f"p{i}", True, _steps(first_error=False)) for i in range(3)]
    for i in range(3):
        traces[i].spans[1].error = "AgentParsingError: x"
        traces[i].spans[2].error = None
    traces += [_run("f1", False, [Span("e", None, "Step 1", "component", error="AgentParsingError: x")],
                    detail="said unknown")]  # fmt: skip
    traces += [_run("f2", False, [Span("e", None, "Step 1", "component", error="AgentParsingError: x")],
                    detail="said unknown")]  # fmt: skip
    llm = ScriptedChat(['[{"groups": [0], "label": "Gives up", "description": "d"}]'])
    (c,) = cluster_failures(traces, llm)
    prompt = llm.calls[0][0]["content"]
    assert "about as often in PASSING runs" in prompt and "2/2 failing runs, 3/3 passing" in prompt
    assert c.label == "Gives up"


def test_normalize_masks_prefixed_ids_but_not_model_names():
    assert normalize("account acct_12345 not found") == "account <id> not found"
    assert normalize("order order-98765 shipped") == "order <id> shipped"
    assert normalize("gpt-5 is overloaded") == "gpt-<n> is overloaded"  # the model family stays
