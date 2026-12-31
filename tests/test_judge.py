import random

import fiden as fd
from fiden.judge import (
    Label,
    LabelStore,
    calibrate,
    judge_project,
    output_key,
    ppi_mean,
    ppi_paired,
)
from fiden.optimize.space import Param, SearchSpace


def _biased_world(rng, n, p_human=0.6, false_pass=0.4, false_fail=0.05):
    """Human truth plus a lenient judge: it passes 40% of what people fail."""
    out = []
    for _ in range(n):
        h = rng.random() < p_human
        j = (rng.random() >= false_fail) if h else (rng.random() < false_pass)
        out.append((float(j), float(h)))
    return out


def test_calibration_counts_each_error_kind():
    pairs = [(True, True)] * 40 + [(False, False)] * 40 + [(True, False)] * 15 + [(False, True)] * 5
    c = calibrate(pairs)
    assert c.n == 100 and c.agreement == 0.8
    assert c.false_pass_rate == 15 / 55 and c.false_fail_rate == 5 / 45
    assert 0.55 < c.kappa < 0.65 and c.agreement_ci[0] < 0.8 < c.agreement_ci[1]
    assert "kappa" in c.render()


def test_ppi_corrects_a_lenient_judge_and_covers():
    rng = random.Random(1)
    covered, judge_bias = 0, []
    for _ in range(300):
        world = _biased_world(rng, 400)
        labeled = rng.sample(world, 60)
        est = ppi_mean([j for j, _ in world], labeled)
        truth = 0.6
        covered += est.ci_low <= truth <= est.ci_high
        judge_bias.append(est.judge_only - truth)
    assert covered / 300 >= 0.92  # nominal 95%
    assert sum(judge_bias) / 300 > 0.1  # the judge alone overstates the pass rate by ~0.13


def test_ppi_paired_catches_a_judge_pleasing_gain():
    """The candidate learned to please the judge: the judge sees +30 points, people see nothing."""
    rng = random.Random(2)
    judged, rows = [], []
    for _ in range(300):
        h = float(rng.random() < 0.5)
        jb = h if rng.random() < 0.9 else 1 - h
        jc = 1.0 if rng.random() < 0.8 else h  # pleases the judge whatever the truth
        judged.append((jb, jc))
        rows.append((jb, jc, h, h))
    est = ppi_paired(judged, rng.sample(rows, 80))
    assert est.judge_only > 0.2
    assert est.ci_low <= 0.0 <= est.ci_high


def test_labels_store_latest_wins(tmp_path):
    store = LabelStore(tmp_path / "labels.jsonl")
    store.add(Label("c1", "Right, exactly.", False))
    store.add(Label("c1", "Right,  exactly. ", True, note="changed my mind"))  # same output, spacing
    labels = store.load()
    assert len(labels) == 1 and labels[output_key("c1", "Right, exactly.")].passed


def test_optimizer_picks_the_judge_that_agrees_with_people():
    rng = random.Random(3)
    outputs = []
    for i in range(80):
        good = rng.random() < 0.5
        text = f"reply {i} " + ("calm question?" if good else "Right, exactly! " + "so " * (i % 5))
        outputs.append((fd.Case(f"m{i}", {"q": str(i)}, tags=["coding"]), Label(f"m{i}", text, good)))

    def build_judge(config):
        if config["rubric"] == "strict":
            return lambda case, out: "Right, exactly" not in out
        return lambda case, out: True  # a judge that passes everything

    project = judge_project(
        "judge",
        outputs,
        build_judge,
        {"rubric": "lenient"},
        SearchSpace([Param("rubric", ["lenient", "strict"])]),
    )
    s = project.splits()
    assert s.train and s.val and s.test
    run = fd.evaluate(project.build, {"rubric": "strict"}, s.test, project.scorer)
    base = fd.evaluate(project.build, {"rubric": "lenient"}, s.test, project.scorer)
    assert run.mean == 1.0 and base.mean < 0.8


def test_label_then_calibrate_from_the_cli(tmp_path, capsys):
    from fiden.cli import cmd_judge_label, main
    from fiden.tracing.span import Trace
    from fiden.tracing.store import TraceStore

    store = TraceStore(tmp_path / "traces.jsonl")
    for i in range(6):  # the judge passes everything; people pass the even ones
        store.save(
            Trace(
                trace_id=f"t{i}",
                name="run",
                case_id=f"c{i}",
                inputs={"q": i},
                output=f"out {i}",
                outcome={"passed": True, "score": 1.0},
            )
        )
    answers = iter(["?", "p", "f", "p", "f", "p", "f"])

    class A:
        traces, labels, n, seed, by = str(tmp_path / "traces.jsonl"), str(tmp_path / "l.jsonl"), 6, 0, "me"

    cmd_judge_label(A, ask=lambda prompt: next(answers))
    shown = capsys.readouterr().out
    assert "PASS" not in shown and "passed" not in shown  # blind to the judge
    assert len(LabelStore(A.labels).load()) == 6
    assert main(["judge", "calibrate", "--traces", A.traces, "--labels", A.labels]) == 0
    assert "false pass 100.0%" in capsys.readouterr().out


def test_claude_code_backend_drops_the_api_key_and_caps_calls(tmp_path, monkeypatch):
    import json as _json
    import stat

    from fiden.llm import ClaudeCodeChat

    fake = tmp_path / "claude"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "prompt = sys.stdin.read()\n"
        "sp = sys.argv[sys.argv.index('--system-prompt') + 1]\n"
        "print(json.dumps({'type': 'result', 'is_error': False, 'total_cost_usd': 0.001,\n"
        "  'result': json.dumps({'key': 'ANTHROPIC_API_KEY' in os.environ, 'system': sp, 'prompt': prompt})}))\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    chat = ClaudeCodeChat("haiku", max_calls=2, binary=str(fake))
    seen = _json.loads(chat.complete([{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]))
    assert seen == {"key": False, "system": "S", "prompt": "hi"}
    multi = _json.loads(
        chat.complete(
            [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
            ]
        )
    )
    assert "<assistant>\nb\n</assistant>" in multi["prompt"]
    try:
        chat.complete([{"role": "user", "content": "x"}])
        raise AssertionError("budget not enforced")
    except RuntimeError as exc:
        assert "max_calls" in str(exc)


def test_labeling_shows_runs_readably_hides_the_judges_verdict_and_keeps_labels_when_input_ends(
    tmp_path, capsys
):
    # HOF's runs carry their own judge's verdict in the output, and their text is Spanish
    from fiden.cli import cmd_judge_label
    from fiden.tracing.codec import encode
    from fiden.tracing.span import Trace
    from fiden.tracing.store import TraceStore

    store = TraceStore(tmp_path / "traces.jsonl")
    for i in range(3):
        store.save(Trace(trace_id=f"t{i}", name="run", case_id=f"c{i}",
                         inputs=encode({"prompt": "¿Cuál es la mejor apuesta?"}),
                         output=encode({"answer": f"Por supuesto {i}.\nDos preguntas.",
                                        "judge": {"passed": True, "rationale": "JUDGE-SAYS-OK"},
                                        "grade": {"template_strict": True}}),
                         outcome={"passed": True, "score": 1.0, "detail": "pass (JUDGE-SAYS-OK)",
                                  "expected": {"must": ["Replies in Spanish"]}}))  # fmt: skip
    answers = iter(["p"])

    def ask(_prompt):
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None  # stdin ends after one label

    class A:
        traces, labels, n, seed, by, show = (
            str(tmp_path / "traces.jsonl"),
            str(tmp_path / "l.jsonl"),
            3,
            0,
            "me",
            None,
        )

    assert cmd_judge_label(A, ask=ask) == 0
    shown = capsys.readouterr().out
    assert "JUDGE-SAYS-OK" not in shown and "template_strict" not in shown  # blind to the judge
    assert "hidden, may carry the verdict: judge, grade" in shown
    assert "¿Cuál es la mejor apuesta?" in shown and "__dict__" not in shown and "\\u00bf" not in shown
    assert "Replies in Spanish" in shown  # the case's spec, which a person grades against
    assert len(LabelStore(A.labels).load()) == 1 and "1 labelled this session" in shown

    A.show, A.labels = "answer,grade", str(tmp_path / "l2.jsonl")
    answers = iter(["q"])
    cmd_judge_label(A, ask=ask)
    shown = capsys.readouterr().out
    assert "template_strict" in shown and "JUDGE-SAYS-OK" not in shown  # exactly the fields asked for
