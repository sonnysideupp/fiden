# Quickstart: plain Python

Any agent you can call from Python. No framework, no platform, no keys for the first steps.

```bash
pip install git+https://github.com/sonnysideupp/fiden
fiden start --demo        # what the first verdict looks like, on bundled traces
```

## Record runs

```python
import fiden as fd

store = fd.TraceStore("traces.jsonl")


@fd.tool
def lookup_order(order_id: str) -> dict: ...


@fd.agent
def answer(question: str, instructions: str = "You are a support agent.") -> str: ...


with fd.trace("support", {"question": q}, store=store) as t:
    answer(q)
    t.outcome = {"passed": is_right}  # or leave it unscored: fiden start --judge SPEC grades it
```

`fiden start --traces traces.jsonl` gives the first verdict on them.

## Gate a change

Describe the cases and the scorer in a project file (`fiden init --template function` writes one with
TODOs; `fiden init --auto --llm SPEC` writes a working one by reading your repository):

```python
import fiden as fd


def score(case: fd.Case, output, trace) -> bool:  # or fd.Score(value, passed, detail), or fd.llm_judge(...)
    return case.expected in output


project = fd.Project(
    name="support",
    build=lambda config: lambda question: answer(question, **config),  # called with each case's inputs
    base_config={"instructions": "You are a support agent."},  # what a candidate may change
    cases=[fd.Case(id="refund-7", inputs={"question": "Refund order 7?"}, expected="already refunded")],
    scorer=score,
)
```

```bash
fiden doctor --project fiden_project.py:project
fiden eval fiden_project.py:project --repeat-failures 2
fiden gate fiden_project.py:project --candidate my_change.json
```

A worked project with no keys: `examples/tiny_sql_agent/project.py`. Next:
[Your own agent](../guides/your-agent.md), [Optimize and gate](../guides/optimize.md).
