# Quickstart: plain Python

Any agent you can call from Python. No framework, no platform, no keys for the first steps.

```bash
pip install git+https://github.com/sonnysideupp/fiden
fiden start --demo        # what the first verdict looks like, on bundled traces
```

Every snippet below runs as written, in an empty directory (the docs tests run them).

## The agent

Mark the agent and its tools, so fiden records each call and can replay the tools later. Here a
stand-in support agent answers from a tiny order table; yours calls a model.

```python
# agent.py
import fiden as fd

STATUSES = ["refunded", "shipped", "processing"]
ORDERS = {str(n): {"status": STATUSES[n % 3]} for n in range(1, 61)}


@fd.tool
def lookup_order(order_id: str) -> dict:
    return ORDERS.get(order_id, {"status": "unknown"})


@fd.agent
def answer(question: str, instructions: str = "You are a support agent.") -> str:
    order_id = "".join(ch for ch in question if ch.isdigit())
    status = lookup_order(order_id)["status"]
    reply = {"refunded": "already refunded", "shipped": "on its way", "processing": "being packed"}
    text = f"Order {order_id} is {reply.get(status, 'not found')}."
    return text if "brief" in instructions.lower() else f"Thanks for asking! {text}"
```

## Record runs

Wrap each production call in `fd.trace` and say whether it went right, if you know:

```python
# record.py
import fiden as fd
from agent import answer

store = fd.TraceStore("traces.jsonl")
for q, expected in [("Refund order 3?", "already refunded"), ("Where is order 4?", "on its way")]:
    with fd.trace("support", {"question": q}, store=store) as t:
        out = answer(q)
        t.outcome = {"passed": expected in out}  # or leave it unscored: fiden start --judge SPEC grades it
```

```bash
python record.py
fiden start --traces traces.jsonl     # the first verdict on them
```

## Gate a change

Describe the cases, the scorer and what a change may touch in a project file (`fiden init --template
function` writes one with TODOs; `fiden init --auto --llm SPEC` writes a working one by reading your
repository):

```python
# fiden_project.py
import fiden as fd
from agent import ORDERS, answer

EXPECTED = {"refunded": "already refunded", "shipped": "on its way", "processing": "being packed"}


def score(case: fd.Case, output, trace) -> bool:  # or fd.Score(value, passed, detail), or fd.llm_judge(...)
    return case.expected in output and len(output) <= 40  # right, and short enough for a chat bubble


cases = [
    fd.Case(
        id=f"order-{order}",
        inputs={"question": f"Where is order {order}?"},
        expected=EXPECTED[info["status"]],
    )
    for order, info in ORDERS.items()
]

project = fd.Project(
    name="support",
    build=lambda config: lambda question: answer(question, **config),  # called with each case's inputs
    base_config={"instructions": "You are a support agent."},
    cases=cases,
    scorer=score,
    # what a candidate may change: a change to anything not declared here is refused
    space=fd.SearchSpace([fd.Param("instructions", text=True)]),
)
```

A change is a JSON file with the keys it changes (`my_change.json`):

```json
{"instructions": "You are a support agent. Be brief."}
```

```bash
fiden doctor --project fiden_project.py:project
fiden eval fiden_project.py:project --repeat-failures 2
fiden eval fiden_project.py:project --config my_change.json
fiden gate fiden_project.py:project --candidate my_change.json
```

`fiden eval` shows the base config failing on validation (its replies are too long for the scorer);
`fiden eval --config my_change.json` scores the change there too, next to the base config: the gate refuses, spending
nothing, a change with no validation result or a worse one than the base config's (the
[val check](../concepts/test-set-ledger.md#the-val-check)). The gate runs the change on the held-out test split and prints ACCEPTED (exit 0) with the
permutation test and its bounds behind it. With fewer cases it would say INSUFFICIENT_EVIDENCE (exit
3) rather than guess: `fiden power fiden_project.py:project` says whether a gate can decide, and
`fiden tests generate` / `fiden tests draft` help write more cases.

A worked project with no keys: `examples/tiny_sql_agent/project.py`. Next:
[Your own agent](../guides/your-agent.md), [Optimize and gate](../guides/optimize.md).
