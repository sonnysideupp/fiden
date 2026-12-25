# proofloop

Improve a production AI agent with changes that are **proven before they merge**.

proofloop records what your agent does, finds the ways it fails, proposes config and prompt changes,
and accepts one only if it wins on cases the optimizer never saw, without regressing anything you
guard. Everything runs on your machine or in your CI. Traces stay in your own storage.

```
trace ──► cluster failures ──► propose changes ──► race on training cases ──► gate on held-out + guards ──► report / branch
```

## Why another tool

Prompt optimizers report a score on the cases they were tuned on. Tracing platforms show you the
failures, and then a person decides. proofloop sits in the gap. Its unit of output is an
evidence-backed change, and the evidence is built to be hard to fool:

- **Held-out split by case group.** The split is deterministic. Metamorphic variants of a case always
  land on the same side as the original, so nothing about a held-out case can leak into optimization.
- **Paired statistics.** A cluster bootstrap CI and an exact sign test are computed on per-case
  differences. Variants count as one unit, not as independent evidence.
- **Guard suites.** Other components, end-to-end tasks and safety cases must stay non-inferior.
- **Tamper check.** The held-out cases and the scorer source are fingerprinted before optimizing and
  checked at the gate. Candidates may only change declared parameters.
- **Replay fidelity.** Tool calls replay from recordings. The gate rejects runs where too many calls
  had to fall back to live execution.

## 1. Trace

Mark component boundaries with decorators:

```python
import proofloop as pl


class Agent:
    @pl.retriever
    def search(self, q: str, k: int): ...

    @pl.llm
    def generate(self, prompt: str) -> str:
        pl.set_attrs(model="claude-sonnet-5-5", temperature=0)
        ...

    @pl.tool
    def run_sql(self, sql: str): ...

    @pl.agent
    def ask(self, question: str): ...
```

To leave the agent's source untouched, instrument existing classes from outside instead:

```python
pl.instrument(ReadOnlyDB, "execute", kind="tool")
pl.instrument(ExampleRetriever, "search", kind="retriever")
```

In production, `pl.configure("traces/prod.jsonl")` appends every `@pl.agent` call as one trace.
`proofloop otlp traces.jsonl out.json` exports traces as OTLP/JSON spans using GenAI semantic
conventions.

### Replay

Tools and retrievers are replayable by default. Inside `pl.trace(cassette=Cassette.from_trace(t))`
they return what they returned in trace `t`, without running. Other settings:

- **A call with new inputs** runs live and is marked as a replay miss. Under `policy="strict"` it
  raises instead.
- **Holding an upstream LLM call fixed** while testing a downstream component: pass
  `include={"planner.generate"}` to the cassette and `replay_names={"planner.generate"}` to the
  trace.

## 2. Describe the project

```python
project = pl.Project(
    name="support-agent",
    build=lambda config: Agent(config).ask,  # a config dict -> a callable target
    base_config={"instructions": "...", "few_shot_k": 0, "model": "small"},
    cases=[pl.Case("c1", {"question": "..."}, expected=...)],
    scorer=lambda case, output, trace: ...,  # bool, float or pl.Score
    space=pl.SearchSpace(
        [
            pl.Param("instructions", text=True, describe="system prompt"),
            pl.Param("few_shot_k", [0, 2, 4, 8]),
            pl.Param("model", ["small", "large"], model=True),
        ]
    ),
    guards=[pl.Suite("end-to-end", e2e_cases, e2e_scorer)],
)
```

Prefer checkable scorers, such as executing the SQL or running the tests, over LLM judges.

### Generating more cases

These live in `proofloop.evals`:

- **Entity swaps:** `substitute({"team": [["CHI", "Chicago Bears"], ...]})` creates variants by
  swapping an entity consistently in both the input and the expected answer.
- **Paraphrases:** `paraphrase(llm, "question")` rewrites the input and keeps the expected answer.
- **From production:** `cases_from_traces(traces)` turns failed production traces into regression cases.

## 3. Optimize and gate

```bash
proofloop eval      app.py:project                 # score + failure types
proofloop clusters  traces.jsonl --llm anthropic:claude-sonnet-5-5
proofloop optimize  app.py:project --proposers sweep,reflect --llm anthropic:claude-sonnet-5-5
proofloop gate      app.py:project --candidate .proofloop/latest/config.json   # exit 1 if rejected
```

Proposers:

- **`sweep`** is coordinate search over discrete parameters: retrieval depth, retry budgets, and which
  model each component uses.
- **`reflect`** shows an LLM the failing *training* traces, grouped by failure type, and asks for
  targeted edits to text and knobs. This is GEPA-style reflective mutation. Proposals outside the
  search space are dropped.

Candidates are raced on the training cases and abandoned early once their paired CI against the
incumbent is entirely below zero. Every evaluation is cached by config, cases, scorer and code
version, so the baseline is never paid for twice.

`optimize` writes three files:

- `report.md`: the PR description, with the verdict, the change, how it was found, the checks,
  per-tag and per-failure-type deltas, and the search log;
- `config.json`: the winning config;
- `run.json`: everything, machine-readable.

`proofloop.ship.commit_branch` commits the config on a new **local** branch. Pushing is left to you.
`.github/workflows/proofloop-gate.yml` is a CI template that runs the gate on pull requests.

## Example

`examples/tiny_sql_agent` is a text-to-SQL agent over SQLite with a deterministic stand-in LLM. It
needs no keys and no GPU:

```bash
uv run proofloop optimize examples/tiny_sql_agent/project.py:project --rounds 3
```

## Development

```bash
uv sync && uv run pytest && uv run ruff check .
```
