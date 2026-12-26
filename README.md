# proofloop

Improve a production AI agent with changes that are **proven before they merge**.

proofloop records what your agent does, finds the ways it fails, proposes config and prompt changes,
and accepts one only if it wins on cases the optimizer never saw, without regressing anything you
guard. Everything runs on your machine or in your CI. Traces stay in your own storage.

```
trace ──► cluster failures ──► propose (train) ──► select (validation) ──► gate once (test + guards) ──► report / branch
```

## Why another tool

Prompt optimizers report a score on the cases they were tuned on. Tracing platforms show you the
failures, and then a person decides. proofloop sits in the gap. Its unit of output is an
evidence-backed change, and the evidence is built to be hard to fool:

- **Train / validation / test, each with one job.** Proposers see only training failures. Validation
  picks between candidates, so a change that helps train but not validation is caught as overfitting
  and dropped. The test set never influences a choice: it judges the final config once.
- **Orthogonal splits.** Variants and near-duplicates (by text similarity, MinHash-LSH plus an exact
  check) form one group that lands in one split, so no case has a near-copy on the other side, and
  copies don't count as independent evidence. A training case that nearly copies a val/test case is
  dropped. Assignment is a stable hash: adding cases never moves an existing test case into train.
- **Test-set budget.** A ledger counts how many candidates each test set has judged; past the limit
  the gate fails until the test set is refreshed (pick the best of enough candidates on a fixed test
  set and one passes by chance).
- **Paired statistics.** A cluster bootstrap CI and an exact sign test are computed on per-case
  differences. Variants count as one unit, not as independent evidence.
- **Guard suites.** Other components, end-to-end tasks and safety cases must stay non-inferior.
- **Tamper check.** The test cases and the scorer source are fingerprinted before optimizing and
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

### LangChain and LangGraph

A LangChain or LangGraph agent needs no decorators. Pass the tracer in the run's callbacks
(`pip install 'proofloop[langchain]'`):

```python
from proofloop.integrations.langchain import ProofloopTracer

with pl.trace("run", question, case_id=case.id):
    graph.invoke({"messages": [("user", question)]}, config={"callbacks": [ProofloopTracer()]})
```

Model calls (messages, tool calls, token usage), tool calls (arguments and results), retriever calls,
the graph and its named nodes all become spans. Callbacks can only observe, so these tool spans are
not replayable; to replay, wrap the tool functions with `pl.tool` before building the tools.
`PromptedToolChat(chat=...)` runs a LangChain agent on any proofloop `ChatModel` (tool calls in
text), e.g. on the local Claude Code CLI during development.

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

Before the gate, the winner is simplified: each changed parameter is reverted to its base value in
turn, and a revert that scores no lower on train and validation is kept. A proposal that changed four
settings when two did the work ships as a two-setting change. Pass `simplify=False` to skip this.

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

## Deterministic checks in CI

An LLM judge is slow, costs money and is noisy. Many judged failures have a mechanical signature,
and those belong in a free check that runs on every pull request.

- **Checks are data, not code.** A check is a kind from a fixed catalog (`regex_absent`,
  `regex_present`, `contains_none`, `max_chars`, `max_count`, `json_keys`, `tool_called`,
  `tool_not_called`, `max_tool_calls`, `not_empty`) plus parameters, stored in a JSON file and
  reviewed like a test. Regexes are length-bounded and nested quantifiers are refused, so a
  generated check cannot hang CI. Projects register their own kinds with `@primitive`.
- **Synthesized from judged traces.** `proofloop checks synth` shows a model the judge's failures
  and reasons, and keeps a proposed check only if it fires on no output the judge passed, catches
  failures on held-out examples (split by case group), and catches something the existing checks
  miss. Each kept check records its evidence, including the 95% upper bound on its false-alarm
  rate. Edit a check by hand, then validate it again.
- **Before the judge.** `with_checks(scorer, "proofloop_checks.json")` fails an output on a check
  without calling the judge. The checks are part of the test fingerprint.
- **A ratchet in CI.** `proofloop checks ci` runs the agent and applies only the checks. Each check
  lists its known failures; only new ones fail the build, and only if they reproduce on re-runs.
  `--update` drops known failures that now pass, so the baseline only tightens. See
  `.github/workflows/proofloop-checks.yml`.


## Checking the judge

The LLM judge measures everything else, so an optimizer can learn to please the judge instead of
people. `proofloop.judge` keeps it honest with a small number of human labels:

- `proofloop judge label --traces ...` shows a random sample of judged outputs without the judge's
  verdict, so the verdict cannot anchor the labeler.
- `proofloop judge calibrate` reports agreement, Cohen's kappa, and false-pass and false-fail
  rates with confidence intervals, plus the pass rate corrected for the judge's errors.
- `ppi_mean` and `ppi_paired` use prediction-powered inference: the judge scores every output,
  people label a random sample, and the estimate is unbiased for what people would say. The paired
  form checks a candidate's gain, so a gain only the judge sees is caught.
- `judge_project` turns the judge into a proofloop project, scored on agreement with the labels,
  so the optimizer can find the cheapest judge model and rubric that still agrees with people.
