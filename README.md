# fiden

Improve a production AI agent with changes that are **proven before they merge**.

fiden records what your agent does, finds the ways it fails, proposes config and prompt changes,
and accepts one only if it wins on cases the optimizer never saw, without regressing anything you
guard. Everything runs on your machine or in your CI. Traces stay in your own storage.

```
trace ──► re-run failures ──► cluster what repeats ──► propose (train) ──► select (validation) ──► gate once (test + guards) ──► PR comment
                                    │
                    ground truth: draft from traces, derive from the architecture, generate scenarios ──► review ──► cases
```

## Quickstart

```bash
pip install git+https://github.com/sonnysideupp/fiden     # not on PyPI yet
fiden init                                                 # writes fiden.toml: set `project` and `traces` in it
fiden import export.jsonl                                  # or from Phoenix, LangSmith, Langfuse or OpenTelemetry

fiden eval --repeat-failures 2 --traces traces.jsonl       # score; which failures repeat, which were chance
fiden clusters traces.jsonl --min-fail-rate 0.5            # the failure types that repeat
fiden rescore traces.jsonl                                 # after fixing the scorer: re-judge recorded runs
fiden tests draft --failed                                 # draft expected outcomes from failing traces
fiden tests generate -n 20 --aim                           # or invent scenarios aimed at those failure types
fiden review                                               # confirm tests, label outputs, see the dashboard
fiden optimize --out out                                   # search for a better config, gated on test cases
fiden gate --candidate out/config.json --comment gate.md   # the verdict, as a pull-request comment
fiden graph traces.jsonl                                   # the system graph: components, calls, data flow
fiden improve --traces runs.jsonl --llm SPEC --plan        # optimize one component at a time, in blame order
fiden gate --base main --head my-branch                    # or certify any change between two commits
fiden mcp                                                  # or let a coding agent do it (section 7)
```

Every command reads `fiden.toml` from the nearest parent directory. The example in
`examples/tiny_sql_agent` runs all of this without keys except drafting and generating, which need
an LLM. Every model is an adapter (anything with `complete(messages) -> str`; no LiteLLM, no
provider SDKs): `anthropic:<model>`, `openai:<model>[@url]` for any OpenAI-compatible server,
`claude-code:<model>`, or your own as `module:Class` / `file.py:factory`. Register a provider with
`fiden.llm.register(name, factory)` or a `fiden.llm` entry point in an installable package.
Built-in adapters also take `stop=[...]` and `max_tokens=N` per call (`ClaudeCodeChat` streams and
ends the CLI process at the first stop sequence, so a ReAct model can't play out an imagined run);
`fiden.llm.complete(chat, messages, stop=..., max_tokens=...)` works with any adapter, cutting the
reply afterwards for those that don't take them. All `claude-code` models in a process share one
limit on concurrent CLI calls, `$FIDEN_CLAUDE_CODE_WORKERS` (default 4); see
[Fast gates](#fast-gates) for the other providers.

## Trying it on your own agent

Start the project file one of two ways, in the agent's repository:

```bash
fiden init --auto --llm claude-code:sonnet   # reads the repo and writes a project that loads
fiden init --template langgraph              # or: function, http, openai-agents, claude-agent-sdk
```

`--auto` works out the framework from the imports, reads the files where the agent, its prompt and
tools are defined (`.env` files and keys are never read; secrets in code are masked), and writes
`fiden_project.py`. It also writes `agent_config.json` with the prompt and settings the agent runs with
today, copied exactly. It loads the project the way fiden will and repairs it until it does. If the agent hardcodes its
prompt, it also writes `fiden/wire-config.patch`, which makes the agent read `agent_config.json` so an
accepted fix can reach production. Nothing in your code is changed; review the patch and `git apply`
it. A template does the same with TODOs for you to fill in.

What you need:

- **An agent callable from Python.** `build(config)` returns a function that runs one request.
  The settings fiden may change (prompt text, few-shot count, retries, model per component) go in
  `config`; everything else stays your code.
- **Cases with a way to score them.** Existing eval cases work; with no checkable answer, use
  [`fd.llm_judge`](#an-llm-judge). With no cases at all, record traces from production or staging
  (`with fd.trace(...)` per run and `@fd.tool` on tools, or `FidenTracer` for LangChain/LangGraph)
  and turn them into reviewed tests with `fiden tests draft` and `fiden review`.
- **Recorded tool calls, or tools safe to run.** Replays use recorded tool results. Tools that
  change real systems need a state adapter (`fd.track_state`) or a sandboxed copy; see
  [Environment state](#environment-state).
- **An LLM for drafting, proposing and judging** (`--llm anthropic:<model>`,
  `claude-code:<model>` or `openai:<model>[@url]`). Scoring and the gate need none.
  Or fiden's hosted models, `fiden:judge`, `fiden:proposer` and `fiden:setup`, with `FIDEN_API_KEY`
  from fiden cloud. They are tuned on outcomes across teams (which verdicts reviewers overturned,
  which fixes were merged) and keep improving; the open prompts in this package stay the default.

Start with `fiden eval --repeat-failures 2`. If no failure repeats, there is nothing for an
optimizer to fix yet, and the useful output is the test set and the gate. A worked project is in
`examples/tiny_sql_agent/project.py`.

## Status

Early (0.1). What has been measured is in this README, including what did not work: on τ-bench
retail, an agent's failures turned out to be chance or quirks of the answer key, and the gate
rejected the only candidate change. Not yet on PyPI. Issues and reports of runs on real agents,
good or bad, are the most useful contribution.

## Why another tool

Prompt optimizers report a score on the cases they were tuned on. Tracing platforms show you the
failures, and then a person decides. fiden sits in the gap. Its unit of output is an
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
  differences. Variants count as one unit, not as independent evidence. The gate needs both: the
  CI's lower bound above the margin, and the exact one-sided sign test on groups better vs worse at
  1 − confidence (0.05 by default). A bootstrap alone is lenient on few groups (4 better and 0 worse
  can clear it, while the sign test gives p = 1/16), so at the default policy at least 5 test groups
  must improve with none worse (p = 1/32), however many groups the split has.
- **Guard suites.** Other components, end-to-end tasks and safety cases must stay non-inferior.
- **Tamper check.** The test cases, the scorer (its source and the plain data and helpers it reads),
  and every guard suite are fingerprinted before optimizing and checked again at the gate. In CI,
  `fiden gate --expect-fingerprint` takes the fingerprint from the base branch, so a pull request
  that also edits tests or the scorer fails "tests untouched" (protect the workflow file and the
  base branch so the check itself cannot be edited away). Data behind a connection, such as a
  database the scorer queries, is not covered: pin it with a version the scorer reads. Candidates
  may only change declared parameters.
- **Replay fidelity.** Tool calls replay from recordings. When more than 10% of replayable calls on
  either side had to fall back to live execution (`GatePolicy.max_replay_miss_rate = 0.1`: replay
  fidelity must be at least 90%), the runs measured live tools rather than the recorded cases, and
  the verdict is INCONCLUSIVE (exit 2), with the measured miss rate: "candidate 30% (90 of 300) of
  replayable calls ran live". That is no verdict either way; record the missing calls and re-run.
- **Infra noise.** A run that a provider rate limit, an overload, a network or auth error, a replay
  miss, a worker crash or a failing judge stopped says nothing about the agent: it is not run, not a
  failure. Transient ones are retried (twice by default, with backoff) and reported; the rest are
  left out of the scores, and a case whose every run hit one is dropped from both sides, so noise
  can neither penalize nor reward a candidate. Past `GatePolicy.max_infra_rate = 0.1` of runs on
  either side the verdict is INCONCLUSIVE. See [Where errors come from](#where-errors-come-from).

## 1. Trace

Mark component boundaries with decorators:

```python
import fiden as fd


class Agent:
    @fd.retriever
    def search(self, q: str, k: int): ...

    @fd.llm
    def generate(self, prompt: str) -> str:
        fd.set_attrs(model="claude-sonnet-5-5", temperature=0)
        ...

    @fd.tool
    def run_sql(self, sql: str): ...

    @fd.agent
    def ask(self, question: str): ...
```

To leave the agent's source untouched, instrument existing classes from outside instead:

```python
fd.instrument(ReadOnlyDB, "execute", kind="tool")
fd.instrument(ExampleRetriever, "search", kind="retriever")
```

### Traces you already have

No re-instrumenting: import from where your traces already live, or point an OpenTelemetry
exporter at fiden.

```bash
fiden import langsmith --since 7d --feedback thumbs       # LangSmith's API (v2), see below
fiden import langfuse --since 7d --feedback thumbs        # Langfuse's API (v4), see below
fiden import phoenix --since 7d --feedback thumbs         # Arize Phoenix's REST API, see below
fiden import braintrust --since 7d --feedback thumbs      # Braintrust's REST API, see below
fiden import otel_export.json                             # OTLP/JSON: OpenInference, OTel GenAI, OpenLLMetry
fiden collect --port 4318                                 # live OTLP/HTTP endpoint, any language
```

The format is detected. `--feedback NAME` turns production feedback into verdicts: a trace whose
score of that name is below `--threshold` (default 0.5; thumbs down is 0) fails, so failure types
come from what users actually disliked. Crashed traces fail regardless; the rest stay unscored
rather than counted as passes. Re-importing skips traces already in the file.

#### Langfuse

`fiden import langfuse` reads Langfuse's v4 public API (Langfuse Cloud removed the v3 trace and
session endpoints on 2026-11-16). It pages through observation rows
(`/api/public/v2/observations`) and scores (`/api/public/v3/scores`) with their cursors, and
rebuilds each trace:

```bash
export LANGFUSE_PUBLIC_KEY=pk-lf-... LANGFUSE_SECRET_KEY=sk-lf-...
export LANGFUSE_HOST=https://us.cloud.langfuse.com   # default https://cloud.langfuse.com (EU)
fiden import langfuse --since 7d --feedback thumbs --save-raw langfuse.json
fiden import langfuse --session sess-42 --experiments   # one session; experiment items' expected outputs
fiden import langfuse.json                              # the saved rows again, offline
```

- **Keys.** They are read only from those three variables and are never printed or logged.
- **Pacing.** Requests are spaced for Langfuse's General rate limit: `--rate`, default 30 a minute,
  which is the Hobby plan's limit. A 429 waits as long as its `Retry-After` says.
- **The tree.** It is rebuilt from `parentObservationId`, whatever order the rows come in. A row
  whose parent was not exported becomes a top-level span, counted in `meta.orphan_spans`. That
  happens to a trace that began before `--since`.
- **Inputs and outputs.** The trace's input and output are its root observation's.
- **Span kinds.** Generations are model calls; agents, tools and retrievers keep their kind. Embeddings
  count as retrievers. Spans, chains, events, evaluators and guardrails are components. The Langfuse
  type stays in `attrs.langfuse_type`.
- **Span details.** Tokens, cost (`cost_usd`), model, prompt name and version, time to first token
  and timing are carried over.
- **Errors.** An `ERROR` row is a failed span. An `ERROR` root is a crashed run. A `WARNING` is kept as
  an attribute.
- **Scores.** Numeric and boolean scores are the trace's feedback, from most specific to least: the
  trace's own scores, then its observations' scores, then its session's scores. Within each level
  the newest score of a name wins. Categorical and text scores land in `outcome.feedback_labels`. A
  correction score, or an experiment item's expected output, becomes the expected value of a test
  drafted from the trace.
- **Sessions.** Each session is one unit, kept in `meta.group`. A conversation's turns land in the
  same train, validation or test split and are resampled together by the gate's bootstrap. They are
  never counted as independent cases.

Files keep importing too. That covers API pages saved as JSON or JSON Lines, rows one per line, and
exports of the old v3 API, which are traces with observations nested in them or passed with
`--observations obs.json`. The format is detected row by row.

#### LangSmith

`fiden import langsmith` reads LangSmith's v2 API, which replaces `Client.list_runs` (deprecated,
removed from the SDK after 2027-02-15) and the server's `POST /runs/query`. It resolves the project,
pages through its runs (`POST /api/v2/runs/query`) by cursor, reads the feedback given since
`--since` (`GET /api/v1/feedback`), and rebuilds each trace:

```bash
export LANGSMITH_API_KEY=lsv2_...                               # or LANGCHAIN_API_KEY
export LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com    # default https://api.smith.langchain.com
fiden import langsmith --project support-bot --since 7d --feedback thumbs --save-raw langsmith.json
fiden import langsmith --thread 0193f000-... --max-runs 5000    # one conversation, at most 5,000 runs
fiden import langsmith.json                                     # the saved rows again, offline
```

- **Keys.** The key is read only from `LANGSMITH_API_KEY` (or `LANGCHAIN_API_KEY`) and sent as
  `X-API-Key`; it is never printed, logged or saved with `--save-raw`. An org-scoped key also needs
  `LANGSMITH_WORKSPACE_ID`. `--project` takes a name or an id, defaulting to `LANGSMITH_PROJECT`, else
  `default`.
- **The window.** Runs that started in `[--since, --until)` are read. Both bounds are always sent,
  because the API reads only the last day by default and at most 401 days at a time.
- **Pacing.** Requests are spaced to `--rate`, default 60 a minute. LangSmith Cloud's published limit
  for the old run query is 15 requests per 10 s per key. A 429 waits for its `Retry-After` when it has
  one, and otherwise backs off.
- **The tree.** It is rebuilt from `parent_run_ids` (the ancestors, root first), or `dotted_order`, or
  `parent_run_id`, whatever order the rows come in. A run whose parent was not read hangs off its
  nearest ancestor that was, counted in `meta.orphan_spans`.
- **Span kinds.** Run types are read in any case (v2 writes `LLM`, `TOOL`): LLM calls are model calls,
  tools and retrievers keep their kind, embeddings count as retrievers, and chains, prompts and
  parsers are components. The run type stays in `attrs.langsmith_type`.
- **Span details.** Tokens (with their cache and reasoning breakdowns), cost (`cost_usd`), model, time
  to first token and timing are carried over for model calls. A chain's subtree totals are not counted
  again.
- **Errors and runs that did not finish.** An `ERROR` run is a failed span, and an `ERROR` root is a
  crashed run. A `CANCELLED` or `INTERRUPTED` run (a stop button, a graph waiting for a human) is not
  an error: such a root leaves the trace not run, like a case stopped by a usage limit. It is never
  counted as a failure and never drafted into a test, whatever its feedback. So is a root still
  `PENDING` when read.
- **Feedback.** Numeric and boolean feedback is the trace's feedback, from most specific to least: the
  root run's, then its other runs', then its thread's. Within each level the newest wins; the runs'
  `feedback_stats` count as oldest. Categorical feedback lands in `outcome.feedback_labels`. A
  correction becomes the expected value of a test drafted from the trace.
- **Threads.** A thread is one unit, kept in `meta.group`: the run's `thread_id`, else the `thread_id`,
  `session_id` or `conversation_id` metadata LangSmith groups threads by. Its turns land in the same
  split and are resampled together by the gate's bootstrap. A `list_runs` row's top-level
  `session_id` is its project, not a thread.

Dumps of `Client.list_runs` keep importing (lower-case types, `parent_run_id`, `extra.metadata`), as
do saved v2 pages and rows one per line. The format is detected row by row, so one file may mix them.

#### OpenInference and the OpenTelemetry GenAI conventions

OpenTelemetry traces say what each span is in one of two vocabularies, and fiden reads both: an
OTLP/JSON file, `fiden collect`, the live `fd.instrument()` processor and `fiden import phoenix` all
map spans the same way. Each span's convention is detected and kept in `attrs.semconv`
(`openinference`, `genai`, or both). A span carrying both, as Phoenix stores converted GenAI spans,
is read OpenInference first, as Phoenix does on a conflict.

- **Span kinds.** fiden reads every kind of the current
  [OpenInference spec](https://github.com/Arize-ai/openinference/blob/main/spec/general/span-kinds.md):
  - Model calls are `LLM` and `DECISION` (a decision model answers typed questions).
  - `TOOL` and `AGENT` keep their kind.
  - Retrievers are `RETRIEVER`, `RERANKER` and `EMBEDDING`.
  - Components are `CHAIN`, `PROMPT`, `GUARDRAIL` and `EVALUATOR`.

  `UNKNOWN` is left to the other attributes. GenAI's `gen_ai.operation.name` maps the same way:
  `chat`, `execute_tool`, `invoke_agent`, `retrieval`, `embeddings`, and so on. The original kind
  stays in `attrs["openinference.span.kind"]` or `attrs["gen_ai.operation.name"]`. When the run's
  root is the run itself, its kind moves to the trace's `meta`.
- **Sessions.** `session.id` (GenAI: `gen_ai.conversation.id`) becomes `meta.session`, and
  `meta.group` is `session:<id>`. A conversation's turns land in the same split and are resampled
  together by the gate's bootstrap. `user.id` and `tag.tags` are kept too.
- **The execution graph.** `graph.node.id`, `graph.node.parent_id` and `graph.node.name` are kept
  in the span's attributes under the same names, for the system graph.
- **Span details.** fiden carries over:
  - the model, the provider and token counts (`usage`, with cache reads and reasoning tokens);
  - cost (`llm.cost.*` as `cost_usd`, summed into the trace's `meta.cost_usd`);
  - the messages, rebuilt from OpenInference's flattened `llm.input_messages.0.message.*`, and
    GenAI's system instructions, put in front of the messages;
  - the tool calls a model asked for (`tool_calls`), and each tool's name, arguments, result and
    call id;
  - retrieved and reranked documents (`documents`), and the prompt template, its version and
    variables (`prompt`);
  - embedded texts, but never their vectors.
- **Errors.** A failed span's error is its status message, or else the recorded exception
  (`RefundError: order 7 already refunded`), or else `error.type`.
- **Feedback on spans.** OpenInference annotations and evaluations are scores. That covers span,
  trace and session scope (`annotations.0.annotation.*`, `trace.evaluations.*`, and so on) and GenAI
  `gen_ai.evaluation.result` events. A post-hoc carrier, an `EVALUATOR` span linked to a span of
  another trace, scores the linked trace and is not imported as a trace of its own. The most
  specific result of a name wins: the trace's own, then its spans', then its session's. Within a
  level, the newest wins. Numeric scores are `outcome.feedback`, labels are
  `outcome.feedback_labels`, and who judged (`HUMAN`, `LLM`, `CODE`) is `meta.annotators`.

#### Phoenix

`fiden import phoenix` reads a Phoenix server's REST API: self-hosted or Phoenix Cloud. It pages
through the project's spans (`GET /v1/projects/{project}/spans`) with their cursor, in a time
range. Then it reads the span, trace and session annotations of what it read. Phoenix stores
OpenInference spans, so everything above applies.

```bash
export PHOENIX_COLLECTOR_ENDPOINT=https://app.phoenix.arize.com/s/my-space   # default http://localhost:6006
export PHOENIX_API_KEY=...                                                    # if auth is on
fiden import phoenix --project support --since 7d --feedback thumbs --save-raw phoenix.json
fiden import phoenix --session sess-42                  # one session; or --trace ID
fiden import phoenix --dataset refunds --experiments    # also a dataset and its experiments' runs
fiden import phoenix.json                               # the saved rows again, offline
```

- **Configuration.** It is read only from the environment, as Phoenix's own client reads it:
  - the server: `PHOENIX_ENDPOINT`, else `PHOENIX_COLLECTOR_ENDPOINT` (a trailing `/v1/traces` is
    dropped), else `PHOENIX_BASE_URL`;
  - the key: `PHOENIX_API_KEY`, sent as a bearer token and never printed, logged or saved;
  - the project: `--project`, else `PHOENIX_PROJECT` or `PHOENIX_PROJECT_NAME`, else `default`.
- **Pacing.** Requests are spaced to `--rate`, default 60 a minute. A 429 waits as long as its
  `Retry-After` says. The ids whose annotations are read go in batches small enough for any URL
  limit.
- **The window.** `--since` and `--until` bound the spans' start times. A trace that began before
  `--since` brings only its later spans. A span whose parent was not read becomes top-level, and is
  counted in `meta.orphan_spans`.
- **Annotations.** They are the traces' feedback, as above: a trace annotation, then its spans'
  annotations, then its session's. A note, an explanation without a score or label, is no verdict.
  `--no-annotations` skips them.
- **Datasets and experiments.** `--dataset NAME` reads the dataset's examples. An example curated
  from a production span gives that span's trace its expected output (`outcome.expected`) and
  `meta.dataset`. `--experiments` also reads every run of the dataset's experiments
  (`GET /v1/experiments/{id}/json`), with the runs' spans from each experiment's own project. Each
  run's trace gets `meta.experiment`, the reference output as its expected output, and the run's
  evaluations as feedback. A run with no trace, such as one that failed, becomes a trace of its own.
- **License.** Phoenix is under the Elastic License 2.0. fiden only talks to a Phoenix you run, or
  to Phoenix Cloud, over its public API, and includes none of Phoenix's code.

#### Braintrust

`fiden import braintrust` reads a Braintrust project over its REST API: the project's logs, and
optionally experiments and a dataset. Logs come from Braintrust's SQL endpoint (`POST /btql`), one
page per batch of whole traces (`project_logs('<id>', shape => 'traces')`, newest first, the next
page from the `x-bt-cursor` header). Experiments and datasets come from `POST /v1/experiment/{id}/fetch`
and `POST /v1/dataset/{id}/fetch`, page by page. Those pages can repeat an older version of a row,
so only each row's newest version (`_xact_id`) is kept.

```bash
export BRAINTRUST_API_KEY=...                                             # never printed, logged or saved
export BRAINTRUST_API_URL=https://api-eu.braintrust.dev                   # only off the default, https://api.braintrust.dev
export BRAINTRUST_PROJECT=support-bot                                     # or pass --project
fiden import braintrust --since 7d --feedback thumbs --save-raw bt.json   # the project's logs
fiden import braintrust --trace ROOT_SPAN_ID                              # one trace
fiden import braintrust --experiment prompt-v2 --dataset refunds          # also an experiment and a dataset
fiden import braintrust --experiments --no-logs                           # every experiment since --since, no logs
fiden import bt.json                                                      # the saved rows again, offline
```

- **Configuration.** The key and the URL are read only from the environment, as Braintrust's own
  SDK reads them (`BRAINTRUST_API_KEY`, `BRAINTRUST_API_URL`, `BRAINTRUST_ORG_NAME`). The key goes
  out as a bearer token. The project is `--project` (a name or an id), else `BRAINTRUST_PROJECT`.
- **Pacing.** Braintrust allows 20 SQL queries a minute per organization, and `/fetch` calls count
  against it too, so `--rate` defaults to 20 a minute. A 429 waits as long as its `Retry-After`
  says. A large result that Braintrust hands over from object storage (a redirect to another host)
  is followed without the API key.
- **Spans.** Each row is a span: `llm` rows are model calls (tokens, cached tokens, cost and time to
  first token from `metrics`, the model from `metadata.model`), `tool` rows are tool calls, and the
  rest are components. A `task` or `eval` root is the run itself, so its children become the
  trace's top-level spans. Parents come from `span_parents`. A conversation (`metadata.thread_id`,
  `session_id` or `conversation_id`) is one unit for splits and the bootstrap, as elsewhere.
- **Scores.** A row's scores are feedback: the trace's own, then its spans' (a scorer's span). Rows
  an online scoring automation wrote (`span_attributes.purpose: scorer`) are not part of the trace.
- **Experiments and datasets.** An experiment's rows become traces with `meta.experiment` and their
  `expected` output. A row that ran a dataset record (its `origin`) gets that record's expected
  output, and a log trace that a record was curated from gets it too, with `meta.dataset`.
- **fiden's own output** is skipped: `fiden_*` scores, experiments named `fiden-gate-*` or with
  `fiden_run` in their metadata.

`fiden collect` is how agents in other languages send traces: set
`OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318` in a TypeScript, Go or Python agent that uses
OpenTelemetry. JSON works out of the box; protobuf exporters need `pip install 'fiden[otlp] @ git+https://github.com/sonnysideupp/fiden'`.
Record feedback as a span attribute `fiden.feedback.<name>`. Imported traces carry what the source
recorded (inputs, outputs, model and tool calls, errors, timing), enough to cluster failures and
draft tests; replaying a run still needs the agent wired up as a project (below).

### LangChain and LangGraph

A LangChain or LangGraph agent needs no decorators. Pass the tracer in the run's callbacks
(`pip install 'fiden[langchain] @ git+https://github.com/sonnysideupp/fiden'`):

```python
from fiden.integrations.langchain import FidenTracer

with fd.trace("run", question, case_id=case.id):
    graph.invoke({"messages": [("user", question)]}, config={"callbacks": [FidenTracer()]})
```

Model calls (messages, tool calls, token usage), tool calls (arguments and results), retriever calls,
the graph and its named nodes all become spans. Callbacks can only observe, so these tool spans are
not replayable; to replay, wrap the tool functions with `fd.tool` before building the tools. For a
LangGraph graph, `fiden.integrations.langgraph` does more: replayable tool calls, nodes as components,
and per-node tests from a checkpoint (see [LangGraph](#langgraph)).
`PromptedToolChat(chat=...)` runs a LangChain agent on any fiden `ChatModel` (tool calls in
text, see below), e.g. on the local Claude Code CLI during development.

### Text tool calling

`fiden.toolcall` (standard library only) is the protocol every integration uses to run a tool-using
agent on a model with no native tool calling here: tool schemas in the system prompt,
`<tool_call>{json}</tool_call>` blocks back. The parser accepts what models actually write:
Claude's native `<invoke name=...><parameter ...>` markup and its variants, a missing opening or
closing tag, and JSON with a brace or quote left off (repaired). Calls written after a tool result
the model invented are dropped (and the model is stopped before it writes one), unreadable markup
becomes an invalid call or a re-prompt rather than the agent's answer, and text after the calls is
flagged. Each llm span records the trouble as `tool_protocol`, and `fiden eval` prints it per model,
so a harness problem can't decide a model comparison.

### OpenAI Agents SDK, pydantic-ai, smolagents, and any OpenTelemetry instrumentation

Each is a thin optional module (install the framework yourself) that runs the agent on any fiden
`ChatModel` through `fiden.toolcall` and records its steps into the active `fd.trace`:

```python
from fiden.integrations.openai_agents import FidenModelProvider, use_fiden_tracing

use_fiden_tracing()  # the SDK's spans go to fiden instead of OpenAI's exporter
Runner.run_sync(agent, q, run_config=RunConfig(model_provider=FidenModelProvider(chat)))  # optional

from fiden.integrations.pydantic_ai import instrument, prompted_model

processor = instrument()  # pydantic-ai's OTel spans -> fiden
agent = Agent(prompted_model(chat, processor=processor), output_type=Flight)

from fiden.integrations.smolagents import FidenModel, instrument

instrument()  # OpenInference spans and code executions -> fiden
CodeAgent(tools=[...], model=FidenModel(chat))
```

Handoffs are tool calls, pydantic-ai's structured output is output tools, and smolagents' stop
sequences reach the model. `fiden.integrations.otel.FidenSpanProcessor` is the general piece: add it
to any OpenTelemetry `TracerProvider` (OpenInference, OpenLLMetry, logfire, GenAI conventions) and
the spans land in the active fiden trace with kinds, inputs, outputs and token counts, no collector
needed. To write your own integration, `fd.tracing.start_span` / `end_span` open and close spans
from callbacks, nested by span id.

In production, `fd.configure("traces/prod.jsonl")` appends every `@fd.agent` call as one trace.
`fiden otlp traces.jsonl out.json` exports traces as OTLP/JSON spans using GenAI semantic
conventions.

### Replay

Tools and retrievers are replayable by default. Inside `fd.trace(cassette=Cassette.from_trace(t))`
they return what they returned in trace `t`, without running. Other settings:

- **A call with new inputs** runs live and is marked as a replay miss. Under `policy="strict"` it
  raises instead.
- **Holding an upstream LLM call fixed** while testing a downstream component: pass
  `include={"planner.generate"}` to the cassette and `replay_names={"planner.generate"}` to the
  trace.

### Environment state

Replaying an agent that writes (orders, tickets, database rows) needs the world it wrote to.
`fd.track_state(adapter)` snapshots the state when a trace starts and records a JSON-Pointer diff of
what the run changed when it ends. Under a cassette, the snapshot is restored first, so model calls
come from the recording while side-effecting tools run for real against the same starting state.

```python
with fd.trace("run", inputs) as t:
    fd.track_state(fd.SQLiteState(conn))  # or fd.DictState(env, "data")
    agent(inputs)
t.meta["state"]["db"]["changes"]  # [{"op": "replace", "path": "/orders/7/status", ...}]
```

Snapshots are content-addressed (gzip JSON in a `SnapshotStore`), so identical starting states are
stored once. Adapters are a two-method protocol (`snapshot`, `restore`) for anything else.

### Failures that repeat

Agents sample, and simulated users vary, so one failed run is weak evidence. `fiden eval
--repeat-failures K` re-runs each failing case K more times and reports which failures repeat;
failure types, the dashboard and `tests generate --aim` then use only those. On τ-bench retail, 3 of
an agent's 5 train failures never recurred in 3 re-runs, and the 2 that did came from a quirk of the
benchmark's answer key. Set `Project(trials=3)` to score every case over several runs.

### Where errors come from

Every run, live, replayed or imported, gets an error class naming the span the error started in:

| class | what |
|---|---|
| `tool` | a tool raised, timed out, or returned an error-shaped result (`{"error": ...}`, an HTTP status, MCP `isError`) |
| `tool_args` | the model called a tool with bad arguments, or one that doesn't exist |
| `model` | a refusal, a reply cut off at max tokens, output the framework couldn't parse |
| `harness` | the agent's own code raised, or hit a recursion, step or context limit |
| `infra` | provider rate limit, overload, 5xx, auth or network; a replay miss; the scorer failing; a worker crash: not run, not counted |
| `quality` | no error: the scorer failed the answer |

A tool error the agent got past (a retry that worked, another tool) is recorded as recovered and
doesn't class the run. `fiden show` prints each run's `error:` line, `fiden eval` and `fiden gate`
print the breakdown (also in `gate.json` and the history), failure types never mix classes, and
`fiden blame --error-class tool` blames only those failures. Tool outages still count as failures,
reported apart: "15% of failures: a tool raised or timed out". Errors are read from exception type
names and messages (anthropic, openai, httpx, litellm, LangChain, LangGraph, CrewAI, smolagents,
pydantic-ai, OpenAI Agents), without importing them.

A judged pass whose answer says the data couldn't load or asks the user to try again, after a tool
error or a replay miss, is an *ungrounded pass*: the judge passed an apology. It is flagged and
counted, not failed, unless you set `fail_ungrounded`: the check reads the answer's wording, and
owning up to a real outage can be the right reply.

```toml
[errors]
error_patterns = ["^no data recorded"]  # tool outputs that are errors, beyond the defaults
expect_data = ["search_*"]              # tools whose empty result is an error
failure_claims = ["data is unavailable"]  # more ways your agent says it failed
fail_ungrounded = false
retries = 2                             # transient infra errors, with backoff
backoff = 2.0
```

## 2. Describe the project

```python
project = fd.Project(
    name="support-agent",
    build=lambda config: Agent(config).ask,  # a config dict -> a callable target
    base_config={"instructions": "...", "few_shot_k": 0, "model": "small"},
    cases=[fd.Case("c1", {"question": "..."}, expected=...)],
    scorer=lambda case, output, trace: ...,  # bool, float or fd.Score
    space=fd.SearchSpace(
        [
            fd.Param("instructions", text=True, describe="system prompt"),
            fd.Param("few_shot_k", [0, 2, 4, 8]),
            fd.Param("model", ["small", "large"], model=True),
        ]
    ),
    guards=[fd.Suite("end-to-end", e2e_cases, e2e_scorer)],
)
```

Prefer checkable scorers, such as executing the SQL or running the tests, over LLM judges.

### Generating more cases

These live in `fiden.evals`:

- **Entity swaps:** `substitute({"team": [["CHI", "Chicago Bears"], ...]})` creates variants by
  swapping an entity consistently in both the input and the expected answer.
- **Paraphrases:** `paraphrase(llm, "question")` rewrites the input and keeps the expected answer.
- **From production:** `cases_from_traces(traces)` turns failed production traces into regression cases.

## 3. Optimize and gate

```bash
fiden eval      app.py:project                 # score + failure types
fiden clusters  traces.jsonl --llm anthropic:claude-sonnet-5-5
fiden optimize  app.py:project --proposers sweep,reflect --llm anthropic:claude-sonnet-5-5
fiden gate      app.py:project --candidate .fiden/latest/config.json   # exit 1 rejected, 3 no power
```

Each outcome records the version of the scorer that gave it (`outcome["scorer"]`, a hash of its code
and data). After a scorer fix, `fiden rescore traces.jsonl` scores the recorded outputs again,
without running the agent, writes `traces.rescored.jsonl` (or `--in-place`), and lists the verdicts
that changed and how many scores were stale. `TraceStore` skips lines that aren't traces, so the
result cache's files in `.fiden/cache/` load directly.

`fiden clusters` reads failures against the passing runs. A span error that passing runs show
about as often (a step re-prompted after a parse error) is not a cause and does not name a type; a
tool output much more common in failures (a lookup answering "I don't know") groups the failures
after it, whatever the scorer said. Each type lists that evidence ("in 14/14 failing runs, 18/106
passing") and one unmasked example; near-identical labels merge without a model, and `--llm` gets
the same counts.

Optimized prompts can absorb wrong facts from training runs (a flag attributed to the wrong
command, a setting that does not exist), and nothing in the search checks them against the agent's
tools or docs. So `report.md` has a "New factual claims introduced by this change" section: every
sentence the change adds to a text parameter that names a code span, flag, identifier, URL, path or
number, with those named, for the reviewer to check (`claims` in `run.json`). It makes no model call;
few-shot demo blocks are left out, since they are copied from passing runs.

`gate --out DIR` writes `gate.json` with every check, each test case's score on both sides with its
trace ids (changed cases first), and paired intervals for latency, model calls and tokens per run.
The same gate runs as a test with `fd.assert_gate` (see [pytest](#pytest)).

Proposers:

- **`sweep`** is coordinate search over discrete parameters: retrieval depth, retry budgets, and which
  model each component uses.
- **`reflect`** shows an LLM the failing *training* traces, grouped by failure type, and asks for
  targeted edits to text and knobs: one reflective mutation of the current best per round.
  Proposals outside the search space are dropped. A text parameter is edited, not retyped: the
  model returns `{"append": ...}` or `{"replace": <exact span>, "with": ...}` and fiden applies the
  edits to the current text, so a 15k-char prompt stays intact around a one-line change. An edit
  whose span is not in the text exactly once is rejected; the model may still write a short text
  out in full.
- **`gepa`** is full GEPA (below): a pool of prompts evolved on training minibatches.
- **`fewshot`** is MIPROv2's demos plus instruction proposal (below), searched together.

Every proposed text (reflect and its rules, GEPA rewrites, few-shot instruction variants) is checked
before it is raced. It is rejected, with the reason in the log, when it holds a placeholder instead of
the text (`<EXISTING system_prompt verbatim, with this bullet added>`, "rest unchanged", "... same as
before") that the original does not contain, or when it cuts a text over 1,000 chars to under half
its length and its rationale (for a few-shot variant, the prompting tip it was written under) does
not say it means to shorten it: "reflect: rejected proposal: system_prompt shrinks the text from
15,400 to 991 chars (6%) without saying it means to shorten it".

Proposers only see training data. Each gets a view of the search with every validation result
removed, and the searching ones (`gepa`, `fewshot`) run candidates through `state.train`, which
refuses any case outside the training split and charges every run to `--max-runs`, keeping back the
gate's runs and the runs needed to validate what they return. Their finalists then go through the
same validation selection and the same gate as any other candidate; a finalist already run on every
training case is not raced again. `report.md` and `run.json` record which proposer produced each
candidate (`origin`, with its `meta`) and the runs each proposer used, by phase
(`cost.by_proposer`: `search`, `race`, `val`).

#### GEPA

`--proposers gepa --llm ...` (Agrawal et al., 2025). The proposer keeps a pool of configs with each
one's score on every training case. Each iteration it picks a parent from the Pareto front (the
candidates that are best on at least one case; dominated ones are pruned, the rest sampled in
proportion to how many cases they win), picks one text parameter (round-robin, or the one the
failing spans point at), and shows an LLM the parent's runs on a minibatch of three training cases:
inputs, steps, output, the scorer's feedback (`outcome.detail`, an LLM judge's rationale, its failure
label) and BEHAVIOR.md. The prompt states the parameter's length limit (`Param.max_chars`) and the
current length; a rewrite that still comes back too long gets one cheap call asking for it shorter,
and is dropped only if that fails too (`stats.shortened`, `stats.too_long`). The rewritten parameter
joins the pool only if it beats the parent on that minibatch, and is then scored on all of train. After each accepted mutation a merge is tried: two
Pareto candidates from different lineages that changed different parameters are combined
parameter by parameter, and kept if they score at least as well as the better parent on a few
cases where the parents differ, against their nearest common ancestor. When the budget runs out,
the best pool members by training mean are the finalists, each described by its own step first ("#4
merge of #2 and #3 (...); built on #1 edit ..."), with every step of its lineage in the report.

Use it when the agent's behavior lives in prompts, and failures are varied enough that one round of
reflection does not cover them: the Pareto pool keeps a prompt that fixes a minority of hard cases
alive instead of averaging it away. It spends rollouts freely, up to whatever `--max-runs` allows
(without a budget it stops after 30 iterations; `GEPAProposer(max_iterations=, max_rollouts=)` in
Python). Where it differs from the paper: the Pareto set is the training split (validation stays
the engine's), the parent's minibatch scores come from its earlier runs instead of a re-run, only
text parameters are mutated (knobs are the sweep's), and the final pick is made on validation by
the engine. The module docstring (`fiden/optimize/gepa.py`) has the details.

#### Few-shot demos and instructions (MIPROv2)

`--proposers fewshot [--llm ...]` (Opsahl-Ong et al., 2024). Demos are bootstrapped from the
current best's **passing** training runs: the input, the agent's final output and a compact
excerpt of its steps. Training case groups are split in two: demos come from one half, the search
is scored on the other, so a demo is never graded on its own case. Validation and test cases never
become demos. With `--llm`, one call per text parameter proposes instruction variants grounded in a
sample of training inputs, outputs and feedback, a summary of the agent (its parameters, the shape
of a run) and BEHAVIOR.md, each under a different tip (concise, descriptive, persona, ...); without
one, only demos are searched. The search runs successive halving over (instruction variant × demo
set) per text parameter on growing training minibatches, adding after each rung the combination
of each dimension's best value so far (a factored model like the univariate TPE MIPROv2 uses). The
finalists must beat the current best on the search half, and are then scored on all of train. The
search keeps back, from the start, what its finalists need afterwards (their runs on the rest of
train and their validation), so every finalist it returns gets validated.

The report's "Few-shot search" section lists every combination scored, with the instruction
variants and demos it used and its score on each rung, and a summary by kind of change (neither,
instructions only, demos only, both) on the first rung, where every combination ran on the same
cases: the search's own evidence on whether demos or instructions did the work. The simplify step's
demo ablations (below) measure it on validation.

Which parameters get demos: instruction-like ones. A name with `role`, `name`, `title`, `persona` or
`label` in it gets none (agents render a role as "You are {role}" or use it as a coworker's name); a
name with `instruction(s)`, `prompt`, `system`, `description`, `goal` or `task` gets them; any other
text parameter gets them when its base text is at least 200 characters
(`FewShotProposer(min_demo_chars=)`). `Param(..., demos=True)` or `demos=False` decides it for one
parameter. Every text parameter still gets instruction variants.

Where demos go: if the space declares a text parameter `<param>__examples`, demos are written there
and the instruction is left alone (your agent decides where they go in its prompt). Otherwise they
are appended to the instruction between `[fiden:examples]` and `[/fiden:examples]` lines. A later
search replaces that block, and `fiden.optimize.text.strip_block(text, "examples")` removes it.

Use it when a model does better from seeing correct runs than from rules, for example for output
formats, tool-call shapes or house style, and when passing training runs exist to copy from.

#### Rules from failure types (InferRules)

`--rules` makes `reflect` add one candidate per round, and makes every `gepa` mutation write
numbered rules (from the failure types it sees) into a `[fiden:rules]` block at the end of an
instruction instead of rewriting it. The rest of the prompt stays verbatim, a later induction
replaces the block, and the simplify step can revert it exactly. Use it when you want edits a
reviewer can read rule by rule.

#### Head to head

Run each optimizer alone with the same budget and compare the reports:

```bash
for p in sweep reflect gepa fewshot; do
  fiden optimize app.py:project --proposers $p --llm anthropic:claude-sonnet-5-5 \
    --max-runs 2000 --rounds 10 --out .fiden/h2h-$p
done
```

`--max-runs` caps all agent runs, the gate's included (they are set aside first), so every run
ends with a verdict. Runs read from the result cache count against it like runs made now, so the loop
is fair as written: the first optimizer makes the base config's runs and the gate's base runs, the
next ones reuse them, and every one is charged the same for them and searches with the same budget.
Each report's Cost section says how many runs were charged, how many were made, and how many reused.
Warming the cache before a head-to-head saves time, not budget. `gepa` and `fewshot` spend most of it in their own search in the first round;
`sweep` and `reflect` spend it over rounds, so give enough `--rounds` that the budget, not the round
count, is what stops them. The "runs charged by proposer" line in each report says what was actually used.

**Stronger search overfits more.** GEPA and the few-shot search try many more candidates than one
reflective edit, and the more you try, the likelier one of them looks better on a small validation
set by chance. That is why the choice is made on validation and then checked, once, on test cases
nothing in the search saw: a lucky winner is rejected by the gate, not shipped. When the test split
is too small to certify anything, the power check says so before the search starts, and the gate
says INSUFFICIENT_EVIDENCE instead of a verdict; more test case groups, not a stronger optimizer,
is the fix then.

Candidates are raced on the training cases and abandoned early once their paired CI against the
incumbent is entirely below zero. Every evaluation is cached by config, cases, scorer and code
version, so the baseline is never paid for twice. A cached run is free in time and money but not in
budget: `--max-runs` charges it, so how far a search gets never depends on what the cache held.

Before the gate, the winner is simplified on validation, one step at a time, and a step that scores
no lower than the best so far is kept. When the winner carries few-shot demos, the first two steps
drop every demo, then keep only the demos (instructions back to base): they say whether demos or
instructions did the work. Then each changed parameter is reverted to its base value in turn. A
proposal that changed four settings when two did the work ships as a two-setting change. Each step
costs at most one run of the config on the validation cases (stopped early once clearly worse; no
training runs), and the steps run only while the budget has room: the ones it has none for are named
in the log with what they would cost. `fiden simplify app.py:project --candidate
.fiden/latest/config.json --max-runs N` runs the steps on their own later (validation runs only) and
writes the simplified `config.json`, which then goes through `fiden gate` like any candidate. Pass
`simplify=False` to skip this.

### Fast gates

A gate on a cached base and an early stop takes seconds of fiden's time; the rest is your agent.

- **Every run is cached once and reused everywhere.** `.fiden/cache/runs.sqlite` keys each run on
  the case, the trial, the config, `code_version`, the suite and the scorer's fingerprint. The model
  is part of the config or the code version, so put it in one of them. A gate's base side reuses the
  base runs any earlier gate, `eval` or optimizer made, and a test set with one new case runs only
  that case. Runs that did not happen (a usage limit, a scorer error) are never cached. Within
  `fiden optimize`, a reused run is still charged to `--max-runs`, once per run, so a search's reach
  does not depend on what the cache held. Cache files from earlier fiden versions are read and
  copied in on first use.
- **Runs and scoring overlap.** Agent runs go to `runs` workers (`--concurrency N`, or the project's
  `workers`), and each finished run is scored on a scoring pool while the next one runs. With one
  worker, everything stays in the calling thread. Model calls have one limit per provider:
  `claude-code` 4 (`$FIDEN_CLAUDE_CODE_WORKERS`), `anthropic`, `openai` and `fiden` 16, and `local` 8
  (an OpenAI-compatible server on localhost). Set them in `fiden.toml`, or with
  `$FIDEN_CONCURRENCY_<PROVIDER>`, which wins:

  ```toml
  [concurrency]
  runs = 4          # agent runs at once
  anthropic = 8     # model calls at once, per provider
  local = 2
  ```

  A rate limit (HTTP 429/529, a Claude rate-limit message) halves the provider's limit, and it grows
  back by one after as many successes as the limit. Usage limits still wait for their reset
  ([Usage limits](#usage-limits)). Judge verdicts are cached in `.fiden/verdicts.sqlite` by the
  judge's fingerprint and exactly what it was given.
- **The gate stops once its verdict is certain** (the default, `exact`). The candidate's test
  groups run in a random order fixed by a seed, 4 groups at a time. After each batch fiden asks
  whether the full gate's test checks (CI lower bound, exact sign test, few regressions) would pass
  even if every remaining group scored zero, or fail even if every one scored perfectly. Every check
  can only improve as a difference rises (the bootstrap's resampled positions do not depend on the
  values), so filling the rest with the worst or best case bounds every possible completion. When
  either holds, the verdict is the full gate's, and the rest are not run. On a certain rejection the
  guards are skipped too. The verdict, accept or reject, is always the one the full gate would give;
  the reported delta and CI cover the groups run. A candidate score above both 1 and the base's
  top score switches stopping off, since the best case is then unknown.
- **`--sequential` stops sooner on clear evidence.** This opt-in group-sequential rule also accepts
  when the wins among the groups run reach a boundary. The boundary is an O'Brien-Fleming
  alpha-spending sign test: exact under the null that each group that changed is a fair coin, with
  the boundaries at the looks chosen so that crossing any of them has chance at most `alpha` in all.
  The CI over the groups run must also clear the margin, and losses must stay under the policy's
  share of the groups run. It rejects when an always-valid e-process shows the candidate is worse,
  or when the exact rule above says the full gate must reject. **What it guarantees:** a false
  accept (a candidate no better than the base) has chance at most `alpha`, the same as the fixed
  gate. **What it does not:** it can accept a candidate the full-data gate would reject, mostly
  because it reads "few regressions" over the groups run. `--no-early-stop` runs every group.

  Simulated with `scripts/sequential_sim.py` (paired binary scores, 2 trials, 75% hard cases, batches
  of 4; A/A is the candidate equal to the base config):

  | scenario (gates) | fixed gate accepts | `exact`: groups run | `--sequential` accepts | … where the fixed gate rejects | `--sequential`: groups run |
  |---|---|---|---|---|---|
  | A/A, 10 groups (10,000) | 0.17% | 63% | 0.18% | 0.01% | 63% |
  | A/A, 20 groups (10,000) | 1.29% | 74% | 1.39% | 0.10% | 74% |
  | A/A, 37 groups (10,000) | 1.82% | 74% | 2.47% (95% upper 2.79%) | 0.67% | 74% |
  | A/A, 80 groups (10,000) | 2.26% | 80% | 3.34% (95% upper 3.71%) | 1.20% | 80% |
  | better by 0.20, 37 groups (2,000) | 51.95% | 84% | 61.85% | 10.05% | 73% |
  | better by 0.35, 37 groups (2,000) | 75.80% | 84% | 86.15% | 10.35% | 61% |
  | better by 0.50, 37 groups (2,000) | 90.55% | 82% | 95.90% | 5.35% | 52% |
  | better by 0.35, 80 groups (2,000) | 89.90% | 84% | 95.35% | 5.45% | 44% |
  | worse by 0.20, 37 groups (2,000) | 0.20% | 62% | 0.25% | 0.05% | 62% |
  | better by 0.35 on some, worse by 0.20 on others, 37 groups (2,000) | 37.60% | 77% | 56.60% | 19.00% | 62% |
  | the same mixed change, 80 groups (2,000) | 41.35% | 83% | 62.20% | 20.85% | 58% |

  `exact` gave the fixed gate's verdict in every one of the 78,000 simulated gates. The full grid
  (n = 10 to 80, effects 0.1 to 0.7) is `python scripts/sequential_sim.py`.

  **Use `--sequential` for changes that mostly help.** On a change that helps some cases and hurts
  others, it accepts much more often than the full gate (the mixed rows), because "few regressions"
  is read over the groups run, and a few early wins can clear the boundary before the losses show.
  A/A false accepts stay under `alpha` all the same.

  Replayed from the cache of a CrewAI case study's three head-to-head gates (37 test groups, 2
  trials; all ACCEPTED in full), `exact` gave the same three verdicts after 28 groups, and
  `--sequential` after 16, 24 and 16.

Each mode counts as one look in the test-set ledger. `max_runs` replays the deterministic stop on
cached runs, so a gate run before costs nothing again. Every gate and optimize report (`fiden gate`'s
`STOP` and `TIME` lines, `gate.json`, `run.json`, `report.md`'s Time section) has the breakdown:
wall time per phase, runs made and reused, judge calls made and cached, runs at once, and each
provider's calls, peak and throttles:

```
STOP  stopped after 8 of 20 test groups: the fixed gate's test checks must pass: they pass even if every remaining group scored zero (order seed 0, 4 groups per look)
TIME  gate: base: 0.0 s; 20 runs (0 made, 20 reused)
TIME  gate: candidate: 5.6 s; 8 runs (8 made, 0 reused); 2.0 runs at once on average (peak 2)
TIME  model calls via claude-code: 8, at most 2 at once (limit 2)
```

### Comparing base and candidate, case by case

Every gate prints the comparison after its checks, and `fiden gate --out DIR` keeps it:
`gate.json`, `gate_run.json` (each run's score, timing, cost, replay counts and span outline),
`report.md`, and `report.html`. `fiden compare DIR` reads a saved gate back:

```
fiden compare gate                                  # regressions first
fiden compare gate --sort delta --only tradeoffs    # --sort regressions|delta|case
fiden compare gate --html again.html --md again.md  # --only regressions|improvements|tradeoffs
```

Cases are matched by id and their trials collapsed: the base and candidate columns show passes over
trials (`1/2`) or the mean score. Each case gets one class from its score, latency and cost:
**Improvement** (better on one, worse on none), **Regression** (the reverse), **Tradeoff** (both),
**Tie**, and three that are not comparisons at all: **Not run** (an early-stopped gate skipped its
group), **Unscored**, and **Replay miss** (a replayable call ran live). Any score difference
counts; latency counts past ±25% and 50 ms, cost past ±10%. Every class has a symbol as well as a
color (▼ ◆ ▲ = ↯ ? ·), in every renderer.

The aggregate is the gate's own: the delta with its paired-bootstrap interval, the one-sided sign
test and the better / worse group counts, for the test score, each guard, each cost metric and each
case tag with two or more groups. A case row has no interval of its own, and the reports say so. An
early-stopped gate names the groups that ran and the ones that did not, and states that the delta,
interval and sign test cover only the groups that ran. An inconclusive or rejected gate says why.

- **The terminal** shows the summary, then the case table (15 rows in `fiden gate`, all in
  `fiden compare`; `--limit N`). Color only on a terminal, and never with `NO_COLOR`.
- **The pull-request comment** (`--comment`) leads with the verdict and the statistics, then the
  regressions table (a case whose class is Regression, or whose score dropped); tradeoffs,
  improvements, groups not run, tags, checks and the change are folded in `<details>`. It is cut to
  stay under GitHub's 65,536-character limit, with a pointer to `report.html` for the rest. It holds
  case ids and numbers, never inputs or outputs; every outside string is escaped, `@` mentions are
  defused and emails and other `[privacy]` kinds are redacted.
- **`report.md`** has every case row, the groups, tags, checks, the change and the time breakdown.
- **`report.html`** is one self-contained file: no external assets or libraries, light and dark
  themes from the system setting (or the theme button), a sticky header with the verdict and the
  interval, filter chips by class, a search box, sortable columns, and per case an expandable panel:
  each trial's scores, latency, tokens, scorer detail, error and span outline, and a word- or
  character-level diff (base → candidate, expected → base or expected → candidate), inline or side
  by side. It holds each case's input and outputs, so it stays a local file: share the comment or
  `report.md` instead. Everything in it is escaped; the case data sits in a JSON block that cannot
  close its script tag.

`fiden optimize --out DIR` writes the same `report.html` next to its `report.md`, whose gate section
gets the case table.

### Power before spending

A gate can only accept a change if the test split has room to show it. With 10 test groups of which
8 already pass, even a perfect fix gives per-group gains of `[1, 1, 0 x 8]`: the 95% lower bound
stays at 0 and 2 better / 0 worse has sign-test p = 0.25, so no change can pass, however long the
search runs. At the default policy the gate needs at least 5 groups to improve with none worse, at
any split size (a split with fewer than 5 groups can never accept). The power checks below use the
gate's own rule, so "needs N of M groups to improve" is exactly what the gate will accept. fiden
checks this before runs are spent:

- **Before the search**, from the base config's failure rate on train and validation (the test
  outcomes are not read), `fiden optimize` estimates how many test groups will have room to improve
  and the chance that this reaches the gate's bar (5 improved groups at the default policy).
  When that chance is under 5% it stops and says what to change (more test cases, other
  fractions); `--anyway` searches regardless.
- **From an earlier gate on the same tests.** Every gate saves the base config's per-case test
  scores in `.fiden/gate_base.json`, keyed on the project fingerprint (test cases, scorer, guards)
  and a hash of the base config. When both match, `fiden optimize` uses those outcomes instead of
  the estimate and computes what a perfect candidate would get. If that can't clear the margin, it
  stops before even the base config runs, with exit code 4: "the gate can't accept any change (based
  on the earlier gate run on 2026-12-20: the base config fails 2 of 13 test groups, and the gate
  needs at least 5 to improve)". `--anyway` searches regardless. A changed base config or test set
  makes the saved scores stale, so they are ignored. A change to the agent's code is not part of
  the key, but the message says so when the code differs.

  This doesn't leak the test set into the search. What is read is the base config's outcomes, which
  the gate runs again anyway, and nothing about any candidate. They decide one thing before the
  search starts: whether to search at all. The proposers, the race and validation still never see
  a test case or a test score, and the gate still judges the one config the search picks.
- **At the gate**, once the base config has run on the test cases, it computes the interval a
  perfect candidate would get. If even that cannot clear the margin, the verdict is
  **INSUFFICIENT_EVIDENCE** (exit 3), not REJECTED: the split could not show anything, which says
  nothing against the change. `fiden gate` then skips the candidate's runs (`--run-anyway` runs
  them).
- **Tampering is checked first.** `fiden gate` compares the fingerprint before any run; a gate on
  changed tests can only fail, so it fails at once.
- **Split sizes.** `fiden splits` (and the optimize log) warns when val or test has under 10 case
  groups or far fewer than its share (hash assignment is lumpy on small sets) and suggests
  fractions; `fiden splits --list` shows every group and its split. Choose fractions or a salt from
  sizes alone, before any run.

### From "can't tell" to a verdict

INSUFFICIENT_EVIDENCE and INCONCLUSIVE are not dead ends. Each ends with the single cheapest next
step and what it costs, for example:

```
NEXT  add 6 targeted groups (~24 runs): fiden tests generate --to-power --gate g && fiden gate --continue g
```

Three commands follow that path. Each one is safe to run by itself:

- **`fiden power --plan [--gate DIR] [--effect E | --fix F] [--json]`** works from the base
  config's per-case scores (the gate's own, with `--gate`) and runs nothing. It prints the power now,
  the minimum detectable effect at 80% power, and for each way to add evidence the amount needed for
  80% power and its cost in runs: *targeted groups* (new cases like the ones the base fails),
  *groups like these* (the current mix), and *trials* (only before the candidate has run). Each case's
  base pass rate is a beta-binomial empirical-Bayes estimate. How flaky cases are is measured from
  repeat trials when there are any, and assumed low when each case ran once. Power is an exact sum
  over the counts of better and worse groups, using the gate's own rule (sign test, CI and the
  few-regressions limit). A plan whose expected share of groups made worse by chance is near the
  gate's 10% limit is flagged *fragile*.
- **`fiden tests generate --to-power [--gate DIR] [--groups N] [--accept]`** writes held-out cases
  aimed at the base's failure clusters, as many as the plan needs. The aim comes from the clusters'
  content, never from which test cases failed: choosing cases by the base's own gate runs would
  regress to the mean. The cases go into a **new test-set version** under
  `.fiden/testsets/ts<k>-<parent>/`, with its own fingerprint and a link to its parent. The project's
  test set and fingerprint are never changed. Cases that copy or nearly copy any train, val or test
  case, or each other, are dropped and replaced. Duplicates are found by normalized text and word
  Jaccard similarity (no embeddings). New cases are drafts until `fiden review` confirms them, and
  `--accept` counts them at once. `fiden gate --test-set VERSION` judges a new candidate on a
  version.
- **`fiden gate --continue DIR`** re-decides the gate in `DIR` on its test set plus everything added
  since, as **the same gate**, under one alpha. Gate identity is (first test set, base config,
  candidate, code). Each look is one distinct set of fresh test-split evidence, recorded with the
  alpha it could spend; reading the same runs twice is not a new look. The first look is the
  ordinary gate. Every later look accepts only when the **mixture e-value** of the sign test over all
  groups so far reaches 1 / (alpha - alpha_1), and the CI and few-regressions checks pass too.
  Here alpha_1 is the exact size of what the first look could have accepted: 0 when it could not
  accept anything, as for INSUFFICIENT_EVIDENCE. The e-value is
  `e(W, L) = 2^(n+1) B(W+1, L+1) P(Bin(n+1, 1/2) <= W)`, which averages the likelihood ratio over a
  uniform prior on the win share in [1/2, 1]. Under the null (no more wins than losses among the
  groups that differ) it is a nonnegative supermartingale whatever the order of the groups and
  whenever you stop. By Ville's inequality, any number of continuations then accept a null change
  with probability at most alpha - alpha_1. With the first look, the total is at most alpha. A look
  rejects when the loss side's e-value reaches 1 / alpha, or, given `--effect`, when the CI's upper
  bound falls below the planned effect (futility). Otherwise the result is INSUFFICIENT_EVIDENCE
  with a new plan. The earlier gate.json is kept as `gate.look<k>.json`. A plain `fiden gate` of the
  same candidate on a descendant test set is refused (INCONCLUSIVE: "continue that gate instead"),
  so the e-process can't be sidestepped by re-gating.

  At alpha 0.05 with nothing spent by the first look, a continuation needs 7 of 7 groups better
  (the fixed gate needs 5 of 5), 10 of 10, 16 of 20, 23 of 30, 36 of 50 or 65 of 100. That is the
  price of being allowed to look again.

**Error control**, from `uv run python scripts/continuation_sim.py` (2,000 gates per row, fixed
seeds). Each gate starts small and, adversarially, is continued after *every* look that did not
accept. Groups are one case with 2 trials. The base passes 75% of cases with probability 0.05 and the
rest with probability 0.8. "naive" re-runs the fixed gate on the grown test set each time, as if it
were fresh:

| scenario | gates | naive rerun: accepts (95% upper) | fiden --continue: accepts (95% upper) | mean alpha_1 | groups at accept: naive / fiden |
|---|---|---|---|---|---|
| A/A, start 4 (INSUFFICIENT), +8 x 6 | 2,000 | 5.55% (6.64%) | 0.80% (1.30%) | 0.0000 | 33 / 39 |
| A/A, start 12, +12 x 9 | 2,000 | 8.00% (9.27%) | 1.60% (2.25%) | 0.0041 | 58 / 52 |
| A/A, start 20, +5 x 20 | 2,000 | 9.50% (10.86%) | 1.75% (2.42%) | 0.0127 | 52 / 37 |
| harmful (harm 0.2), start 12, +12 x 9 | 2,000 | 0.35% (0.72%) | 0.15% (0.44%) | 0.0047 | 38 / 24 |
| effect 0.35, start 4, +8 x 6 | 2,000 | 92.55% (93.62%) | 90.50% (91.71%) | 0.0000 | 18 / 24 |
| effect 0.5, start 4, +8 x 6 | 2,000 | 98.55% (98.99%) | 98.20% (98.70%) | 0.0000 | 15 / 19 |
| effect 0.35, start 12, +12 x 9 | 2,000 | 97.95% (98.49%) | 97.75% (98.31%) | 0.0190 | 24 / 27 |

The naive rerun passes alpha: 9.5% false accepts after 20 looks, and the rate keeps rising with
more looks. The continuation stays under 2.5%, below alpha, because the e-value bound is
conservative. It costs a few more groups and about 2 points of power on real effects.

**The plan matches the gate.** From `uv run python scripts/power_plan_sim.py` (300 simulated gates
per cell with the real rule, earlier run). Predicted power against simulated power, on three base
profiles: CrewAI-like (75% of cases pass 5% of the time, 2 trials), mostly passing (pydantic-like,
85% at 0.98, 1 trial), and middling and flaky:

| profile | groups | fresh gate: plan | simulated | continuation: plan | simulated |
|---|---|---|---|---|---|
| CrewAI-like | 10 | 65.5% | 66.0% | 31.2% | 30.3% |
| CrewAI-like | 20 | 91.7% | 91.3% | 81.3% | 80.0% |
| mostly passing | 40 | 22.5% | 22.0% | – | – |
| mostly passing | 80 | 60.5% | 59.0% | 30.5% | 26.3% |
| middling flaky | 40 | 47.5% | 48.7% | – | – |
| middling flaky | 80 | 42.7% | 41.7% | – | – |

The middling profile loses power as it grows. About 11.5% of its groups get worse by chance, past
the gate's 10% few-regressions limit, so no size works. The plan says so ("no amount reaches the
target") instead of naming a number. Plans built from a 10-group pilot reach 73 to 87% of their 80%
target when not flagged fragile, and 64% or less when flagged. From a 30-group pilot they reach
97 to 99%.

**Variance reduction: a stratified bootstrap, only by design.** On a test-set version, the gate
resamples within strata: the parent test set, and each aim's quota of new cases. Each stratum's size
was fixed before any of its cases ran, so the version is a stratified sample by design. The spread
between strata is not sampling noise, and the plain mean stays the point estimate. Strata taken from
the gate's own outcomes (for example "the base passed this group") are not used. Neither is CUPED on
the base's runs in the same gate. Both condition on the outcomes being compared, and on paired data,
CUPED with a sample-centered covariate leaves the estimate unchanged anyway. gate.json reports both
intervals under `variance_reduction` (`ci_plain`, `ci_stratified`, `width_ratio`, `used`, `why`).
From `uv run python scripts/stratified_sim.py` (1,000 gates per row):

| design | gates | CI width: plain | design strata | (ratio) | coverage: plain | design strata | own-run strata | accepts: plain | design strata |
|---|---|---|---|---|---|---|---|---|---|
| A/A, 12 + 2 x 12 | 1,000 | 0.210 | 0.203 | (0.97) | 94.7% | 94.0% | 91.2% | 2.0% | 2.1% |
| fix 0.3, 12 + 2 x 12 | 1,000 | 0.264 | 0.255 | (0.96) | 93.9% | 93.3% | 90.0% | 56.2% | 56.2% |
| fix 0.5, 12 + 2 x 12 | 1,000 | 0.272 | 0.261 | (0.96) | 95.0% | 93.6% | 89.9% | 84.3% | 84.3% |
| A/A, 30 + 2 x 20 | 1,000 | 0.151 | 0.149 | (0.98) | 95.7% | 95.6% | 92.6% | 1.3% | 1.6% |
| fix 0.3, 30 + 2 x 20 | 1,000 | 0.190 | 0.186 | (0.98) | 94.2% | 93.8% | 90.1% | 69.4% | 69.4% |

The shrink is modest: 2 to 4% narrower when strata differ as much as these. Coverage stays near
95%, and accept rates do not change, because the sign test decides the close calls. Strata from the
gate's own runs would cover only about 90%, which is why fiden does not use them. When the strata
differ more, for example a new aim the base never passes alongside a parent set it mostly passes, the
CI narrows more: 40% in the test suite's example and 11% in the CrewAI replay below.

**On CrewAI, replayed from cache (no model calls, no agent runs).** The test set starts as 4 groups of
the head-to-head's fresh test set, the base fails all 4, and the GEPA candidate is judged:

```
INSUFFICIENT_EVIDENCE: the test split has 4 case groups: too few for any change to clear the gate's margin
NEXT  add 6 targeted groups (~24 runs): fiden tests generate --to-power --gate g && fiden gate --continue g
  (6 drafts written, reviewed and confirmed)
look 2, 9 groups: 6 better / 0 worse; e-value 18.14 of the 20.0 needed: not enough evidence yet
NEXT  add 2 targeted groups (~8 runs): ...
look 3, 11 groups: 7 better / 0 worse; e-value 31.9 >= 20.0; CI +0.227 to +0.591 -> ACCEPTED
```

All three looks are recorded as one gate (`ca2b75cd…`), with alpha_1 = 0.

`fiden gate --trials N` and `fiden eval --trials N` set runs per case. Long evaluations print a
progress line on stderr (`--quiet` turns it off).

`optimize` writes three files:

- `report.md`: the PR description, with the verdict, the change (a diff for each changed prompt),
  how it was found, the checks, per-case, per-tag and per-failure-type deltas, latency / model-call /
  token deltas with confidence intervals, and the search log. "Pass rate" and "mean score" are
  labeled apart: with partial-credit scores, the optimizer compares the mean;
- `config.json`: the winning config;
- `run.json`: everything, machine-readable.

`fiden.ship.commit_branch` commits the config on a new **local** branch. Pushing is left to you.
`templates/github/fiden-gate.yml` is a CI template (copy it into your agent repo's `.github/workflows/`) that runs the gate on pull requests that change the config file.

### Certify any PR

Every observability platform now proposes fixes (LangSmith, Arize, Braintrust, Langfuse), and coding
agents write them too. Whoever wrote a pull request, fiden can certify it with the same held-out
gate, on the base branch's test set:

```bash
fiden gate app.py:project --base main --head my-branch --out gate --comment gate/comment.md
```

- **Any change.** `--base` and `--head` are git refs (or directories holding a checkout; `--head .`
  is the working tree, uncommitted edits included). Each ref is checked out in a temporary
  `git worktree`, removed with `git worktree remove` afterwards. The project is loaded from each
  side as that commit has it, with its own build, config and code version, so a prompt edited in
  code, a new verifier, a model swap and a config edit are all just a change.
- **Each side runs its own code.** Every agent run happens in a subprocess inside its side's
  checkout (`fiden.certify.WorktreeRunner`): its own imports, files and module state, never the
  other side's. Results are cached per commit, so the base's runs are reused by every pull request
  on it.
- **The test set is pinned to the base.** A head whose test cases, scorer or guard suites differ
  from the base's is rejected before anything runs, and `--run-anyway` does not override it: a
  change must not edit the tests that judge it. Land test changes in their own pull request first.
- **Each head is one look.** The test-set ledger counts a code change as the head's config on the
  head's code: every distinct head spends one of the test set's looks, the same head gated again
  does not.
- **The report says what changed:** the files, and the prompts, models and parameters found
  changed, in the config, in prompt files, and in string and number constants in Python files
  (`SYSTEM_PROMPT = ...`, `model="..."`, `temperature=0.2`). A prompt built at run time is only a
  changed file. The terminal, `gate.json` (`diff`) and the pull-request comment all show it.
- `--candidate` stays the way to gate a config-only change on the current checkout. `--max-runs N`
  caps the agent runs either gate may make: a gate that needs more runs nothing and is INCONCLUSIVE.

Both sides run in the current Python environment, so a head that adds a dependency needs it
installed. The agent code is imported from each side's checkout, including a `src/` layout
installed in editable mode from the caller's checkout.

**In CI**, `templates/github/fiden-certify.yml` runs on every pull request: `fiden power` first (it
runs nothing), then `fiden gate --base <the PR's base commit> --head <the commit under test>`, posts
the verdict as one pull-request comment that updates in place, and uploads `gate.json`. ACCEPTED
passes the check, REJECTED fails it, and INCONCLUSIVE and INSUFFICIENT_EVIDENCE are neutral: the
job passes with a warning that says why (`FIDEN_UNDECIDED: fail` fails them instead). The model
usage-limit wait is capped at `FIDEN_MAX_WAIT` (30m) and the runs at `FIDEN_MAX_RUNS`. Nothing is
hardcoded: the agent's provider keys come from repository secrets (`ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, or whichever your agent and judge read; add them to the gate step's `env`), and
the comment is posted with the workflow's own `GITHUB_TOKEN`. Pull requests from forks get neither,
so the gate runs on branches of the repository itself.

## 4. Ground truth from traces

Most agents have no labeled answers, and an LLM judge alone is a noisy scorer. fiden drafts
expected outcomes from real traces and has a person confirm them: what a correct run must say
(`facts`, `answer`), the tool calls it must and must not make, and the state it must leave.

```bash
fiden tests draft --failed -n 50     # an LLM drafts an expectation per trace
fiden review                          # confirm, edit or reject them in the browser
fiden tests stats                     # what is confirmed and what it cost in review time
```

- **Drafts are derived, not copied.** The drafter is told the run may be wrong and must justify each
  expectation from the request and the tool results. `GroundTruthSpec(brief=...)` gives it the
  agent's real policy; `verify=` checks a draft against the live system (run the gold SQL, say)
  before anyone looks at it.
- **Reviewers look where it matters.** Drafts whose check failed come first, then the least
  confident, marked "look carefully". On 30 τ-bench retail traces (Claude Sonnet, answer key hidden)
  83% of drafts could be confirmed unchanged: 92% from runs that passed, none from runs that
  failed, where the agent had steered the simulated customer and the trace no longer shows what
  they wanted. Confidence helps but is no guarantee: 21 of 24 drafts at 85% or above were exact.
- **Answer keys stay hidden.** `redact = ["reward", "expected_actions"]` in `fiden.toml` strips a
  grader's fields from what drafters and reviewers see.
- **Confirmed tests become cases.** `cases_from(store)` yields `fd.Case`s scored by
  `expectation_scorer` (partial credit per key), split and gated like any other case.

## 5. Ground truth from the architecture

A trace shows what an agent did, not what the user wanted. When the agent steers a customer, the
trace no longer holds their real intent, and a drafter reading it copies the mistake: on τ-bench
retail, trace drafting got 0 of 3 failing runs right. So fiden can also start from a known
intent and the system itself, with no trace at all:

```python
from fiden.groundtruth import GroundTruthSpec
from fiden.groundtruth.spec import Architecture, ToolSpec

arch = Architecture(
    policy=POLICY,  # what the agent must follow
    tools=[ToolSpec("get_order", ..., writes=False), ToolSpec("cancel_order", ..., writes=True)],
    new_world=load_snapshot,  # a fresh, mutable copy of the starting state
    call=lambda world, name, args: TOOLS[name](world, **args),
    seed=pick_a_customer,  # a slice of real data to anchor scenarios on
)
groundtruth = GroundTruthSpec(architecture=arch, categories=[...], complications=[...])
```

Or build it from the tool definitions you already have: OpenAI function schemas, Anthropic tools,
MCP tools, LangChain tools or plain Python functions (schema from the signature and docstring):

```python
arch = Architecture.from_tools(POLICY, [get_order, cancel_order], writes=["cancel_order"])
```

`writes` names the tools that change state. Without it, MCP's `readOnlyHint`/`destructiveHint`
decide, then the name (`get_`, `list_`, `search_`... read; anything else is assumed to write).
Without `new_world`, there is no sandboxed copy of your system, so **write tools are never run**:
drafting must not issue real refunds. Drafts then name the actions a correct agent takes, two
solvers must agree on those actions, and no end state is claimed. Give `new_world` and a `call`
that acts on it to have writes executed and end states checked.

```bash
fiden tests spec intents.txt     # expected outcomes for intents you know (one per line)
fiden tests generate -n 50       # invent scenarios from real data, each solved twice
fiden tests corrections --out pairs.jsonl   # reviewer decisions as drafter training data
```

- **The spec drafter** looks things up with the read-only tools, proposes the state-changing calls a
  correct agent must make by the end of the conversation, and has them run on a copy of the system.
  A failed call comes back as feedback; the exact state change becomes the expected end state.
- **The scenario generator** invents a request from a slice of real data, solves it, and has an
  independent spec drafter solve it again from the request text alone. Agreed scenarios come first
  in review; disagreements are flagged with both answers.
- **Replay verification.** With an architecture set, every draft (trace-drafted ones too) is checked
  by running its tool calls on a fresh copy and comparing the end state.

Measured where the real answers are known (Claude Sonnet drafting; the drafter sees only the policy,
tool schemas, read-only lookups and the intent):

| agent | tasks | exact | at confidence ≥ 0.85 |
|---|---|---|---|
| τ-bench retail, tasks trace drafting was measured on | 29 | 93% (trace drafting: 83%) | 25/25 |
| τ-bench retail, 30 random test tasks | 30 | 100% and 97% (two runs) | 16/16 and 20/20 |
| τ-bench airline, all test tasks | 50 | 62%, 68% after a prompt fix found on these tasks | 20/22 |
| NFL text-to-SQL, one question per template | 55 | 89% | 46/48 |

"Exact" is τ-bench's own check (the database after the drafted calls hashes the same as after the
true ones) and, for SQL, the agent's execution-accuracy rule. What the numbers do not show:

- **Misses are mostly ambiguity, and are flagged.** Retail misses were all requests like "exchange
  it for the same one", which the drafter read as no change; NFL misses were regular season vs.
  playoffs and similar conventions. Nearly every miss had confidence under 0.85.
- **Airline is hard.** Most misses apply the cancellation and compensation rules more strictly than
  τ-bench's labels; which side is right was not adjudicated.
- **Agreement between two runs of the same model is weak evidence.** On airline, two runs drafted
  the same calls on 43 tasks, of which 30 were exact: shared misreadings agree too. Review stays.
- **Replay verification finds bad ground truth, including human-written.** Replaying τ-bench's own
  answers, 19 of 500 retail train and 4 of 115 test tasks expect a call that its tools reject (an
  insufficient gift-card balance, an exchange of an undelivered order). It catches invalid calls,
  not valid-but-wrong ones: none of the wrong trace drafts were caught.
- **Generated scenarios are valid, but not yet hard.** 40 retail scenarios (20 plain, 20 with a
  complication such as several items, a price question first, or a change of mind): 37 were agreed
  by a second solver and by an independent Claude Opus audit; the other 3 reached the same end
  state but were marked as disagreements by a fact-matching bug, now fixed (regenerated from the
  same seeds, they were agreed and audited). τ-bench's own agent (Claude Haiku) passed every agreed
  scenario, against 73% on τ-bench's test tasks; its single failure was a fact phrased too
  literally to check.
- **Aiming at failure types found nothing to aim at, because the failures did not repeat.**
  `generate --aim` clusters failing traces and aims scenarios at each type. On 40 τ-bench train
  tasks the agent failed 5 (three types); 20 scenarios aimed at those types were all agreed and
  audited, and the agent passed all 20. Re-running the 5 failed tasks 3 times each explains it:
  three never failed again, and the two that did both expect an item to be "exchanged" for the
  identical item, a τ-bench convention (47 of its 500 train tasks) that its simulated customer
  reads as a request for a different variant. Before aiming at a failure type, re-run its
  failures: aim only at those that repeat.

## Testing one agent

In a crew, an end-to-end failure says something went wrong, not which agent did it. Mark each agent
as a component (`@fd.agent(name="qa")`, or `@fd.component`); the rest builds on recorded runs.

```python
import fiden as fd
from fiden.tracing.recorder import Cassette


class Crew:
    @fd.agent(name="support")
    def draft(self, ticket): ...
    @fd.agent(name="qa")
    def review(self, ticket, draft): ...
    def run(self, ticket):
        return self.review(ticket, self.draft(ticket))


# QA alone: everything before its first call (the support draft, and the draft's tool calls) comes
# from run t, unchanged; QA and whatever follows it run live.
with fd.trace(inputs=t.inputs, cassette=Cassette.upstream(t, "qa")) as again:
    crew.run(ticket)
```

- **Upstream replay.** `Cassette.upstream(trace, name, call=0)` holds fixed every component that
  started before that call, matched by name and exact inputs. Calls after it are downstream: they run
  live and are not replay misses (a manager that delegates back to a held agent works). A replayed
  agent brings its recorded tool calls along, marked `replayed`, so a judge that reads tool results
  sees the same evidence, and costs count only what ran.
- **Cases from one agent's calls.** `fd.evals.cases_from_spans(traces, "qa", which="failed")` gives
  one case per call (or `calls="first"`), with its source case's group and split, so a QA case from a
  test ticket stays in test.
- **Blame by swap.** `fiden blame` re-runs each failing run with one component's output replaced by a
  known-good one and checks whether the run now passes. Known-good comes, in order, from a passing run
  of the same case, a stronger config (`--stronger-config qa:qa_model=sonnet`, or `--stronger sonnet`
  for every component's model parameter), or your fixtures (`--fixtures file.jsonl`, rows of `case`,
  `component`, `outputs`). A component whose output is the run's answer skips the passing source,
  since swapping that in only re-scores the passing answer. Repeated calls are matched by order per
  caller (the k-th call from the manager gets the k-th recorded output from the manager); `--match
  key` matches by exact inputs instead. It reports each component's blame rate with a 95% CI
  (bootstrap over cases), and shared blame: failures no single swap fixes. `--control` adds a plain
  re-run of each held run, so you can read the rates against chance. Cost: one run per (failing run,
  component); `--plan` prints it without running, `--max-runs` caps the runs made (whole failing runs
  are kept together, spread over cases), and the result cache makes a repeat free.
- **Clusters.** `fiden clusters runs.jsonl --blame .fiden/blame.json` labels each failure type with
  its cause, e.g. `[caused by qa (82%, 9 of 11)]`.
- **Optimizing one agent.** `fiden optimize --component qa --component-traces runs.jsonl` searches
  only QA's parameters, on QA's own cases with the upstream replayed. A judge grades QA's output
  against its role: the rubric is drafted from QA's prompt texts and BEHAVIOR.md into
  `.fiden/components/qa/rubric.md` (edit it; it is read from there afterwards), and `fiden judge
  label|calibrate|agreement --component qa` labels and checks it on QA's calls. The base side of every
  split is the recorded runs themselves (`--rerun-base` to run them again). The gate checks QA's test
  cases and adds the end-to-end test set as a guard, which must be non-inferior; that look is counted
  in the end-to-end test set's gate ledger too. `fiden gate --component qa` re-checks a candidate.

On a two-agent CrewAI support crew (Haiku agents, Sonnet judge), `fiden blame` over 37 failing train
runs (74 swap runs) put QA at 59% (CI 39-77%) and the support drafter at 41% (24-57%), with 9 failures
no single swap fixed. Optimizing QA alone with the drafts replayed found one edit of its expected output;
the gate accepted it on QA's test cases (18% to 89%) and on the end-to-end guard (16% to 69%, CI of the
gain +39 to +66 pp). That matched an end-to-end search of the same crew (70%) with 250 runs against 364,
its search runs being QA alone (1.25 model calls a run against 5).

## The system graph

```bash
fiden graph traces.jsonl                                  # tree of components, data flow, per-node stats
fiden graph traces.jsonl --blame .fiden/blame.json --clusters   # with blame shares and failure types
fiden graph traces.jsonl --format json --out graph.json   # or --format mermaid
fiden graph --diff before.jsonl after.jsonl               # two configs or code versions (traces or saved graphs)
```

`fiden graph` derives the system's structure from its traces; nothing is declared. Nodes are the
components the runs recorded: agents, LLM calls, tools, retrievers and `@fd.component` spans. Edges
are calls (span nesting) and data flow: a component's output (32 characters or more) that appears
in a later component's input, whole or as at least 3 of 5 evenly spaced 64-character windows, found
with a bounded scan per run. Of nested producers and consumers only the outermost pair is kept (the
drafter handed its draft to the reviewer, not its last model call to the reviewer's model call),
except that a tool never stands in for the agent it ran (a code tool that runs a sub-agent). The
graph is the union over the runs: per node, the runs it appears in and its calls; per edge, how
often it was used. Loops, repeated calls and recursion are kept.

Names are stable across runs: ids, counters and step numbers are masked as in `fiden clusters`
("Step 3" → "Step <n>", "call_8f2a9c1e4b7d" → "<id>"). Agents and components are named globally; a
model call, tool or retriever that fiden did not record by name is named under its agent
(`searcher/web_search`), since frameworks give every agent's model call the same span name. A
framework's own spans that start and end with a component fiden recorded (CrewAI's task and agent
spans around `@fd.agent(name="qa")`) are folded into it, and framework step spans are transparent. When a trace says which node of the agent's own
graph a span is, that comes first: OpenInference's `graph.node.id` (named by `graph.node.name`,
placed under the span with its `graph.node.parent_id`) and LangGraph's node spans name the node as
the graph does, unmasked, and the model calls and tools inside it are named under it.

Per node: runs and calls a run, the pass rate of the runs through it, error rate, latency p50/p90,
tokens a run (its own model calls and those nested in it), cost when spans carry `cost_usd`, and
replay fidelity (of its calls in replayed runs, the share served from the recording). With
`--blame`, each blamed component's share of the failing runs its swap fixed, with its 95% interval;
with a project (`--project`, or `project` in fiden.toml), the parameters that tune it and the
accepted changes to it from the run history; and the failure types of the failing runs through it
(`--clusters` prints those that are about one component: its error signature names it, or its swap
fixed most of them). The fingerprint covers the topology only (node ids and kinds, edges), so two
configs with the same structure share it; `optimize`, `gate` and `improve` store it in their history
records and `run.json`, and `--diff` lists the nodes and edges added or removed and the stats that
moved. `fiden loop` sends each tick's graph to fiden cloud (names, counts and rates only).

The CrewAI support crew from above, 46 train runs, with blame:

```
system graph over 46 runs, 9/46 passed (fingerprint cd2c4e7f4125f6d8): 4 tools, 3 agents, 2 llms
  component                                       kind        runs calls/run   pass   err   p50 s   p90 s  tok/run  blame
  crew:crew                                       agent         46      1.00    20%    0%    31.8    61.6   27,765
  ├─ support                                      agent         46      1.35    20%    0%    15.9    28.9   19,326  41% [24%, 57%] of 37
  │  ├─ llm:Senior Support Representative         llm           46      4.15    20%    0%     4.2    10.7   19,326
  │  ├─ tool:search_crew_ai_docs                  tool          46      1.59    20%    0%     0.0     0.0        0
  │  └─ tool:read_crew_ai_docs_page               tool          30      1.87    23%    0%     0.0     0.0        0
  └─ qa                                           agent         46      1.00    20%    0%    12.6    42.6    9,843  59% [39%, 77%] of 37
     ├─ support (↺ above)
     ├─ llm:Support Quality Assurance Specialist  llm           46      1.39    20%    0%    10.8    13.3    8,439
     ├─ tool:ask_question_to_coworker             tool           8      1.88    12%   40%     7.4    16.6        0
     └─ tool:delegate_work_to_coworker            tool           6      1.17    17%    0%    11.5    17.0        0
data flow (an output consumed by a later input):
  support → qa  in 46 of 46 runs
  ...
```

Support drafts with its two doc tools, QA reads the draft (the data edge in every run) and, in a
few runs, delegates back to support or asks it a question. The smolagents manager and its search
agent (120 runs) come out as the manager calling its code tool, which runs the sub-agent, whose
report the manager's next model call reads:

```
  CodeAgent.run                 agent        120      1.00    88%    0%    30.5    67.3   47,934
  ├─ FidenModel.generate        llm          120      2.72    88%    0%     2.6     4.6   15,414
  └─ python_interpreter         tool         120      2.37    88%    2%    10.8    31.2   32,520
     ├─ web_search_agent.run    agent        120      1.32    88%    0%    19.9    35.5   32,520
     │  ├─ FidenModel.generate  llm          120      6.97    88%    0%     3.1     7.9   32,520
     │  ├─ web_search           tool         120      2.13    88%    0%     0.0     0.0        0
     │  ├─ visit_webpage        tool         112      2.79    88%    0%     0.0     0.0        0
     │  └─ final_answer         tool         120      1.00    88%    0%     0.0     0.0        0
     └─ final_answer            tool         120      1.00    88%    0%     0.0     0.0        0
data flow (an output consumed by a later input):
  web_search_agent.run → CodeAgent.run/FidenModel.generate  in 85 of 120 runs, 150 hand-offs
```

## Improving node by node

```bash
fiden improve app.py:project --traces runs.jsonl --blame .fiden/blame.json \
    --llm claude-code:sonnet --proposers reflect --max-runs 300 --max-steps 2 --plan   # then without --plan
```

`fiden improve` optimizes one component at a time, in the order blame gives, from the base config's
recorded runs on every split (`--traces`, as for `optimize --component`). Each step:

1. blames the failing training runs (a `--blame` file of those runs is reused for the first ranking;
   later blames reuse the result cache);
2. ranks the components by blame share × fixability: the share of failing runs the component's swap
   fixed, for components the search space can change (`Param(component=...)`);
3. optimizes the top one alone, its own calls with the upstream replayed (`optimize --component`),
   with a component judge whose rubric is drafted into `.fiden/components/NAME/rubric.md` or given
   with `--rubric NAME=FILE`;
4. gates it on that component's test calls plus the end-to-end test set as a guard;
5. on ACCEPTED, adopts the change, runs the new config on train and val (its test runs are the
   guard's, already made) and blames again, since the ranking shifts; otherwise sets the component
   aside for this config and tries the next;
6. stops when no component is left, the runs are spent, `--max-steps` gates were made, the test
   set has no look left, or blame is too thin to rank on.

A ranking from fewer than `--min-failing` failing train runs (default 10) is not trusted: with a
handful, each share is 0%, 50% or 100% with an interval across most of the range, and the little
headroom left gives a component's test calls almost no power. The loop neither guesses nor falls
back to graph order, which would spend a test-set look on a component nothing points at: it refuses
to start, or stops after a re-blame, and says so. Each gate is `fiden gate`'s own (`run_gate`): the
result cache, `--concurrency`, and early stopping (`--sequential`, `--no-early-stop`) apply.

`--max-runs` caps the agent runs made by the whole loop (blame, measuring, searches and gates); the
recorded runs and cached results are free. Each gate is one more look at the end-to-end test set,
which judges at most `GatePolicy.max_test_uses` (10) candidates before it must be refreshed. The
loop refuses to start when the looks left can't cover `--max-steps`, and says how many are left;
`--plan` prints the looks, the ranking and the first step's run estimate without running anything.
Everything goes into one experiment record (`history.jsonl`, kind `improve`) and into
`--out` (default `.fiden/improve`): `improve.json`, `config.json` (all accepted changes) and one
`report.md` for one pull request, the accepted component changes in the order they were made, each
step's own optimizer report beside it.

## LangGraph

`fiden init --from-langgraph my_agent.graph:graph` sets up a LangGraph project in one step. It writes
three files:

- `fiden_project.py`, which wraps the compiled graph;
- `agent_config.json`, with the prompts and models found in the nodes as params;
- a `BEHAVIOR.md` stub that lists the nodes and tools.

Tool I/O is recorded from the first run, so there is no wiring to write by hand. In your own code,
wrap the compiled graph:

```python
from fiden.integrations import langgraph as fl

graph = fl.instrument(compiled, checkpointer=fl.checkpointer(".fiden/checkpoints.sqlite"))
with fd.trace("run", {"question": q}, case_id=case.id):
    graph.invoke({"messages": [("user", q)]})
```

`instrument` returns a copy of the graph of the same class, so every LangGraph API still works. It
records three things:

- **Nodes.** Each node call is a component span named by the node, with its step and the checkpoint
  it started from. So `--component NODE` works for `fiden blame`, `optimize`, `gate` and `judge`.
  Some nodes write to the state directly (`CONFIG_KEY_SEND`; deepagents writes files this way)
  instead of returning an update. Those writes are recorded under the node too, and made again when
  the node is replayed.
- **Tools.** Each `ToolNode` call is keyed by the tool name and the arguments the model wrote, and it
  is replayable. A replayed result gets the new call's `tool_call_id`. A tool that reads the graph
  state, the store or the runtime (`InjectedState`, `ToolRuntime`) is recorded but runs live, since
  its result depends on more than its arguments. To replay it anyway, pass `replay_tools={...}`.
- **Model calls.** Each one is an observed span under its node, with its messages and tokens.

**Per-node tests fork from the checkpoint.** A component test of node N at call k
(`Cassette.upstream(trace, "N", k)`, which `--component` builds per case) starts from the checkpoint
just before that call. It uses LangGraph time travel, `invoke(None, {thread_id, checkpoint_id})`.
Nothing upstream runs, not even replayed, and N gets its exact recorded state. The recorded upstream
spans are copied into the new trace, marked replayed, so judges read the same run. N runs live, and so
do the nodes after it; their tool calls come from the cassette where the arguments match. With
`instrument(..., downstream=False)`, the test stops after N's step.

If the graph has no checkpointer, or the checkpointer no longer holds the checkpoint, the test falls
back to upstream replay: the graph runs from the start, with the earlier nodes replayed by name and
exact input state. The graph span's `fork` attribute says which of the two happened.

- **Checkpointer.** Forking needs a checkpointer that outlives the process that recorded the run, so a
  later `fiden optimize` can read it. `fl.checkpointer(path)` gives SQLite (`pip install
  langgraph-checkpoint-sqlite`); Postgres works the same. `MemorySaver` works within one process. A
  graph with no checkpointer gets an in-memory one.
- **Subgraphs.** A subgraph is one opaque node: its own nodes get no spans, and a test forks at the
  parent's checkpoint before it. A subgraph compiled with its own checkpointer (`checkpointer=True`)
  keeps checkpoints of its own steps. So its inner nodes get spans (`inner/agent`), and a test of one
  forks inside the subgraph. A graph that a node or tool invokes (a deepagents sub-agent behind its
  `task` tool) is part of that call.
- **Params.** `fl.knobs(graph)` finds the system prompts and chat models that nodes use, as closure
  variables or module globals. `fl.configure(graph, config)` returns a copy that uses other values.
  A model spec goes through `fl.make_model`: fiden's own adapters (`claude-code:haiku`) or LangChain's
  `init_chat_model`. Call `configure` before `instrument`.

On the deepagents research agent (`create_deep_agent`, LangGraph 1.3.6), we replayed a cached Haiku
run into the instrumented graph, with every model call answered from the recording. The report came
out identical, and checkpoints went into SQLite. Forking at the orchestrator's last `model` call then
gave the node its exact recorded input state; with the replayed model, it returned the same output.
On live Haiku, that one-node test took 8.0 s and 1 model call. The full run had taken 70.9 s and 12
model calls, so the test was 8.9× faster in wall time and used 12× fewer calls. On four cached runs
(11 to 22 model calls each), the replayed reports matched and every forked node got its exact input
state. The upstream-replay fallback reached the same node with no replay misses.

## 6. On its own: `fiden loop`

`fiden loop` runs the whole cycle next to your production agent, with nobody running commands:

```bash
fiden loop --every 60          # or one run per cron job: fiden loop --once
fiden loop --status            # what it has seen and done
```

Each run reads the traces that arrived since the last one (from `fiden collect` or an import),
grades a sample of the unscored ones with your project's scorer (an `fd.llm_judge`, say), sorts
failures into types, and reports the types that are new or growing (to a Slack-compatible webhook
if you set one). It drafts tests for those failures and waits for people to confirm them in
`fiden review`. Once enough are confirmed it searches for a fix; when the gate accepts one, it
opens a pull request (or a local branch) that changes your config file, then waits until that
change is merged or closed before searching again.

```toml
[loop]
every = 60                           # minutes
min_cases = 5                        # failures of a type before it is reported
min_confirmed = 10                   # confirmed tests since the last search before the next one
judge_sample = 0.2                   # share of unscored traffic graded
config_file = "agent_config.json"    # where your agent reads its config; changes are made here
github_repo = "acme/support-agent"   # open pull requests (token in $GITHUB_TOKEN); else a local branch
webhook = "https://hooks.slack.com/services/..."
```

Nothing reaches production without two people steps: confirming tests and merging the change. A
budget (`[budget]`) caps each run; when it runs out the run stops cleanly and the rest waits.

**fiden cloud.** `fiden worker --server <url>` runs the same loop as jobs from a control plane
(schedules, a team dashboard, alerts), inside your infrastructure: your code, traces and keys stay
there, and only redacted summaries are sent: pass rates (from the random sample when traces say how
they were picked), latency percentiles, cancellations, tokens and cost, failure types, the judge's
audit and agreement with labels, and the label queue's size. `[judge]` in fiden.toml names the
production judge's model and its view (for the audit); a project with no agent to run can set
`name` instead of `project` and only monitor. The protocol is in
[docs/worker-protocol.md](docs/worker-protocol.md).

## 7. From a coding agent: `fiden mcp`

`fiden mcp` serves fiden to coding agents (Claude Code, Cursor, and any other MCP host) as tools,
and `skills/fiden/SKILL.md` teaches an agent the loop: check power, read the failure types, propose
a change, try it on validation, then gate it once. It never claims an improvement without an
ACCEPTED verdict.

```bash
pip install 'fiden[mcp] @ git+https://github.com/sonnysideupp/fiden'   # the MCP SDK; the core stays stdlib-only
claude mcp add fiden -- fiden mcp                                      # Claude Code, in the agent's repository
claude mcp add --scope project fiden -- uv run fiden mcp               # or shared with the team in .mcp.json
mkdir -p .claude/skills && cp -r path/to/fiden/skills/fiden .claude/skills/   # the skill
```

Cursor and other hosts take the same command, e.g. in `.cursor/mcp.json`:
`{"mcpServers": {"fiden": {"command": "fiden", "args": ["mcp"]}}}`. The server reads the nearest
`fiden.toml` from the directory it starts in (`fiden --settings path/to/fiden.toml mcp` names
another), and it reads settings and the project again on every call, so edits are seen without a
restart. `fiden mcp --transport streamable-http --port 8000` serves the same tools over HTTP.

| Tool | |
|---|---|
| `power_check` | Can a gate decide on this test split: `yes`, `possible`, `unknown`, `unlikely` or `no`? It uses an earlier gate's base results, else cached base runs, else the split sizes. |
| `failure_clusters` | Failure types, largest first: counts, case ids, example trace ids, and the span evidence that separates them from passing runs. |
| `show_trace` | One run as readable lines, spans trimmed; `raw=true` returns all of it. |
| `show_project` | The base config, the parameters a candidate may change, and the gate's run count. |
| `evaluate` | Score a candidate on `train` or `val` (never `test`). |
| `gate` | The held-out gate for one candidate, the same procedure and verdict as `fiden gate`. |
| `show_report`, `list_runs` | Gate, optimize and eval reports and their history; `wait_seconds` waits for a running run. |
| `judge_audit`, `judge_agreement` | Is the LLM judge shown the facts the agent saw, and does it agree with people's labels? |
| `optimize_dry_run` | The most agent runs `fiden optimize` could take, by phase, and the cost per run from cached runs. |

What the tools hold to:

- **Read-only by default.** Only `evaluate` and `gate` run the agent. Both refuse without
  `confirm=true` and a `max_runs` that covers the most runs they could make, and the refusal says
  how many that is. Nothing calls a model to cluster, draft or propose.
- **Background runs.** `evaluate` and `gate` return a run id at once. The run's record is kept in
  `.fiden/mcp/runs/`, under the same id as its history entry, so it outlives the server. One run
  goes at a time.
- **Summaries and ids, not raw traces.** Excerpts from traces go through the `[privacy]` filter
  (the agent reading them is a model too), and a whole trace is returned only when asked for.
- **Structured results.** Every tool has an output schema. Each result carries the JSON, plus a
  one-line summary for the model to read first.

A session on `examples/tiny_sql_agent` (summaries as the agent sees them):

```
> power_check()
  can the gate decide? unknown (split sizes): the gate needs at least 5 of 10 test groups to improve;
  run the base config on train and validation (an eval) to estimate the chance
> failure_clusters(limit=3)
  36 failed of 48 traces in 3 failure types; largest: 12 after: tool TinySQLAgent.execute returned
  '[[8]]', 12 tool:TinySQLAgent.execute OperationalError: no such column:…, 12 wrong: result ...
> show_trace(trace_id='9b2f02d0abf0')
  trace 9b2f02d0abf04190 (tiny-sql:primary) failed, 3 spans, 0.0s, case count-0-Engineering
> show_project()
  tiny-sql: 3 parameters a candidate may change (instructions, few_shot_k, max_attempts); ...
> evaluate(candidate={'few_shot_k': 4}, confirm=True, max_runs=14)
  evaluate abf164ce3a4c started on val (14 runs at most); read it with show_report(...)
> show_report(run_id='abf164ce3a4c', wait_seconds=60)
  val: 10/14 passed = 71.4% (95% CI 45.4%-88.3%); 1 failure type; 14 runs made, 0 cached
> gate(candidate={'few_shot_k': 4})
  Error executing tool gate: the gate runs the agent up to 26 times, spending its model calls (and
  an LLM judge's). Call again with confirm=true and max_runs=26 (or more) to start it.
> gate(candidate={'few_shot_k': 4}, confirm=True, max_runs=26)
  gate b6f831e6edc6 started (26 runs at most); read the verdict with show_report(...)
> show_report(run_id='b6f831e6edc6', wait_seconds=60)
  ACCEPTED: test mean 0.300 -> 0.900 (delta +0.600, 95% CI +0.300 to +0.900, 10 groups)
```

The same checks are available without an MCP host: `fiden power` says whether a gate could
decide (exit 3 when it can't) and runs nothing.

## Writing results back

fiden's results can land in the tool a team already watches: `fiden push langfuse`, `langsmith`,
`phoenix` or `braintrust`. Each is one small sink (`fiden.sinks`: `post_scores`, `post_experiment`,
`post_prompt_version`) over the same records. It is opt-in and uses the same environment as
`fiden import` from that tool, never printed:

| Sink | Credentials | Default `--rate` |
| --- | --- | --- |
| `langfuse` | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | 30 a minute (the Hobby limit) |
| `langsmith` | `LANGSMITH_API_KEY` (or `LANGCHAIN_API_KEY`), `LANGSMITH_ENDPOINT`, `LANGSMITH_WORKSPACE_ID` | 300 |
| `phoenix` | `PHOENIX_ENDPOINT` (or `PHOENIX_COLLECTOR_ENDPOINT`, `PHOENIX_BASE_URL`), `PHOENIX_API_KEY` | 300 |
| `braintrust` | `BRAINTRUST_API_KEY`, `BRAINTRUST_API_URL`, and `BRAINTRUST_PROJECT` for a gate run | 60 |

```bash
fiden gate --candidate c.json --out g --push langfuse --push-prompt support/system=system_prompt
fiden push langsmith --run g --prompt support-system=system_prompt --report-url "$PR_URL"   # later, or again
fiden push braintrust --scores traces.jsonl --audit --blame .fiden/blame.json               # production traces
fiden push phoenix --run g --dry-run      # each request with its ids; sends nothing, reads no key
```

The same three things land in each tool, in its own terms:

- **A gate run becomes two experiments**, `fiden-gate-<run>-baseline` and
  `fiden-gate-<run>-candidate`, one item per test run, on one test set so the tool's compare view
  lines the two up case by case. Each item carries `fiden.score` and `fiden.verdict`; the verdict,
  the confidence interval and the sign-test p are in each experiment's metadata.
  - Langfuse v4 has no endpoint that creates an experiment, so fiden sends the item traces over
    OpenTelemetry with Langfuse's experiment attributes, in the `fiden` environment, away from
    production traffic. The verdict is also a `fiden.gate` score on the candidate's experiment.
  - LangSmith: each side is uploaded with `POST /api/v1/datasets/upload-experiment`, both on one
    external dataset `fiden-test-<fingerprint>`; the verdict is the candidate's `fiden.gate`
    summary score.
  - Phoenix: the test set becomes a dataset (`POST /v1/datasets/upload`), each side an experiment
    on it, each test run an experiment run with `fiden.score` and `fiden.verdict` as its
    evaluations.
  - Braintrust: each side is an experiment (`POST /v1/experiment`), the candidate's `base_exp_id`
    set to the baseline so Braintrust compares the pair; each test run is a row with `fiden_score`
    and `fiden_verdict` scores (a Braintrust score name has no dots).

  `fiden gate --out DIR` keeps the run in `DIR/gate_run.json`, which `fiden push --run DIR` reads.
- **An accepted prompt becomes a certified version.** On ACCEPTED, `--prompt NAME=KEY` adds a version
  of the tool's prompt `NAME` with the candidate's `KEY` as its text. Its message names the gate run
  and the verdict, and the evidence (the run, the CI, p, the experiment ids, `--report-url`) goes
  with it. Model settings are copied from the current version. The prompt must already exist in the
  tool, and a prompt with anything the `[privacy]` filter catches is not written: a certified
  version is the exact text that was gated. fiden never promotes it: promoting is your step, in the
  tool.
  - Langfuse: a version labeled `fiden-certified`, the evidence in `config.fiden`.
  - LangSmith: a Prompt Hub commit on the latest one (`NAME` is `repo` or `owner/repo`) with only
    the template replaced, so a `prompt | model` manifest keeps its model; tagged `fiden-certified`.
  - Phoenix: a prompt version tagged `fiden-certified`, the evidence in `metadata.fiden`.
  - Braintrust: a new version of the prompt with slug `NAME`, its description starting
    `[fiden-certified]`. Braintrust prompts have no labels, and fiden never assigns an environment.
  In LangSmith, Phoenix and Braintrust, code that loads a prompt's latest version, rather than a
  tag or an environment, gets the certified version as soon as it is written.
- **Production traces get fiden's verdicts.** `--scores` takes traces imported from that tool and
  writes:
  - `fiden.verdict`: the corrected pass/fail. A person's label wins, then the reference judge's
    majority, then fiden's own scorer.
  - `fiden.judge_disagrees`: whether that correction overturns the evaluator the trace came with.
  - `fiden.audit_flag`: what the judge was not shown (`--audit`, or `--view file.py:fn`), such as
    `judge_missing_input` or `judge_calls_dropped`.
  - `fiden.failure_type`: the failure type.
  - `fiden.error_class`: where the run's error came from (`tool/raised`, `infra/rate_limit`, ...).
  - `fiden.blame`: the component whose swap fixed the run (`--blame`).

  They are Langfuse scores, LangSmith feedback (on the trace's root run, with the tracing project
  as its session), Phoenix trace annotations (`annotator_kind: CODE`), and in Braintrust a merge into
  the trace's root row: booleans and numbers in `scores` (`fiden_verdict`, ...), and every result
  with its reason in `metadata.fiden`, which is where the categorical ones live. With
  `--component NAME`, the verdicts are about that component's call and land on its observation, run
  or span.

Running a push twice changes nothing. Every id is derived from what it is about: a score's or
feedback's id from its subject and name (with a fixed timestamp), a Phoenix annotation's
`identifier`, a Braintrust row's id, a LangSmith row id. Sending one again updates it in place. An
experiment that is already there is not created again, and a version certified by the same run is
not added twice. A write the server numbers itself (a prompt version, a commit, an upload) is never
retried after a server error, so it cannot land twice. Requests are paced (`--rate`) and a 429
waits for its `Retry-After`. A failed push never changes `fiden gate`'s exit code: the verdict
stands. Missing credentials stop the gate before it runs anything.

fiden writes ids, numbers and short reasons by default, never a run's inputs or outputs
(`--include-content` sends them, capped). Every text it sends goes through the `[privacy]` filter
first. Each importer skips what fiden wrote: `fiden.*` scores, feedback and annotations, Braintrust's
`fiden_*` scores, Langfuse's `fiden` environment, and experiments named `fiden-gate-*` or carrying
`fiden_run`, so fiden never reads its own output back as feedback or traffic.

### What is confirmed, and what needs a real account

The LangSmith, Phoenix and Braintrust sinks and the Braintrust importer were built without an
account on any of them. Their tests run against local fakes that check every request body against
the platform's published OpenAPI spec, strictly (a field the spec does not name fails the test):
`tests/fixtures/{langsmith,phoenix,braintrust}/`, cut from the specs on 2026-12-28.

Confirmed from the specs, the docs and the official SDKs:

- **Braintrust** (github.com/braintrustdata/braintrust-openapi, the Python SDK, docs.braintrust.dev):
  every endpoint and field fiden sends; bearer auth; list pagination (`limit`, `starting_after`);
  `/fetch` cursors and that pages may repeat a row's older versions; that `POST /v1/experiment`
  with an existing name returns that experiment unchanged; that `POST /v1/prompt` with an existing
  slug appends a version; that `_is_merge` merges a row (the SDK's `log_feedback` sends scores
  this way); the SQL endpoint's body, `shape => 'traces'`, `_trace_pagination_key`, the
  `x-bt-cursor` header and `OFFSET '<cursor>'` paging; the 20-a-minute SQL limit.
- **LangSmith** (api.smith.langchain.com/openapi.json, docs.langchain.com): the feedback, upload,
  sessions, repo, commit and tag endpoints and every field fiden sends; that an uploaded
  experiment's rows must fall within its start and end times and that experiments on one external
  dataset are grouped for comparison.
- **Phoenix** (schemas/openapi.json in github.com/Arize-ai/phoenix): every endpoint and field; that
  an annotation's `identifier` updates an existing one; that experiment evaluations are upserted;
  that an upload's `create` of an existing name is a 409.

Not confirmed until someone runs it against a real account:

- **LangSmith**: what a POST of a feedback id that exists returns. fiden treats 409 as "replace it"
  (`PATCH /api/v1/feedback/{id}`) and also works with a server that upserts, but the spec says
  neither. How LangSmith uses an upload's `row_id` (fiden sends the same one for an item on both
  sides) and whether `GET .../commits/{owner}/{repo}/latest` resolves when the repo response has no
  manifest.
- **Braintrust**: the SQL filter `created >= '<ISO time>'` on the `traces` shape against real data,
  the cursor across an object-storage redirect, and that a merge deep-merges `metadata.fiden` as the
  SDK's docs describe. The rate limit for inserts.
- **Phoenix**: that `example_ids` in an upload are kept as the examples' ids (fiden maps examples by
  `metadata.fiden_item` instead, so it does not depend on it), that a second run of an example is a
  409, and how an older self-hosted Phoenix answers endpoints it lacks.

## Privacy

Traces hold customer data, and drafting, clustering, proposing and judging send parts of them to a
model. By default every model call goes through a filter: emails, phone numbers, card numbers
(Luhn-checked), US social security numbers, IP addresses and secrets (API keys, bearer tokens,
JWTs, private keys) become placeholders such as `<email_1>` before the prompt leaves your machine.
The same value keeps the same placeholder, so the model can still tell two mentions of one customer
apart, and placeholders in the reply are put back locally, so a drafted test keeps the real values.

```toml
[privacy]
pii = ["secret", "email", "card", "ssn", "phone", "ip"]   # the default; [] turns it off
patterns = { account = "ACC-\\d{8}" }                     # your own formats
```

Pattern matching is a floor, not a guarantee: names and street addresses are not caught. For data
that must not leave your infrastructure, use a model you host (`openai:<model>@http://...` works
with vLLM, Ollama and other OpenAI-compatible servers). Traces themselves stay in your own files;
`fiden push` sends ids, numbers and short reasons, through this same filter (see Writing results back).

## Cost

Two things cost money: your agent's runs during `fiden optimize`, and the model calls fiden makes
itself (drafting tests, clustering, proposing). Both have limits:

```toml
[budget]                                  # per command; flags --max-runs, --max-llm-calls, --max-llm-usd win
agent_runs = 5000                         # optimize: the gate's runs are set aside first
llm_calls = 2000
llm_usd = 20.0
price = { input = 3.0, output = 15.0 }    # USD per million tokens, for providers that report no cost
```

`fiden optimize --estimate` prints the most runs a search could take before anything runs. When a
limit is reached, work in flight finishes, nothing more starts, and the command says what it
stopped; the search keeps the runs it needs for the gate, so it still ends with a verdict. Drafting
skips requests that already have a test, so running it again continues where the budget stopped
it. Every command that used a model ends with a line of what it spent.

### Usage limits

A run that can't be made (a quota ran out, a provider is down) is not a failure. An agent raises
`fiden.errors.Unavailable`, or lets it propagate, and that case is left unscored. A gate with
unscored test cases is INCONCLUSIVE. fiden's own adapters raise it for a Claude plan's usage limit
and for an HTTP 429 that retries didn't clear. It is also caught when the agent swallows it.

When the limit says when it resets, `fiden eval`, `optimize` and `gate` wait for it instead of
leaving the rest unscored and searching on half the evidence. The forms read are `resets 8:50am
(America/New_York)` (from `claude -p`), a date or a UTC time, `try again in 2h 14m`, and an HTTP
`Retry-After`. The command prints one line when it pauses and one when it resumes:

```
[fiden] usage limit: waiting until 08:52 (2h14m), then resuming 37 unscored runs
[fiden] usage limit reset: resuming 37 unscored runs
```

Runs not yet started are held back rather than sent into the limit. After the reset (plus two
minutes), only the runs that limit left unscored run again, with the same cases and trials, and
they replace the unscored ones. The result is the one a run that never hit the limit would have
given, and a `--traces` file holds each run once. `--max-wait` caps a wait (default `6h`). With a
reset further off, with no reset time, or with `--no-wait`, the runs stay unscored as before, and
the command says when to run again (finished runs are cached). fiden's own budgets (`[budget]`)
never wait: they are limits you set. In Python, pass `wait=fiden.limits.UsageWait(...)` to
`evaluate` or `usage_wait=` to `Optimizer`. Its sleep and clock can be swapped out for tests.
`fiden loop` and `fiden worker` don't wait, because a run that sleeps for hours would hold up
the schedule. Their searches leave such runs unscored, as before.

## One system for a team

`fiden init` writes a `fiden.toml` naming the project, the traces, the test and label stores
and the drafting model; every command reads it from the nearest parent directory, so most commands
need no arguments.

- **`fiden review`** is a local page (bound to 127.0.0.1, host-checked, writes need a per-session
  token) with three sections: tests to confirm, outputs to label blind to the judge, and a dashboard
  of score over time, open failure types, gate verdicts, ground-truth cost and judge agreement.
  It is keyboard-driven (`?` lists the keys) and has light and dark themes.
- **A shared review server.** `fiden reviewers add "Ana Li"` makes a personal access key (shown once;
  only its hash is stored, in `.fiden/reviewers.json`). `fiden review --host 0.0.0.0` then requires
  everyone to sign in; each decision is recorded under the signed-in name, whatever the page sends,
  and a decision on a test someone else changed since it was opened is refused rather than
  overruling them. `fiden reviewers remove` ends access on the next request. Several reviewers, a
  drafting run and the collector can write the same files at once (records are appended under a
  file lock). Behind HTTPS, pass `--secure-cookie`; `--allow-host` limits the host names it answers.
  Sessions are kept in `.fiden/review_sessions.json` (hashes only), so a restart keeps people
  signed in.
- **Google sign-in.** Instead of (or as well as) access keys, point the server at a Supabase project
  with Google enabled, and list who may review:

  ```toml
  [review]
  allow = ["ana@acme.com", "@acme.com"]      # emails, or everyone at a domain
  [review.supabase]
  url = "https://<project-ref>.supabase.co"  # or $FIDEN_SUPABASE_URL
  anon_key = "..."                           # the public key; or $FIDEN_SUPABASE_ANON_KEY
  ```

  The server runs the OAuth flow itself (PKCE, no script, no extra dependency). Add
  `<server address>/auth/callback` to the project's redirect URLs (Authentication -> URL
  configuration); behind a proxy, pass `--url https://review.acme.com`. Unconfirmed emails and
  addresses not on the list are refused; taking someone off the list ends their session.
- **Docker.** `docker build -t fiden .`, then `docker run -v "$PWD:/work" fiden reviewers add NAME`
  and `docker run -d -p 8765:8765 -v "$PWD:/work" fiden` for the review server. The container runs as
  uid 1000; on Linux add `--user "$(id -u):$(id -g)"` so files it writes stay yours.
- **Run history.** `eval`, `optimize`, `gate` and `checks ci` append a record (with the git commit)
  to `.fiden/history.jsonl`; the dashboard reads it.
- **Pull-request comments.** `fiden gate --comment gate.md` writes the verdict as markdown, and
  `fiden comment gate.md` posts it to the pull request in GitHub Actions, editing its earlier
  comment instead of adding one per push. The gate workflow template does both; it needs only
  `pull-requests: write` and the built-in `GITHUB_TOKEN`.

## Example

`examples/tiny_sql_agent` is a text-to-SQL agent over SQLite with a deterministic stand-in LLM. It
needs no keys and no GPU:

```bash
uv run fiden optimize examples/tiny_sql_agent/project.py:project --rounds 3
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
- **Synthesized from judged traces.** `fiden checks synth` shows a model the judge's failures
  and reasons, and keeps a proposed check only if it fires on no output the judge passed, catches
  failures on held-out examples (split by case group), and catches something the existing checks
  miss. Each kept check records its evidence, including the 95% upper bound on its false-alarm
  rate. Edit a check by hand, then validate it again.
- **Before the judge.** `with_checks(scorer, "fiden_checks.json")` fails an output on a check
  without calling the judge. The checks are part of the test fingerprint.
- **A ratchet in CI.** `fiden checks ci` runs the agent and applies only the checks. Each check
  lists its known failures; only new ones fail the build, and only if they reproduce on re-runs.
  `--update` drops known failures that now pass, so the baseline only tightens. See
  `templates/github/fiden-checks.yml`.


## pytest

fiden installs a pytest plugin (it loads itself, and does nothing in tests that don't use it).
`fd.assert_gate(project, config)` runs the held-out gate, the same as `fiden gate`: the base config
and the candidate on the test split and every guard suite, the paired confidence interval, the sign
test, the tamper and replay checks. The test fails, with the gate's reasons, unless the verdict is
ACCEPTED:

```python
import fiden as fd
import pytest


def test_prompt_fix_is_proven():
    fd.assert_gate("fiden_project.py:project", ".fiden/latest/config.json")


@pytest.mark.fiden_gate(project="fiden_project.py:project", allow_insufficient=True)
def test_retry_budget(fiden_gate):
    fiden_gate({"max_attempts": 3})  # a dict of changes, or a config.json path
```

```
E       fiden.testing.GateFailed: fiden gate on support: REJECTED: test 61.5% -> 69.2%, Δ +0.077, 95% CI [-0.038, +0.192] over 13 case groups; 2 better, 1 worse
E         change: system_prompt
E         - test improvement: Δ +0.077, 95% CI [-0.038, +0.192], n=13; 2 better / 1 worse, one-sided sign-test p=0.5 (must be <= 0.05)
```

- INCONCLUSIVE (unscored test cases, replays that ran live, a run cap too small for the gate) and
  INSUFFICIENT_EVIDENCE (no change could be accepted on this test split) fail the test by default.
  `allow_inconclusive=True` and `allow_insufficient=True` let them pass.
- `expected_fingerprint=` (from `fiden fingerprint` on the base branch) fails a change that also edits
  the tests or the scorer. A `config.json` from `fiden optimize --out` brings its own fingerprint.
- `--fiden-max-runs N` caps the agent runs each gate may make. Cached results are free, and a gate
  that needs more runs runs nothing and is INCONCLUSIVE. `--fiden-no-wait` leaves runs that a usage
  limit stopped unscored, instead of waiting for the limit to reset.
- The fixtures are `fiden_project` and `fiden_gate`. The project comes from the mark's `project=`,
  else `--fiden-project`, else `fiden_project` in the pytest ini, else `project` in `fiden.toml`. Tests
  that use `fiden_gate` are marked `fiden_gate`, so `-m "not fiden_gate"` skips them.
- At the end of the run, the terminal summary prints each gate's verdict with its confidence interval:

```
================================== fiden gate ==================================
test_agent.py::test_retry_budget
  ACCEPTED: test 38.5% -> 76.9%, Δ +0.385, 95% CI [+0.154, +0.615] over 13 case groups; 5 better, 0 worse
```

**Per-case checks are not a gate.** `@pytest.mark.fiden_case` runs a test once per case, the way
DeepEval's `assert_test` does, and hands it the case already run and scored. Each pass means one
output passed one scorer. A per-case check has no baseline, no interval and no held-out split, so a
row of green cases does not show that a change is better. Use these checks to see failures while you
work; `assert_gate` is the check that means something statistically. They run on the training split
by default (`split="val"`, `"test"` or `"all"` to change it): looking at test cases one at a time leaks
the test set the gate depends on.

```python
from fiden.testing import assert_case


@pytest.mark.fiden_case(project="fiden_project.py:project", scorer=correctness, config={"max_attempts": 3})
def test_case(fiden_case):  # test_case[refund-07], test_case[refund-12], ...
    assert_case(fiden_case)  # fails with the scorer's reason
```

## An LLM judge

When there is no checkable answer, `fd.llm_judge` is a ready scorer:

```python
judge = fd.llm_judge(
    "anthropic:claude-sonnet-5-5",
    rubric="Resolves the customer's request with exactly the right changes, within policy.",
    policy=open("docs/agent_policy.md").read(),  # optional: the rules the agent works under
)
project = fd.Project(..., scorer=judge)
```

With no `policy=`, the judge reads `BEHAVIOR.md` (see below); `policy=""` turns that off.

### BEHAVIOR.md: the intended behavior, written once

Put what the agent should and should not do in `BEHAVIOR.md` beside `fiden.toml` (or name another
file with `behavior = "docs/agent.md"`). The judge uses it as its policy, `fiden clusters --llm`
names failures against it, `fiden tests draft` and the loop add it to the drafting brief, and the
reflective, GEPA and few-shot proposers are asked to move the agent toward it. It is part of the judge's version, so
editing it changes the gate's fingerprint and invalidates cached verdicts. Without the file nothing
changes.

- **What it reads.** The rubric (a case's own `meta["rubric"]` or `expected["rubric"]` wins), extra
  `criteria=[...]`, the policy, a reference answer when the case has one, the request, every tool call
  with its result, and the reply. `render=(case, output, trace) -> str` replaces the run section for
  conversations or outputs the default does not show well.
- **The prompt is in the open** (`fiden/judge/scorer.py`): outcome first, then every action, then
  every claim against the tool results; no credit for length or tone; text from the run is treated
  as data, not instructions.
- **Strict reading.** The verdict is JSON (pass/fail, a reason, a confidence, and for a fail a
  short name for the problem, such as "refund sent to the wrong card", which becomes the run's
  failure label so failures group by what went wrong). An unreadable reply is
  asked for once more, then the run is recorded as unscored rather than failed.
- **Cached** by the exact prompt in `.fiden/verdicts.sqlite`, so an unchanged output is never judged
  twice.
- **Measured.** On 40 τ-bench retail runs that passed, each also shown with one realistic error
  planted in the agent's last change (a requested item dropped, a different variant, a different
  payment method, while the reply still claims success), the default prompt with Claude Haiku caught
  all 40 errors and passed 37 of the 40 originals (judge-v3; false-fail 95% CI 3-20%). The three it
  failed are borderline runs where Haiku's verdict varies between calls: judged three more times
  each, the earlier prompt (judge-v2, which passed all 40 the first time) passed them 7 of 9 times
  and judge-v3 6 of 9. Sonnet caught fewer dropped items (1 of 4, judge-v2). Against τ-bench's own reward agreement is only about 60%, and the reason
  matters: most runs the reward fails did exactly what the simulated customer asked in the
  conversation (the simulator strayed from its hidden instructions), so no judge reading the
  conversation should fail them. Check the judge on your own labels before trusting it
  (`fiden judge calibrate`). Scripts: `judge_mutants.py`, `judge_eval.py` in the τ-bench harness.
- **Part of the tamper check.** The judge model, rubric, criteria and prompt are in the fingerprint:
  a pull request that loosens the judge fails the gate.

## Checking the judge

The LLM judge measures everything else, so an optimizer can learn to please the judge instead of
people. `fiden.judge` keeps it honest with a small number of human labels:

- `fiden judge label --traces ...` shows a random sample of judged outputs without the judge's
  verdict, so the verdict cannot anchor the labeler.
- `fiden judge calibrate` reports agreement, Cohen's kappa, and false-pass and false-fail
  rates with confidence intervals, plus the pass rate corrected for the judge's errors.
- `ppi_mean` and `ppi_paired` use prediction-powered inference: the judge scores every output,
  people label a random sample, and the estimate is unbiased for what people would say. The paired
  form checks a candidate's gain, so a gain only the judge sees is caught.
- `judge_project` turns the judge into a fiden project, scored on agreement with the labels,
  so the optimizer can find the cheapest judge model and rubric that still agrees with people.
- `fiden judge audit` needs no labels. It checks whether the judge sees what the agent saw: for
  each judged trace it compares the facts in the tool results and the output (numbers, ids) with
  the text the judge was given, and counts the failed verdicts that say support was missing where
  the judge's view lacked the evidence. The view defaults to `fd.llm_judge`'s own prompt (for a
  [DeepEval metric](#use-deepeval-metrics), the test case fields it reads); for another
  outside judge, pass `--view file.py:fn`, a function that renders a trace the way that judge's code
  does. On a production chat agent whose judge cut tool results to 900 characters, the audit found
  that the judge saw on average 55% of the facts in the tool results, and that 172 of its 262
  failures said support was missing on turns where its view lacked the evidence. `fd.llm_judge`
  now shows tool results whole while the run fits a 24,000-character budget, and cuts each result
  to an equal share past it.
- Fewer labels, aimed where they tell the most. `fiden judge reference --grader file.py:fn` grades
  every output with a reference judge (ideally a stronger model from another family than the agent's,
  shown the whole run) twice, with a third vote on a split. `fiden judge plan -n 30 [--check
  file.py:fn]` picks the outputs to label: mostly *disputed* ones (the reference votes split, or the
  reference, the production judge and an optional code check disagree), a few *agreed* ones, each
  with its stratum weight. `fiden review` serves that plan in its label queue. `fiden judge
  agreement` then estimates each grader's agreement with people over all outputs from the weighted
  labels, so oversampling the hard cases does not bias it. A reference judge that agrees with people
  well (kappa >= 0.8) can grade from then on, with a small random spot-check.

## Use DeepEval metrics

Any single-turn [DeepEval](https://github.com/confident-ai/deepeval) metric can be a fiden scorer:
GEval, DAG, tool correctness, task completion, the RAG metrics, or your own `BaseMetric`. Install the
extra with `pip install 'fiden[deepeval]'`.

```python
from deepeval.metrics import GEval, ToolCorrectnessMetric
from deepeval.test_case import SingleTurnParams
from fiden.integrations.deepeval import metric_scorer

correctness = metric_scorer(
    GEval(
        name="Correctness",
        criteria="The answer agrees with the expected output and every figure in it comes from a tool result.",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
            SingleTurnParams.TOOLS_CALLED,
        ],
        evaluation_steps=[
            "Compare the figures in the answer with the expected output.",
            "Check each figure against the tool outputs.",
        ],
        threshold=0.7,
    )
)
project = fd.Project(..., scorer=correctness)
guards = [fd.Suite("tools", tool_cases, metric_scorer(ToolCorrectnessMetric()))]
```

- **The test case** is built from the case and the run: `input` from the case's inputs, `actual_output`
  from the output, `expected_output` from `case.expected`, `retrieval_context` from the run's
  `@fd.retriever` spans, and `tools_called` from its tool spans (name, arguments, output or error).
  `expected_tools` comes from `case.expected["expected_tools"]`, given as names or as dicts with
  `name`, `input_parameters` and `output`. `fields=(case, output, trace) -> dict` sets or replaces any
  `LLMTestCase` field.
- **The verdict is the metric's.** The score comes from `measure()`, pass or fail from
  `is_successful()` against the metric's `threshold`, and the reason from `reason`. Each run measures a
  fresh copy of the metric (DeepEval's `evaluate()` copies metrics the same way), so parallel runs don't
  share state. A metric that errs or skips leaves the run unscored, not failed.
- **It is part of the tamper check.** The metric's class, its configuration (criteria, evaluation
  steps, rubric, DAG, threshold, strict mode, evaluation params), its judge model and the DeepEval
  version all go into the gate's fingerprint. A pull request that loosens the metric fails the gate. When
  GEval has no `evaluation_steps`, it drafts new steps from `criteria` at every measurement, so pass
  them explicitly to keep the judge fixed between runs. GEval without `evaluation_params` grades a
  DeepEval trace, which fiden does not produce, so it is refused when the scorer is built.
- **It is checked like any judge.** Verdicts are cached in `.fiden/verdicts.sqlite`. `fiden judge
  calibrate`, `audit`, `reference` and `agreement` work with `--project` as they do for `fd.llm_judge`
  (see [Checking the judge](#checking-the-judge)). For the audit, the metric's view is the test case
  fields it reads (GEval's `evaluation_params`, otherwise the fields the metric requires), so it shows
  whether a metric that ignores the tool calls is grading claims it cannot check.

Conversational and arena metrics are not supported yet: they grade a whole conversation, not one run.

## License

Apache-2.0. See [LICENSE](LICENSE).
