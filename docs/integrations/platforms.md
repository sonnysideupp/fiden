# Trace platforms: Langfuse, LangSmith, Phoenix, Braintrust, OpenTelemetry

This page covers reading these platforms' APIs and exports. For the OpenAI Agents SDK, OpenLLMetry,
LangSmith run trees, Langfuse's blob-storage export, promptfoo, and the import report, see
[Importing from other tools](import-formats.md).

## Langfuse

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

## LangSmith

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

## OpenInference and the OpenTelemetry GenAI conventions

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

## Phoenix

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

## Braintrust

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
OpenTelemetry (fiden's [TypeScript SDK](../quickstart/typescript.md) sends there by default). JSON works out of the box; protobuf exporters need `pip install 'fiden[otlp] @ git+https://github.com/sonnysideupp/fiden'`.
Record feedback as a span attribute `fiden.feedback.<name>`. Imported traces carry what the source
recorded (inputs, outputs, model and tool calls, errors, timing), enough to cluster failures and
draft tests; replaying a run still needs the agent wired up as a project (below).
