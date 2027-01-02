# Importing from other tools: OpenAI Agents SDK, OpenLLMetry, LangSmith, Langfuse, promptfoo

If your agent is already traced or tested with another tool, you don't need to instrument it again.
`fiden import` reads what that tool writes, prints what it mapped and what it left out, and stores
the traces (and, for promptfoo, the test cases) where the rest of fiden finds them.

```bash
fiden import export.jsonl                      # the format is detected
fiden import openai-agents spans.jsonl         # or named: FORMAT PATH
fiden import langfuse ./langfuse-export/       # a directory of files (gzipped or not) is read whole
fiden import traceloop https://example.com/traces.json --header "Authorization: Bearer $TOKEN"
fiden import promptfooconfig.yaml              # test cases, written to fiden/cases.jsonl
fiden import results.json --dry-run --report import-report.json
```

- **Formats.** `otlp`, `openinference`, `traceloop`, `atif`, `phoenix`, `langsmith`, `langfuse`,
  `braintrust`, `raindrop`, `openai-agents`, `promptfoo` and `fiden` (`fiden plugins` lists them
  with any a plugin adds). `openinference` and `traceloop` read OTLP/JSON, as `otlp` does. They
  exist so you can name the format you have.
- **Files.** fiden reads JSON, JSON Lines, YAML (with `fiden[yaml]`), Parquet (with pyarrow), any
  of them gzipped, or a directory of them, read in name order.
- **Network.** fiden makes no network call unless you name an http(s) URL, or a service
  (`fiden import langfuse --since 7d`) whose keys you set for fiden. A `--header` goes only with
  the URL you named. On a redirect to another host, fiden drops it. It is never printed, and
  neither is a URL's query string. fiden never reads keys from other projects' `.env` files.
- **The report.** Every import ends with what was mapped: traces, spans by kind, how many model
  calls have their model, tokens and messages, how many tool calls have arguments and results,
  sessions, users, releases, feedback and cost. It also lists what was dropped (with the reason)
  and the attributes that had no fiden field (`not mapped: gen_ai.response.id (2)`). `--report
  FILE` writes the same as JSON. `--dry-run` reads and maps without writing anything.
- **Users.** An end-user id found in any format is stored as fiden stores its own: hashed with
  `FIDEN_USER_ID_SALT` by default (`[privacy] user_ids` in `fiden.toml`).

## OpenAI Agents SDK

There are two ways in: a one-line processor that writes fiden traces as the app runs, or an import
of spans the SDK already exported.

```python
from agents import add_trace_processor
from fiden.integrations.openai_agents import FidenTraceWriter

add_trace_processor(FidenTraceWriter("traces/prod.jsonl"))  # every SDK trace, as it ends
```

`FidenTraceWriter` keeps what the SDK's own export leaves out: a Responses API call's model,
instructions, input, output and tool calls, and a tool's output as the value it returned. A trace
still open at shutdown is written as far as it got and marked `meta["unfinished"]`. What a span
records follows the SDK's switch: with `RunConfig(trace_include_sensitive_data=False)`, model
inputs and outputs stay out of the file.

`fiden import` reads the SDK's export format (`Trace.export()` and `Span.export()`, one object per
line, as a file-writing `TracingProcessor` writes them), and also the `{"data": [...]}` batches its
`BackendSpanExporter` posts. The fields are those of openai-agents 0.30 (`src/agents/tracing/`).

| SDK span (`span_data.type`) | fiden span |
| --- | --- |
| `agent` | `agent`, named after the agent; its `handoffs`, `tools` and `output_type` in attrs |
| `generation` (Chat Completions) | `llm`: model, messages in and out, tool calls, tools, `model_config`, usage |
| `response` (Responses API) | `llm`: the response id and usage (from the writer: model, messages, tool calls, tools, finish reason) |
| `function` | `tool`: arguments, output (a Python repr such as `{'a': 1}` is read back into a value), error |
| `handoff` | `component` `handoff:<from>-><to>` |
| `guardrail` | `component` `guardrail:<name>`, output `{"triggered": ...}` |
| `mcp_tools` | `component`: the server and the tools it listed |
| `transcription`, `speech` | `llm`: model and text (the audio is left out) |
| `custom` task | `component`, with the run's usage |
| `custom` turn | left out (the report counts them): its children hang off the agent |

- **The trace.** Its name is the `workflow_name`. Its input is the first user message and its
  output the last reply. Each span's `component` is the agent it ran under.
- **Sessions and users.** `group_id` is the session (`meta.group` is `session:<id>`).
  The trace's `metadata` fills the production context: `user_id` (or `user`, `end_user_id`) is
  the user, `environment`, `release` (or `version`), `commit` and `branch` are the build, and the
  rest goes in `meta.properties`.
- **Errors.** A span's `error` (`message: data.error`) is kept as the span's error.
- **Not mapped.** The SDK export has no final output and no model for Responses calls (use the
  writer). Audio is left out. A tool error's details are redacted by the SDK by default, so fiden
  sees only its message.

## OpenLLMetry (Traceloop) and the GenAI conventions

OpenLLMetry's spans (`traceloop-sdk`, or its instrumentations alone) are OTLP, read by `fiden
import`, `fiden collect` and `fd.instrument()` alike. On top of the
[OpenInference and GenAI mapping](platforms.md#openinference-and-the-opentelemetry-genai-conventions),
fiden reads:

- **Kinds.** `traceloop.span.kind`: `workflow` and `task` are components, `agent` is an agent,
  `tool` is a tool. It wins over `gen_ai.agent.name`, which OpenLLMetry 0.64 copies onto every span
  under an agent. `llm.request.type`: `chat` and `completion` are model calls, `embedding` and
  `rerank` retrievers.
- **Names and I/O.** `traceloop.entity.name` names the span. `traceloop.entity.input` and `output`
  are its I/O. A decorated function's `{"args": [...], "kwargs": {...}}` is unwrapped to its
  keyword arguments, or to its one argument.
- **Legacy message attributes** (OpenLLMetry before the GenAI conventions, e.g. 0.40):
  `gen_ai.prompt.N.role/content/tool_call_id`, `gen_ai.completion.N.*` with its `tool_calls.M.*` and
  `finish_reason`, and `llm.request.functions.N.*` as the tools offered.
- **Tokens.** Both the old and the new usage names are read, including cache reads, cache writes,
  reasoning tokens and `llm.usage.total_tokens`.
- **Association properties.** `traceloop.association.properties.*`: `user_id` is the user,
  `session_id` the session, and the rest go in `meta.properties`.
- **Not mapped** (listed by the report): streaming flags, API base URLs, response ids and request
  headers.

Verified against spans written by traceloop-sdk 0.64.2 and 0.40.14 with the OpenAI
instrumentation (`tests/fixtures/traceloop/`).

## LangSmith run trees

Besides the v2 runs API and its flat exports ([LangSmith](platforms.md#langsmith)), `fiden import`
reads a run with its `child_runs` nested, as `Client.read_run(id, load_child_runs=True)` returns
it and as `Run.model_dump_json()` writes it. The nesting gives each child its parent and trace.
`feedback_stats`, the thread, tokens and errors map as for the runs API.

## Langfuse blob-storage exports

Langfuse's scheduled blob-storage export (S3, GCS or Azure: JSON, JSONL, CSV or Parquet, optionally
gzipped, one folder per table) writes its tables' snake_case columns. Download the folders and
import the directory:

```bash
fiden import langfuse ./langfuse-export/     # traces/, observations/ (or observations_v2/), scores/
```

Rows are renamed to the public API's names (`provided_model_name` is the model, `usage_details`
the tokens, `parent_observation_id` the tree) and read as the
[v4 and v3 API rows](platforms.md#langfuse) are: sessions, users, releases, environments, prompts,
time to first token, cost, scores as feedback. A row of the v4 events table that roots an
experiment item also gives the item and its expected output. The column lists are Langfuse's
(`packages/shared/src/domain/export-field-groups.ts` and `observation-field-groups.ts`). The
fixtures in `tests/fixtures/langfuse/blob*` are built from them, not downloaded from a live
export.

## promptfoo

promptfoo's test suites import as fiden test cases, its results as traces, and fiden's test cases
export as promptfoo tests.

```bash
fiden import promptfooconfig.yaml                  # its tests: fiden/cases.jsonl
fiden import results.json --cases fiden/cases.jsonl  # promptfoo eval -o results.json (or .jsonl): traces, and the tests
fiden export fiden/cases.jsonl tests.yaml --format promptfoo   # then in a config: tests: file://tests.yaml
```

- **Tests.** fiden reads inline tests, or `tests:` files (YAML, JSON, JSON Lines or CSV), relative
  to the config. `defaultTest` is merged in as promptfoo merges it, and array vars expand into one
  case per combination. CSV columns follow promptfoo's rules: `__expected` / `__expectedN` cells
  such as `icontains:refunded`, `not-contains:x`, `similar(0.9):...`, `grade:...`, or a bare value
  for `equals`, plus `__description`, `__threshold`, `__metric`, `__prefix` / `__suffix`,
  `__metadata:key`, `__metadata:key[]` and `__config:__expectedN:threshold`. A test generator, a
  script or a remote tests URL is not run or fetched: the report names it, and importing
  promptfoo's output file gets its tests.
- **Cases.** `inputs` are the vars. The id is stable over the vars and assertions, so the same test
  read from the config and from the results is one case. `meta["promptfoo"]` keeps the test as
  written.
- **Results.** Each result is a trace: the vars as input, one span for the provider call (the
  rendered prompt, the output, tokens, cost, latency), and promptfoo's verdict as the outcome
  (`success`, `score`, the grader's reason, `namedScores` as feedback, each assertion's result in
  `outcome.assertions`). An errored result (`failureReason` 2) is a crashed run. All runs of one
  test share `meta.group`, so repeats and prompts are one unit for the gate.

The assertions fiden's expectation scorer can check become the case's `expected`:

| promptfoo | fiden `expected` |
| --- | --- |
| `equals` | `answer` (exact) |
| `icontains`, `icontains-all` | `facts` (fiden also ignores runs of whitespace) |
| `contains`, `contains-all` | `facts` (looser: fiden ignores case; the report says so) |
| `trajectory:tool-used` (a name, or a list of names) | `tool_calls: [{"name"}]` |
| `trajectory:tool-args-match` (mode `partial`, the default) | `tool_calls: [{"name", "args"}]` |
| `trajectory:tool-sequence` (mode `in_order`) | `tool_calls` in order, `tool_calls_ordered: true` |
| `not-trajectory:tool-used` | `forbidden_tools` |

Everything else stays in `meta["promptfoo"]` and is listed in the report as `not mapped`. That
includes model-graded assertions (`llm-rubric`, `factuality`, ...), `javascript`, `python`,
`regex`, `similar`, `cost`, `latency`, `not-` forms other than the one above, assertion sets, any
assertion with a `transform` or `config`, tool patterns with wildcards or counts, and `exact`
argument matching. A test's `threshold` (pass on a partial score) is kept but not applied: fiden's
expectation scorer passes a case only when every check passes.

**Export.** `fiden export CASES OUT --format promptfoo` writes a list of promptfoo tests: YAML for
`.yaml` / `.yml` (`fiden[yaml]`), otherwise JSON.

- A case imported from promptfoo whose vars and expected outcome haven't changed is written exactly
  as it was read. That includes its `defaultTest` assertions, so leave `defaultTest` out of the
  config that uses the file.
- Any other case gets the inverse of the table above. `answer` with `match: normalized` or
  `number` becomes a `javascript` assertion that checks what fiden checks. A changed promptfoo case
  also gets back the assertions fiden couldn't check.
- `state` has no promptfoo assertion, so it is left out and the command says so.
- Trajectory assertions need promptfoo's tracing turned on in the config that runs them.
