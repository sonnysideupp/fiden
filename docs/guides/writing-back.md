# Writing results back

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
  lines the two up case by case. Each item carries `fiden.score` and `fiden.verdict`; the verdict and
  the statistic it was decided on are in each experiment's metadata (paired-v2: `design`,
  `permutation_p` and the one-sided bounds `bound_low` / `bound_high`; the bootstrap CI and the
  sign-test p are kept beside them, and are what a paired-v1 gate decided on).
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
  - `fiden.error_class`: where the run's error came from (`tool/raised`, `infra/rate_limit`, ...;
    [Where errors come from](../concepts/errors.md)).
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
experiment that is already there is completed, not created again, and a version certified by the
same run is not added twice. In every tool the certified prompt only moves forward: pushing an older accepted run after a
newer one leaves the newer run's prompt certified. A write the server numbers itself (a prompt version, a commit, an upload) is never
retried after a server error, so it cannot land twice. Requests are paced (`--rate`) and a 429
waits for its `Retry-After`. A failed push never changes `fiden gate`'s exit code: the verdict
stands. Missing credentials stop the gate before it runs anything.

By default fiden writes ids, numbers and its own reasons (the verdict line, error classes, audit
flags), never a test run's input, output, scorer detail or error text, each of which can quote the
run (`--include-content` sends them, capped). A case id the `[privacy]` filter catches something in
is sent as `case-<hash>`. Every text it sends goes through the `[privacy]` filter first. Each importer skips what fiden wrote: `fiden.*` scores, feedback and annotations, Braintrust's
`fiden_*` scores, Langfuse's `fiden` environment, and experiments named `fiden-gate-*` or carrying
`fiden_run`, so fiden never reads its own output back as feedback or traffic.

## What is confirmed, and what needs a real account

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
