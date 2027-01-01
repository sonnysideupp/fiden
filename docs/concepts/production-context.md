# Production context

A production trace says who the run was for, which conversation it belongs to, which build served
it and which feature flags were on. With that, a failure is not just "12% of runs": it is "31 users,
starting with deploy `dpl_8f2c1a`". fiden keeps this context on every trace in one place, reads it
the same way from every source, and hands it to drift, clustering, monitoring and `fiden ui`.

## The fields

| Field | What it is | OpenTelemetry attribute | Raindrop |
|---|---|---|---|
| `user` | the end user, as stored (hashed by default) | `user.id` (`enduser.id`, deprecated); `fiden.user_id` says `hashed` or `raw` | `user_id` |
| `session` | the conversation | `session.id`, `gen_ai.conversation.id` | `convo_id` |
| `environment` | `production`, `staging`, ... | `deployment.environment.name` | `environment` property |
| `deploy` | the deployment's id | `deployment.id` | `vercel.deployment_id` |
| `commit`, `branch`, `dirty` | the application's git state | `vcs.ref.head.revision`, `vcs.ref.head.name`, `fiden.commit_dirty` | `raindrop.app.commit_sha`, `.branch`, `.commit_dirty` |
| `service`, `version` | the service and its release | `service.name`, `service.version` | |
| `flags` | feature flags, `{name: value}` as text | `fiden.flags` (a JSON object); `feature_flag.key` + `feature_flag.result.variant` (and the `feature_flag.evaluation` event) | `feature_flags` |

fiden's own exports write the names in the OpenTelemetry column, the first one where there are
several: `fiden otlp` / `fiden export --format otlp` from Python, and the
[TypeScript SDK](https://github.com/sonnysideupp/fiden/blob/main/sdks/typescript/README.md#field-names),
which uses the same names (its README lists every attribute it sends). A run's tags, properties and
case id travel with it as `tag.tags`, `fiden.properties` and `fiden.case_id`.

They live in `trace.meta["production"]`, with unknown fields left out. Traces stored before this
existed, and importers' own keys (`meta["user"]`, `meta["environment"]`, `meta["release"]`), are read
the same way: `fiden.tracing.production.production(trace)` is the one answer every consumer uses.
The *release* a run ran on is its deploy id, else its commit (12 characters), else its version.

Per model call, on the `llm` span rather than the trace:

- `attrs["tools"]`: the tools the model was given, normalized from any common declaration shape
  (OpenAI, Anthropic, MCP, OTel `gen_ai.tool.definitions`, Raindrop's `ai.prompt.tools`, ATIF), and
  written as `fiden.tools` (with `fiden.tools_source`). No
  key means unknown; `[]` means the model was given none. `attrs["tools_source"]` marks a catalog,
  which may list more than the call was given.
- token usage in `span.usage` (`input_tokens`, `output_tokens`, `cache_read_input_tokens`,
  `cache_write_input_tokens`, `reasoning_tokens`) and cost in `attrs["cost_usd"]`, with
  `attrs["cost_source"]` (`reported` or `estimated`), written as the `gen_ai.usage.*` attributes,
  `llm.cost.total` and `fiden.cost_source`. Summed, input tokens count cached tokens too,
  as OTel and ATIF define them.

## Capturing it

From fiden's Python SDK:

```python
import fiden as fd

fd.configure("traces.jsonl", environment="production")  # release="auto": commit, branch, deploy id


@fd.agent
def answer(question, user_id, conversation_id):
    fd.set_context(user=user_id, session=conversation_id, flags={"new_ranker": "on"})
    ...


with fd.trace("turn", user=user_id, session=conversation_id, flags=["beta"]):  # or per block
    ...


@fd.llm
def call_model(messages, tools):
    fd.set_tools(tools)  # the tools this call was given
    ...
```

From the [TypeScript SDK](https://github.com/sonnysideupp/fiden/blob/main/sdks/typescript/README.md),
with the same fields and the same hashing:

```ts
import * as fd from "fiden";

fd.init({ environment: "production" }); // release: "auto": commit, branch, deploy id

await fd.trace("turn", { user: userId, session: conversationId, flags: { new_ranker: "on" } }, async () => {
  fd.setFeatureFlag("beta"); // or fd.setContext({ ... }), from anywhere inside the run
  // ...
});

const callModel = fd.llm(async function callModel(messages: Message[], tools: Tool[]) {
  fd.setTools(tools); // the tools this call was given
  // ...
});
```

`release="auto"` (in both SDKs) reads the build from the environment (`FIDEN_COMMIT_SHA`, `FIDEN_DEPLOY_ID`,
`FIDEN_ENVIRONMENT`, and what GitHub Actions, GitLab, Vercel, Render, Heroku, Fly, Railway,
CircleCI and Buildkite set), else the commit and branch from the git checkout (read from `.git`
directly, no subprocess). fiden's own test runs never get production context.

From OpenTelemetry: `fiden import` and `fiden collect` read the attributes in the table, on any span
of the trace or its resource; `fiden otlp` / `fiden export --format otlp` write them back on the root
span, so the context survives a round trip. From other platforms: Langfuse's `userId`, `environment`
and `release`, Raindrop's events (see [Raindrop](../integrations/raindrop.md)) and ATIF's
`principal` and `environments[].vcs` (see [ATIF](../integrations/atif.md)).

## User ids are hashed

A user id is personal data. fiden stores it as `u_` and 16 hex characters of HMAC-SHA256 over the
id, before the trace is written: by the SDK, and by `fiden import` / `fiden collect` for imported
traces. The same id always gives the same key, so distinct users can be counted and followed across
traces, and the raw id is in no file and no report.

```toml
[privacy]
user_ids = "hash"   # the default; "keep" stores raw ids, "drop" stores none
```

The hash key is `FIDEN_USER_ID_SALT` when it is set. Set it, to a secret per deployment: with the
built-in key, someone who can guess an id can hash it and find that user's traces. Changing the salt
changes every key, so users before and after cannot be matched.

## What uses it

- **Drift** (`fiden monitor`): each comparison counts the distinct users the recent window's
  failures reached (`users`, "4 users affected" in its line; unknown, not zero, when no run said who)
  and the releases they ran on (`releases`, most first).
- **Failure types** (`fiden clusters`, `fiden ui`): how many users and conversations a failure type
  reached, on which releases, and when it was first and last seen.
- **Run stats** (`fiden monitor`'s per-run report): distinct users and sessions, users whose runs
  failed, traffic by release, environment and flag.
- **`fiden ui`**: a run's user, conversation and release in its header; searchable in the run list.

## Design note: the Issues inbox

Built: `fiden issues`, the Issues view in `fiden ui` and MCP's `list_issues` ([Issues](issues.md)
has what each number means and its measured error rate). Where the built version differs from the
note below: severity is worked out from the lower end of the rate's exact interval, users affected
and the trend from the monitor's drift test; "caused by deploy" is a two-part test, an
anytime-valid early look and a frozen Fisher exact test, with alpha split over each week's deploys;
a fix is confirmed when the drift test sees the rate back, or when a full window of traffic shows
none of its failures. The original note:

An *issue* is a failure type (a cluster)
followed over time, shown in one inbox ordered by what to fix first.

- **Users affected**: distinct users, as stored, among the issue's failing runs; the headline number,
  because a failure that hits one power user 200 times is a different problem from one that hits 200
  users once. Runs without a user count as unknown, never as zero users.
- **Severity**: the users affected, weighted by how bad the failure is (a crash or a wrong answer
  above a slow one) and by the share of that user's runs it spoils; ties broken by sessions affected,
  since a conversation that fails once is often abandoned.
- **Trend**: the issue's rate per scored run in fixed windows (hourly, daily), with the same
  confidence sequences drift uses, so "rising" is a claim that holds at every look, not a wiggle;
  new, rising, steady, falling, resolved.
- **Caused by deploy**: the release whose arrival the issue's rate changes at. For each release, the
  issue's rate on that release's runs against the runs of the release before it, over the same
  window (releases overlap during a rollout, so it compares runs by the build that served them, not
  by time); the first release where the rate rises beyond its interval is named, with the runs on
  each side. Reading the release from the deploy id first and the commit second means a redeploy of
  the same commit is not blamed twice; a dirty commit is marked, since it is not the commit's code.
- Each issue links to its runs (`fiden ui`), to `fiden blame` for the component, and to its gate once
  a fix is proposed; resolved means the fix's release shows the rate back at the reference, not that
  someone closed it.
