# Raindrop

fiden reads Raindrop's events and traces, and writes its verdicts back as signals on those events,
over Raindrop's public, documented APIs only. Nothing here needs a Raindrop SDK.

## Reading: `fiden import raindrop`

```bash
export RAINDROP_QUERY_API_KEY=...          # an Organization API key with Query API access (beta)
fiden import raindrop --since 7d --feedback thumbs_down --save-raw raindrop.json
fiden import raindrop --project support-prod --session convo-42   # one project, one conversation
fiden import raindrop.json                 # the saved bundle again, offline
```

- **Keys.** The Query API takes an Organization API key, not the write key. fiden reads it only from
  `RAINDROP_QUERY_API_KEY` and never prints or logs it. `RAINDROP_QUERY_URL` overrides the server
  (default `https://query.raindrop.ai`).
- **Project.** `--project` (else `RAINDROP_PROJECT_ID`) is sent as `X-Raindrop-Project-Id`; without
  one Raindrop reads the org's Production project.
- **What is read.** `GET /v1/events` since `--since` (and before `--until`; `--user`, `--session`
  for one conversation, `--trace` for one event, `--max-events`), each event's spans
  (`GET /v1/traces?event_id=`) and the signal definitions (`GET /v1/signals`) for their sentiment.
- **Pacing.** Raindrop allows a key 400 requests a minute; fiden asks for at most 300 (`--rate`),
  and waits as long as a 429's `Retry-After` says.

Files work too: a saved bundle, Query API pages or rows, and Raindrop's exports (Enterprise) as JSON
Lines or Parquet (`pip install pyarrow`): an event file, with its span file given as
`--observations` or mixed into the same file. Raindrop's trace downloads are ATIF; `fiden import`
reads them (see [ATIF](atif.md)) and marks them as Raindrop's, so `fiden push raindrop` writes back
to their events.

## How an event maps

| Raindrop | fiden |
|---|---|
| an event (`id`, or `event_id` in exports) | a trace, with the event id as its id |
| `event_name` | the trace's name |
| `user_input` / `assistant_output` (`ai_input` / `ai_output`) | the trace's input and output |
| `convo_id` | the session: one statistical unit for splits and intervals |
| `user_id` | the user, hashed on import (`[privacy] user_ids`) |
| `feature_flags` | flags |
| `raindrop.app.commit_sha`, `.branch`, `.commit_dirty`, `environment`, `vercel.deployment_id` properties | commit, branch, dirty, environment, deploy |
| other properties, `topics`, attachments, signal ids, the OTel trace id | `meta.raindrop` |
| a span: `LLM_GENERATION` / `_STREAM`, `TOOL_CALL`, `INTERNAL` | an `llm`, `tool` or `component` span; `ERROR` an error; tokens, model and provider; `ai.prompt.tools` the tools the call was given |
| no spans | one model call, with `tool_calls` and `error_spans` under it |
| signals | feedback: a NEGATIVE signal 0, a POSITIVE one 1, any other its score (else 1); `--feedback NAME` fails the events whose NAME is below `--threshold` |

Not read: user traits (personal data fiden has no use for), and fiden's own signals (`fiden_*`),
which are never read back as feedback.

## Writing back: `fiden push raindrop`

```bash
export RAINDROP_WRITE_KEY=...              # the project's write key
fiden push raindrop --scores traces.jsonl --dry-run    # what would be sent; reads no key
fiden push raindrop --scores traces.jsonl --labels labels.jsonl
```

fiden's results on imported traces go to `POST https://api.raindrop.ai/v1/signals/track`
(`RAINDROP_API_URL` overrides the server), in batches of 100:

| fiden result | Raindrop signal |
|---|---|
| `fiden.verdict` pass / fail | `fiden_pass` (POSITIVE) / `fiden_fail` (NEGATIVE) |
| `fiden.failure_type`, `fiden.error_class`, `fiden.blame`, `fiden.audit_flag` | `fiden_failure_type`, ... (OTHER, a label signal), the value in `properties.value` |
| `fiden.judge_disagrees` | `fiden_judge_disagrees` (OTHER), only when true |

Every signal carries `properties.fiden_id` (the result's stable id) and `properties.comment`
(fiden's short reason, through the `[privacy]` filter). A signal name's sentiment is fixed the first
time Raindrop sees it, so pass and fail are two names.

## What does not map

- **Idempotency.** Raindrop documents no idempotency key for signals: pushing the same traces twice
  records each signal twice (dedupe on `fiden_id`). A batch that failed part-way is not sent again,
  since it may have been applied.
- **Experiments and prompt versions.** Raindrop has no public API to write them; `fiden push raindrop
  --run DIR` says so and sends nothing. Gate results stay in fiden (and in sinks that take them).
- **Span rows alone.** Query API span rows do not name their event; read them through `fiden import
  raindrop`, which keeps each event's spans with it.
- **Cost.** Raindrop's events and downloads carry tokens but no cost.
