# fiden worker protocol (v1)

`fiden worker` runs inside your infrastructure, next to your agent. It asks a control plane (fiden
cloud, or anything that speaks this protocol) for jobs, runs them with the same engine as
`fiden loop`, and reports back. Your code, traces and model keys stay with the worker: what leaves
is listed under [What is sent](#what-is-sent).

All requests are JSON over HTTPS with `Authorization: Bearer <worker token>` (tokens start with
`fdw_`; the server stores only a SHA-256 of each). Every path below is relative to the server URL.
Errors are `{"error": "..."}` with a 4xx/5xx status; 401 means the token is unknown or revoked.

## Calls

### `POST /api/v1/worker/hello`

Sent at start-up and again after any 401/5xx recovery.

```json
{"name": "prod-worker-1", "fiden_version": "0.1.0", "protocol": 1,
 "projects": [{"name": "support-agent", "spec": "app/fiden_project.py:project"}]}
```

Response: `{"worker_id": "wkr_...", "poll_s": 25}`. The server records the projects this worker
can run (a job names a project; only a worker that announced it may claim the job).

### `POST /api/v1/worker/jobs/claim`

Long poll: the server holds the request up to `wait_s` seconds for a job.

```json
{"worker_id": "wkr_...", "wait_s": 25}
```

- `200 {"job": {"id": "job_...", "kind": "tick", "project": "support-agent", "params": {}, "lease_s": 600, "ack_s": 30}}`
- `204` (no body): nothing to do; claim again.

`kind` is `tick` (one loop iteration) or `optimize` (search now even below the usual threshold).
`params` may override [loop settings](#params) for this job only.

A claim holds the job for `ack_s` only. The worker confirms it got the job with a heartbeat right
away, which extends the lease to `lease_s`. A claim whose reply reached no one (the worker restarted
or crashed during the long poll; servers often cannot tell the caller is gone) is back in the queue
after `ack_s`, not `lease_s`. Without a heartbeat before the lease ends, the server puts the job back
in the queue (at most 3 attempts, then it is failed).

### `POST /api/v1/worker/jobs/{id}/heartbeat`

`{}` → `{"lease_s": 600}`. Sent once right after the claim (the acknowledgment), then every 60 s
while the job runs. `409` means the job is no longer this
worker's (it expired and was re-queued, or was cancelled): stop it.

### `POST /api/v1/worker/jobs/{id}/events`

Events as they happen, batched: `{"events": [Event, ...]}` → `{"ok": true}`.

### `POST /api/v1/worker/jobs/{id}/finish`

```json
{"ok": true, "report": Report, "error": null}
```

or `{"ok": false, "report": Report | null, "error": "RuntimeError: ..."}`. → `{"ok": true}`.

## Event

```json
{"at": 1798351626.5, "kind": "new_failure_type", "message": "New failure type: refunds sent to the wrong card (7 runs, 4% of traffic)",
 "data": {"key": "...", "label": "...", "count": 7, "rate": 0.04}}
```

`message` is one human-readable line; `data` is for machines. Kinds:

| kind | when |
|---|---|
| `new_failure_type` | a failure signature reached `min_cases` in the window for the first time |
| `growing_failure_type` | its rate grew by `growth`x since it was last reported |
| `drafted_tests` | expected outcomes were drafted for its failures and wait for review |
| `needs_review` | drafts are waiting; optimizing waits for confirmed tests |
| `needs_llm` | a step needs a model and none is configured |
| `optimize_started` | a search started |
| `change_accepted` / `change_rejected` | the gate's verdict on the best candidate |
| `change_shipped` | a pull request was opened (or a local branch made) |
| `change_merged` / `change_closed` | the shipped change was merged / closed unmerged |
| `budget_stopped` | a budget ran out; the rest waits for the next job |
| `error` | a step failed; the others still ran |

## Report

```json
{
  "project": "support-agent",
  "traces_new": 412, "scored": 80,
  "window": {"total": 500, "passed": 441, "failed": 47, "unscored": 12},
  "recent": {"total": 412, "passed": 380, "failed": 20, "unscored": 12},
  "types": [{"key": "...", "label": "refunds sent to the wrong card", "description": "...",
             "count": 7, "rate": 0.014, "status": "new"}],
  "tests": {"draft": 12, "confirmed": 30, "drafted_now": 7},
  "optimize": {"verdict": "ACCEPTED", "base": 0.62, "candidate": 0.81, "delta": 0.19,
               "ci": [0.08, 0.30], "change": {"instructions": "..."}},
  "change": {"kind": "pull_request", "url": "https://github.com/acme/agent/pull/12", "state": "open"},
  "cost": {"llm_calls": 31, "usd": 0.42, "agent_runs": 380},
  "duration_s": 71.2
}
```

`window` counts the last `window` traces (a rolling view); `recent` counts only the traces this run
read. Plot `recent` over time: after a fix, the window still holds the traffic from before it.

`status` is `new`, `growing`, `steady` or `fading`. `optimize` and `change` are `null` when there
was none. Text fields from traces (labels, descriptions) pass through the worker's privacy redaction
first.

## What is sent

Counts, rates, failure-type labels and descriptions (written by your model from your traces, after
redaction), gate statistics, the changed config values, the pull-request link, and cost. Never raw
traces, inputs, outputs, test cases or keys.

## Params

Per-job overrides of `[loop]` settings: `window`, `min_cases`, `growth`, `judge_sample`,
`draft_per_tick`, `min_confirmed`, `rounds`, `max_runs`, `max_llm_calls`, `max_llm_usd`.
