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

The heartbeat is also the worker's lease check. The fiden worker sends one right before it ships a
change (opens a pull request or makes a branch: the server cannot take that back) and ships only on
`200`. A `409` or `404` from a heartbeat, events or finish means the lease is gone: the worker stops
the tick at its next step, ships nothing, sends nothing more, and drops the result.

### `POST /api/v1/worker/jobs/{id}/events`

Events as they happen, batched: `{"events": [Event, ...]}` → `{"ok": true}`.

### `POST /api/v1/worker/jobs/{id}/finish`

```json
{"ok": true, "report": Report, "error": null}
```

or `{"ok": false, "report": Report | null, "error": "RuntimeError: ..."}`. → `{"ok": true}`.

A finish answered `5xx` (or lost to the network) is sent again, the same body, with backoff (1 s,
doubling, at most 30 s), heartbeats continuing meanwhile, until it is accepted, a `409`/`404` says the
job is gone, or the lease would end first. The server counts the same body once. The traces a job
read count as read on the worker only once its finish is accepted: a report the server never got is
made again, from the same traffic, by the next job.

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
  "duration_s": 71.2,

  "period": {"start": 1798262400.0, "end": 1798348799.9},
  "outcomes": {"total": 412, "cancelled": 9, "errored": 2},
  "latency": {"n": 401, "p50_s": 25.4, "p90_s": 79.2, "p99_s": 184.9, "buckets": [[51, 3], [52, 7], ...]},
  "usage": {"runs": 412, "input_tokens": 9210334, "output_tokens": 161220, "tokens_p50": 13311,
            "tokens_p90": 52003, "cost_runs": 0, "usd": null},
  "sample": {"random": {"total": 80, "passed": 26, "failed": 54}, "targeted": 31, "unknown": 0},
  "judge": {"model": "gpt-6-luna", "family": "openai", "agent_model": "gpt-6-luna", "agent_family": "openai",
            "same_family": true,
            "audit": {"judged": 111, "evidence_short": 74, "output_short": 4, "calls_dropped": 25,
                      "evidence_shown_mean": 0.55, "failed": 85, "failed_blind": 1, "failed_missing": 61,
                      "failed_missing_short": 55, "threshold": 0.9, "view": "views.py:v5"},
            "calibration": {"labels": 100, "agreement": 0.81, "agreement_ci": [0.72, 0.87], "kappa": 0.58,
                            "false_pass": 0.12, "false_pass_ci": [0.06, 0.22], "false_fail": 0.31,
                            "false_fail_ci": [0.19, 0.46],
                            "corrected": {"pass_rate": 0.41, "ci": [0.33, 0.49], "judge_says": 0.33, "judged": 2755}}},
  "labeling": {"source": "random", "queue": 100, "labeled": 0, "target": 100, "strata": null,
               "review_url": "http://127.0.0.1:8790/#labels"},
  "graph": {"version": 1, "fingerprint": "cd2c4e7f4125f6d8", "runs": 412, "scored": 380, "passed": 301,
            "pass_rate": 0.79, "data_truncated": 0, "attached": {"project": "support-agent", "clusters": 3},
            "nodes": [{"id": "qa", "name": "qa", "kind": "agent", "owner": null, "declared": true,
                       "runs": 412, "calls": 412, "calls_per_run": 1.0, "errors": 0, "error_rate": 0.0,
                       "scored": 380, "passed": 301, "pass_rate": 0.792, "entry": 0,
                       "latency_p50_s": 12.6, "latency_p90_s": 42.6, "tokens": 4055316, "tokens_per_run": 9843.0,
                       "cost_usd": null, "replay": {"hits": 0, "misses": 0, "fidelity": null},
                       "blame": {"rate": 0.59, "ci": [0.39, 0.77], "fixed": 22, "tried": 37},
                       "params": ["qa_goal", "qa_expected_output"], "fixable": true,
                       "clusters": [{"key": "...", "label": "...", "size": 9, "runs": 9, "about": "blame"}],
                       "changes": [{"at": 1798445500.1, "params": ["qa_expected_output"], "delta": 0.709,
                                    "ci": [0.581, 0.824], "source": "optimize", "scope": "component"}],
                       "order": 11.8}],
            "edges": [{"src": "crew:crew", "dst": "qa", "kind": "call", "count": 412, "runs": 412},
                      {"src": "support", "dst": "qa", "kind": "data", "count": 412, "runs": 412}]}
}
```

`window` counts the last `window` traces (a rolling view); `recent` counts only the traces this run
read. Plot `recent` over time: after a fix, the window still holds the traffic from before it.

Only the fields listed here are sent; anything else the loop records stays on the worker.

`status` is `new`, `growing`, `steady` or `fading`. `optimize` and `change` are `null` when there
was none. Text fields from traces (labels, descriptions) pass through the worker's privacy redaction
first. A type may also carry `recent` and `recent_rate` (its count and rate in this run's traffic) and,
only if the project opts in, `examples` (see [What is sent](#what-is-sent)).

The fields after `duration_s` describe this run's new traces (the same traffic as `recent`); each is
`null` when the traces do not carry what it needs, never a guess:

| field | what it holds |
|---|---|
| `period` | the earliest start and latest end among the traces (seconds since the epoch): when the traffic happened, as opposed to when the job ran. Plot over this. `null` when nothing new was read. |
| `outcomes` | runs read, cancelled (the user stopped the run: `meta.cancelled`, or an error or failure label saying cancelled) and errored (crashed). |
| `latency` | percentiles (nearest rank) of answered runs' durations, `end - start`, cancelled and errored runs left out; `n` is how many. `buckets` is a histogram on fixed edges, `[k, count]` pairs with bucket `k` holding durations in [0.1·2^((k-1)/4), 0.1·2^(k/4)) seconds (bucket 0: under 0.1 s), so a server can add runs together and take percentiles over any period. |
| `usage` | token totals over the `runs` whose traces carry tokens (`meta.input_tokens` / `output_tokens`, or the spans' `usage`), per-run token percentiles, and cost: `usd` summed over the `cost_runs` whose traces carry `meta.cost_usd` (or spans' `cost_usd`); `usd` is `null` when none do. This is the agent's cost, apart from `cost` (fiden's own model spend). |
| `sample` | judged runs by how they were picked for judging: `random` (with its pass/fail counts), `targeted` (picked because a check failed or a user complained: these inflate failure rates) and `unknown`. From `outcome.labels.sample_reason` (or `sampled`, or the same keys in `meta`); runs the loop scored itself count as random. `null` when no trace says, so no rate claims to be from a random sample. |
| `judge` | `model` (from `[judge] model` in fiden.toml; `null` when not configured), `agent_model` (`[judge] agent_model`, else the model most traces record), their vendor families and `same_family` (`null` when either is unknown); `audit`, the `fiden judge audit` summary over this run's judged traces, from `[judge] view` (or the project's `llm_judge`), else `null`; `calibration`, agreement with people's random-sample labels (with 95% intervals) and the pass rate corrected for the judge's errors, else `null`. |
| `graph` | the system graph of this run's new traces (`fiden graph`): components with their traffic, pass rate of the runs through them, errors, latency percentiles, tokens, replay fidelity, the failure types of the failing runs through each, the parameters that tune it and its accepted changes (from the worker's run history), and blame from the latest `fiden blame` (`.fiden/blame.json`, its time in `attached.blame.at`); call and data edges with how often they were used. Names, counts and rates only: no input or output. At most 60 nodes. `null` when nothing new was read. |
| `labeling` | outputs waiting for a person: the unlabeled items of a triaged label plan (`<workdir>/label_plan.json`, `source: "plan"`, with counts per stratum) if there is one, else the random sample still short of 100 labels (`source: "random"`). `review_url` links to the worker's local review UI, where labels are given; the outputs never leave the worker. |

## What is sent

Counts, rates, latency percentiles and histogram, token and cost totals, failure-type labels and
descriptions (written by your model from your traces, after redaction), the judge's model name and
audit and agreement figures, the label queue's size and the local review UI's address, the system
graph (component names, counts, rates, edges), gate statistics, the changed config values, the pull-request link, and cost. Never raw traces, inputs,
outputs, test cases or keys.

**Examples (opt-in, off by default).** With `[worker] examples = true` in fiden.toml, each failure
type also carries up to 2 short examples (a trace summary: question, answer, verdict), passed through
the privacy redaction and cut to 500 characters. Leave it off unless your data policy allows it.

A project that only monitors traces (no agent to run or optimize) needs no `project` in fiden.toml:
`name = "support-agent"` is what the worker announces.

## Params

Per-job overrides of `[loop]` settings: `window`, `min_cases`, `growth`, `judge_sample`,
`draft_per_tick`, `min_confirmed`, `rounds`, `max_runs`, `max_llm_calls`, `max_llm_usd`.

They are requests, not orders: the worker spends its own machine's model keys, so its fiden.toml
settings are bounds a job can only tighten. `window`, `judge_sample`, `draft_per_tick`, `rounds`,
`max_runs`, `max_llm_calls` and `max_llm_usd` take the smaller of the job's and the local value;
`min_cases`, `growth` and `min_confirmed` the larger. A value that is not a finite, non-negative
number fails the job. `fiden worker` refuses to start without a local budget: `[budget] llm_calls`
or `llm_usd`, and (with a project to optimize) `agent_runs` or `[loop] max_runs`.
