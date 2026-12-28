# fiden worker protocol (v1)

`fiden worker` runs inside your infrastructure, next to your agent. It asks a control plane (fiden
cloud, or anything that speaks this protocol) for jobs, runs them with the same engine as
`fiden loop` and `fiden monitor`, and reports back. Your code, traces and model keys stay with the worker: what leaves
is listed under [What is sent](#what-is-sent).

All requests are JSON over HTTPS with `Authorization: Bearer <worker token>` (tokens start with
`fdw_`; the server stores only a SHA-256 of each). Every path below is relative to the server URL.
Errors are `{"error": "..."}` with a 4xx/5xx status; 401 means the token is unknown or revoked.

## Calls

### `POST /api/v1/worker/hello`

Sent at start-up and again after any 401/5xx recovery.

```json
{"name": "prod-worker-1", "fiden_version": "0.1.0", "protocol": 1,
 "projects": [{"name": "support-agent", "spec": "app/fiden_project.py:project"}],
 "kinds": ["tick", "optimize", "monitor", "improve"]}
```

Response: `{"worker_id": "wkr_...", "poll_s": 25}`. The server records the projects this worker
can run (a job names a project; only a worker that announced it may claim the job) and the job
kinds it runs. A hello without `kinds` (an older worker) runs `tick` and `optimize` only; a server
must not hand a worker a kind it did not announce.

### `POST /api/v1/worker/jobs/claim`

Long poll: the server holds the request up to `wait_s` seconds for a job.

```json
{"worker_id": "wkr_...", "wait_s": 25}
```

- `200 {"job": {"id": "job_...", "kind": "tick", "project": "support-agent", "params": {}, "lease_s": 600, "ack_s": 30}}`
- `204` (no body): nothing to do; claim again.

`kind` is one of:

| kind | what the worker runs | report |
|---|---|---|
| `tick` | one loop iteration (`fiden loop --once`) | [Report](#report) |
| `optimize` | the same, searching now even below the usual threshold | [Report](#report) |
| `monitor` | one online-scoring run (`fiden monitor --once`): judge a sample of new traces, test for drift, keep the annotation queue | [Monitor report](#monitor-report) |
| `improve` | the suggested improvement for a confirmed drift (`fiden monitor --improve`); `params.metric` names the drift metric, `params.min_new_cases` and `params.new_cases` size its held-out cases | [Improve report](#improve-report) |

`params` may override [settings](#params) for this job only.

A claim holds the job for `ack_s` only. The worker confirms it got the job with a heartbeat right
away, which extends the lease to `lease_s`. A claim whose reply reached no one (the worker restarted
or crashed during the long poll; servers often cannot tell the caller is gone) is back in the queue
after `ack_s`, not `lease_s`. Without a heartbeat before the lease ends, the server puts the job back
in the queue (at most 3 attempts, then it is failed).

### `POST /api/v1/worker/labels`

Labels people gave in the server's annotation queue, on their way to the worker's label store (where
they feed `fiden judge calibrate` and the loop's corrected pass rate like labels given in `fiden
review`). The worker fetches them at the start of every job:

```json
{"worker_id": "wkr_...", "project": "support-agent"}
```

→ `{"labels": [{"id": "lab_...", "key": "3f9c0a...", "passed": false, "by": "ana@acme.com", "at": 1798351626.5, "note": "wrong card"}]}`

`key` is the queued item's key from the monitor report (a hash of the output; the trace id never
leaves). Then it acknowledges them, so they are not sent again:

```json
{"worker_id": "wkr_...", "project": "support-agent", "ack": ["lab_..."], "dropped": ["lab_..."]}
```

`ack` are the labels stored. `dropped` are labels that can never be stored: one without a pass/fail
verdict, or one whose output the worker no longer has. A label whose key matches nothing the worker
knows (its current queue, or the queues it replaced: a queue rebuilt while people labeled it still
takes their labels) is in neither list: it stays on the server and comes again with the next job. A
server without this endpoint answers 404, and the worker stops asking.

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

A finish answered `5xx` (or lost to the network, or answered with a body that is cut short or is not
a JSON object) is sent again, the same body, with backoff (1 s, doubling, at most 30 s), heartbeats
continuing meanwhile, until it is accepted, a `409`/`404` says the job is gone, 8 attempts fail, or
the lease would end first; then the job is not counted as done. Every reply on every call must be
empty or a JSON object: anything else is treated like a network error (retried later), never a crash. The server counts the same body once. The traces a job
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
| `epoch_started` | (`monitor`) a drift epoch started: its reference window is frozen |
| `epoch_extended` | (`monitor`) an epoch goes on past `epoch_days` while a metric is on watch (at most 4 epochs long) |
| `epoch_reset` | (`monitor`) the saved epoch started in the future (a trace with a wrong time, before times were checked): drift monitoring starts again |
| `drift_alarm` | (`monitor`) a metric drifted past chance: `data` is the [comparison](#monitor-report) |
| `drift_resolved` | (`monitor`) an open alarm's metric is shown back: its confidence sequence rules out half the change that raised it |
| `drift_accepted` | (`monitor`) `--rebaseline` accepted the open alarms' new level as the reference |
| `new_failure_cluster` | (`monitor`) a failure type in production has no similar test case (or is new since the reference) |
| `budget_exhausted` | (`monitor`) today's sample is more than the daily judge budget: each run now scores a uniform part of its new traffic |
| `timestamps_quarantined` | (`monitor`) new traces whose time cannot be right (before 2000, or later than the worker's clock allows) were set aside, unscored |
| `improvement_started` | (`improve`) the suggested improvement started for a drift |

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

## Monitor report

```json
{
  "kind": "monitor", "project": "support-agent", "traces_new": 812,
  "scoring": {"rate": 0.1, "rate_note": null, "seen": 812, "sampled_today": 80, "scored": 80, "reused": 3,
              "duplicates": 0, "cancelled": 2, "not_sampled": 730, "unscorable": 0, "over_budget": 0,
              "unstamped": 0, "quarantined": 0,
              "budget": {"daily": 500, "used_today": 212, "skipped_today": 0, "exhausted_at": null, "allowance": 260.4}},
  "sessions": {"judged": 4, "pending": 11, "waiting_for_budget": 0},
  "epoch": {"number": 3, "start": 1798000000.0, "reason": "rolled", "alpha": 0.05,
            "reference": {"from": 1797395200.0, "to": 1798000000.0, "runs": 640},
            "min_samples": 50, "min_effect": 0.02, "carried_alarms": []},
  "drift": [{"key": "pass_rate", "kind": "pass_rate", "label": "Pass rate", "bad": "down", "alpha": 0.02,
             "status": "alarm", "reference": {"x": 560, "n": 640, "rate": 0.875, "ci": [0.846, 0.9]},
             "recent": {"x": 210, "n": 300, "rate": 0.7, "cs": [0.61, 0.78]},
             "delta": -0.175, "delta_ci": [-0.29, -0.066], "ci_level": 0.97,
             "traffic_rate": {"reference": 0.871, "recent": 0.694}}],
  "alarms": [Comparison], "open_alarms": [Comparison], "resolved": [Comparison], "drift_note": null,
  "clusters": [{"key": "type:wrong-card", "label": "refund to the wrong card", "count": 14, "rate": 0.05,
                "in_reference": 0, "covered": {"test": false, "similarity": 0.21, "drafted": 0},
                "flags": ["new in production", "not in the test set"], "suggestion": "..."}],
  "queue": {"kind": "queue", "queue": 24, "labeled": 6, "target": 30, "strata": {"new_cluster": 9, "uncertain": 8, "other": 7},
            "random_waiting": 5, "rebuilt": false, "annotation": false,
            "items": [{"key": "3f9c0a...", "stratum": "new_cluster", "random": false, "unit": "trace",
                       "reasons": ["refund to the wrong card: not in the test set"]}]},
  "period": {"start": 1798000000.0, "end": 1798086400.0}, "duration_s": 4.1, "cost": {"judge_calls": 80}
}
```

`scoring`: traces are sampled by a hash of the trace id at `rate` (lowered from the last full traffic
day's volume to fit `daily_budget`; `rate_note` says why); a trace already scored is a `duplicate`; an
identical run (same input, output and error) `reused` the earlier verdict without a call. Each run
may spend its share of what is left of the day's budget (`allowance`, cumulative for the day: the share
of the day the run stands for, from how long ago the last run was), so a burst early in the day does
not spend the hours after it. When a run's sample is more than that, it scores the part of it with the
smallest hashes, again a uniform sample, and the rest is `over_budget`; a trace counts its full judge
calls there even if it turns out free (a crash, a repeated output), so which traces are scored never
depends on how they turn out. Times are read in seconds, milliseconds, microseconds or nanoseconds,
or ISO 8601; a trace with no time counts from when it was read (`unstamped`), one whose time cannot be
right is `quarantined` (`.fiden/monitor/quarantine.jsonl`). `drift` holds every
metric (`pass_rate`, `session_pass_rate`, `component:<name>`, `failure:<type key>`) with its status
(`insufficient`, `ok`, `watch`, `improved`, `alarm`). `reference.ci` is the frozen reference window's
exact interval, `recent.cs` the recent window's confidence sequence (valid at every look), and
`delta_ci` an interval for the change that holds at every look with probability `ci_level`. The
chance of any false alarm in an epoch, over every metric and look, is at most `epoch.alpha`.
`traffic_rate` (pass rate only) weights each scored run by 1 / its chance of being scored: the
traffic's own pass rate when days were sampled at different rates; the alarm test counts runs
unweighted, which is valid whatever the weights. `alarms` are the ones new in this run (each also sent
as a `drift_alarm` event); `open_alarms` all that are open. An alarm stays open, across epochs and
against the same reference, until it is `resolved` (its metric shown back) or accepted with
`fiden monitor --rebaseline`: traffic is never taken as the reference while an alarm is open. A cluster's `suggestion` says how to turn its runs into test cases on the worker.

`queue` is the annotation queue: outputs worth a person's label, in strata (`new_cluster`,
`disagreement`: where people overturned the judge before, `uncertain`: the judge's confidence was low,
components disagree, and so on, `other`) plus a uniformly random slice (`random: true`) whose labels
feed calibration without bias. Each item carries only its `key` and why it is queued; with
`[worker] annotation = true` it also carries `view` (input, output and, for sessions, the turns,
redacted and cut to 4000 characters) so people can label it on the server. Without it, labels are
given in the worker's `fiden review`.

## Improve report

```json
{"kind": "improve", "metric": "pass_rate", "status": "needs_review", "alarm": Comparison,
 "failures": 90, "clusters": [{"label": "refund to the wrong card", "description": "...", "size": 14}],
 "tests": {"testset": "ts1-3f9c0a1b", "cases": 12, "confirmed": 1, "needed": 3,
           "review": "fiden review --tests .fiden/testsets/ts1-3f9c0a1b/expectations.jsonl"},
 "loop": null, "ledger": null, "optimize": null, "change": null,
 "message": "1 of the 3 confirmed test cases the gate needs in test set ts1-3f9c0a1b: ..."}
```

`tests`: the held-out cases aimed at the drift, a test-set version written as `fiden tests generate
--to-power` writes them (one per alarm). `loop`: which search ran, `"fiden improve"` (a system of
components, blame-ordered steps) or `"fiden loop"` (the whole config). `ledger`: the looks of the
version's test set, which the gate judges on.

`status`: `no_alarm` (the metric is not a confirmed drift of the current epoch), `no_failures`,
`no_project` (a monitoring-only project: nothing to improve), `needs_llm`, `needs_review` (the cases
wait for people), `change_open` (an earlier change waits for review), `test_set_spent` (the version's
test set has judged its limit of candidates), `refused` (`fiden improve` would not start: thin blame,
or too few looks for its plan), `needs_evidence` (the gate could not tell; `message` has the next
step, `fiden tests generate --to-power --gate DIR` then `fiden gate --continue DIR`), then `accepted`
or `rejected` with `optimize` and `change`. An accepted change is shipped as a pull request or branch;
nothing merges on its own. Local paths in the report are relative to the project.

## What is sent

Counts, rates, latency percentiles and histogram, token and cost totals, failure-type labels and
descriptions (written by your model from your traces, after redaction), the judge's model name and
audit and agreement figures, the label queue's size and the local review UI's address, the system
graph (component names, counts, rates, edges), gate statistics, the changed config values, the pull-request link, and cost. Never raw traces, inputs,
outputs, test cases or keys.

Every report is cut to the fields listed here at every level: a nested value the protocol does not
name never leaves, whatever the loop or monitor adds to it. Every string passes the privacy redaction
(`[privacy]`; by default emails, phone, card and social security numbers, IP addresses and secrets),
has its absolute paths cut to their last part (`…/agent.py`) and is cut short. A failed job's `error`
is one line: the exception's type and message, filtered the same way (the traceback stays in the
worker's log).

**Limits.** A job's params may only tighten the worker's own settings (`[budget]`, `[loop]`,
`[monitor]`); a cap of `0` or `null` asks for nothing, and the worker's own cap holds. The worker runs
at most `[worker] jobs_per_day` jobs per UTC day (default 200, or `--max-jobs-per-day`), counted in
`.fiden/worker/jobs.json`; past it, it claims nothing until midnight UTC.

**Examples (opt-in, off by default).** With `[worker] examples = true` in fiden.toml, each failure
type also carries up to 2 short examples (a trace summary: question, answer, verdict), passed through
the privacy redaction and cut to 500 characters. Leave it off unless your data policy allows it.

**Annotation (opt-in, off by default).** With `[worker] annotation = true`, the monitor report's
queued items carry the output to label (`view`, redacted, cut to 4000 characters), so people can
label on the server. Labels come back through `/api/v1/worker/labels`. Off, only the queue's counts
and opaque keys leave.

A project that only monitors traces (no agent to run or optimize) needs no `project` in fiden.toml:
`name = "support-agent"` is what the worker announces.

## Params

Per-job overrides of `[loop]` settings (`tick`, `optimize`, and the search an `improve` job runs):
`window`, `min_cases`, `growth`, `judge_sample`, `draft_per_tick`, `min_confirmed`, `rounds`,
`max_runs`, `max_llm_calls`, `max_llm_usd`.

They are requests, not orders: the worker spends its own machine's model keys, so its fiden.toml
settings are bounds a job can only tighten. `window`, `judge_sample`, `draft_per_tick`, `rounds`,
`max_runs`, `max_llm_calls` and `max_llm_usd` take the smaller of the job's and the local value;
`min_cases`, `growth` and `min_confirmed` the larger. A value that is not a finite, non-negative
number fails the job. `fiden worker` refuses to start without a local budget: `[budget] llm_calls`
or `llm_usd`, and (with a project to optimize) `agent_runs` or `[loop] max_runs`.

Per-job overrides of `[monitor]` settings (`monitor`), bounded the same way: `sample_rate`,
`daily_budget`, `component_calls`, `queue_size`, `horizon_days`, `alpha`, `max_llm_calls` and
`max_llm_usd` take the smaller value (a `daily_budget` the worker does not set is the job's);
`min_failures`, `min_samples`, `min_effect`, `slot_after` and `epoch_days` the larger (more evidence
before an alarm, fewer epochs to spend `alpha` on). `session_idle_minutes`, `coverage_similarity`,
`random_share`, `rebuild_queue_at` and `reference_days` change what is looked at, not what is spent or
how sure an alarm is, and are taken as they come. Which components and whether sessions are judged
stay the worker's (`[monitor] components`, `sessions`).

An `improve` job takes the `[loop]` keys for its search, `metric` (the drift to improve), and
`min_new_cases` (at least 3: confirmed cases the gate needs) and `new_cases` (at most 12: cases
drafted per alarm, each a model call). Unknown keys fail the job.

A `monitor` or `improve` job is held to the lease like a `tick`: the monitor checks it before each
judge call and between steps, an `improve` job between steps and with the server right before it
opens a pull request, and the trace file's read position advances only once the finish is accepted.
