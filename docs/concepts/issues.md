# Issues: what each number means, and how often it is wrong

The Issues inbox (`fiden issues`, the Issues view in `fiden ui`, MCP's `list_issues`) lists the
failures `fiden monitor` finds in production traffic, most urgent first. Every claim it makes comes
with an interval or a stated error rate. When fiden cannot measure a claim, the inbox says so
instead of showing a number. This page covers what each field is, how it is computed, and the
error rates measured by simulation. [The guide](../guides/issues.md) covers how to use the inbox.

## What an issue is

An issue is one of these, followed over time:

- a **failure type** from the monitor's catalog: a label the judge gave, a crash signature or a
  tool error (`fiden monitor`, [the monitoring guide](../guides/monitoring.md)), once it has failed
  at least `min_events` scored runs (default 3) in the last 30 days;
- a **drift alarm on a metric**: the pass rate, a component's pass rate or the session pass rate.

Its **identity is stable.** It has an id (`ISS-7`) and the catalog keys it covers. A failure type
whose wording drifts ("Misquotes the refund window policy", then "Misquotes the refund-window
policy") joins the issue it is a near-duplicate of. It joins only an issue from the same error
class, using the same near-duplicate test `fiden clusters` uses, so the issue keeps its id,
status and history. The store is `<workdir>/issues/issues.json`. It is versioned: an older fiden
refuses a newer file rather than misreading it, and fields it does not know are ignored.

## The numbers

| Field | What it is | Its uncertainty |
|---|---|---|
| Share of runs | The issue's failing runs over the scored runs in the last `window_days` (7) | Exact (Clopper-Pearson) 95% interval |
| Users affected | Distinct users (hashed ids) among those failing runs | A lower bound, since the monitor scores a sample; its share of the users seen has a 95% interval |
| Trend | new, rising (the drift test alarmed), falling, quiet, steady or resolved | Comes from the drift test; see detection below |
| Daily series | Scored runs, failing runs and users per UTC day over 30 days | Counts only |

**Severity** is worked out from the lower end of the rate's interval, so a rate measured on a
handful of runs does not inflate it. The rules:

- The base level is *high* at a 10% lower bound or more, *medium* at 3%, and *low* below that.
- It goes up one level for 25 or more users affected, or when the lower bound of the users' share
  is 5% or more.
- It goes up one level when the drift test has an open alarm on the issue.
- It goes up by the `[issues] importance` of the issue's tags, for example `money = 1`.
- An issue with no failing run in the window and no alarm stays *low*.

Each issue lists the reasons for its level.

## Detection: new and spike alarms

An issue raises a **new** or **spike** alert only when `fiden monitor`'s drift test raises an alarm
on it. The drift test compares a frozen reference window against a confidence sequence on the
recent runs. It is valid at every look, so checking every minute costs nothing. The failure
rate's alpha is split across the metrics and failure types it watches. The guarantee: **at most a
5% chance of any false alarm per epoch (7 days by default), over every metric, however often the
monitor looks** ([monitoring](../guides/monitoring.md), `scripts/drift_sim.py`).

"New" means the failure was absent from the reference window. Each issue shows the alarm's
reference and recent rates and the interval on the change, at the confidence level that metric's
share of alpha gives it (99.958%, for example).

## Confidence: how often its failures are real

A judge's failing verdict can be wrong. Confidence is the judge's **precision**: of the runs it
failed, the share people also fail. It is measured only on labels from a **random sample**
(`fiden judge label`, `fiden review`); targeted labels are skipped because they would bias it.

- With 10 or more labeled runs of the issue itself, the issue's own precision is shown.
- Otherwise the judge's overall precision on everything it failed is shown, marked *judge-wide*.
- Both come with an exact 95% interval.
- With no labels, confidence is **uncalibrated**. fiden never shows an invented percentage.
- A crash is **exact**: it is recorded, not judged.

## Caused by deploy

fiden names the deploy (or commit) at which the issue's rate rose. It uses a before/after test
whose error rate is stated.

**What is compared.** A *boundary* is the first scored run of a release: its deploy id, else its
commit, else its version. The test compares two sets of runs:

- the runs served by the previous build in the 48 hours before the boundary (`caused_by_hours`);
- the runs served by the new build in the 48 hours after it.

During a rollout, each run counts for the build that served it, not for the time it ran.

**The test.** It has two parts, each spending half of the boundary's alpha:

1. **An early look, while the new build's window fills.** This part runs on every monitor run. A
   confidence sequence on the new build's rate must clear the previous build's exact upper bound.
   It is valid at every look, so a large rise is named within hours.
2. **One final exact test when the window closes.** This is Fisher's exact test, one-sided, on the
   two builds' counts. It runs once and is frozen in the store, so looking again never re-tests
   it.

**Alpha across many deploys.** Each UTC week's deploys take slots in the order they appeared. Slot
j gets alpha times 6/(π²j²), and the slots sum to alpha. So **per issue and per week, the chance
of naming any deploy at which its rate did not rise is at most 5%**, however many deploys there
are and however often anyone looks. The `p_adjusted` shown puts each boundary's p-value on that
5% scale.

**Measured** by `scripts/issues_sim.py`: 300 simulated fortnights per scenario, 7 deploys each,
3-hour rollouts, a look every 10 runs.

| Scenario | Named a deploy at which nothing changed | Named the planted deploy |
|---|---|---|
| No change, 200 runs/day | 3.3% | |
| No change, 60 runs/day | 0.3% | |
| No change, base rate 20% | 3.7% | |
| 4% → 12% at a deploy, 200 runs/day | 1.7% | 89% (median 345 of its runs) |
| 4% → 8% at a deploy | 2.0% | 29% |
| 4% → 12% at a deploy, 60 runs/day | 1.0% | 22% |
| 0% → 6% at a deploy (a new failure) | 0.7% | 99.7% (median 258 of its runs) |
| 4% → 12% from an outage 30 h or more from any deploy | **8.7%** | |

The last row shows what the test cannot do. A rise with another cause, such as a provider outage
or a traffic shift within 48 hours after a deploy, looks the same as the deploy's doing. **This is
association, not causation.** The test also assumes that which runs are scored does not depend on
their outcome (the monitor samples by a hash of the trace id) and that deploy times do not depend
on the failures being tested.

When it matters, `fiden blame` is the causal check. It replays the issue's failing runs with one
component swapped for a known-good one and names the component whose swap fixes them, measured
against the rate at which rerunning alone fixes them. When `<workdir>/blame.json` covers the
issue's runs, the issue shows that component and its interval. Otherwise it offers the command,
with the issue's runs written to `<workdir>/issues/runs/<id>.jsonl`:

```bash
fiden blame --traces .fiden/issues/runs/ISS-6.jsonl
```

## Statuses

An issue is *open*, *acknowledged*, *resolved*, *regressed* or *ignored*. Every change is kept in
its history, with who made it and why.

- **People** ack, resolve, ignore and reopen an issue. They can do this from `fiden issues`, the
  issue page in `fiden ui`, or MCP's `update_issue`.
- **The monitor resolves an issue itself** in two cases. One is when the drift test sees the rate
  back at the reference. The other is when a full window of 200 or more scored runs passes without
  one of its failures; the note states the bound ("its rate is under 0.4% at 95%"). A resolve by
  the monitor is marked as confirmed. A resolve by a person is confirmed once the monitor sees the
  same.
- **Regressed** means a resolved issue came back. Either the drift test alarmed again after the
  resolve, or 3 or more failing runs (`regress_after`) arrived while its alarm was still open or
  after it was resolved as quiet.
- **Ignored** issues raise no alerts.

## Alerts

Each monitor run sends the alerts it owes, to the destinations in `[[alerts.destinations]]`.
There are two kinds: a generic JSON webhook (`schema: fiden.issues.alert/1`) and Slack incoming
webhooks.

- **Routing**: each destination has a minimum severity, optional tags and a list of events (new,
  spike, regressed, escalated, optionally resolved).
- **Dedupe**: each event is sent once per destination.
- **Rate limit**: `max_per_hour` per destination (10 by default). Events over the limit go out as
  one digest, and what still does not fit waits for the next hour. `digest = true` sends one
  message per monitor run.
- **Retries**: a failed send is retried on later runs, 5 times.
- **What an alert says**: ids, numbers and fiden's own words only (title, rates and intervals,
  users, caused-by, confidence). It never includes run inputs, outputs or judge reasons.

The URL comes from `fiden.toml` or an environment variable (`url_env`, recommended). It must be
https, or http to this machine. It is never printed, logged or written to fiden's files: a failed
send is reported as `oncall: HTTP 500` or `oncall: URLError`.
