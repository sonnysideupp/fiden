# Production monitoring: fiden monitor

`fiden loop` reports failure types. `fiden monitor` scores production traffic as it arrives and
tells you, with a stated false-alarm rate, when something got worse:

```bash
fiden monitor --every 60       # or --once from cron; fiden worker runs it as a "monitor" job
fiden monitor --status         # drift per metric, open alarms, coverage gaps, the label queue
fiden judge queue --show       # what people should label next
fiden judge label --queue      # label it, blind, in that order
fiden monitor --improve        # a suggested improvement for the largest open alarm
```

Each run does the following:

- **Scores a sample.** It scores a share of the new traces (`sample_rate`) with the project's judge,
  each component judge (`components`), and, with `sessions = true`, a session judge that grades a
  finished multi-turn conversation as one unit. A trace is in the sample when a hash of its id falls
  below the rate, so the sample stays random and a re-run picks the same traces. `daily_budget`
  caps judge calls per UTC day: the day's rate is lowered from the last full traffic day's volume so
  the budget lasts the whole day, and each run spends only its share of what is left (by how long
  ago the last run was), so a morning spike cannot spend the afternoon's budget. A run whose sample
  is still too big scores a uniform part of it (the smallest hashes) and an alert says so; crashes
  and repeated outputs, which cost no call, are never kept in preference to the rest, so a spike or
  a backlog read at once is sampled as evenly as quiet traffic. Outputs already judged are not
  judged again (dedupe by content). Verdicts are written to the TraceStore, and `fiden loop` reuses
  them. Trace times may be in seconds, milliseconds, microseconds, nanoseconds or ISO 8601; a time
  that cannot be right (before 2000, or ahead of the clock) is quarantined, reported, and not scored.
  Runs on one work dir take turns, so overlapping runs (cron and `--every`) never judge a trace twice.
- **Tests for drift.** It compares a frozen reference window (the first `reference_days` of an
  epoch) with the traffic since, for the pass rate, each component, sessions, and each failure
  type's share of runs. A metric alarms only when the reference's exact (Clopper–Pearson) interval
  and the recent window's anytime-valid confidence sequence (a beta-binomial mixture, from
  `fiden.evals.sequential`) no longer overlap in the bad direction, the change is at least
  `min_effect` (2 points), and both sides have at least `min_samples` runs (50). Because the
  confidence sequence holds at every look at once, checking every hour is as safe as checking once.
  `alpha` (0.05) is the chance of *any* false alarm in an epoch, over every metric and every look.
  It is split by weight across the metrics, and a failure type takes a share only once it is
  established (`slot_after`, 3 failures), so one-off failure types use none of it. Each alarm
  carries the change with an interval, plus the level at which that interval holds at every look.
  An alarm stays open across epochs, against the same reference, until the metric is shown back
  (its confidence sequence rules out half the change that raised it) or you accept the new level
  with `fiden monitor --rebaseline`: regressed traffic never becomes the reference on its own.
- **Finds gaps in the test set.** A failure type that appears in production but resembles no test
  case is flagged "new in production", with a suggestion to add tests for it.
- **Updates the Issues inbox.** Failure types and drift alarms become issues. Each issue has its
  share of runs with an interval, users affected, a severity, confidence measured on human labels,
  and the deploy its rate rose at (a before/after test with a stated error rate). The run then
  sends the alerts it owes to the Slack or webhook destinations in `[[alerts.destinations]]`. See
  [the Issues inbox](issues.md).
- **Keeps an annotation queue filled.** The queue is a stratified triage plan in this order: new
  failure types, then judge–label disagreements, then low judge confidence, then the rest. A random
  slice (`random_share`, 20%) is drawn uniformly at random. Each label records which stratum it came
  from, so calibration (`fiden judge calibrate`) uses the random slice as an unbiased sample and
  weights the others by stratum.

**When drift is confirmed,** `fiden monitor --improve` (or fiden cloud, with auto-improve turned
on) suggests an improvement. It uses fiden's existing machinery and adds none of its own:

1. It clusters the drifted runs, so the report says what broke.
2. It writes held-out test cases aimed at those failure types, with production failures as the
   examples, the same way `fiden tests generate --to-power` writes them. They go into a new
   test-set version (one per alarm), never into the existing test set, and wait for review
   (`fiden review --tests <version>/expectations.jsonl`). Until `--min-new-cases` of them are
   confirmed it stops there, because a gate that never saw the new failures could not show they
   are fixed.
3. It gates on that version's test set, so the test-set ledger counts the looks there, and a test
   set with no look left is not used.
4. A project whose search space configures components (`Param(component=...)`) is improved by
   [`fiden improve`](system-graph.md): blame order, one component per gated step, with its
   thin-blame stop. A project with only whole-config parameters is improved by the optimizer that
   `fiden loop` runs.
5. A gate that can't tell leaves `gate.json`, and the report gives the next step:
   `fiden tests generate --to-power --gate DIR`, then `fiden gate --continue DIR`
   ([to a verdict](to-a-verdict.md)).
6. An accepted change becomes a pull request or a local branch. Nothing merges on its own, and
   while that change is open no new search starts.

```toml
[monitor]
sample_rate = 0.1
daily_budget = 2000      # judge calls per UTC day
components = ["planner"]
sessions = true
alpha = 0.05
min_samples = 50
reference_days = 7       # the reference window; epoch_days later a new epoch freezes a new one
```

**How often it is wrong, and what it can see.** `scripts/drift_sim.py` simulates epochs: a
400-run reference and 2,000 recent runs looked at every 25 runs, with five failure types and two
components. In the A/A scenarios both windows come from the same process, so every alarm is a
false one. 2,000 epochs per scenario at alpha 0.05 (±2 standard errors):

| Scenario | Any false alarm, all metrics | Pass rate: this test | Pass rate: naive z-test at every look |
|---|---|---|---|
| A/A, pass rate 80% | 0.00% | 0.00% | 18.4% |
| A/A, pass rate 95% | 0.05% (±0.10) | 0.05% | 20.3% |
| A/A, pass rate 50% | 0.00% | 0.00% | 19.1% |
| A/A, 100-run reference | 0.35% (±0.26) | 0.25% | 13.1% |
| A/A, 5,000 recent runs | 0.05% (±0.10) | 0.05% | 18.1% |

| Drift | Detected in the epoch | Median runs to the alarm |
|---|---|---|
| pass rate −10 pts from the start | 73.2% | 675 |
| pass rate −10 pts after 500 runs | 32.0% | 1,063 |
| pass rate −5 pts from the start | 7.0% | 1,200 |
| pass rate −5 pts, 1,500-run reference | 30.1% | 1,100 |
| pass rate −3 pts, 1,500-run reference | 3.4% | 1,125 |
| new failure type at 5% of runs | 95.2% | 950 |
| new failure type at 2%, 1,500-run reference | 76.3% | 1,150 |
| new failure type at 1% or 2%, 400-run reference | ≤0.2% | – |

A naive test that is re-run at every look raises a false alarm in about one epoch in five.
This test stays under 0.5% in every A/A scenario. That is well under its 5% budget, because a
union bound over the metrics and a disjoint-intervals rule are both conservative. The price is
power. A 3–5 point drop in the pass rate is rarely caught on a 400-run reference; a 1,500-run
reference makes a 5-point drop visible about a third of the time. A new failure type has to
exceed what the reference can rule out: zero cases in 400 runs, at the small α a type receives,
cannot rule out about 2%. So 5% is caught almost always and 1% almost never. Score more traffic
(a higher `sample_rate`) or use a longer `reference_days` when smaller changes matter. A
"watch" status shows a change in the bad direction that is not yet beyond chance.
Reproduce the tables with `uv run python scripts/drift_sim.py` (about 4 minutes on 8 cores).
