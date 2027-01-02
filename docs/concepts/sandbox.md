# The sandbox and its fidelity

A gate's verdict is only as good as the world it was earned in. fiden replays recorded tool calls so
both sides of a comparison see the same world (see [Replay fidelity](replay-fidelity.md)), but
replaying a recording only works while the candidate makes the calls the recording holds. A fix
usually changes them. An agent that writes better SQL sends different SQL. An agent that retrieves
more examples sends a different retrieval. An agent that reorders two reads, or reads after a write
it now makes earlier, asks for a different state of the world. The sandbox is fiden's answer: an
environment built per case from production traces, with a measured fidelity that every verdict
reports.

## Why plain replay breaks

Sequential record/replay, the cassette model most agent-replay tools use, gives the k-th call to a
tool the k-th recorded response. It is exact while the candidate stays on the recorded path and
silently wrong once it leaves it. If the agent asks for the submission before the policy, it is
handed the policy. Agentic Behavior Engineering names this failure and its fix
([arXiv 2611.05454](https://arxiv.org/pdf/2611.05454)): match each call by its normalized
arguments and the session state, independent of call order.

fiden's cassette already matched by name and exact arguments, so reordered reads were fine. It
still broke in two ways, reproduced in `tests/test_sandbox.py` and on the NFL agent:

- **Changed calls.** A reformatted query, or a new one, has no recording. It ran live and counted as
  a replay miss. Once more than 10% of calls missed, the gate returned INCONCLUSIVE. A candidate that
  changes most of its SQL could not be gated at all.
- **State.** Identical calls were answered in recorded order. A read of a balance that the candidate
  makes after a deposit it now makes first got the balance from before the deposit.

## An environment per case

`fiden.sandbox.Sandbox` compiles production traces into fixtures and serves each tool by a
`ToolPolicy`: a list of backends in order, taken from the fidelity ladder. Given a case, it returns
that case's `Environment`. The environment is a cassette whose tool calls each backend answers in
turn, matched first against the case's own production run.

| Backend | What answers the call | Use it for | Cost |
|---|---|---|---|
| `Real(adapter, handler)` | the tool's own logic against a private copy of real state, made per run and discarded after | owned state: a database, a file store | a copy per run (a rolled-back transaction, a template database, a Neon branch) |
| `"live"` | the tool itself | read-only tools (search, price lookups) | real, but answers as the world is now, not as it was recorded |
| `"fake"` | the recorded response for the same normalized arguments in the same session state | any tool production called | unrecorded calls are unmatched |
| `Simulated(model)` | a model writes the response, shown recorded calls of the tool | the last resort | too clean ([EnvSimBench](https://arxiv.org/pdf/2605.07247)); marked, and limited by the gate |

**The stateful fake.** Each recorded call becomes a fixture keyed by the tool, the *normalized*
arguments (`normalize="sql"` collapses whitespace, case and comments; `"drop:request_id"` ignores
volatile keys; any function works), and the *session state*. The session state is the set of writes
the run made before the call, in its tool's `domain`. It is a set, so commutative writes can come in
any order, and a write to one domain (an email outbox) does not change another (a database). A read
after a write gets what production returned after that write. A read in a state production never
recorded is unmatched, even when the same arguments were recorded in another state. Repeated
identical calls follow the recording, then repeat its last answer. A tool declared `shared=True`
(its answers depend only on its arguments and the run's writes: a reference database, a pinned index)
may also be answered from other production runs. Otherwise only the case's own run answers.

Fixtures keep what production returned, errors and empty results included. A response that was
cut, that a model simulated, or that fiden itself served from a recording never becomes a fixture.
"Cut" is what `fiden.tracing.coverage` calls it: a truncation marker at the end, or three or more
different results that stop at exactly one length with nothing recorded longer (an exporter's or a
platform's size cap). The second rule needs many results, so it is applied over every run the
sandbox holds, and a cap that only shows once more traffic arrives withdraws the recordings it had
cut (`fiden sandbox build` says how many). A call `fd.record_tools` recorded says itself whether it
is whole.

**Unmatched calls are never invented.** When no backend answers a call, the call is recorded as
unmatched, with what each backend said ("fake: recorded with these arguments only in another session
state"). It then fails with `ReplayMiss`, the default, which the gate counts as an infra miss. For a
read, it can instead run live (`miss="live"`), marked as a replay miss. A tool that writes never runs
live in the sandbox.

**Real state per run.** An adapter has two methods: `begin()` makes a copy for one run and `end(handle)`
discards it. fiden ships four:

- `Transaction(connect)`: one transaction per run, rolled back, on any DB-API connection.
- `PostgresTemplate(admin_connect, template, dsn)`: `CREATE DATABASE ... TEMPLATE snapshot` per run.
- `SQLiteCopy(path)`: a copy of a SQLite file per run.
- `NeonBranch(project_id)`: a copy-on-write branch per run.

Aurora and Lakebase branches fit the same two methods. Anonymize a snapshot before agents read it:
they copy query results into prompts, traces and pull requests
([ClickHouse](https://clickhouse.com/resources/engineering/safe-postgres-copies-preview-databases-ai-coding-agents)).

## Full tool recording

A fixture is only as good as its recording. By default a span cuts every string at 20,000
characters. `fd.record_tools()` turns on full recording for tool and retriever calls, and it is
opt-in:

- **Whole values.** Arguments and responses are kept whole, up to `max_bytes` per call (default 1 MB
  of JSON). A call over the cap is kept cut and marked incomplete (`span.attrs["io"]["complete"] =
  False`), so it is never served back.
- **Redaction you control.** `redact(tool, args, output) -> (args, output)` sees the raw values before
  anything is stored. `pii=("email", "secret", ...)` replaces the kinds `fiden.redact` knows with
  *stable* placeholders (`<email:3f2a9c1b>`), the same value always getting the same placeholder.
  The agent still receives the real response. Give the sandbox the same policy
  (`Sandbox(..., recording=policy)`) and it redacts a new run's arguments the same way before
  matching them. A hook that raises stores neither value.

The TypeScript SDK does not have per-tool full recording yet. Its `maxStringLength` option raises
the cut for every span (see [Gaps](#gaps)).

## The fidelity score

Fidelity is measured, not assumed. `fiden sandbox fidelity` (`fiden.sandbox.measure`) replays the
*unchanged* production version in the sandbox, on production's own runs: by default the latest
release's, sampled by a hash of the trace id. A sandbox that changes the outcomes of the version
already deployed will change a candidate's too. Each sampled run is replayed on its recorded inputs,
in its own environment, `repeats` times (default 2), and each replay is scored with the project's
scorer.

**Why not agreement.** Counting how often a replay's pass/fail equals production's confuses the
sandbox with the model's sampling. An agent that passes a case with probability p agrees with itself
only p² + (1-p)² of the time. At p = 0.7 a perfect sandbox would score 58%, and no floor on that share
can be met by an agent that samples, whatever the sandbox does.

**The definition.** For each case, let p be the distribution of production's outcome and q the
sandbox's. The outcome is pass/fail, or the output itself when production did not score the run. The
sandbox's error on the case is d = ½ Σ_k (p_k - q_k)², which for pass/fail is (p - q)², and

    fidelity = 1 - mean over cases of d

This is 1 for a perfect sandbox, however much the agent samples. For a deterministic agent it is
exactly the share of cases whose outcome the sandbox reproduces, which is the earlier definition
(the NFL agent below still scores 100%). It is estimated without bias from three agreement rates,
because for independent draws d = (A_pp + A_ss)/2 - A_sp:

- `A_sp`: a replay agrees with the production run it replays (each replay is paired with its own
  recorded run, whose world it is served);
- `A_pp`: two production runs of the case agree. This is production's own test-retest: pairs among the
  case's recorded runs in the release, plus `--retest N` runs of the production config with real
  tools;
- `A_ss`: two replays of the same recorded run agree.

A case that production ran only once, with no retest, has no measured run-to-run variation. It is
assumed deterministic (A_pp = 1). For an agent that samples, that overstates the error, so it can only
lower the score. The report counts those cases and, when the replays show the agent samples, says to
measure them (`--retest 1`, or more production runs per case). The per-case estimates are averaged
over case groups (a case's runs are not independent evidence). The 95% interval comes from a bootstrap
over groups, widened to at least the Wilson interval with one observation per group, so 12 of 12 is
not certainty. The report also gives the **pass-rate shift**: the sandbox's mean pass rate minus
production's, per case, with its interval.

**Operating characteristics.** The estimator was simulated with 200 replications per cell, with
cases drawn with a pass probability p:

- deterministic agent: p is 0 or 1, 60% passing;
- "p=0.7": every case passes 70% of the time;
- beta(.5,.5): most cases near 0 or 1, some in between.

A "slightly wrong" sandbox breaks 10% of cases and a "badly wrong" one 40%. Breaking a case pushes it
to the other outcome (p becomes 0.05 or 0.95). Each production run is replayed twice. The columns
are:

- **true** is the fidelity by the definition;
- **est** is the mean estimate and **low** the mean lower bound;
- **cover** is how often the 95% interval held the true value;
- **pass** is how often the gate's floor (lower bound ≥ 80%) was met;
- **old pass** is the same for the earlier agreement share.

| agent | sandbox | cases | retest | true | est | low | cover | pass | old pass |
|---|---|---|---|---|---|---|---|---|---|
| deterministic | perfect | 50 | - | 100% | 100% | 93% | 100% | 100% | 100% |
| deterministic | perfect | 150 | - | 100% | 100% | 98% | 100% | 100% | 100% |
| deterministic | slightly wrong (10%) | 50 | - | 90% | 90% | 79% | 100% | 43% | 43% |
| deterministic | slightly wrong (10%) | 150 | - | 90% | 90% | 84% | 100% | 91% | 91% |
| deterministic | badly wrong (40%) | 50 | - | 60% | 60% | 46% | 100% | 0% | 0% |
| deterministic | badly wrong (40%) | 150 | - | 60% | 60% | 52% | 100% | 0% | 0% |
| p=0.7 | perfect | 50 | 1 | 100% | 97% | 86% | 99% | 90% | 0% |
| p=0.7 | perfect | 150 | 1 | 100% | 99% | 93% | 100% | 100% | 0% |
| p=0.7 | slightly wrong (10%) | 50 | 1 | 96% | 94% | 82% | 98% | 62% | 0% |
| p=0.7 | slightly wrong (10%) | 150 | 1 | 96% | 96% | 88% | 98% | 97% | 0% |
| p=0.7 | badly wrong (40%) | 50 | 1 | 83% | 83% | 68% | 94% | 7% | 0% |
| p=0.7 | badly wrong (40%) | 150 | 1 | 83% | 83% | 74% | 98% | 12% | 0% |
| p=0.7 | perfect | 50 | 0 | 100% | 80% | 66% | 0% | 1% | 0% |
| p=0.7 | perfect | 150 | 0 | 100% | 79% | 72% | 0% | 0% | 0% |
| beta(.5,.5) | perfect | 50 | 1 | 100% | 98% | 89% | 98% | 94% | 0% |
| beta(.5,.5) | perfect | 150 | 1 | 100% | 99% | 94% | 98% | 100% | 0% |
| beta(.5,.5) | slightly wrong (10%) | 50 | 1 | 94% | 93% | 82% | 99% | 64% | 0% |
| beta(.5,.5) | slightly wrong (10%) | 150 | 1 | 94% | 94% | 88% | 98% | 99% | 0% |
| beta(.5,.5) | badly wrong (40%) | 50 | 1 | 76% | 76% | 62% | 98% | 2% | 0% |
| beta(.5,.5) | badly wrong (40%) | 150 | 1 | 75% | 76% | 67% | 100% | 0% | 0% |
| beta(.5,.5) | perfect | 50 | 0 | 100% | 88% | 76% | 10% | 20% | 0% |
| beta(.5,.5) | perfect | 150 | 0 | 100% | 88% | 82% | 0% | 74% | 0% |

A deterministic agent scores exactly as before. A perfect sandbox passes, a badly wrong one never
does, and a slightly wrong one (true fidelity 90%) passes once there are enough cases to show it is
above 80%.

For an agent that samples, the earlier share failed even a perfect sandbox every time. With
`--retest 1`:

- a perfect sandbox passes 90%-100% of the time;
- the interval holds the true value 94%-100% of the time;
- a badly wrong sandbox passes in at most 12% of trials.

That 12% is for an agent that passes its cases 70% of the time. There, breaking 40% of cases costs
only 17 points of squared error: the true fidelity is 83%, above the floor, so passing is what the
definition asks for. The **pass-rate shift** printed beside the score (about -26 points there) is
what shows the damage.

Without a retest, cases are assumed deterministic, so the score sits below the truth. An agent that
samples is then told to retest rather than passed: a perfect sandbox scores about 80% when cases pass
70% of the time, and 88% for the beta agent.

**Where replays diverge.** Outcomes can agree by chance; inputs say what the sandbox got wrong. Every
replay is compared step by step with the run it replays, and the report names the first step that
differs:

- `model input`: a model call's prompt differed, so the sandbox does not hold something the agent
  reads (the classic case is today's date);
- `tool result`: a tool call was answered differently in the sandbox, or failed;
- `model output`: the same prompt was answered differently (sampling, not the sandbox);
- `tool arguments` or `path`: the agent made other calls after no difference it could see in its
  inputs (an uninstrumented model call, randomness in code);
- `run error` or `output`: the same steps ended in a different error or final answer;
- `score`: the same steps and answer were scored differently (a scorer that is not deterministic).

`model input` and `tool result` mean the sandbox handed the agent something production did not. The
report counts them over all replays, whether or not the outcome agreed.

## What the gate does with it

Every gate whose runs were made in a sandbox adds a **sandbox fidelity** check, and `fiden gate`
prints a `FIDELITY` line just above the verdict. From the NFL agent's gate
([guide](../guides/sandbox.md#the-nfl-agent-end-to-end)):

```
PASS  sandbox fidelity: fidelity 99% (95% CI 91%-100%) on 69 cases, measured 2027-01-02T07:32:21+00:00 on release
      nfl-v1; this gate's 205 tool calls in 74 runs: 107 fake, 66 real, 32 live
FIDELITY sandbox fidelity 99% (95% CI 91%-100%, 69 cases); tool calls served: fake 52%, real 32%, live 16%
```

`gate.json` keeps the same information under `fidelity`. The verdict is **INCONCLUSIVE** when any of
these holds:

- the fidelity was never measured;
- the sandbox is stale (below);
- the score's lower bound is under `GatePolicy.min_fidelity` (0.8);
- more than `GatePolicy.max_simulated_rate` (5%) of the gate's tool calls were simulated by a model.

`min_fidelity` is a floor on the lower bound, so it works as an equivalence test: the sandbox adds at
most 20% squared outcome error on top of the agent's own variation, a root-mean-square error of
about 0.45 in a case's pass probability. When the lower bound is under the floor but the measured
score is above it, the problem is too few case groups, not a poor sandbox. The check says so, and
says about how many groups would clear the floor.

A verdict earned in a sandbox that does not mirror production is not evidence about production.
Unmatched calls count as replay misses, under the existing limit
(`GatePolicy.max_replay_miss_rate`).

## Staying in sync

Production changes under the sandbox. `fiden sandbox sync --traces NEW.jsonl`
(`fiden.sandbox.sync.sync`) reads new traffic and handles three changes:

1. It adds the traffic's recordings.
2. It marks what changed:
   - **A new release.** The score was measured on another build.
   - **A new tool.** It is served by the default policy and flagged for review.
   - **A changed response shape**: a field removed, a field added, or a field's type changed,
     judged over many responses (`fiden.sandbox.shapes`), not by comparing one response's structure
     with another's. Different data is not a change of shape: a dict whose keys are data (ids, dates,
     names: `{"Jokic": {...}}` vs `{"Curry": {...}}`, or keys that churn among one release's
     responses) is a map, a field that is null or missing in some responses is optional, an empty
     list says nothing about its elements, and ints and floats are both numbers. A field is removed
     or added when it was (or is) there in 90% of the responses whose parent object is, and in none
     on the other side. A change needs at least 3 responses on each side (`min_samples`); with fewer
     it is reported as possible and acts on nothing. For a confirmed change, the tool's recordings
     from earlier releases that show it (they have the removed field, lack the added one, or have
     only the old type) are *superseded*: kept on disk, no longer served. Relabelling the same code
     as a new release changes no shape: on 400 production runs of a real agent split in two, the
     old comparison found 10 tools changed and superseded 38 recordings, this one none; dropping one
     field from one tool's new responses supersedes exactly that tool's old recordings.
3. It marks the fidelity stale, with the reasons. The gate is INCONCLUSIVE until the score is
   measured again. `--measure` measures it in the same step.

`fiden monitor` calls the same hook (`sync.monitor_hook`) with the traffic it reads on every run, and
reports `sandbox: ...`. With `[monitor] sandbox_remeasure = true` and a project whose recordings are
a `Sandbox`, it measures the score again as well. That spends agent runs, so it is off by default.

Editing a tool's policy or refreshing recordings changes the sandbox's digest. A score measured on
another digest is stale too. Runs are cached on the digest, so a changed sandbox never reuses old
runs.

## What it assumes

- **Commutative writes within a domain.** The session state is a set. Writes whose order changes the
  outcome need their own domain, or a `Real` backend that applies them in order for real.
- **Normalizers erase only what the tool ignores.** A normalizer that erases too much serves one call's
  response to a different call. The default is exact.
- **Shared tools are really shared.** Pooling answers across runs is right for a reference database and
  wrong for per-user state.
- **Fidelity is measured on the production config.** A candidate that takes paths production never
  took is served by the real backends, and unmatched otherwise. The score says how faithful the
  recorded world is, not how faithful a backend is for calls nobody recorded. The per-gate backend
  shares and unmatched counts cover that part.
- **The sandbox is not the canary.** A simulated improvement has to be confirmed in production. fiden's
  caused-by-deploy monitoring (`fiden issues`) is that check.

## Gaps

- The TypeScript SDK has no per-tool full recording, redaction hooks or size cap yet. Use
  `maxStringLength` in the meantime.
- Fidelity is measured on pass/fail or output equality. A graded score is compared as passed or
  not.
- `Simulated` has no conformance check against recorded error states. Keep it off for tools that
  write.
