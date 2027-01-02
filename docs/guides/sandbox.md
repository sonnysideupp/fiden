# A sandbox from production: fiden sandbox

This guide builds a sandbox from an agent's production traces, measures how faithfully it mirrors
production, gates a fix in it, and keeps it in sync when production changes. The worked example is
the NFL text-to-SQL agent (a Qwen2.5-Coder-3B model over a read-only Postgres database). Its numbers
are at the end. [The sandbox and its fidelity](../concepts/sandbox.md) explains the design.

## 1. Record tool calls whole

In production, turn on full tool recording next to `fd.configure`:

```python
import fiden as fd

fd.configure("traces/production.jsonl", environment="production")
fd.record_tools(max_bytes=2_000_000, pii=("secret", "email"))  # whole calls, redacted, capped
```

Every `fd.tool` and `fd.retriever` call, or method you `fd.instrument` as one, now keeps its
arguments and whole response. `span.attrs["io"]` says whether it is complete. Recorded responses
are what the sandbox serves back, so record everything the agent reads from the world, including
what it reads from the clock. The NFL agent puts today's date and the current week in every
prompt, so its harness instruments that read as a tool:

```python
fd.instrument(ReadOnlyDB, "execute", kind="tool", name="db.execute")
fd.instrument(ExampleRetriever, "search", kind="retriever", name="examples.search")
fd.instrument(prompts, "season_context", kind="tool", name="env.season_context")  # the date
```

## 2. Say how each tool is served

```python
from fiden.sandbox import Real, Sandbox, ToolPolicy, Transaction


def run_sql(conn, args):  # what db.execute does, on the run's own copy
    return run_query(conn, args["sql"])


sandbox = Sandbox(
    ".fiden/sandbox",
    tools={
        # recordings first, matched by the SQL's normalized text; any other query against real data,
        # in a transaction per run that is rolled back
        "db.execute": ToolPolicy(["fake", Real(Transaction(connect), run_sql)], normalize="sql", shared=True),
        "examples.search": ToolPolicy(["fake", "live"], shared=True),  # read-only: live on a miss
        "env.season_context": ToolPolicy(["fake"], shared=True),  # the date: recorded only
        # a tool that writes: its calls change the state later reads are matched in
        # "tickets.create": ToolPolicy(["fake"], effects="write", domain="tickets"),
    },
)
project = fd.Project(..., cassettes=sandbox)
```

Tools with no policy are served by the default, `ToolPolicy(["fake"])`: recordings only, with
unmatched calls failing. A fiden.toml-only setup (no project code) can use `fiden sandbox build`
with the default policy. Real state and simulation need a project.

## 3. Build it and measure its fidelity

```bash
fiden sandbox build --traces traces/production.jsonl
fiden sandbox fidelity            # replays the production config on the latest release's runs
fiden sandbox status              # tools, recordings, shapes, the score, what is stale
```

`fidelity` replays each production run twice (`--repeats`) and exits 0 when the score's lower bound
reaches the gate's floor (80%) and the pass-rate shift's 95% interval lies within ±25%, and 2
otherwise, saying which failed and, for an interval that is only too wide, how many groups would
decide it. Both limits are `[sandbox] min_fidelity` and `max_shift` in `fiden.toml`
([why these defaults](../concepts/sandbox.md#the-pass-rate-shift)). The score is how far the sandbox moves the agent's
outcomes from production's, beyond the agent's own run-to-run variation
([the definition](../concepts/sandbox.md#the-fidelity-score)), so a model that samples is not
mistaken for a broken sandbox, provided production's variation is measured. If production ran each
case once and the agent samples, the report warns: pass `--retest 1` (one more run per case with real
tools) or record more production runs per case. It names the first diverging step of each replay
that did not reproduce, and counts the replays the sandbox fed a model input or tool result
production did not see.

## 4. Gate in it

Nothing changes in how you gate: `fiden gate` runs both sides in the sandbox, and prints the
fidelity with the verdict. A stale or unmeasured sandbox makes the verdict INCONCLUSIVE, and so does
one that moves the pass rate: a sandbox problem never REJECTS the candidate.

## 5. Keep it in sync

```bash
fiden sandbox sync --traces traces/production.jsonl --measure
```

`fiden monitor` does the sync part on every run and reports `sandbox: ...`. Set
`[monitor] sandbox_remeasure = true` to measure again automatically.

## The NFL agent, end to end

The NFL agent answers football questions by writing SQL against a read-only Postgres database
(`sonnysideupp/FinetunedSQLAgent`, branch `sandbox-proof`, `src/nflsql/sandbox.py`). Its model runs
locally (Qwen2.5-Coder-3B, 8-bit MLX, greedy decoding). "Production" is release `nfl-v1`, the base
config, run once on each of the project's 69 cases (29 train, 19 val, 21 test; guards 8 + 8), with
`fd.record_tools()` on and each run scored as the monitor scores traffic. It passed 15 of 69. The
candidate is the fix the optimizer found: schema docs, entity hints and two retrieved examples.

```bash
python -m nflsql.sandbox record --release nfl-v1   # production traffic, 69 runs
python -m nflsql.sandbox build                     # 69 runs -> 169 recordings (db.execute, env.season_context)
python -m nflsql.sandbox replay-demo -n 12         # plain replay vs the sandbox, candidate config
python -m nflsql.sandbox fidelity                  # replay nfl-v1 in the sandbox
python -m nflsql.sandbox gate                      # fiden's gate, both sides in the sandbox
```

**Plain replay breaks once the agent changes its calls.** On 12 test cases, the candidate ran against
three environments built from the same production recording:

| Environment | db calls | served from the recording | wrong payload | ran live | real state per run | passed |
|---|---|---|---|---|---|---|
| sequential (k-th call gets the k-th recording) | 16 | 15 | **15** | 1 | 0 | 3 of 12 |
| fiden's cassette (exact arguments) | 13 | 0 | 0 | **13 (100% replay miss)** | 0 | 11 of 12 |
| the sandbox | 13 | 0 | 0 | 0 | **13** | 11 of 12 |

Sequential replay handed the candidate's new queries the old queries' results: 15 wrong payloads,
and 3 passes where the candidate really gets 11. Exact matching never lies, but the candidate rewrote
every query, so all 13 ran live. That is a 100% replay miss rate, which makes the gate INCONCLUSIVE.
The sandbox answered each new query from real data in a transaction per run, rolled back after, and
counted none as a miss. The unit tests reproduce the other two failures, order and state (a reordered
read given the wrong payload, a read after a reordered write given the pre-write balance).

**Fidelity.** Replaying the unchanged `nfl-v1` config twice on each of its 69 production runs
reproduced production's outcome in 136 of 138 replays. That gives **fidelity 99%, 95% CI 91%-100%**
(69 cases in 52 groups, above the 80% floor). The two misses are both replays of one case
(`dev-average_total_line-1~team:PIT`). They agree with each other and first diverge at `model output`:
the same prompt, answered differently by the model even under greedy decoding, not something the
sandbox fed it. Of the 338 tool calls, 332 were answered by the stateful fake and 6 by the real
database (the diverging SQL), with none unmatched. No replay read a model input or tool result that
production did not see. Each case ran once in production and its two replays always agreed, so the
agent shows no run-to-run variation to allow for, and the score is the share reproduced, as before.
(Measured before this definition, with one replay per run, it was 69 of 69, 100%, 95% CI 93%-100%.)
It needed one fix first: the
agent's prompt includes today's date (`prompts.season_context()`, read from the clock and the
database), which a replay on another day reads differently. Recording that read as the tool
`env.season_context` pins it. `tests/test_sandbox.py::test_fidelity_names_an_input_the_sandbox_does_not_hold`
shows what fidelity reports when it is not pinned: not reproduced, first diverging at `model input`.

**The gate, with fidelity.** Base (`nfl-v1`) against the candidate on the 21 test cases and both
guards, all runs in the sandbox:

```
INCONCLUSIVE
  PASS  test improvement: Δ +0.643 over 14 groups, one-sided 95% bounds [+0.444, +0.833]; stratified permutation p=5e-05
  PASS  case regressions: 0 of 21 cases flagged worse
  UNDECIDED guard: templated test: Δ +0.250, CI [-0.250, +0.625], n=8; not shown non-inferior or worse: [...]
        8 groups are too few to decide this guard, which is no evidence of harm; about 48 groups (40 more
        guard groups) coming out like these would show it non-inferior, 80% of the time
  PASS  guard: hand-written test: Δ +0.625, CI [+0.250, +1.000], n=8
  PASS  replay fidelity: base 0% (0 of 49), candidate 0% (0 of 21) of replayable calls ran live
  PASS  sandbox fidelity: fidelity 99% (95% CI 91%-100%) on 69 cases, measured 2027-01-02T07:32:21+00:00 on release
        nfl-v1; pass-rate shift +1% (95% CI +0% to +5%, limit ±25%); this gate's 205 tool calls in 74 runs:
        107 fake, 66 real, 32 live
  FIDELITY sandbox fidelity 99% (95% CI 91%-100%, 69 cases), pass-rate shift +1%; tool calls served: fake 52%,
        real 32%, live 16%
```

The two fidelity lines come from running this gate a second time, after fidelity was measured under
its current definition, and were read again from the same cached runs once the gate checked the
pass-rate shift: +1.5 points (95% CI 0.0 to +4.6 on 52 groups), within ±25% (and ±5%), so the check
still passes and the verdict is unchanged. That run served slightly different tool calls, so the counts in those lines
differ from the rest: the 37 live calls below are the first run's.

The candidate fixed 13 of the 21 test cases and made none worse. One of them is `dev-ats_record-1`
("Cleveland's record against the spread in 2007"). In production, `nfl-v1` listed the games (16
rows where one was expected) and failed. The gate's base run got the same two queries back from
the recording and failed the same way. The candidate's query counts covers with `FILTER (WHERE
o.ats_winner = 'CLE')` over `nfl.game_odds`. It is new SQL, answered from real data in the run's
own rolled-back transaction, and it passes. The retrieval of examples, which the base config never
made, ran live (the 37 live calls).

The verdict is INCONCLUSIVE, and the sandbox is not why. The templated-test guard has only 8 cases.
The candidate made 3 of them better and 1 worse, and an interval on 8 groups (Δ +0.25, CI −0.25 to
+0.63) can neither rule out a drop past the guard's 0.02 margin nor show one. That is too little
evidence, not harm: on 8 pass/fail groups, one group worse with none better already fails the
margin. fiden 0.2.0 before this fix reported it as REJECTED ("not safe"); the gate now says the guard
is UNDECIDED and how many guard cases would decide it (about 48), and `fiden doctor` and `fiden
power` warn about both 8-case guards before any run. The sandbox made the comparison possible:
plain replay gave the candidate 3 of 12 where it really got 11, and exact matching made every gate
INCONCLUSIVE. What is left is a question of evidence, answered by more guard cases, not by a better
sandbox. The verdict above is the gate's decision on the same 74 cached runs, read again with the
fixed rule; no agent ran.

**Sync after a release.** The candidate shipped as release `nfl-v2` and served 12 runs. Syncing
the sandbox with that traffic, then measuring again:

```
$ python -m nflsql.sandbox record --release nfl-v2 --config candidate -n 12
$ python -m nflsql.sandbox sync --fidelity --release nfl-v2
12 new runs, 37 recordings added; new release nfl-v2; new tools examples.search; fidelity measured again: 100%
```

The new release and the new tool (the example retrieval `nfl-v1` never made) marked the score
stale. Until the score is measured again, any gate in this sandbox is INCONCLUSIVE. On the 12 `nfl-v2` runs, the
score was 12 of 12 reproduced, **95% CI 74%-100%**. That lower bound is under the gate's 80% floor,
so a gate on this score alone would be INCONCLUSIVE: twelve runs of a new release are not yet
evidence that the sandbox mirrors it. The check says it is the interval, not the sandbox: "its lower
bound 74% is under the 80% floor only because 11 case groups are too few to show it: the measured
100% clears the floor, and about 16 groups reproduced at that rate would". Measure on more of the new
release's traffic (`-n`) before gating against it.
