# Cost

Two things cost money: your agent's runs during `fiden optimize`, and the model calls fiden makes
itself (drafting tests, clustering, proposing). Both have limits:

```toml
[budget]                                  # per command; flags --max-runs, --max-llm-calls, --max-llm-usd win
agent_runs = 5000                         # optimize: the gate's runs are set aside first
llm_calls = 2000
llm_usd = 20.0
price = { input = 3.0, output = 15.0 }    # USD per million tokens, for providers that report no cost
```

`fiden optimize --estimate` prints the most runs a search could take before anything runs. It
counts at most `--max-candidates` candidates a round, and no more than the proposers can make in a
round when each has a cap (the code proposer: `max_proposals`); with `--max-runs`, only the
candidates the budget pays for once the base config and the gate are paid, and never more than
`--max-runs` in all. When a limit is reached, work in flight finishes, nothing more starts, and the command says what it
stopped; the search keeps the runs it needs for the gate, so it still ends with a verdict. Drafting
skips requests that already have a test, so running it again continues where the budget stopped
it. Every command that used a model ends with a line of what it spent.

## Usage limits

A run that can't be made (a quota ran out, a provider is down) is not a failure. An agent raises
`fiden.errors.Unavailable`, or lets it propagate, and that case is left unscored. A gate with
unscored test cases is INCONCLUSIVE. fiden's own adapters raise it for a Claude plan's usage limit
and for an HTTP 429 that retries didn't clear. It is also caught when the agent swallows it.

When the limit says when it resets, `fiden eval`, `optimize` and `gate` wait for it instead of
leaving the rest unscored and searching on half the evidence. The forms read are `resets 8:50am
(America/New_York)` (from `claude -p`), a date or a UTC time, `try again in 2h 14m`, and an HTTP
`Retry-After`. The command prints one line when it pauses and one when it resumes:

```
[fiden] usage limit: waiting until 08:52 (2h14m), then resuming 37 unscored runs
[fiden] usage limit reset: resuming 37 unscored runs
```

Runs not yet started are held back rather than sent into the limit. After the reset (plus two
minutes), only the runs that limit left unscored run again, with the same cases and trials, and
they replace the unscored ones. The result is the one a run that never hit the limit would have
given, and a `--traces` file holds each run once. `--max-wait` caps a wait (default `6h`). With a
reset further off, with no reset time, or with `--no-wait`, the runs stay unscored as before, and
the command says when to run again (finished runs are cached). fiden's own budgets (`[budget]`)
never wait: they are limits you set. In Python, pass `wait=fiden.limits.UsageWait(...)` to
`evaluate` or `usage_wait=` to `Optimizer`. Its sleep and clock can be swapped out for tests.
`fiden loop` and `fiden worker` don't wait, because a run that sleeps for hours would hold up
the schedule. Their searches leave such runs unscored, as before.
