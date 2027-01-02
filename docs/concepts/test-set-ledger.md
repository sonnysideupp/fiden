# The test-set ledger

Every candidate judged on a test set is a look at it. Pick the best of enough candidates on a fixed
test set and one passes by chance: at a 5% false-accept rate, twenty unrelated tries give a better
than even chance of one false accept. So fiden counts looks.

- **What is counted.** The evidence store, `.fiden/cache/runs.sqlite` (beside the cached runs, so
  whatever keeps the cache keeps the looks), records every look at each test set. A look is fresh
  evidence about a candidate: its runs on test cases that were made now, or that no earlier look has
  counted, whichever command made them (`fiden gate`, `fiden eval --split test --spend-test-look`,
  the gate at the end of `fiden optimize`). Re-gating an unchanged candidate from the cache reads
  runs already counted, so it is no new look; the same candidate after a commit, with more trials,
  or with its cache gone makes new runs and is one. A gate's batches (early stopping) are one look.
  The base config's runs are never looks, and neither are runs that never happened or that an infra
  error spoiled. Earlier versions' `test_ledger.json`, `gate_base.json` and `gate_looks.json` are
  imported on first use and left in place.
- **Test-set versions.** A gate on a version (`fiden gate --test-set`) is a look at the version, and
  for its runs on the parent's cases a look at the parent; its "test set fresh" check counts the
  parent's looks too. `fiden gate --continue` adds fresh groups, so it is a look of its own, while
  its alpha is shared with the gate it continues.
- **What "a test set" is.** Its fingerprint covers the test cases, the scorer (its source, the
  source of every helper, method and class it reaches in any of your modules, the data they read, a
  class scorer's instance data, `functools.partial` arguments, and its declared `version` and
  `scale`), every guard suite, and the project's `[errors]` rules when they change scores. Change any
  of them and the count starts again, and `fiden gate --expect-fingerprint` (the base branch's) fails
  "tests untouched" on changed tests, naming the part that changed.
- **The limit.** `GatePolicy.max_test_uses` (10 by default). Past it, the gate's "test set fresh"
  check fails: "this test set has had 11 looks (limit 10); judge on a test set mostly of new cases
  (more new cases than it has) before trusting it".
- **Concurrency.** Writes are SQLite transactions: concurrent gates, a worker and a developer on one
  work dir never lose or tear a look.
- **One work dir.** The ledger is in the work dir fiden.toml names (`workdir`, default `.fiden`
  beside it). A project that sets another one (`Project(workdir=...)`) is refused, naming both and
  what each holds, rather than silently counting looks in the wrong one: make them agree.
- **What does not count.** The search never looks at the test set. Proposers see training cases only;
  validation picks between candidates; the test set judges the one config the search returns.
- **`fiden eval` stays off the test set.** It scores the validation split by default. `--split test`
  (or `all`) also needs `--spend-test-look`; it says before it runs that a candidate config spends
  a look, and after, how many the test set has had.

## The val check

Validation costs no look, so a candidate config goes there first. `fiden gate --candidate` and the
MCP `gate` tool (sealed or not) refuse, before anything runs and without spending a look, a
candidate that has no recorded validation result on the current code, or whose validation mean is
below the base config's:

```
$ fiden gate --candidate real.json
fiden gate: refused, nothing was run: the candidate has no recorded validation result on this code, and a gate would spend one of the test set's limited looks (3 of 3 sealed queries left) on a candidate nobody checked. Check it on validation first, which spends no look: fiden eval --split val --config real.json (it scores the base config too). --skip-val-check gates it anyway.
$ fiden eval --split val --config real.json
...
  val check: passed: validation mean base 0.0%, candidate 100.0%, +100.0 pts over 21 cases
  the gate may judge it now: fiden gate --candidate real.json
```

- **What counts.** A result is kept for a config on a code version, scored on the whole validation
  split as it is now: the config as the result cache reads it, the code version runs are keyed on
  (an edit to the agent's code or prompts is a new version), and the split's cases and scorer. A
  result from before any of those changed (a `fiden seal refresh`, which retires cases to
  validation, changes the split) does not count; evaluate again. Results are kept in
  `.fiden/val_evals.jsonl`.
- **Who records.** `fiden eval --split val` (the default split) and MCP `evaluate` on val record
  every run. On a candidate they also score the base config, when its result is not recorded yet
  (usually from the result cache), and print how the two compare. `fiden optimize`, and `fiden
  loop` through it, record the base config and the best candidate they found, so `fiden gate
  --candidate` on what they wrote passes.
- **Worse** is a lower mean score than the base config's on the same cases; a tie passes. It is the
  base config (the sealed gate's champion) the gate compares with too.
- **The override.** `--skip-val-check` (MCP `skip_val_check=true`) gates the candidate anyway;
  gate.json (and the MCP result) records the check as `val_check`: its status, both sides'
  validation numbers, and `"skipped": true`.
- **Where it does not apply.** A project with no validation split (`fiden doctor` warns: "val
  check"); a code change (`fiden gate --base/--head`, since `fiden eval` scores one checkout; evaluate
  the head on validation first); a component gate (`--component`); `fiden gate --continue`, whose
  look is already spent; and an unsealed re-gate of a candidate that had a look at the test set
  already (after a commit, say): it carries that ACCEPTED verdict, re-reads the same runs or spends
  the alpha that candidate has left, so it opens no fresh look. A sealed gate is checked every time,
  since each one spends a query. `fiden optimize`, `fiden improve` and `fiden loop` gate what their own
  validation chose, so they never ask.

## What doctor shows

`fiden doctor` shows the looks used and left:

```
WARN  test-set ledger: 9 of 10 looks used on this test set (1 left)
      fix: plan new test cases before the next few gates
```

Refreshing means new cases, not reshuffling old ones: split assignment is a stable hash, so adding
cases never moves an existing test case into train. `fiden tests generate` and `fiden tests draft`
make new ones; see [Ground truth](../guides/ground-truth.md).

The ledger lives in the work dir, inside the repository, and so do the test cases. A coding agent
that proposes changes can read both, and it can reset the count by deleting `.fiden/`. [The sealed
gate](sealed-gate.md) (`fiden seal migrate`) moves the test cases, their runs and the count into a
signed store outside the repository. There, the count is a hard query budget: a spent set is
REJECTED until a person refreshes it (`fiden seal refresh`), and the spent cases are retired to
validation.
