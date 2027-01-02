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
