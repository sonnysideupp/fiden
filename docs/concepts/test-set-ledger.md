# The test-set ledger

Every candidate judged on a test set is a look at it. Pick the best of enough candidates on a fixed
test set and one passes by chance: at a 5% false-accept rate, twenty unrelated tries give a better
than even chance of one false accept. So fiden counts looks.

- **What is counted.** `.fiden/test_ledger.json` records, per test set, every distinct candidate the
  gate has judged on it: the hash of its config, and for a code change (`fiden gate --base/--head`)
  the code version too. Re-gating the same candidate is not a new look.
- **What "a test set" is.** Its fingerprint covers the test cases, the scorer (its source and the
  data and helpers it reads) and every guard suite. Change any of them and the count starts again, and
  `fiden gate --expect-fingerprint` (the base branch's) fails "tests untouched" on changed tests.
- **The limit.** `GatePolicy.max_test_uses` (10 by default). Past it, the gate's "test set fresh"
  check fails: "this test set has judged 11 candidate(s) (limit 10); add new test cases before
  trusting it".
- **What does not count.** The search never looks at the test set. Proposers see training cases only;
  validation picks between candidates; the test set judges the one config the search returns.

`fiden doctor` shows the looks used and left:

```
WARN  test-set ledger: 9 of 10 looks used on this test set (1 left)
      fix: plan new test cases before the next few gates
```

Refreshing means new cases, not reshuffling old ones: split assignment is a stable hash, so adding
cases never moves an existing test case into train. `fiden tests generate` and `fiden tests draft`
make new ones; see [Ground truth](../guides/ground-truth.md).
