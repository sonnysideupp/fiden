# Gate statistics

Every test is computed on **case groups**: a case and its variants and near-duplicates count as one
unit, so copies are not independent evidence. The default design, **paired-v2** (since fiden 0.2;
[the paired-v2 design](../guides/fast-gates.md#the-paired-v2-design)), accepts a change when a
stratified permutation test (each case's runs relabelled between the arms) shows the mean group
difference above the margin at alpha 0.05, and no more than one case regressed significantly.
**paired-v1**, fiden 0.1's default (`--design paired-v1`), accepts only when two tests agree:

- **A paired, cluster bootstrap CI** on the per-group difference (candidate − base). Its lower bound
  must clear the margin (`GatePolicy.min_delta`, 0 by default).
- **An exact one-sided sign test** on groups better vs worse, at 1 − confidence (0.05 by default).
  The bootstrap alone is lenient on few groups: 4 better and 0 worse can clear it, while the sign
  test gives p = 1/16. So at the default policy at least 5 test groups must improve with none worse
  (p = 1/32), however many groups the split has.

In both designs there is no limit on the share of groups that got worse. On a flaky agent that share is mostly
chance, a property of the agent rather than of the change, so fiden 0.1's "at most 10% of groups
worse" blocked real gains, and blocked them more often the more groups and trials a gate had. What protects against a change that breaks
cases is a significance test per case, **case regressions**: for each case, an exact one-sided test
that the candidate's trials score lower than the base's (Fisher's on pass/fail), with
Benjamini-Hochberg over every case at `GatePolicy.regression_q` (0.10), and at most
`GatePolicy.max_regressions` (1) case flagged. A case run once on a side cannot be flagged on its
own; the improvement test, and the harm rule below, are what reject a net loss then.

Both live in `fiden.evals.stats` (`paired_compare`, `shows_improvement`, `sign_test_greater`), and
`fiden verify` applies the same rule to experiments run elsewhere: "shown to help" is exactly what
the gate would accept. A change that is shown to help on neither test is "not shown to help", which
is not evidence that it does nothing; the power line says how many cases would tell.

## Infra noise

A run that a provider rate limit, an overload, a network or auth error, a replay miss, a worker crash
or a failing judge stopped says nothing about the agent: it is not run, not a failure
([Where errors come from](errors.md)). Transient ones are retried (twice by default, with backoff) and
reported; the rest are left out of the scores, and a case whose every run hit one is dropped from both
sides, so noise can neither penalize nor reward a candidate. Past `GatePolicy.max_infra_rate = 0.1` of
runs on either side the verdict is **INCONCLUSIVE**. The same holds on every look of `fiden gate
--continue`, and the power plan counts only runs that ran.

## How many cases a gate needs

`fiden.evals.power` answers "how many paired cases to show a change of this size, 80% of the time".
The answer is a sum over the numbers of better and worse groups (`fiden.evals.plan`, the engine of
`fiden power --plan`) with the design's improvement rule: for paired-v2 its permutation test in a
normal approximation (with a continuity correction, and each group's expected relabelling variance),
for paired-v1 the exact sign test and the CI's lower bound.

- **A change that breaks nothing.** +5 pts needs about 134 groups under either design.
- **A change that also breaks cases** (it fixes a share `win` and breaks `loss`; net lift
  `win − loss`). The churn costs power: +5 pts from fixing 7.5% and breaking 2.5% needs about 272
  groups (paired-v1: 291); +6 pts from 14% better and 8% worse (the `fiden verify --demo` case), about
  405 (470). A change that wins 16% of groups and loses 10% gets there too, at about 474 groups (558):
  neither design limits the share worse, only the evidence that the change is better.

These are for groups that come out better or worse at a fixed rate. A flaky agent's groups also
come out better or worse by chance, so a real test set needs more: **`fiden power`** reads the base
config's stored runs on the test cases and says what gain a gate of the project's design detects 80%
of the time with the cases as flaky as those runs show (`--design` for the other one). Each case's
pass rate is shrunk toward the pooled rate by an empirical-Bayes prior whose strength is measured
from the cases that ran more than once, and when flakiness clusters within groups (AppWorld: 29 of
162 tasks flipped between two runs, in 13 of 54 scenarios, where 24 would if flips were spread
evenly) a case's group-mates' flips set how flaky it is taken to be. When no test case has run more
than once, how flaky they are is not measured: `fiden power` says so, gives the number for steady
cases and for cases as flaky as a real agent's, and names the measurement, a second base run on the
test cases (`fiden eval --split test --spend-test-look --trials 2`). With no base runs at all it
gives only the noise-free floor, called a floor. fiden 0.1 headlined that floor ("the smallest gain
it can certify ... noise makes it larger"), which on the calibration study's flaky agents was about
half the real number.

`cases_needed(win, loss)` and `detectable_lift(n)` are the two directions; `fiden start` prints both
for your traces, and `fiden verify` prints the cases needed when a result is not shown.

## Power before spending

A gate can only accept a change if the test split has room to show it. With 10 test groups of which
8 already pass, even a perfect fix gives per-group gains of `[1, 1, 0 x 8]`: the 95% lower bound
stays at 0 and 2 better / 0 worse has sign-test p = 0.25, so no change can pass, however long the
search runs. At the default policy the gate needs at least 5 groups to improve with none worse, at
any split size (a split with fewer than 5 groups can never accept). The power checks below use the
gate's own rule, so "needs N of M groups to improve" is exactly what the gate will accept. fiden
checks this before runs are spent:

- **Before the search**, from the base config's failure rate on train and validation (the test
  outcomes are not read), `fiden optimize` estimates how many test groups will have room to improve
  and the chance that this reaches the gate's bar (5 improved groups at the default policy).
  When that chance is under 5% it stops and says what to change (more test cases, other
  fractions; no fractions when the cases pin their splits with `meta["split"]`, since fractions
  move none of them); `--anyway` searches regardless.
- **From cached base runs on the test split.** When the result cache holds the base config's runs
  on test cases (an earlier eval on the test split or a gate made them), the power line uses them
  instead of the train/val rate, which can predict the test split badly, and says so. Covering every
  test case, they give the real headroom ("the base config fails 5 of them (its cached runs on the
  test split)"); covering some, the share of those test groups that fail predicts the rest ("fails
  36% of the 7 test groups it has cached runs on"). `fiden power` reports this source as "cached
  base test runs".
- **From an earlier gate on the same tests.** Every gate saves the base config's per-case test
  scores in the evidence store (`.fiden/cache/runs.sqlite`), keyed on the project fingerprint (test
  cases, scorer, guards) and a hash of the base config. When both match, `fiden optimize` uses those outcomes instead of
  the estimate and computes what a perfect candidate would get. If that can't clear the margin, it
  stops before even the base config runs, with exit code 4: "the gate can't accept any change (based
  on the earlier gate run on 2026-12-20: the base config fails 2 of 13 test groups, and the gate
  needs at least 5 to improve)". `--anyway` searches regardless. A changed base config or test set
  makes the saved scores stale, so they are ignored. A change to the agent's code is not part of
  the key, but the message says so when the code differs.

  This doesn't leak the test set into the search. What is read is the base config's outcomes, which
  the gate runs again anyway, and nothing about any candidate. They decide one thing before the
  search starts: whether to search at all. The proposers, the race and validation still never see
  a test case or a test score, and the gate still judges the one config the search picks.
- **At the gate**, once the base config has run on the test cases, it computes the interval a
  perfect candidate would get. If even that cannot clear the margin, the verdict is
  **INSUFFICIENT_EVIDENCE** (exit 3), not REJECTED: the split could not show anything, which says
  nothing against the change. `fiden gate` then skips the candidate's runs (`--run-anyway` runs
  them).
- **Tampering is checked first.** `fiden gate` compares the fingerprint before any run; a gate on
  changed tests can only fail, so it fails at once.
- **Split sizes.** `fiden splits` (and the optimize log) warns when val or test has under 10 case
  groups or far fewer than its share (hash assignment is lumpy on small sets) and suggests
  fractions; `fiden splits --list` shows every group and its split. Choose fractions or a salt from
  sizes alone, before any run.
