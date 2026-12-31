# From "can't tell" to a verdict

INSUFFICIENT_EVIDENCE and INCONCLUSIVE are not dead ends. Each ends with the single cheapest next
step and what it costs, for example:

```
NEXT  add 6 targeted groups (~24 runs): fiden tests generate --to-power --gate g && fiden gate --continue g
```

Three commands follow that path. Each one is safe to run by itself:

- **`fiden power --plan [--gate DIR] [--effect E | --fix F] [--json]`** works from the base config's
  per-case scores (the gate's own, with `--gate`) and runs nothing. It prints the power now, the
  minimum detectable effect at 80% power, and for each way to add evidence the amount needed for 80%
  power and its cost in runs: *targeted groups* (new cases like the ones the base fails), *groups
  like these* (the current mix), and *trials* (only before the candidate has run). Each case's base
  pass rate is a beta-binomial empirical-Bayes estimate over every stored run of the base config on
  that case: its trials, and the runs of earlier gates and evals (two single-trial gates are two
  runs of each case), scored by the same scorer. How flaky cases are is measured from the cases that
  ran more than once. When each case ran once it is not known: the plan assumes they mostly behave
  the same way run to run and says so. It prints its power as *at most* that, next to the power if
  the cases were as flaky as a real agent's (23 of 101 cases flipped between two of its gates; the
  steady plan said 86% power, the measured one 64%). It also names the cheap measurement: a second
  run of the base on the test cases (`fiden eval --split test --spend-test-look --trials 2`, which
  reuses the first run and spends no look). Power is a sum over the counts of better and worse
  groups, using the improvement rule of the gate's design: paired-v2's permutation test (in a normal
  approximation), or paired-v1's sign test and CI.
- **`fiden tests generate --to-power [--gate DIR] [--groups N] [--accept]`** writes held-out cases
  aimed at the base's failure clusters, as many as the plan needs. The aim comes from the clusters'
  content, never from which test cases failed: choosing cases by the base's own gate runs would
  regress to the mean. The cases go into a **new test-set version** under
  `.fiden/testsets/ts<k>-<parent>/`, with its own fingerprint and a link to its parent. The project's
  test set and fingerprint are never changed. Cases that copy or nearly copy any train, val or test
  case, or each other, are dropped and replaced. Duplicates are found by normalized text and word
  Jaccard similarity (no embeddings). New cases are drafts until `fiden review` confirms them, and
  `--accept` counts them at once. `fiden gate --test-set VERSION` judges a new candidate on a
  version.
- **`fiden gate --continue DIR`** re-decides the gate in `DIR` on its test set plus everything added
  since, as **the same gate**, under one alpha. Gate identity is (first test set, base config,
  candidate, code). Each look is one distinct set of fresh test-split evidence, recorded with the
  alpha it could spend; reading the same runs twice is not a new look. The first look is the
  ordinary gate. Every later look accepts only when the **mixture e-value** of the sign test over all
  groups so far reaches 1 / (alpha - alpha_1), and the CI and case-regressions checks pass too.
  Here alpha_1 is the exact size of what the first look could have accepted: 0 when it could not
  accept anything, as for INSUFFICIENT_EVIDENCE. The e-value is
  `e(W, L) = 2^(n+1) B(W+1, L+1) P(Bin(n+1, 1/2) <= W)`, which averages the likelihood ratio over a
  uniform prior on the win share in [1/2, 1]. Under the null (no more wins than losses among the
  groups that differ) it is a nonnegative supermartingale whatever the order of the groups and
  whenever you stop. By Ville's inequality, any number of continuations then accept a null change
  with probability at most alpha - alpha_1. With the first look, the total is at most alpha. A look
  rejects when the loss side's e-value reaches 1 / alpha, or, given `--effect`, when the CI's upper
  bound falls below the planned effect (futility). A loss-side e-value over a CI that still holds the
  planned effect (a few large gains against many small losses) is INCONCLUSIVE, not REJECTED: the
  look shows nothing against the change it was planned to be. Otherwise the result is
  INSUFFICIENT_EVIDENCE with a new plan. A gate with no alpha left cannot be continued: paired-v2's
  fresh look decides at the whole alpha, so a paired-v2 gate that is INCONCLUSIVE says to judge the
  candidate on a new test set, of cases not grown from this one, instead (one that was
  INSUFFICIENT_EVIDENCE spent nothing, and continues as above). `fiden gate --continue` and `fiden
  tests generate --to-power --gate` refuse a spent gate before anything runs or is generated. The earlier gate.json is kept as `gate.look<k>.json`. A plain `fiden gate` of the
  same candidate on a descendant test set is refused (INCONCLUSIVE: "continue that gate instead"),
  so the e-process can't be sidestepped by re-gating.

  At alpha 0.05 with nothing spent by the first look, a continuation needs 7 of 7 groups better
  (paired-v1's fixed sign test needs 5 of 5), 10 of 10, 16 of 20, 23 of 30, 36 of 50 or 65 of 100.
  That is the price of being allowed to look again.

**Error control**, from `uv run python scripts/continuation_sim.py` (2,000 gates per row, fixed
seeds). Each gate starts small and, adversarially, is continued after *every* look that did not
accept. Groups are one case with 2 trials. The base passes 75% of cases with probability 0.05 and
the rest with probability 0.8. "naive" re-runs the fixed gate (paired-v1's sign test) on the grown
test set each time, as if it were fresh:

| scenario | gates | naive rerun: accepts (95% upper) | fiden --continue: accepts (95% upper) | mean alpha_1 | groups at accept: naive / fiden |
|---|---|---|---|---|---|
| A/A, start 4 (INSUFFICIENT), +8 x 6 | 2,000 | 5.55% (6.64%) | 0.80% (1.30%) | 0.0000 | 33 / 39 |
| A/A, start 12, +12 x 9 | 2,000 | 8.00% (9.27%) | 1.60% (2.25%) | 0.0041 | 58 / 52 |
| A/A, start 20, +5 x 20 | 2,000 | 9.50% (10.86%) | 1.75% (2.42%) | 0.0127 | 52 / 37 |
| harmful (harm 0.2), start 12, +12 x 9 | 2,000 | 0.35% (0.72%) | 0.15% (0.44%) | 0.0047 | 38 / 24 |
| effect 0.35, start 4, +8 x 6 | 2,000 | 92.55% (93.62%) | 90.50% (91.71%) | 0.0000 | 18 / 24 |
| effect 0.5, start 4, +8 x 6 | 2,000 | 98.55% (98.99%) | 98.20% (98.70%) | 0.0000 | 15 / 19 |
| effect 0.35, start 12, +12 x 9 | 2,000 | 97.95% (98.49%) | 97.75% (98.31%) | 0.0190 | 24 / 27 |

The naive rerun passes alpha: 9.5% false accepts after 20 looks, and the rate keeps rising with
more looks. The continuation stays under 2.5%, below alpha, because the e-value bound is
conservative. It costs a few more groups and about 2 points of power on real effects.

**The plan matches the gate.** From `uv run python scripts/power_plan_sim.py` (300 simulated gates
per cell with the real rule, earlier run). Predicted power against simulated power, on three base
profiles: CrewAI-like (75% of cases pass 5% of the time, 2 trials), mostly passing (pydantic-like,
85% at 0.98, 1 trial), and middling and flaky:

| profile | groups | fresh gate: plan | simulated | continuation: plan | simulated |
|---|---|---|---|---|---|
| CrewAI-like | 10 | 65.5% | 66.0% | 31.2% | 30.3% |
| CrewAI-like | 20 | 91.7% | 91.3% | 81.3% | 80.0% |
| mostly passing | 40 | 22.5% | 22.0% | – | – |
| mostly passing | 80 | 60.5% | 59.0% | 30.5% | 26.3% |
| middling flaky | 40 | 47.5% | 48.7% | – | – |
| middling flaky | 80 | 42.7% | 41.7% | – | – |

These were run with fiden 0.1's limit on the share of groups worse (10%), since removed from both
designs. Under it the middling profile lost power as it grew: about 11.5% of its groups get worse by
chance, past the limit, so no size worked, and the plan said so ("no amount reaches the target")
instead of naming a number. Plans built from a 10-group pilot reach 73 to 87% of their 80% target
when not flagged fragile, and 64% or less when flagged. From a 30-group pilot they reach 97 to 99%.

**Variance reduction: a stratified bootstrap, only by design.** On a test-set version, the gate's
bootstrap CI (paired-v1 decides on it; paired-v2 reports it) resamples within strata: the parent
test set, and each aim's quota of new cases. Each stratum's size was fixed before any of its cases
ran, so the version is a stratified sample by design. The spread between strata is not sampling
noise, and the plain mean stays the point estimate. Strata taken from the gate's own outcomes (for
example "the base passed this group") are not used. Neither is CUPED on the base's runs in the same
gate. Both condition on the outcomes being compared, and on paired data, CUPED with a
sample-centered covariate leaves the estimate unchanged anyway. gate.json reports both intervals
under `variance_reduction` (`ci_plain`, `ci_stratified`, `width_ratio`, `used`, `why`).
From `uv run python scripts/stratified_sim.py` (1,000 gates per row):

| design | gates | CI width: plain | design strata | (ratio) | coverage: plain | design strata | own-run strata | accepts: plain | design strata |
|---|---|---|---|---|---|---|---|---|---|
| A/A, 12 + 2 x 12 | 1,000 | 0.210 | 0.203 | (0.97) | 94.7% | 94.0% | 91.2% | 2.0% | 2.1% |
| fix 0.3, 12 + 2 x 12 | 1,000 | 0.264 | 0.255 | (0.96) | 93.9% | 93.3% | 90.0% | 56.2% | 56.2% |
| fix 0.5, 12 + 2 x 12 | 1,000 | 0.272 | 0.261 | (0.96) | 95.0% | 93.6% | 89.9% | 84.3% | 84.3% |
| A/A, 30 + 2 x 20 | 1,000 | 0.151 | 0.149 | (0.98) | 95.7% | 95.6% | 92.6% | 1.3% | 1.6% |
| fix 0.3, 30 + 2 x 20 | 1,000 | 0.190 | 0.186 | (0.98) | 94.2% | 93.8% | 90.1% | 69.4% | 69.4% |

The shrink is modest: 2 to 4% narrower when strata differ as much as these. Coverage stays near 95%,
and accept rates do not change, because the sign test decides the close calls (these rows are
paired-v1's rule). Strata from the gate's own runs would cover only about 90%, which is why fiden
does not use them. When the strata differ more, for example a new aim the base never passes
alongside a parent set it mostly passes, the CI narrows more: 40% in the test suite's example and
11% in the CrewAI replay below.

**On CrewAI, replayed from cache (no model calls, no agent runs).** The test set starts as 4 groups of
the head-to-head's fresh test set, the base fails all 4, and the GEPA candidate is judged:

```
INSUFFICIENT_EVIDENCE: the test split has 4 case groups: too few for any change to clear the gate's margin
NEXT  add 6 targeted groups (~24 runs): fiden tests generate --to-power --gate g && fiden gate --continue g
  (6 drafts written, reviewed and confirmed)
look 2, 9 groups: 6 better / 0 worse; e-value 18.14 of the 20.0 needed: not enough evidence yet
NEXT  add 2 targeted groups (~8 runs): ...
look 3, 11 groups: 7 better / 0 worse; e-value 31.9 >= 20.0; CI +0.227 to +0.591 -> ACCEPTED
```

All three looks are recorded as one gate (`ca2b75cd…`), with alpha_1 = 0.

A gate on flaky cases plans its trials case by case: paired-v2, the default design, gives steady
cases two runs per arm and mixed ones up to five within paired-v1's runs (cases x trials x 2), and
decides with a permutation test on every run
([The paired-v2 design](fast-gates.md#the-paired-v2-design)).

`fiden gate --trials N` and `fiden eval --trials N` set runs per case. Long evaluations print a
progress line on stderr (`--quiet` turns it off).

`optimize` writes three files:

- `report.md`: the PR description, with the verdict, the change (a diff for each changed prompt),
  how it was found, the checks, per-case, per-tag and per-failure-type deltas, latency / model-call /
  token deltas with confidence intervals, and the search log. "Pass rate" and "mean score" are
  labeled apart: with partial-credit scores, the optimizer compares the mean;
- `config.json`: the winning config;
- `run.json`: everything, machine-readable.

`fiden.ship.commit_branch` commits the config on a new **local** branch. Pushing is left to you.
[`templates/github/fiden-gate.yml`](https://raw.githubusercontent.com/sonnysideupp/fiden/main/templates/github/fiden-gate.yml) is a CI template (copy it into your agent repo's `.github/workflows/`) that runs the gate on pull requests that change the config file. It has `fiden-certify.yml`'s trust model: fiden is pinned from the base commit's `uv.lock`, the job that runs the pull request's code has a read-only token and no persisted credentials, and a second job on the base commit posts the comment and sets the check from `gate.json`.
