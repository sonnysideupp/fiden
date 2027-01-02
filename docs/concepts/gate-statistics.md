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

**The harm rule.** The test split shows a change worse (REJECTED) on the design's improvement test,
mirrored.

- **paired-v2**: the stratified permutation test's p-value for "worse" is at most the harm level,
  `[gate] harm_alpha`, half the gate's alpha by default (0.025). That is stricter than acceptance on
  purpose: a false "worse" kills a change that may well be fine, and a change shown neither better
  nor worse already fails a CI gate (INCONCLUSIVE, `FIDEN_UNDECIDED` defaults to `fail`), so the
  stricter level costs no safety. A change whose 95% upper bound is below 0 but whose p for "worse"
  is above 0.025 is INCONCLUSIVE, and its line says so. Its bootstrap CI is reported and decides
  nothing, harm included.
- **paired-v1**: the bootstrap CI's upper bound is below 0 and the exact one-sided sign test on worse
  vs better groups is significant at 0.05 (the reproduction design keeps its rule).

The reports show the p-value of the side the change moved to ("permutation p=0.0001 (one-sided,
worse)"). A look whose interval still holds the gain the change was planned for (`--effect`, or a
continuation's target) is INCONCLUSIVE rather than REJECTED: an underpowered look is not evidence
against the change. Per-case regressions, a must-pass stratum, a guard shown worse beyond its margin
and the integrity checks reject on their own, as above; a guard too small to rule out harm or show it
does not ([guard suites](#guard-suites)).

paired-v2's tests live in `fiden.evals.paired` (`relabel_test`) and `fiden.evals.design` (`compare`),
paired-v1's in `fiden.evals.stats` (`paired_compare`, `shows_improvement`, `sign_test_greater`), and
`fiden verify` applies the gate's rule to experiments run elsewhere: "shown to help" is exactly what
the gate would accept. A change that is not shown to help is "not shown to help", which is not
evidence that it does nothing; the power line says how many cases would tell.

## How accurate the gate is

Measured by resampling the stored runs of seven real test sets (three HOF agents, AppWorld challenge
and normal, tau-bench retail, an NFL RAG agent; 34 to 136 case groups) through the gate's own
decision code, 194,800 simulated gates in all (the calibration study's `gate-design` rerun; its
paired-v2 cells rerun under paired-v2's own harm rule at half of alpha, 45,300 gates, in
`gate-design/audit2_harm`):

| | paired-v2, 2 trials (the default design, at trials = 2) | paired-v1, 1 trial | paired-v1, 2 trials |
|---|---|---|---|
| A/A (no change) accepted, pooled | 3.8% | 1.8% | 1.8% |
| A/A accepted, worst test set | 6.2% (HOF, 79 groups; CI 4.9 to 7.9) | 2.7% | 2.5% |
| A/A REJECTED | 1.9% pooled (0 to 3.4%) | 0 to 2.5% | 0.1 to 2.4% |
| a planted regression REJECTED: −5 / −10 points | 24 to 90% / 66 to 100% | 23 to 91% / 39 to 99% | |
| a planted regression (−5 or −10 points) accepted | 2 of 8,700 | 4 of 14,000 | 0 of 14,000 |
| HOF `clarify_policy` (+7.3 points, real) accepted at 101 groups | 78% | 35% | 44% |
| a change fixing 20 points and breaking 10 (net +10), accepted, on the six sets with the headroom | 68 to 97% | 23 to 66% | 25 to 78% |

The paired-v2 column is the default design given two trials per case and arm. Its plan asks for
`min_trials` (2) on every case, but its default budget is the cases × the project's `trials` × 2 arms,
so a project with `trials = 1` is cut to one trial per arm (the `DESIGN plan:` line says so, with the
runs it wanted). Set the project's `trials = 2`, or `[gate] budget`, for the column's rates; at one
trial a case can never be flagged as a regression on its own, and the permutation test has about the
power of the sign test.

- **False accepts stay near alpha.** paired-v2's permutation test is exact at its level, so its A/A
  rate sits at about 5% on the flakiest sets and lower on steadier ones; paired-v1 needs its CI and sign test to
  agree and stays near 2%. At the gate's own 20,000 relabellings it is 5.8% (CI 4.7 to 7.1) on HOF
  luna at 101 groups and 4.8% on tau-bench at 54: the 5% level, within simulation error.
- **Regressions are not accepted.** 6 planted regressions in 36,400 gates were accepted (at most
  0.3% in any cell). Under paired-v2 a −10-point change is REJECTED 66 to 100% of the time
  (49% pooled for −5 points, 88% for −10), depending on the test set's size and flakiness
  (paired-v1 at 1 trial: 39 to 99%), and is otherwise INCONCLUSIVE, which fails a CI gate too.
- **paired-v2 shows harm at half its alpha, so an unchanged agent is rarely REJECTED.** At the harm
  level 0.025 an unchanged agent is REJECTED 1.9% of the time pooled (291 of 15,000; 0 to 0.1% on
  the steady NFL set, 3.4% at most, on AppWorld with its aligned runs dealt together and on
  tau-bench at 101 groups, where flips cluster within a group). The same test at alpha 0.05 rejected
  4.1% (up to 7.1%), beyond its nominal level where flips cluster; paired-v1's CI and sign test
  applied to paired-v2's gates (fiden 0.2.0's first rule) rejected 1.8%. The cost: −5 / −10-point
  regressions are REJECTED 49% / 88% of the time pooled (60% / 92% at alpha), and the rest are
  INCONCLUSIVE, which a CI gate fails as well. REJECTED says "shown worse", not "certainly worse":
  a REJECTED change whose effect you expected to be small is worth a second gate.
- **Real gains get through.** fiden 0.1's default (paired-v1 with the share limit) blocked
  `clarify_policy` 69% of the time at 1 trial and 88% at 2 (at 136 groups and 2 trials, 99.9%: more
  evidence, more blocks). Without the share limit paired-v1 blocks it 65% and 56%, and the default
  paired-v2 22%. Every one of those blocks is INCONCLUSIVE, none REJECTED (paired-v2 with its own
  harm rule too: 0 of 400 resampled gates at 101 groups). A gain smaller than the
  test set can detect is what INCONCLUSIVE is for: `fiden power` says how large a gain it can detect.
- **`fiden power` is close.** From each set's stored base runs it predicts the gain detected 80%
  of the time within about a point of the simulated one, on the safe side (paired-v2: HOF harness
  +7.5 predicted, +6.9 simulated; AppWorld +7.0 and +6.8; HOF luna +10.0 and +9.5). fiden 0.1's
  headline, the noise-free floor, was about half the real number on the HOF agents (HOF harness at
  136 groups: +4.9, where paired-v1 at 1 trial needs +11.4).

What these rates assume: a case's runs are independent given its pass rate (flips that cluster
within a group cost power: on AppWorld, with its two aligned runs dealt together, paired-v1 at 1
trial needs +13.0 where `fiden power` says +11.4), the test set is a sample of the cases the change
will meet, and stored base runs that paired-v2 pools still describe the base (`pool = true`; a
drifted base breaks this, see [the paired-v2 design](../guides/fast-gates.md#the-paired-v2-design)).

### The sealed gate's margin

[The sealed gate](sealed-gate.md) decides with paired-v2 as above, and it also requires the
candidate to clear a margin over the champion (default +0.02). An unsealed gate's rule is unchanged:
margin 0, the rates above. The margin has only been measured on gate_v2_sim's synthetic profile
(101 cases in 79 groups). The published real-eval rates above are all at margin 0.
`python scripts/gate_v2_sim.py --sims 1000 --power-sims 300 --processes 4 --margin M`:

| scenario (paired-v2) | gates | margin 0 | margin +0.02 |
|---|---|---|---|
| A/A | 1,000 | 4.30% (3.2%-5.7%) | 0.50% (0.2%-1.2%) |
| A/A, only pooled runs stored | 1,000 | 3.30% (2.4%-4.6%) | 0.70% (0.3%-1.4%) |
| A/A, nothing stored | 300 | 4.00% (2.3%-6.9%) | 0.33% (0.1%-1.9%) |
| A/A, stored base drifted +0.15 (`pool = true`) | 300 | 75.33% (70.2%-79.9%) | 62.67% (57.1%-67.9%) |
| fix 0.2 of failing runs | 300 | 93.67% (90.3%-95.9%) | 79.33% (74.4%-83.5%) |
| fix 0.35 of failing runs | 300 | 100.00% (98.7%-100.0%) | 100.00% (98.7%-100.0%) |
| the profile's candidate | 300 | 82.67% (78.0%-86.5%) | 62.00% (56.4%-67.3%) |

The margin cuts the A/A false-accept rate by a factor of about 6 to 12. On small gains it costs
power (fix 0.2: 94% to 79%). Pooling a drifted base still breaks the level with a margin, which is
why pooling stays off by default. The adaptive-overfitting simulations, where an agent queries the
gate repeatedly, are in [the sealed gate](sealed-gate.md#measured).

## Guard suites

A guard suite protects what the optimizer is not targeting (another component, the end-to-end task,
safety cases). Each guard must be **non-inferior**: the 95% CI of its per-group difference
(candidate − base) has its lower bound at or above −`GatePolicy.guard_margin` (0.02). The lower
bound is the paired bootstrap's, floored by a Wilson bound on how much worse the groups may be,
counting one observation per group (`fiden.evals.guards.lower_floor`, the pattern
`fiden.evals.stats.cluster_share` uses): the bootstrap alone collapses to [0, 0] when no group
changed, so an 8-group guard passed whenever none of its groups came out worse, though 0 of 8 is
consistent with a third of them breaking. With the floor an unchanged guard is shown non-inferior
from 189 groups, and survives one group worse (with none better) from 280. A guard that is not
non-inferior is one of two things:

- **shown worse** beyond its margin (REJECTED): the CI's upper bound is below −0.02 and the exact
  one-sided sign test on its worse vs better groups is significant at 0.05 (paired-v1's harm rule,
  with the margin). A guard with unscored cases fails too: a candidate that crashes on guard cases must
  not pass on the rest.
- **undecided** (INCONCLUSIVE, shown as UNDECIDED): neither. Too few guard groups to tell, which is
  no evidence of harm. The check says about how many guard groups, coming out as these did, would
  decide it 80% of the time (a normal approximation of the guard's own rules, the floor included:
  189 for a guard the candidate left unchanged). When the test split showed the change better,
  `gate.json`'s `inconclusive.kind` is `guard` and the next step is to add those cases and gate
  again: the test split's runs come from the result cache and are decided at the same alpha (the
  grown guard changes the test set's fingerprint, so the [ledger](test-set-ledger.md) counts the
  re-gate as one more look).

fiden 0.2.0 before this fix read every guard that was not shown non-inferior as REJECTED ("not
safe"). On the NFL SQL agent ([the sandbox guide](../guides/sandbox.md#the-nfl-agent-end-to-end)) a
candidate that fixed 13 of 21 test cases (p = 5e-05) and broke none was REJECTED because its 8-case
templated guard came out 3 better and 1 worse (Δ +0.25, CI −0.25 to +0.63); it is now INCONCLUSIVE,
with "about 48 groups (40 more guard groups)". `fiden power`, the MCP `power_check` and `fiden doctor`
warn before any run about a guard too small to pass unchanged, or that one worse group fails.

**Measured.** `python scripts/guard_sim.py --sims 1000 --processes 4` runs each gate through
`fiden.evals.gate.gate` (paired-v2): the test split is gate_v2_sim's synthetic profile (101 cases in
79 groups, 2 trials a case and arm), the guard has n cases of the same mix run once a side (as
`fiden gate` runs a guard: flaky cases flip at random), and the candidate leaves the guard unchanged
or breaks a share of each guard case's passing runs. The same script against the code before the fix
(`PYTHONPATH=<checkout>/src`) gives the "before" columns. 1,000 seeded gates a cell, the same in
both; intervals in `guard_sim`'s output are Wilson 95%.

| scenario | guard cases | ACCEPTED before | ACCEPTED now | REJECTED before | REJECTED now |
|---|---|---|---|---|---|
| test A/A, guard unchanged | 8 / 30 / 100 / 300 | 2.4 / 0.3 / 0.4 / 0.8% | 0.0 / 0.3 / 0.4 / 0.8% | 43 / 92 / 91 / 87% | 1.8 / 3.7 / 2.0 / 2.2% |
| test +fix 0.35, guard unchanged | 8 / 30 / 100 / 300 | 57 / 7.8 / 8.9 / 14% | 0.7 / 6.4 / 8.9 / 14% | 43 / 92 / 91 / 86% | 0.0 / 1.7 / 0.7 / 0.0% |
| test +fix 0.35, guard churn (break 0.1, fix 0.1) | 8 / 30 / 100 / 300 | 45 / 5.5 / 2.0 / 3.9% | 2.6 / 5.2 / 2.0 / 3.9% | 55 / 95 / 98 / 96% | 0.1 / 2.2 / 3.9 / 1.0% |
| test +fix 0.35, guard broken 0.1 | 8 / 30 / 100 / 300 | 42 / 2.1 / 0.2 / 0.1% | 0.4 / 1.9 / 0.2 / 0.1% | 58 / 98 / 99.8 / 99.9% | 0.1 / 6.2 / 13 / 25% |
| test +fix 0.35, guard broken 0.3 | 8 / 30 / 100 / 300 | 19 / 0 / 0 / 0% | 0 / 0 / 0 / 0% | 81 / 100 / 100 / 100% | 0.4 / 32 / 91 / 100% |
| test A/A, guard broken 0.3 | 8 / 30 / 100 / 300 | 1.3 / 0 / 0 / 0% | 0 / 0 / 0 / 0% | 81 / 100 / 100 / 100% | 2.2 / 33 / 91 / 100% |

Every gate that is not ACCEPTED or REJECTED is INCONCLUSIVE, which a CI gate fails as well.

- **No false accept rose.** The floor only lowers the guard's bound, so a guard passes only where it
  passed before. ACCEPTED fell only where guards are tiny: at 8 cases, a guard with 10% of its
  passing runs broken let 42% of real gains through and now lets 0.4% (30% broken: 19% to 0%), and
  an A/A test split's false accepts next to an 8-case guard fell from 2.4% to 0%. From 100 guard
  cases every ACCEPTED rate is unchanged. The published false-accept rates above (and in
  [the sealed gate](sealed-gate.md#measured)) do not involve guards and were re-run unchanged.
- **An unchanged guard no longer rejects.** Before, a flaky guard run once a side rejected 43 to 92% of
  gates, real gains and A/A alike: its flips alone put the CI's lower bound past −0.02. Now 0 to 3.7%
  are REJECTED, about what the test split's own harm rule rejects in an A/A gate.
- **A broken guard is REJECTED when its cases can show it**: breaking 30% of passing guard runs is
  REJECTED 91 to 100% of the time from 100 guard cases. A smaller break, or a smaller guard, is
  INCONCLUSIVE instead of REJECTED: it was not shown.
- **An 8-case guard decides almost nothing**, either way: 97 to 99.6% of its gates are INCONCLUSIVE,
  which is what 8 groups can honestly say about a 0.02 margin.
- **What this does not change:** a guard run once a side on a flaky agent rarely passes at margin
  0.02 at any realistic size (a real gain next to an unchanged guard is ACCEPTED 6 to 14% of the time
  at 30 to 300 guard cases): its flips alone put the bootstrap's bound past the margin. Run guards
  with more trials (`Suite(trials=...)`) and more cases; `fiden doctor` names the ones at risk.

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
gives only the noise-free floor, called a floor. A gate that is shown neither better nor worse
quotes the same plan in its "what would settle it" (`fiden.evals.gate.detectable_gain`, from that
gate's base runs), so the gate and `fiden power --plan` give one number. fiden 0.1 headlined that floor ("the smallest gain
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
