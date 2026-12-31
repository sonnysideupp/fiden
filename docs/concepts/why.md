# Why the evidence holds

Prompt optimizers report a score on the cases they were tuned on. Tracing platforms show you the
failures, and then a person decides. fiden sits in the gap. Its unit of output is an
evidence-backed change, and the evidence is built to be hard to fool:

- **Train / validation / test, each with one job.** Proposers see only training failures. Validation
  picks between candidates, so a change that helps train but not validation is caught as overfitting
  and dropped. The test set never influences a choice: it judges the final config once.
- **Orthogonal splits.** Variants and near-duplicates (by text similarity, MinHash-LSH plus an exact
  check) form one group that lands in one split, so no case has a near-copy on the other side, and
  copies don't count as independent evidence. A training case that nearly copies a val/test case is
  dropped. Assignment is a stable hash: adding cases never moves an existing test case into train.
- **Test-set budget.** The evidence store (`.fiden/cache/runs.sqlite`, beside the cached runs)
  counts the looks each test set has had: a look is a candidate's fresh runs on test cases, whatever
  command made them. Re-reading runs an earlier look counted is free. Past the limit the gate fails
  until the test set is refreshed (pick the best of enough candidates on a fixed test set and one
  passes by chance).
- **Paired statistics.** The gate compares the two configs case by case, on case groups: variants
  count as one unit, not as independent evidence. The default design, paired-v2, accepts when a
  stratified permutation test (each case's runs relabelled between the two sides) shows the mean
  group difference above the margin, one-sided at 1 − confidence (0.05 by default), decided in one
  look at that whole level, and per-case exact tests with Benjamini-Hochberg's correction flag at
  most one case worse. It rejects as worse on the same test mirrored, at half that level (`harm_alpha`, 0.025). paired-v1, fiden 0.1's design
  (`--design paired-v1`), needs a cluster bootstrap CI's lower bound above the margin and an exact
  one-sided sign test on groups better vs worse to agree; it is kept to reproduce earlier gates.
- **Guard suites.** Other components, end-to-end tasks and safety cases must stay non-inferior.
- **Tamper check.** The test cases, the scorer (its source and the plain data and helpers it reads),
  and every guard suite are fingerprinted before optimizing and checked again at the gate. In CI,
  `fiden gate --expect-fingerprint` takes the fingerprint from the base branch, so a pull request
  that also edits tests or the scorer fails "tests untouched" (protect the workflow file and the
  base branch so the check itself cannot be edited away). Data behind a connection, such as a
  database the scorer queries, is not covered: pin it with a version the scorer reads. Candidates
  may only change declared parameters.
- **Replay fidelity.** Tool calls replay from recordings. When more than 10% of replayable calls on
  either side had to fall back to live execution (`GatePolicy.max_replay_miss_rate = 0.1`: replay
  fidelity must be at least 90%), the runs measured live tools rather than the recorded cases, and
  the verdict is INCONCLUSIVE (exit 2), with the measured miss rate: "candidate 30% (90 of 300) of
  replayable calls ran live". That is no verdict either way; record the missing calls and re-run.
- **Infra noise.** Runs a rate limit, an outage or a replay miss stopped are left out of the scores on
  both sides, and past `GatePolicy.max_infra_rate = 0.1` of runs the verdict is INCONCLUSIVE
  ([Gate statistics](gate-statistics.md#infra-noise)).
