# Fast gates

A gate on a cached base and an early stop takes seconds of fiden's time; the rest is your agent.

- **Every run is cached once and reused everywhere.** `.fiden/cache/runs.sqlite` keys each run on
  the case, the trial, the config, the code version, the case's recording, the suite, the scorer's
  fingerprint, the error rules and fiden's version. The code version is the project's declared
  `code_version`, or else a digest of the content of the source your build and scorers load: every
  file git tracks or would track (untracked files that are not ignored included) in their
  repositories, wherever fiden runs from (`fiden.provenance`). So an edited prompt file or helper
  makes new runs, committed or not. Untracked logs and editor or OS litter are left out (`*.log`,
  `nohup.out`, `.DS_Store`, `Thumbs.db`, swap and backup files such as `*.swp` and `*~`, `.idea/`,
  `.vscode/`), so `fiden gate ... > gate.log` in the project does not drop the cache; a file you
  commit always counts, whatever its name. The model is part of the config or the code, so put it in one
  of them; installed packages and environment variables are not, so pin them in the config or a
  declared `code_version`. A gate's base side reuses the base runs any earlier gate, `eval` or
  optimizer made, and a test set with one new case runs only that case. Runs that did not happen (a
  usage limit, a scorer error) are never cached. Raising `--trials` reuses the trials already made
  and makes only the new ones; the project's name is not part of any key. When a run of the same
  config, case and trial was cached but something it is keyed on moved since, the timing line says
  so, and names the files that moved, once: `303 runs made before were not reused: code version
  918887a…, now 2355bbd… (README.md changed)`. A declared
  `code_version` built from `git_head()` moves with every commit, a docs edit included; declare
  one from the agent's own source if commits elsewhere in the repository should keep its runs. Within `fiden optimize`, a reused run is still
  charged to `--max-runs`, once per run, so a search's reach does not depend on what the cache held.
  Cache files from earlier fiden versions are read and copied in on first use.
- **Runs and scoring overlap.** Agent runs go to `runs` workers (`--concurrency N`, or the project's
  `workers`), and each finished run is scored on a scoring pool while the next one runs. With one
  worker, everything stays in the calling thread. Model calls have one limit per provider:
  `claude-code` 4 (`$FIDEN_CLAUDE_CODE_WORKERS`), `anthropic`, `openai` and `fiden` 16, and `local` 8
  (an OpenAI-compatible server on localhost). Set them in `fiden.toml`, or with
  `$FIDEN_CONCURRENCY_<PROVIDER>`, which wins:

  ```toml
  [concurrency]
  runs = 4          # agent runs at once
  anthropic = 8     # model calls at once, per provider
  local = 2
  ```

  A rate limit (HTTP 429/529, a Claude rate-limit message) halves the provider's limit, and it grows
  back by one after as many successes as the limit. Usage limits still wait for their reset
  ([Usage limits](cost.md#usage-limits)). Judge verdicts are cached in `.fiden/verdicts.sqlite` by the
  judge's fingerprint and exactly what it was given.
- **A paired-v1 gate stops once its verdict is certain** (`exact`, paired-v1's default; a paired-v2
  gate stops early only with its own `--sequential` looks, see [the paired-v2
  design](#the-paired-v2-design)). The candidate's test
  groups run in a random order fixed by a seed, 4 groups at a time. After each batch fiden asks
  whether the full gate's improvement test (CI lower bound and exact sign test) would pass even if
  every remaining group scored zero, or fail even if every one scored perfectly. Nothing else stops
  a gate: not the share of groups worse (fiden 0.1 stopped on it, which on a flaky agent stopped real
  gains), and not "case regressions", which is decided on the cases that ran. Both tests can only
  improve as a difference rises (the bootstrap's resampled positions do not depend on the
  values), so filling the rest with the worst or best case bounds every possible completion. When
  either holds, the rest are not run. When the checks could not pass, the guards are skipped too,
  and the verdict is INCONCLUSIVE ("could not pass"), unless the groups run already show the change
  worse (the CI's upper bound below 0 with a significant sign test), which is REJECTED. It is
  ACCEPTED exactly when the full gate would accept; the reported delta and CI cover the groups run. A candidate score above both 1 and the base's
  top score switches stopping off, since the best case is then unknown.
- **`--sequential` stops sooner on clear evidence.** This opt-in group-sequential rule also accepts
  when the wins among the groups run reach a boundary. The boundary is an O'Brien-Fleming
  alpha-spending sign test: exact under the null that each group that changed is a fair coin, with
  the boundaries at the looks chosen so that crossing any of them has chance at most `alpha` in all.
  The CI over the groups run must also clear the margin. It rejects when an always-valid e-process shows the candidate is worse.
  It stops as INCONCLUSIVE when the exact rule above says the full gate could not pass. **What it guarantees:** a false
  accept (a candidate no better than the base) has chance at most `alpha`, the same as the fixed
  gate. **What it does not:** it can accept a candidate the full-data gate would reject: later groups
  could have been losses. `--no-early-stop` runs every group.

  Simulated with `scripts/sequential_sim.py` (paired binary scores, 2 trials, 75% hard cases, batches
  of 4; A/A is the candidate equal to the base config):

  | scenario (gates) | fixed gate accepts | `exact`: groups run | `--sequential` accepts | … where the fixed gate rejects | `--sequential`: groups run |
  |---|---|---|---|---|---|
  | A/A, 10 groups (10,000) | 0.17% | 63% | 0.18% | 0.01% | 63% |
  | A/A, 20 groups (10,000) | 1.29% | 75% | 1.39% | 0.10% | 75% |
  | A/A, 37 groups (10,000) | 1.87% | 83% | 2.50% (95% upper 2.82%) | 0.65% | 82% |
  | A/A, 80 groups (10,000) | 2.30% | 88% | 3.38% (95% upper 3.75%) | 1.20% | 88% |
  | better by 0.20, 37 groups (2,000) | 69.90% | 92% | 73.05% | 3.65% | 80% |
  | better by 0.35, 37 groups (2,000) | 98.15% | 81% | 98.10% | 0.15% | 62% |
  | better by 0.50, 37 groups (2,000) | 99.95% | 71% | 99.95% | 0.00% | 52% |
  | better by 0.35, 80 groups (2,000) | 100.00% | 70% | 100.00% | 0.00% | 41% |
  | worse by 0.20, 37 groups (2,000) | 0.20% | 75% | 0.25% | 0.05% | 75% |
  | better by 0.35 on some, worse by 0.20 on others, 37 groups (2,000) | 84.05% | 87% | 85.70% | 2.25% | 73% |
  | the same mixed change, 80 groups (2,000) | 99.40% | 77% | 99.40% | 0.05% | 51% |

  `exact` gave the fixed gate's verdict in every one of the 78,000 simulated gates. The full grid
  (n = 10 to 80, effects 0.1 to 0.7) is `python scripts/sequential_sim.py`.

  With fiden 0.1's limit on the share of groups worse, the fixed gate accepted the better-by-0.20
  change 52% of the time and the mixed change 38% (80 groups: 41%); those losses were chance, or
  outweighed by the gains, and the share limit read them as harm. **`--sequential` can still accept
  what the full gate would not** (the "where the fixed gate rejects" column): a few early wins can
  clear the boundary before later losses show, most often on a change that helps some cases and hurts
  others. A/A false accepts stay under `alpha` all the same.

  Replayed from the cache of a CrewAI case study's three head-to-head gates (37 test groups, 2
  trials; all ACCEPTED in full), `exact` gave the same three verdicts after 28 groups, and
  `--sequential` after 16, 24 and 16.

## The paired-v2 design

paired-v2 is the gate's default design since fiden 0.2: it plans its runs from stored ones and
decides with permutation tests. How often each design accepts no change, a regression and a real
gain on seven real test sets is in [How accurate the gate is](../concepts/gate-statistics.md#how-accurate-the-gate-is). The design fiden 0.1 used by default is **paired-v1** (the base
config first, from the cache when it can, then the candidate in batches with the early stopping
above, decided by the bootstrap CI and sign test); pass `fiden gate --design paired-v1` (or
`[gate] design = "paired-v1"`) to reproduce an earlier gate. `--design default` is refused with a
message saying which one is meant. Why the default changed: on simulated gates dealt from four
agents' stored runs paired-v2 holds its 5% level and needs about half the effect for 80% power. Early
stopping (`exact`, `--sequential` above) is paired-v1's; paired-v2 stops only with its own
`--sequential` looks. Two other differences from paired-v1: with no stored base runs, paired-v2 runs
both arms before it can tell that no change could pass the test split (paired-v1 runs the base first
and then skips the candidate), and its test spends the gate's whole alpha, so a re-gate of the same
candidate on fresh runs (new code, more trials) has none left. A re-gate on the same code reads the
earlier runs, and that look's verdict, from the cache; after a commit, see [Re-gating after a
commit](#re-gating-after-a-commit). Every choice below is made before the first run, and `gate.json`, `gate_run.json`,
`report.md` (its Design section) and the `DESIGN` lines record it: the settings, each case's class
and trials, the sentinel cases, the group order, the looks, and what the drift check found.

```toml
[gate]
design = "paired-v2"
must_pass = ["category:adversarial"]   # tags whose significant regressions reject on their own
min_trials = 2                         # per arm, for a steady case
max_trials = 5                         # per arm, for the most variable case and every must-pass case
# budget = 400                         # fresh runs, both arms (default: cases x trials x 2, paired-v1's)
# pool = true                          # pool stored base runs behind the drift check (default: off)
# harm_alpha = 0.025                  # the level for "shown worse" (REJECTED; default: half of alpha)
# sentinels = 30, regression_q = 0.10, max_regressions = 1, looks = 3, seed = 0, draws = 20000
```

- **Allocation from stored runs only.** Each case's base pass rate is the empirical-Bayes posterior
  mean over the stored runs of the base config on it (any command, any code version) that the gate
  will not pool. A run either classifies its case or is compared, never both: an allocation that
  read the base runs it then compares against favours whichever way they fell (a case that passed
  its three stored runs by luck is called steady and keeps those passes in its base), and in the
  simulation below that raised false accepts to 8% at alpha 5%. A *steady* case (posterior
  p(1 - p) < 0.1) gets `min_trials` per arm, a *mixed* one Neyman allocation up to `max_trials`, a
  must-pass case `max_trials`, and a case nothing classifies the project's trials (at least
  `min_trials`). Every case gets at least one candidate run. The plan fits a `budget` of fresh runs,
  both arms, by default what paired-v1 would make (cases x trials x 2): mixed cases are cut
  back first, then every other case down to one candidate run. Must-pass cases are never cut: a
  must-pass case cut to one run per arm could never show a significant regression, so a budget that
  cannot pay for their `max_trials` is exceeded by what they need, and a DESIGN line says so
  (`plan: budget 640, planned 660: must-pass cases are never cut (50 runs)`). So paired-v2 plans
  more runs than paired-v1 only for must-pass cases, or when you set a budget.
- **Stored base runs can be pooled, behind a drift check (opt-in, `pool = true`).** Pooling is off
  by default because the drift check is weak: in the simulation below, when the stored runs came
  from a base 0.15 worse on every case, 30 sentinels caught it about a quarter of the time and 73 to
  80% of A/A gates were falsely accepted. Turn it on only when the base's environment cannot have
  moved since the stored runs were made. Stored runs under exactly this gate's run key are more
  trials of the same base; each such case still gets one fresh base run. Drift is a
  property of the config's environment (a provider's model update, live data), so it is checked on
  a sample: `sentinels` cases (30, seeded) get one extra fresh base run, the sentinel, compared with
  their stored runs by a within-case permutation test (directional and omnibus, Bonferroni at 5%).
  On drift the stored runs are dropped and the gate says so. Sentinels are never compared, so the
  base the gate compares against was not used to decide to pool it.
- **Interleaved runs.** Each case's base and candidate runs are made next to each other, the arm
  that goes first alternating from case to case, so drift during the gate reaches both arms. Runs go
  to the project's `workers` (`--concurrency`). A run spoiled by a rate limit or an overload halves
  the runs in flight and is made again after a backoff (4 tries); it is never scored as a failure.
- **Stratified permutation test.** The improvement test relabels each case's runs between the arms
  (20,000 seeded draws) and compares the mean of the groups' differences with its distribution,
  one-sided at the gate's alpha; the confidence bounds invert the same test. With one run per arm
  it is the sign-flip test, but unlike a sign-flip test on group differences it stays exact when the
  base has more runs than the candidate, as pooling gives it (the sign-flip test falsely accepted
  6.25% at alpha 5% on 2-vs-6 runs of 95% cases). paired-v1's bootstrap CI is still reported. The
  same test mirrored shows a candidate worse (REJECTED) at `harm_alpha`, half the gate's alpha
  (0.025) by default: a false "worse" kills a change that may be fine, and a change shown neither
  better nor worse already fails a CI gate (INCONCLUSIVE).
- **Regressions.** Each case gets an exact one-sided test (Fisher's on pass/fail). Over all cases,
  Benjamini-Hochberg at `regression_q` (0.10) flags the cases that got worse, and the candidate is
  rejected when more than `max_regressions` (1) are flagged, or `max_regression_share` of them. Each
  `must_pass` tag is its own Holm family at the gate's alpha, where any significant regression
  rejects.
- **Group-sequential stopping** (`--sequential`): 3 looks at equal shares of the groups (must-pass
  groups first, then the sentinel cases' groups, in a seeded order), O'Brien-Fleming-type alpha
  spending on the same relabellings at every look, and a non-binding futility bound (z at or below
  -0.5 at the first look, 0 at the second). Without `--sequential` every group runs.

**A code change** (`fiden gate --base REF --head REF`, paired-v2 by default): the base
arm runs in the base commit's checkout and the candidate arm in the head's, one interleaved schedule
run for run, each side through one subprocess kept up in its checkout for the whole schedule (it
loads the project and builds each config's agent once). The plan reads the base side's stored runs
only; every output, the head's included, is scored by the base side's scorer; the head spends one
look; the result cache keys each side's runs on its own code. `--candidate config.json` sets the
config the head's code runs.

**In `fiden optimize`, `fiden improve` and `fiden loop`** the gate uses `[gate]` too (or
`--design`): `optimize`'s final gate, on a config winner and on a code winner (`--proposers code`)
alike, each `improve` step's component gate, and the gate of each `loop` search (a `fiden worker`
job runs the machine's own design: a job's params cannot change it). `--estimate` and `improve
--plan` count the gate's runs as the design plans them. `--continue` re-decides with paired-v1's
e-process (it counts groups better and worse).

Simulated with `scripts/gate_v2_sim.py` (1,000 relabellings per test; accept rates with 95% Wilson
intervals; "runs" are the fresh runs a gate makes, both arms, on average). The tables measure
pooling and the uncapped rule, so they run with `pool = true` and no budget (the script's defaults;
`--no-pool` and `--budget` give paired-v2's own). Each case has 3 stored base
runs of an earlier code version, which classify it, and 3 under the gate's run key, which are pooled;
the default design's columns run 1 or 3 fresh trials per arm. On the HOF eval's own per-case rates
(`--hof`, the 101 test cases of `gate-luna-t3`, rates from every stored run of its base and
candidate configs, read-only):

| scenario | gates | default T=1 (202 runs) | default T=3 (606 runs) | paired-v2 | paired-v2 runs | paired-v2 seq | seq runs | drift found |
|---|---|---|---|---|---|---|---|---|
| A/A | 2,000 | 1.80% (1.3%-2.5%) | 0.05% (0.0%-0.3%) | 4.80% (3.9%-5.8%) | 504 | 4.60% (3.8%-5.6%) | 395 | 2.5% |
| A/A, only pooled runs stored (nothing classifies) | 2,000 | 1.80% (1.3%-2.5%) | 0.05% (0.0%-0.3%) | 4.80% (3.9%-5.8%) | 440 | 4.85% (4.0%-5.9%) | 347 | 2.7% |
| A/A, nothing stored | 500 | 2.60% (1.5%-4.4%) | 0.20% (0.0%-1.1%) | 5.00% (3.4%-7.3%) | 614 | 5.00% (3.4%-7.3%) | 442 | 0.0% |
| A/A, stored base drifted +0.15 | 500 | 2.60% (1.5%-4.4%) | 0.20% (0.0%-1.1%) | 72.80% (68.7%-76.5%) | 636 | 74.60% (70.6%-78.2%) | 512 | 25.6% |
| fix 0.2 of failing runs | 500 | 22.00% (18.6%-25.8%) | 6.00% (4.2%-8.4%) | 75.60% (71.6%-79.2%) | 505 | 76.00% (72.1%-79.5%) | 448 | 2.0% |
| fix 0.35 of failing runs | 500 | 51.80% (47.4%-56.1%) | 32.60% (28.6%-36.8%) | 98.80% (97.4%-99.4%) | 505 | 98.80% (97.4%-99.4%) | 400 | 2.0% |
| the real candidate's rates | 500 | 1.80% (0.9%-3.4%) | 0.00% (0.0%-0.8%) | 16.20% (13.2%-19.7%) | 505 | 15.20% (12.3%-18.6%) | 397 | 2.0% |

On the synthetic profile (`python scripts/gate_v2_sim.py`):

| scenario | gates | default T=1 (202 runs) | default T=3 (606 runs) | paired-v2 | paired-v2 runs | paired-v2 seq | seq runs | drift found |
|---|---|---|---|---|---|---|---|---|
| A/A | 2,000 | 1.65% (1.2%-2.3%) | 0.25% (0.1%-0.6%) | 5.15% (4.3%-6.2%) | 453 | 5.20% (4.3%-6.3%) | 335 | 2.3% |
| A/A, only pooled runs stored (nothing classifies) | 2,000 | 1.65% (1.2%-2.3%) | 0.25% (0.1%-0.6%) | 3.90% (3.1%-4.8%) | 440 | 3.95% (3.2%-4.9%) | 323 | 2.1% |
| A/A, nothing stored | 500 | 1.00% (0.4%-2.3%) | 0.60% (0.2%-1.7%) | 3.40% (2.1%-5.4%) | 614 | 2.60% (1.5%-4.4%) | 452 | 0.0% |
| A/A, stored base drifted +0.15 | 500 | 1.00% (0.4%-2.3%) | 0.60% (0.2%-1.7%) | 76.80% (72.9%-80.3%) | 531 | 80.40% (76.7%-83.6%) | 412 | 21.8% |
| fix 0.2 of failing runs | 500 | 33.20% (29.2%-37.4%) | 18.40% (15.2%-22.0%) | 93.80% (91.3%-95.6%) | 454 | 92.60% (90.0%-94.6%) | 359 | 2.8% |
| fix 0.35 of failing runs | 500 | 76.80% (72.9%-80.3%) | 58.60% (54.2%-62.8%) | 100.00% (99.2%-100.0%) | 454 | 100.00% (99.2%-100.0%) | 324 | 2.8% |
| the real candidate's rates | 500 | 24.60% (21.0%-28.6%) | 8.20% (6.1%-10.9%) | 83.80% (80.3%-86.8%) | 454 | 82.80% (79.2%-85.9%) | 379 | 2.8% |

- **The level holds.** A/A false accepts are at alpha (4 to 5%) in every A/A row without drift.
  The default design is far below alpha (0.05 to 2%) because it also needs the CI and few
  regressions, which is also why it has so much less power: on HOF rates, fixing a fifth of the
  failing runs is accepted 76% of the time by paired-v2 against 6% by the default design at 3 trials,
  with 505 runs against 606, and 448 with `--sequential`.
- **Drift is the risk.** If the stored base runs came from a base that has since got better by 0.15
  on every case, 30 sentinels catch it about a quarter of the time and the pooled base makes 73 to
  77% of A/A gates accept. With every case a sentinel (`sentinels = 101`) the fixed design catches it
  84% of the time and falsely accepts 19%; with `--sequential` the check runs after the first look,
  on a third of them, and false accepts stay at 77%. This is why pooling is off by default.
- **The real luna gate** (101 cases, 3 trials, 606 runs, REJECTED): from the 202 base runs stored
  before it (another code version, so they classify but are not pooled), paired-v2 would have planned
  656 fresh runs (40 mixed cases at up to 5 trials, 59 steady at 2, 2 must-pass at 5), 543 had they
  been under the gate's run key, and about 400 with `--sequential` (the simulated mean on its rates).
  With the default budget (606, the default design's) the fixed plan is cut back to 606.
  On the gate's own runs its statistic gives +0.041, p = 0.073: rejected at 5%, like the default.

Each mode counts as one look in the test-set ledger. `max_runs` replays the deterministic stop on
cached runs, so a gate run before costs nothing again. Every gate and optimize report (`fiden gate`'s
`STOP` and `TIME` lines, `gate.json`, `run.json`, `report.md`'s Time section) has the breakdown:
wall time per phase, runs made and reused, judge calls made and cached, runs at once, and each
provider's calls, peak and throttles:

```
STOP  stopped after 8 of 20 test groups: the fixed gate's improvement test must pass: it passes even if every remaining group scored zero (order seed 0, 4 groups per look)
TIME  gate: base: 0.0 s; 20 runs (0 made, 20 reused)
TIME  gate: candidate: 5.6 s; 8 runs (8 made, 0 reused); 2.0 runs at once on average (peak 2)
TIME  model calls via claude-code: 8, at most 2 at once (limit 2)
```

## Re-gating after a commit

A config change re-gated after a commit is the same candidate on the same test set, and it spends
from the same alpha budget: if a commit bought a fresh look, a stream of trivial commits would buy
fresh chances at the threshold. Under paired-v2 one look spends all of it. The code version is the
whole repository, though, so a README fix, a CI edit or a rebase onto a docs commit is new code, and
in the CI template (which keeps `.fiden/cache` between pushes) every push of a pull request is such
a re-gate. fiden tells the cases apart by what the accepted look's runs read (`fiden.evals.carry`):

- **Nothing the runs read moved: the verdict carries.** While a gate runs, fiden watches which of
  the project's files the process opens, imports and lists (an audit hook, from before the project
  loads). When the candidate's latest decided look was ACCEPTED and every file that moved since is
  one those runs did not read, on the same test set, recordings and fiden version, the gate is
  ACCEPTED without a run, spends nothing, and says what moved: `ACCEPTED: carried from this
  candidate's ACCEPTED look of 2026-12-31 14:29 UTC (Δ +1.000 over 13 groups): what moved since
  (README.md changed, docs/usage.md added) is nothing its runs read; nothing was run`. A file added or removed counts when it is an entry of a directory the runs listed (an
  agent that globs `prompts/*.md`), or a name the import system looked a module up by (a new
  `json.py` beside the agent).
- **Something the runs read moved: it does not.** An edited agent module, a prompt file the agent
  reads, or a rebase that brings either is the change on new code, which no look has judged. The
  gate is INSUFFICIENT_EVIDENCE (exit 3) and names the files. The honest options: take those edits
  out of the change, and the earlier verdict carries again; or judge the change on a new test set,
  of cases not grown from this one. Merging on the earlier verdict anyway is a person's call, not
  the gate's.
- **fiden could not watch: nothing carries.** Runs that started a subprocess or a fork (a tool that
  calls git, the `claude` CLI behind a claude-code model, a worker in another language), runs read
  from the cache instead of made in that look, a gate run from Python rather than the `fiden`
  command, or another fiden version: what those runs read is not known, and the gate says which of
  these stopped it. Not seen either: a compiled library that opens files itself (a Rust tokenizer,
  a memory-mapped weights file) and a bare `os.path.exists` check; pin such files in the config or
  a declared `code_version`.

Under paired-v1, whose looks spend less than the whole alpha, the same rule comes first: an ACCEPTED
look that carries is carried, not looked at again (`--run-anyway` looks again).
