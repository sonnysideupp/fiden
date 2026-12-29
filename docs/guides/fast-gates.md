# Fast gates

A gate on a cached base and an early stop takes seconds of fiden's time; the rest is your agent.

- **Every run is cached once and reused everywhere.** `.fiden/cache/runs.sqlite` keys each run on
  the case, the trial, the config, the code version, the case's recording, the suite, the scorer's
  fingerprint, the error rules and fiden's version. The code version is the project's declared
  `code_version`, or else a digest of the content of the source your build and scorers load: every
  file git tracks or would track (untracked files that are not ignored included) in their
  repositories, wherever fiden runs from (`fiden.provenance`). So an edited prompt file or helper
  makes new runs, committed or not. The model is part of the config or the code, so put it in one
  of them; installed packages and environment variables are not, so pin them in the config or a
  declared `code_version`. A gate's base side reuses the base runs any earlier gate, `eval` or
  optimizer made, and a test set with one new case runs only that case. Runs that did not happen (a
  usage limit, a scorer error) are never cached. Raising `--trials` reuses the trials already made
  and makes only the new ones; the project's name is not part of any key. When a run of the same
  config, case and trial was cached but something it is keyed on moved since, the timing line says
  so: `303 runs made before were not reused: code version 918887a…, now 2355bbd…`. A declared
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
- **The gate stops once its verdict is certain** (the default, `exact`). The candidate's test
  groups run in a random order fixed by a seed, 4 groups at a time. After each batch fiden asks
  whether the full gate's test checks (CI lower bound, exact sign test, few regressions) would pass
  even if every remaining group scored zero, or fail even if every one scored perfectly. Every check
  can only improve as a difference rises (the bootstrap's resampled positions do not depend on the
  values), so filling the rest with the worst or best case bounds every possible completion. When
  either holds, the verdict is the full gate's, and the rest are not run. On a certain rejection the
  guards are skipped too. The verdict, accept or reject, is always the one the full gate would give;
  the reported delta and CI cover the groups run. A candidate score above both 1 and the base's
  top score switches stopping off, since the best case is then unknown.
- **`--sequential` stops sooner on clear evidence.** This opt-in group-sequential rule also accepts
  when the wins among the groups run reach a boundary. The boundary is an O'Brien-Fleming
  alpha-spending sign test: exact under the null that each group that changed is a fair coin, with
  the boundaries at the looks chosen so that crossing any of them has chance at most `alpha` in all.
  The CI over the groups run must also clear the margin, and losses must stay under the policy's
  share of the groups run. It rejects when an always-valid e-process shows the candidate is worse,
  or when the exact rule above says the full gate must reject. **What it guarantees:** a false
  accept (a candidate no better than the base) has chance at most `alpha`, the same as the fixed
  gate. **What it does not:** it can accept a candidate the full-data gate would reject, mostly
  because it reads "few regressions" over the groups run. `--no-early-stop` runs every group.

  Simulated with `scripts/sequential_sim.py` (paired binary scores, 2 trials, 75% hard cases, batches
  of 4; A/A is the candidate equal to the base config):

  | scenario (gates) | fixed gate accepts | `exact`: groups run | `--sequential` accepts | … where the fixed gate rejects | `--sequential`: groups run |
  |---|---|---|---|---|---|
  | A/A, 10 groups (10,000) | 0.17% | 63% | 0.18% | 0.01% | 63% |
  | A/A, 20 groups (10,000) | 1.29% | 74% | 1.39% | 0.10% | 74% |
  | A/A, 37 groups (10,000) | 1.82% | 74% | 2.47% (95% upper 2.79%) | 0.67% | 74% |
  | A/A, 80 groups (10,000) | 2.26% | 80% | 3.34% (95% upper 3.71%) | 1.20% | 80% |
  | better by 0.20, 37 groups (2,000) | 51.95% | 84% | 61.85% | 10.05% | 73% |
  | better by 0.35, 37 groups (2,000) | 75.80% | 84% | 86.15% | 10.35% | 61% |
  | better by 0.50, 37 groups (2,000) | 90.55% | 82% | 95.90% | 5.35% | 52% |
  | better by 0.35, 80 groups (2,000) | 89.90% | 84% | 95.35% | 5.45% | 44% |
  | worse by 0.20, 37 groups (2,000) | 0.20% | 62% | 0.25% | 0.05% | 62% |
  | better by 0.35 on some, worse by 0.20 on others, 37 groups (2,000) | 37.60% | 77% | 56.60% | 19.00% | 62% |
  | the same mixed change, 80 groups (2,000) | 41.35% | 83% | 62.20% | 20.85% | 58% |

  `exact` gave the fixed gate's verdict in every one of the 78,000 simulated gates. The full grid
  (n = 10 to 80, effects 0.1 to 0.7) is `python scripts/sequential_sim.py`.

  **Use `--sequential` for changes that mostly help.** On a change that helps some cases and hurts
  others, it accepts much more often than the full gate (the mixed rows), because "few regressions"
  is read over the groups run, and a few early wins can clear the boundary before the losses show.
  A/A false accepts stay under `alpha` all the same.

  Replayed from the cache of a CrewAI case study's three head-to-head gates (37 test groups, 2
  trials; all ACCEPTED in full), `exact` gave the same three verdicts after 28 groups, and
  `--sequential` after 16, 24 and 16.

Each mode counts as one look in the test-set ledger. `max_runs` replays the deterministic stop on
cached runs, so a gate run before costs nothing again. Every gate and optimize report (`fiden gate`'s
`STOP` and `TIME` lines, `gate.json`, `run.json`, `report.md`'s Time section) has the breakdown:
wall time per phase, runs made and reused, judge calls made and cached, runs at once, and each
provider's calls, peak and throttles:

```
STOP  stopped after 8 of 20 test groups: the fixed gate's test checks must pass: they pass even if every remaining group scored zero (order seed 0, 4 groups per look)
TIME  gate: base: 0.0 s; 20 runs (0 made, 20 reused)
TIME  gate: candidate: 5.6 s; 8 runs (8 made, 0 reused); 2.0 runs at once on average (peak 2)
TIME  model calls via claude-code: 8, at most 2 at once (limit 2)
```
