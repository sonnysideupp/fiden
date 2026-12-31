# Comparing base and candidate, case by case

Every gate prints the comparison after its checks, and `fiden gate --out DIR` keeps it:
`gate.json`, `gate_run.json` (each run's score, timing, cost, replay counts and span outline),
`report.md`, and `report.html`. `fiden compare DIR` reads a saved gate back:

```
fiden compare gate                                  # regressions first
fiden compare gate --sort delta --only tradeoffs    # --sort regressions|delta|case
fiden compare gate --html again.html --md again.md  # --only regressions|improvements|tradeoffs
```

Cases are matched by id and their trials collapsed: the base and candidate columns show passes over
trials (`1/2`) or the mean score. Each case gets one class, its score first: **Regression** (the
score dropped, however fast or cheap the run was), **Improvement** (the score rose), **Tradeoff**
(the same score at a different latency or cost, either way), **Tie**, so "N regressions" counts
only cases whose score dropped; and three that are not comparisons at all: **Not run** (an early-stopped gate skipped its
group), **Unscored**, and **Replay miss** (a replayable call ran live). Any score difference
counts; latency counts past ±25% and 50 ms, cost past ±10%. Every class has a symbol as well as a
color (▼ ◆ ▲ = ↯ ? ·), in every renderer.

The aggregate is the gate's own: under paired-v2 (the default) the test score's delta with the
stratified permutation test's p and one-sided bounds, the statistic the verdict was decided on;
under paired-v1 the paired-bootstrap interval and the one-sided sign test. The better / worse group
counts are shown for the test score, each guard, each cost metric and each case tag with two or more
groups, and guards, costs and tags carry their paired-bootstrap interval. A case row has no interval
of its own, and the reports say so. An early-stopped gate names the groups that ran and the ones
that did not, and states that the delta, interval and sign test cover only the groups that ran. An
inconclusive or rejected gate says why.

- **The terminal** shows the summary, then the case table (15 rows in `fiden gate`, all in
  `fiden compare`; `--limit N`). Color only on a terminal, and never with `NO_COLOR`.
- **The pull-request comment** (`--comment`) leads with the verdict and the statistics, then the
  regressions table (every case whose score dropped); tradeoffs,
  improvements, groups not run, tags, checks and the change are folded in `<details>`. It is cut to
  stay under GitHub's 65,536-character limit, with a pointer to `report.html` for the rest. It holds
  case ids and numbers, never inputs or outputs; every outside string is escaped, `@` mentions are
  defused and emails and other `[privacy]` kinds are redacted.
- **`report.md`** has every case row, the groups, tags, checks, the change and the time breakdown.
- **`report.html`** is one self-contained file: no external assets or libraries, light and dark
  themes from the system setting (or the theme button), a sticky header with the verdict and the
  interval, filter chips by class, a search box, sortable columns, and per case an expandable panel:
  each trial's scores, latency, tokens, scorer detail, error and span outline, and a word- or
  character-level diff (base → candidate, expected → base or expected → candidate), inline or side
  by side. It holds each case's input and outputs, so it stays a local file: share the comment or
  `report.md` instead. Everything in it is escaped; the case data sits in a JSON block that cannot
  close its script tag.

`fiden optimize --out DIR` writes the same `report.html` next to its `report.md`, whose gate section
gets the case table.
