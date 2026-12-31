# First verdict: start, doctor, verify

Three commands work before you write any fiden code. None of them sends your traces anywhere: they
read from your platform or a file, compute locally and write to `.fiden/`.

## fiden start

```bash
fiden start --demo                       # bundled traces of a support agent
fiden start                              # the first platform the environment configures
fiden start langsmith --since 3d         # a named platform, a window
fiden start --traces export.jsonl        # any file `fiden import` reads; fully offline
```

It reads the newest `--limit` traces (500) since `--since` (7 days), saves them to
`.fiden/start/traces.jsonl`, and prints five sections:

- **Verdicts.** Where pass/fail came from: the score most traces carry (`--feedback NAME` picks one;
  below `--threshold` fails), verdicts recorded in the traces, or a judge model you name with
  `--judge SPEC` for unscored traces (at most `--judge-sample`, verdicts cached in
  `.fiden/verdicts.sqlite`, every call through the [privacy filter](../concepts/privacy.md)).
- **Failure types.** The three largest clusters of failures, each with its share, a 95% Wilson
  interval and its evidence, e.g. "after: tool get_account returned 'Error: account acct_19857 not
  found' — in 12/12 failing runs, 0/106 passing".
- **Judge trust (no labels needed).** How many failed verdicts say support was missing although the
  facts their reasons cite are in the agent's tool results. Given the judge's input (`--judge-view
  file.py:fn`, `--project`, or fd.llm_judge's own view), also how much of the evidence the judge was
  shown. See [Judge audit](../concepts/judge-audit.md).
- **Power.** How many case groups these traces make, the smallest fix a gate on them could certify,
  and how many test groups a +5 pt change (`--lift`) needs. See
  [Gate statistics](../concepts/gate-statistics.md).
- **Replay coverage.** How many recorded tool calls a gate could replay, which tools fall short, and
  whether results stop at a size cap. See [Replay fidelity](../concepts/replay-fidelity.md).

It ends with two or three commands to run next. `--json` prints the whole report;
`.fiden/start/report.json` always has it.

Platforms are found from the environment:

| Platform | Needs | Optional |
| --- | --- | --- |
| Langfuse | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | `LANGFUSE_HOST` |
| LangSmith | `LANGSMITH_API_KEY` (or `LANGCHAIN_API_KEY`) | `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` |
| Phoenix | `PHOENIX_COLLECTOR_ENDPOINT` (or `PHOENIX_ENDPOINT`, `PHOENIX_BASE_URL`) | `PHOENIX_API_KEY`, `PHOENIX_PROJECT` |
| Braintrust | `BRAINTRUST_API_KEY`, `BRAINTRUST_PROJECT` | `BRAINTRUST_API_URL`, `BRAINTRUST_ORG_NAME` |

A package can add a platform: expose a `fiden.onboard.platforms.Platform` under the
`fiden.platforms` entry point group, and `start`, `doctor` and `verify` all see it. Braintrust comes in
this way (`fiden.onboard.braintrust`), so the path is exercised by fiden's own install. See
[writing a plugin](../integrations/plugins.md).

## fiden doctor

```
PASS  python: Python 3.13.1, fiden 0.2.0 at .../site-packages/fiden
PASS  platform langfuse: configured (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY set; https://cloud.langfuse.com)
FAIL  models: usable: none (keys checked for presence only); fiden.toml's [draft] llm is anthropic:claude-x
      fix: export ANTHROPIC_API_KEY=...
WARN  test-set ledger: 9 of 10 looks used on this test set (1 left)
      fix: plan new test cases before the next few gates
```

One line per check, each WARN and FAIL with its fix: Python, `fiden.toml`, optional extras, each
platform (a half-configured one fails), model providers, whether the project loads, replay coverage of
the traces file, looks left on the test set, and the result and verdict caches (SQLite's
`quick_check`). Keys are checked for presence only; no value is ever printed. Exit 1 when a check
fails. `--json` for scripts.

## fiden verify

```bash
fiden verify "langfuse:prompt v4" "langfuse:prompt v5"
fiden verify langsmith:exp-baseline-1a2b langsmith:exp-candidate-3c4d
fiden verify phoenix:refunds/baseline phoenix:refunds/candidate
fiden verify braintrust:prompt-v2 braintrust:prompt-v3      # or braintrust:PROJECT/EXPERIMENT
fiden verify baseline.csv candidate.csv  # per-case scores: CSV, JSON, JSON Lines, or trace files
fiden verify --demo
```

```
  correct (scores on 0-1, shown as points)
    your dashboard says +6.0 pts (54.0 -> 60.0, every run)
    fiden: not shown to help (+6.0 pts, one-sided 95% bounds [−4.5, +17.4], permutation p = 0.28)
    7 cases better, 4 worse, 39 the same, of 50 paired
    to show a change this size at 80% power: about 405 paired cases (you have 50)
```

Cases are paired by dataset item, example, record or case id when both sides name them, otherwise
by a hash of the input (`--pair` forces either). Repetitions of a case are its trials (relabelled by
the test, averaged for the counts), a crashed run counts as 0, and cases on one side only are left
out and counted. Every numeric score both sides carry is checked (`--metric` picks one). The
statistics are the gate's own ([Gate statistics](../concepts/gate-statistics.md)): "shown to help"
is what the default gate design, paired-v2, would accept: its stratified permutation test (each
case's runs relabelled between the sides) one-sided under 1 − confidence, with no more than one case
flagged worse by the per-case tests; "shown to hurt" is the same test mirrored, at half the level (the gate's harm level). The paired bootstrap
CI and the better/worse counts are reported beside it. Exit 0 shown to help, 1 shown to hurt, 2 not
shown either way, 4 could not read.
