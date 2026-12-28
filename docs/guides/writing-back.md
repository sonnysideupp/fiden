# Writing results back

fiden's results can land in the tool a team already watches. `fiden push langfuse` writes them to
Langfuse; the design keeps one small interface (`fiden.sinks`: `post_scores`, `post_experiment`,
`post_prompt_version`) so LangSmith, Phoenix and Braintrust can follow. It is opt-in and uses the same
keys as `fiden import langfuse`: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST`,
read from the environment and never printed.

```bash
fiden gate --candidate c.json --out g --push langfuse --push-prompt support/system=system_prompt
fiden push langfuse --run g --prompt support/system=system_prompt --report-url "$PR_URL"   # later, or again
fiden push langfuse --scores traces.jsonl --audit --blame .fiden/blame.json               # production traces
fiden push langfuse --run g --dry-run     # each request with its ids; sends nothing, reads no key
```

What lands where:

- **A gate run becomes two experiments.** These are `fiden-gate-<run>-baseline` and
  `fiden-gate-<run>-candidate`. Each test run is one item, on the same dataset id, so Langfuse's
  compare view lines the two up case by case. Each item carries `fiden.score` and `fiden.verdict` on
  its root observation. The verdict, the confidence interval and the sign-test p are in each
  experiment's metadata. They are also a `fiden.gate` score (`accepted`, `rejected`, ...) on the
  candidate's experiment. Langfuse v4 has no endpoint that creates an experiment, so fiden sends the
  item traces over OpenTelemetry with Langfuse's experiment attributes. They go to the `fiden`
  environment, away from production traffic. `fiden gate --out DIR` keeps the run in
  `DIR/gate_run.json`, which `fiden push --run DIR` reads.
- **An accepted prompt becomes a certified version.** On ACCEPTED, `--prompt NAME=KEY` adds a version
  of the Langfuse prompt `NAME` with the candidate's `KEY` as its text, labeled `fiden-certified`.
  Its commit message names the gate run and the verdict. `config.fiden` holds the evidence: the run,
  the CI, p, the experiment ids and `--report-url`. The rest of `config` is copied from the current
  version, so model settings stay. fiden never sets `production`: promoting the version is your
  step, in Langfuse. The prompt must already exist there. A prompt with anything the `[privacy]`
  filter catches is not written: a certified version is the exact text that was gated.
- **Production traces get fiden's verdicts.** `--scores` takes traces imported from Langfuse and
  writes:
  - `fiden.verdict`: the corrected pass/fail. A person's label wins, then the reference judge's
    majority, then fiden's own scorer.
  - `fiden.judge_disagrees`: whether that correction overturns the evaluator the trace came with.
  - `fiden.audit_flag`: what the judge was not shown (`--audit`, or `--view file.py:fn`), such as
    `judge_missing_input` or `judge_calls_dropped`.
  - `fiden.failure_type`: the failure type.
  - `fiden.blame`: the component whose swap fixed the run (`--blame`).

  With `--component NAME`, the verdicts are about that component's call and land on its
  observation.

Running a push twice changes nothing. Each score's id is derived from what it is about and its name,
with a fixed timestamp, and Langfuse updates a score sent again with the same id and timestamp. An
experiment that is already there is not sent again, and a version certified by the same run is not
added twice. Requests are paced (`--rate`, default 30 a minute) and a 429 waits for its
`Retry-After`. A partly rejected batch (HTTP 207) is reported and not retried. A failed push never
changes `fiden gate`'s exit code: the verdict stands. Missing keys stop the gate before it runs
anything.

fiden writes ids, numbers and short reasons by default, never a run's inputs or outputs
(`--include-content` sends them, capped). Every text it sends goes through the `[privacy]` filter
first. `fiden import langfuse` skips fiden's own `fiden.*` scores and its `fiden` environment, so
fiden never reads its own output back as feedback.
