# Blame: which agent failed

In a crew, an end-to-end failure says something went wrong, not which agent did it. Mark each agent
as a component (`@fd.agent(name="qa")`, or `@fd.component`); the rest builds on recorded runs.

```python
import fiden as fd
from fiden.tracing.recorder import Cassette


class Crew:
    @fd.agent(name="support")
    def draft(self, ticket): ...
    @fd.agent(name="qa")
    def review(self, ticket, draft): ...
    def run(self, ticket):
        return self.review(ticket, self.draft(ticket))


# QA alone: everything before its first call (the support draft, and the draft's tool calls) comes
# from run t, unchanged; QA and whatever follows it run live.
with fd.trace(inputs=t.inputs, cassette=Cassette.upstream(t, "qa")) as again:
    crew.run(ticket)
```

- **Upstream replay.** `Cassette.upstream(trace, name, call=0)` holds fixed every component that
  started before that call, matched by name and exact inputs. Calls after it are downstream: they run
  live and are not replay misses (a manager that delegates back to a held agent works). A replayed
  agent brings its recorded tool calls along, marked `replayed`, so a judge that reads tool results
  sees the same evidence, and costs count only what ran.
- **Cases from one agent's calls.** `fd.evals.cases_from_spans(traces, "qa", which="failed")` gives
  one case per call (or `calls="first"`), with its source case's group and split, so a QA case from a
  test ticket stays in test.
- **Blame by swap.** `fiden blame` re-runs each failing run with one component's output replaced by a
  known-good one and checks whether the run now passes. Known-good comes, in order, from a passing run
  of the same case, a stronger config (`--stronger-config qa:qa_model=sonnet`, or `--stronger sonnet`
  for every component's model parameter), or your fixtures (`--fixtures file.jsonl`, rows of `case`,
  `component`, `outputs`). A component whose output is the run's answer skips the passing source,
  since swapping that in only re-scores the passing answer. Repeated calls are matched by order per
  caller (the k-th call from the manager gets the k-th recorded output from the manager); `--match
  key` matches by exact inputs instead. It reports each component's blame rate with a 95% CI
  (bootstrap over cases), and shared blame: failures no single swap fixes. `--control` adds a plain
  re-run of each held run, so you can read the rates against chance. Cost: one run per (failing run,
  component); `--plan` prints it without running, `--max-runs` caps the runs made (whole failing runs
  are kept together, spread over cases), and the result cache makes a repeat free.
- **Clusters.** `fiden clusters runs.jsonl --blame .fiden/blame.json` labels each failure type with
  its cause, e.g. `[caused by qa (82%, 9 of 11)]`.
- **Optimizing one agent.** `fiden optimize --component qa --component-traces runs.jsonl` searches
  only QA's parameters, on QA's own cases with the upstream replayed. A judge grades QA's output
  against its role: the rubric is drafted from QA's prompt texts and BEHAVIOR.md into
  `.fiden/components/qa/rubric.md` (edit it; it is read from there afterwards), and `fiden judge
  label|calibrate|agreement --component qa` labels and checks it on QA's calls. The base side of every
  split is the recorded runs themselves (`--rerun-base` to run them again). The gate checks QA's test
  cases and adds the end-to-end test set as a guard, which must be non-inferior; that look is counted
  in the end-to-end test set's gate ledger too. `fiden gate --component qa` re-checks a candidate.

On a two-agent CrewAI support crew (Haiku agents, Sonnet judge), `fiden blame` over 37 failing train
runs (74 swap runs) put QA at 59% (CI 39-77%) and the support drafter at 41% (24-57%), with 9 failures
no single swap fixed. Optimizing QA alone with the drafts replayed found one edit of its expected output;
the gate accepted it on QA's test cases (18% to 89%) and on the end-to-end guard (16% to 69%, CI of the
gain +39 to +66 pp). That matched an end-to-end search of the same crew (70%) with 250 runs against 364,
its search runs being QA alone (1.25 model calls a run against 5).
