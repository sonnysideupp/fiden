# fiden

Improve a production AI agent with changes that are **proven before they merge**.

fiden records what your agent does, finds the ways it fails, proposes config and prompt changes,
and accepts one only if it wins on cases the optimizer never saw, without regressing anything you
guard. Everything runs on your machine or in your CI. Traces stay in your own storage.

```
trace ──► re-run failures ──► cluster what repeats ──► propose (train) ──► select (validation) ──► gate once (test + guards) ──► PR comment
```

## The first ten minutes

Install (macOS and Linux; no sudo, nothing in your shell files):

```bash
curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh
```

It installs fiden with [uv](https://docs.astral.sh/uv/) as a tool in its own environment (and uv
first, if you have none). Run it again to upgrade; `sh -s -- --uninstall` removes it. Or without
installing anything: `uvx --from 'fiden @ git+https://github.com/sonnysideupp/fiden' fiden start --demo`.

To trace an agent with the SDK, add fiden to the agent's own environment. fiden is not on PyPI or
npm yet, so until its first release it installs from this repository:

```bash
uv add 'fiden @ git+https://github.com/sonnysideupp/fiden'       # or: pip install 'fiden @ git+https://github.com/sonnysideupp/fiden'
                                                                 # `uv add fiden` / `pip install fiden` from the first PyPI release
```

For TypeScript, the [quickstart](https://github.com/sonnysideupp/fiden/blob/main/docs/quickstart/typescript.md#2-your-agent)
packs the SDK from a clone (`npm install fiden` from the first npm release).

Then, in your agent's repository, let your coding agent do the wiring:

```bash
fiden setup               # fiden's skills and MCP server for Claude Code, Codex, Cursor, OpenCode
```

and ask it to run **`/fiden-instrument`** (Codex: `$fiden-instrument`): it traces your agent
(with fiden's Python or TypeScript SDK; Go and anything else over OpenTelemetry), runs it, and shows
you the failure types and the system graph. **`/fiden-setup`** then makes fiden able to run the agent, so
a change can be gated.

No agent code is needed to start. Each command reads what you already have, and nothing leaves
your machine:

```bash
fiden start --demo        # a first verdict on bundled traces: no keys, no network
fiden start               # your traces: Langfuse, LangSmith, Phoenix or Braintrust keys, or --traces FILE
fiden doctor              # what is set up, what is missing, and the fix for each
fiden ui                  # your runs live in a local page: spans, tool calls, graph, failures
fiden verify A B          # recheck an A/B you already ran
```

`fiden start` reports the failure types that repeat, whether your judge contradicts the agent's own
tool results, how many cases a gate needs to certify a fix, and how many tool calls are recorded well
enough to replay. `fiden verify` takes two experiments (Langfuse, LangSmith, Phoenix, Braintrust, or
two files of per-case scores) and recomputes the delta with fiden's gate statistics:

```
  correct (scores on 0-1, shown as points)
    your dashboard says +6.0 pts (54.0 -> 60.0, every run)
    fiden: not shown to help (+6.0 pts, one-sided 95% bounds [−4.5, +17.4], permutation p = 0.28)
    7 cases better, 4 worse, 39 the same, of 50 paired
    to show a change this size at 80% power: about 405 paired cases (you have 50)
```

Quickstarts: [Langfuse](https://github.com/sonnysideupp/fiden/blob/main/docs/quickstart/langfuse.md) ·
[LangSmith](https://github.com/sonnysideupp/fiden/blob/main/docs/quickstart/langsmith.md) ·
[Phoenix](https://github.com/sonnysideupp/fiden/blob/main/docs/quickstart/phoenix.md) ·
[Braintrust](https://github.com/sonnysideupp/fiden/blob/main/docs/quickstart/braintrust.md) ·
[LangGraph](https://github.com/sonnysideupp/fiden/blob/main/docs/quickstart/langgraph.md) ·
[plain Python](https://github.com/sonnysideupp/fiden/blob/main/docs/quickstart/python.md) ·
[TypeScript](https://github.com/sonnysideupp/fiden/blob/main/docs/quickstart/typescript.md)

## Then: gate a change

```bash
fiden init --auto --llm claude-code:sonnet                 # read the repo, write a project that loads
fiden eval --repeat-failures 2                             # which failures repeat, which were chance
fiden tests draft --failed --llm SPEC && fiden review      # failing traces -> reviewed tests
fiden optimize --out out                                   # search on train, select on validation
fiden gate --candidate out/config.json --out gate          # judge once on test; keeps the per-case report
fiden compare gate                                         # what changed, case by case, regressions first
fiden gate --base main --head my-branch                    # or certify any change between two commits
fiden improve --traces runs.jsonl --llm SPEC --plan        # a multi-agent system: one component at a time
```

## What makes the verdict hold

- **Train / validation / test, each with one job**, with near-duplicates kept in one split.
  Proposers never see validation or test.
- **A stratified permutation test** on case groups (each case's runs relabelled between the two
  sides), decided in one look at the full 5% level, and **per-case regression tests**
  (Benjamini-Hochberg): a change that breaks cases is not accepted for its average. The design fiden
  0.1 used (a bootstrap CI and a sign test that must agree) is kept as `--design paired-v1`. Before
  spending runs, fiden checks whether the test split could show any change at all.
  [Gate statistics](https://github.com/sonnysideupp/fiden/blob/main/docs/concepts/gate-statistics.md)
- **"Can't tell" comes with a plan**: the cheapest added evidence that would decide, with its cost,
  and a continuation that keeps the error rate. [To a verdict](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/to-a-verdict.md)
- **A test-set ledger**: each test set is good for a limited number of looks.
  [The ledger](https://github.com/sonnysideupp/fiden/blob/main/docs/concepts/test-set-ledger.md)
- **A sealed gate for coding agents**: `fiden seal migrate` moves the held-out cases out of the
  repository, where the agent proposing changes could read them, into a store only the gate's own
  process reads. Agents get a verdict and a coarse reason, never scores. A query budget, a margin
  over the champion, an audit set and tamper checks keep the verdict from being overfit.
  [The sealed gate](https://github.com/sonnysideupp/fiden/blob/main/docs/concepts/sealed-gate.md)
- **Replayed tool calls**: a gate with too many live calls gives no verdict.
  [Replay fidelity](https://github.com/sonnysideupp/fiden/blob/main/docs/concepts/replay-fidelity.md)
- **Tool failures apart from the agent's**: every run's error is classed (tool, model, harness,
  infra, ...), and rate limits and outages never count as evidence.
  [Where errors come from](https://github.com/sonnysideupp/fiden/blob/main/docs/concepts/errors.md)
- **A tamper check** on the test cases, the scorer and every guard suite.
- **A judge that is checked**: against human labels, and, without labels, for whether it saw what
  the agent saw. [Judge audit](https://github.com/sonnysideupp/fiden/blob/main/docs/concepts/judge-audit.md)
- **Drift alarms that hold under repeated looks**: production traffic sampled and judged, with
  anytime-valid intervals; in simulation, under 0.5% false alarms per epoch where re-running a
  z-test at every look gives about 20%.
  [Monitoring](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/monitoring.md)
- **Blame by swap**: which agent in a crew causes a failure.
  [Blame](https://github.com/sonnysideupp/fiden/blob/main/docs/concepts/blame.md)

The core is stdlib-only, so it installs into any agent project without conflicts (the TypeScript
SDK, likewise, has no runtime dependencies). Every model is an
adapter (`anthropic:`, `openai:` for any OpenAI-compatible server, `claude-code:`, or your own
class); every model call goes through a PII and secrets filter.

## Documentation

All of it is in [`docs/`](https://github.com/sonnysideupp/fiden/tree/main/docs) (a
[mkdocs-material](https://squidfunk.github.io/mkdocs-material/) site: `mkdocs serve`), with an
[`llms.txt`](https://github.com/sonnysideupp/fiden/blob/main/llms.txt) for coding agents:
[the full workflow](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/workflow.md),
[tracing](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/tracing.md),
[optimize and gate](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/optimize.md),
[ground truth](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/ground-truth.md),
[the system graph](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/system-graph.md),
[post-training a component](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/post-training.md),
[pytest](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/pytest.md),
[production monitoring](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/monitoring.md),
[`fiden setup` and `fiden mcp`](https://github.com/sonnysideupp/fiden/blob/main/docs/guides/mcp.md) for coding agents,
the [TypeScript SDK](https://github.com/sonnysideupp/fiden/blob/main/sdks/typescript/README.md),
[OpenTelemetry](https://github.com/sonnysideupp/fiden/blob/main/docs/integrations/otel.md) and
[HTTP agents](https://github.com/sonnysideupp/fiden/blob/main/docs/integrations/http-agents.md) for other languages,
and the [CLI reference](https://github.com/sonnysideupp/fiden/blob/main/docs/reference/cli.md).

## Status

Early (0.2; what changed is in the
[changelog](https://github.com/sonnysideupp/fiden/blob/main/CHANGELOG.md)). What has been measured
is in the docs, including what did not work: on τ-bench retail, an agent's failures turned out to be
chance or quirks of the answer key, and the gate rejected the only candidate change. Issues and
reports of runs on real agents, good or bad, are the most useful contribution.

## License

Apache-2.0. See [LICENSE](https://github.com/sonnysideupp/fiden/blob/main/LICENSE).
