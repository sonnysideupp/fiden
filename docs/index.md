# fiden

Improve a production AI agent with changes that are **proven before they merge**.

fiden records what your agent does, finds the ways it fails, proposes config and prompt changes, and
accepts one only if it wins on cases the optimizer never saw, without regressing anything you guard.
Everything runs on your machine or in your CI. Traces stay in your own storage.

```
trace ──► re-run failures ──► cluster what repeats ──► propose (train) ──► select (validation) ──► gate once (test + guards) ──► PR comment
```

## The first ten minutes

No agent code needed. Each step reads what you already have:

```bash
pip install git+https://github.com/sonnysideupp/fiden   # `pip install fiden` from the first PyPI release
fiden start --demo        # a first verdict on bundled traces: no keys, no network
fiden start               # your own traces (Langfuse, LangSmith, Phoenix or Braintrust keys in the env)
fiden doctor              # what is set up, what is missing, and the fix for each
fiden verify A B          # recheck an A/B you already ran: is that +6 pts real?
```

[First verdict](guides/first-verdict.md) explains each line of their output. Then pick a quickstart:
[Langfuse](quickstart/langfuse.md), [LangSmith](quickstart/langsmith.md),
[Phoenix](quickstart/phoenix.md), [Braintrust](quickstart/braintrust.md), [LangGraph](quickstart/langgraph.md),
[plain Python](quickstart/python.md) or [TypeScript](quickstart/typescript.md) (fiden's TypeScript SDK; agents in
other languages send [OpenTelemetry](integrations/otel.md)).

## What fiden checks before it says "better"

- [Gate statistics](concepts/gate-statistics.md): a stratified permutation test on case groups,
  never single runs, decided in one look at the full alpha, with per-case regression tests beside
  it; and power, before anything is spent.
- [The test-set ledger](concepts/test-set-ledger.md): a test set is good for a limited number of
  looks.
- [Replay fidelity](concepts/replay-fidelity.md): runs replay recorded tool calls, and a gate with
  too many live calls gives no verdict.
- [Where errors come from](concepts/errors.md): each run's error is a tool's, the model's, the
  harness's or infra's; rate limits and outages are never counted as evidence.
- [Judge audit](concepts/judge-audit.md): whether the judge saw what the agent saw, with or without
  labels.
- [Blame](concepts/blame.md): which agent in a crew caused a failure, by swapping in known-good
  output.

[Why the evidence holds](concepts/why.md) puts these together.

## Status

Early (0.2; what changed is in the
[changelog](https://github.com/sonnysideupp/fiden/blob/main/CHANGELOG.md)). What has been measured is
in these pages, including what did not work: on τ-bench retail, an agent's failures turned out to be
chance or quirks of the answer key, and the gate rejected the only candidate change. Planned work is in
the [roadmap](roadmap.md). Issues and reports of runs on real agents, good or bad, are the most useful
contribution. Apache-2.0.
