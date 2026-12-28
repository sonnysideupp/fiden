# Quickstart: LangSmith

You have runs and feedback in LangSmith. Ten minutes, no agent code.

```bash
pip install git+https://github.com/sonnysideupp/fiden
export LANGSMITH_API_KEY=lsv2_...
export LANGSMITH_PROJECT=support-bot          # the tracing project to read (default: "default")
# export LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com   for the EU region or self-hosted

fiden doctor
fiden start --since 7d
fiden start --feedback correctness            # pick the feedback key that means pass/fail
```

Root runs become traces, child runs their spans, and feedback their scores, with the evaluator's
comment kept as the reason.

## Recheck an experiment

An experiment in LangSmith is a tracing project whose runs name a dataset example. Compare two:

```bash
fiden verify langsmith:support-baseline-1a2b langsmith:support-candidate-3c4d
```

Runs are paired by `reference_example_id`. See [First verdict](../guides/first-verdict.md#fiden-verify)
for what the output means.

## Next

- `fiden import langsmith --since 7d --feedback thumbs` keeps the traces for the rest of fiden.
- `fiden init --auto --llm SPEC` wires a LangChain or LangGraph agent up
  ([LangGraph quickstart](langgraph.md)).
- Everything the importer reads: [Langfuse, LangSmith, Phoenix and OpenTelemetry](../integrations/platforms.md#langsmith).
