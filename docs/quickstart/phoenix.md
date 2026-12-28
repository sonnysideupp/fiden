# Quickstart: Phoenix

You have spans and annotations in Arize Phoenix (self-hosted or Phoenix Cloud). Ten minutes, no agent
code.

```bash
pip install git+https://github.com/sonnysideupp/fiden
export PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006   # or https://app.phoenix.arize.com/s/my-space
export PHOENIX_API_KEY=...                               # when the server needs one
export PHOENIX_PROJECT=support                           # default: "default"

fiden doctor
fiden start --since 7d
```

Spans follow the OpenInference conventions; span, trace and session annotations become scores, with
their explanations kept as reasons.

## Recheck an experiment

```bash
fiden verify phoenix:refunds/baseline phoenix:refunds/candidate   # DATASET/EXPERIMENT, by name
fiden verify phoenix:RXhwZXJpbWVudDox phoenix:RXhwZXJpbWVudDoy     # or experiment ids
```

Runs are paired by dataset example; repetitions of an example are averaged. When two experiments
share a name, the newest is used.

## Next

- `fiden import phoenix --dataset refunds --experiments` keeps a dataset, its experiments and their
  runs for the rest of fiden.
- Live OTLP instead of the API: `fiden collect --port 4318` ([Tracing](../guides/tracing.md)).
- Everything the importer reads: [Langfuse, LangSmith, Phoenix and OpenTelemetry](../integrations/platforms.md#phoenix).
