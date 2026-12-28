# Quickstart: Braintrust

You have logs, experiments and scores in Braintrust. Ten minutes, no agent code.

```bash
pip install git+https://github.com/sonnysideupp/fiden
export BRAINTRUST_API_KEY=sk-...
export BRAINTRUST_PROJECT=support-bot                 # the project to read: a name or an id
# export BRAINTRUST_API_URL=https://api-eu.braintrust.dev   for the EU data plane, or your BYOC URL

fiden doctor
fiden start --since 7d                                 # the project's logs: failure types, judge trust, power
fiden start --feedback Factuality                      # the score that means pass/fail
```

Logs are read through Braintrust's SQL endpoint, whole traces at a time, at the shared limit of 20
requests a minute. A trace's scores are its root's, then its scorer spans'.

## Recheck an experiment

```bash
fiden verify braintrust:prompt-v2 braintrust:prompt-v3        # experiments in BRAINTRUST_PROJECT
fiden verify braintrust:support-bot/prompt-v2 braintrust:support-bot/prompt-v3
```

Runs are paired by the dataset record each one ran (its `origin`); experiments run without a dataset
are paired by input. Experiments fiden wrote (`fiden push braintrust`) are never read as yours.

## Next

- `fiden import braintrust --since 7d --experiments --dataset refunds` keeps logs, experiments and a
  dataset for the rest of fiden.
- `fiden push braintrust` writes verdicts back ([Writing results back](../guides/writing-back.md)).
- Everything the importer reads: [Trace platforms](../integrations/platforms.md#braintrust).
