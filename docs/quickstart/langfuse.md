# Quickstart: Langfuse

You have traces and scores in Langfuse (Cloud or self-hosted, v4 API). Ten minutes, no agent code.

```bash
pip install git+https://github.com/sonnysideupp/fiden
export LANGFUSE_PUBLIC_KEY=pk-lf-... LANGFUSE_SECRET_KEY=sk-lf-...
export LANGFUSE_HOST=https://us.cloud.langfuse.com     # your region or server; EU Cloud is the default

fiden doctor                       # the keys are found (names only are printed)
fiden start --since 7d             # failure types, judge trust, power, replay coverage
fiden start --feedback thumbs      # when traces carry several scores: the one that means pass/fail
```

`fiden start` reads observations and scores through the public API at the platform's rate limit and
keeps everything in `.fiden/start/`. Nothing is written to Langfuse.

## Recheck an experiment

A dataset run compares two prompts and the dashboard shows a gain. Check it:

```bash
fiden verify "langfuse:prompt v4" "langfuse:prompt v5"   # experiment names, or experiment ids
```

Runs are paired by dataset item. Every score both experiments carry is checked with the default
gate's own test (paired-v2's one-sided permutation test, per-case regression checks); the verdict
says whether the gain is shown, and how many items an experiment would need to show a gain that
size.

## Next

- Turn failures into reviewed tests: `fiden import langfuse --since 7d --feedback thumbs`, then
  `fiden tests draft --failed --llm SPEC` and `fiden review` ([Ground truth](../guides/ground-truth.md)).
- Wire the agent up so fiden can gate a change: `fiden init --auto --llm SPEC`
  ([Your own agent](../guides/your-agent.md)).
- Send verdicts back as Langfuse scores: `fiden push langfuse` ([Writing results back](../guides/writing-back.md)).
- Everything the importer reads: [Trace platforms](../integrations/platforms.md#langfuse).
