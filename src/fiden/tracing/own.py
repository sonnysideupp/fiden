"""What `fiden push` writes about a gate run, so that every importer can tell it apart from the agent's
own traffic and skip it: fiden never reads its own output back as traces or feedback.

Each tool's sink also has names of its own (Langfuse: `fiden.*` scores and the `fiden` environment,
`fiden.tracing.langfuse_api`; Braintrust: `fiden_*` scores, `fiden.tracing.braintrust_api`)."""

FIDEN_RUN_KEY = "fiden_run"  # metadata on every experiment and experiment item fiden writes
FIDEN_EXPERIMENT_PREFIX = "fiden-gate-"  # experiment names: `fiden.sinks.records.experiment_id`
FIDEN_DATASET_PREFIX = "fiden-test-"  # the gate's test set as a dataset
