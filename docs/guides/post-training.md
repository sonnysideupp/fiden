# Post-training a component

A fine-tuned open model is one more kind of change: the QA role's model becomes `local:qa-qwen3@<digest>`,
and `fiden gate --component qa` judges it on QA's test cases with the end-to-end guard, exactly as it
judges a prompt edit. The model is trained on what passing runs said, from training cases only.

The component's cases, its replayed upstream and the end-to-end guard are the ones
[blame](../concepts/blame.md) and `fiden optimize --component` use; the commands are in the
[CLI reference](../reference/cli.md).

```bash
# 1. rows: QA's model calls in passing train-split runs, plus a teacher's (Sonnet QA) that pass
fiden train export app.py:project --component qa --component-traces runs.jsonl --judge claude-code:sonnet \
    --teacher qa_model=sonnet --teacher-samples 2 --format sft --out data/qa
# 2. a LoRA adapter (MLX on Apple silicon), registered as a local model
FIDEN_MLX_PYTHON=~/venvs/mlx/bin/python \
fiden train run --data data/qa --base mlx-community/Qwen3-8B-4bit --name qa-qwen3 --iters 200 --rank 8
# -> model: local:qa-qwen3@5d1c0e9a2b7f
# 3. the change, gated like any other
echo '{"qa_model": "local:qa-qwen3@5d1c0e9a2b7f"}' > lora.json
fiden gate app.py:project --component qa --component-traces runs.jsonl --judge claude-code:sonnet --candidate lora.json
```

- **Rows.** `--format sft` gives chat rows, `{"messages": [..., {"role": "assistant", ...}]}`: with the
  default `--unit llm`, one per model call inside the component, as that model saw it and answered (a
  ReAct agent's tool-use turns included; calls of a coworker it delegated to and replayed upstream calls
  are left out), so the model is trained on the prompts it will be served. Known-good is a run the
  scorer passed (the component judge, with `--component`): a passing run of the base config, or a run
  of a teacher config (`--teacher KEY=VALUE`, its model swapped for a stronger one). The first teacher
  pass covers every training case, later ones (`--teacher-samples N`) only cases with fewer than
  `--min-per-case` passing calls; `--max-runs` caps them, and cached runs are free. `--format dpo` pairs
  a passing and a failing completion of the same prompt: `{"prompt", "chosen", "rejected"}`.
- **Only training cases, enforced.** `--split` accepts only `train`. Every row goes through one check
  built from the split assignment: its case must be in the train split, the case its run came from must
  be a training case of the end-to-end project, and its group must hold no validation or test case. A run
  of any other case raises `SplitLeak` rather than being skipped. The trainer's own held-out loss uses a
  few train-split groups (`valid.jsonl`), never the validation split.
- **The manifest** (`manifest.json`, next to the rows) records the component and call ids, the cases
  they came from, the groups, the split assignment's fingerprint, the teacher config, the scorer version
  and each file's hash; `fiden train run` refuses rows that changed since. The trained model's record
  (`.fiden/models/NAME/model.json`) keeps the manifest, the job (base model, rank, steps, learning rate)
  and what training reported (time, peak memory, losses).
- **Backends.** `fiden.train.backends.Trainer` is one call, `train(job, out) -> TrainedAdapter` (an
  adapter path plus metadata). Built in: `mlx`, LoRA SFT with `mlx_lm`'s training loop, run in the Python
  that has mlx-lm (`$FIDEN_MLX_PYTHON` or `--python`; fiden's own environment does not need it).
  Unsloth or TRL on a cloud GPU, or an inference host's fine-tuning API, are a class registered with
  `register_trainer` or a `fiden.trainers` entry point ([writing a plugin](../integrations/plugins.md)); none is built in. The mlx backend trains SFT only. `fiden train run` exits 64 when it refuses (rows changed since
  export, an unknown backend, a Python without mlx-lm, free disk under `--min-free-gb`, default 5)
  and 70 when a run started and produced no adapter, with a one-line reason and the log's path
  ([exit codes](../reference/exit-codes.md)).
- **Serving.** `local:<name>` resolves to the registered base model plus adapter, served by
  `mlx_lm.server` on 127.0.0.1 (a free port), started on the first call and stopped at exit; agents and
  roles use it like any model spec (`make_llm`). `local:<name>@<digest>` pins the weights and fails if
  the model was retrained since. Pinned or not, the result cache and a gate key a local model on the
  digest of the weights registered now, so a retrained adapter never reuses the old one's runs.
  `fiden train register NAME --base MODEL` adds a base model with no adapter (for a base-model arm),
  `fiden train serve NAME` serves one in the foreground (`local:NAME@http://127.0.0.1:PORT/v1`), and
  `fiden train models` lists them. fiden can't see the weights behind a URL, so runs of a
  `local:NAME@URL` model are never cached and each counts as fresh evidence; the gate says so in a
  `NOTE` line. Its training data can't be checked either, so the gate's **training data held out**
  check is UNVERIFIED: such a gate is never ACCEPTED (INCONCLUSIVE when nothing else fails; REJECTED
  and INSUFFICIENT_EVIDENCE as usual). Register the model so fiden can check it, or pass
  `--trust-unverified-model`: the check then passes as TRUSTED, and gate.json records it as trusted,
  not verified (the check's `status`, and the model's `verified: false, trusted: true`). Only loopback URLs
  are accepted, no redirect is followed (a server that answers with one fails the call), and no API
  key is sent. Hugging Face
  is offline for the server and the trainer (`HF_HUB_OFFLINE=1` unless you set it), so a model missing
  from the cache fails at once instead of downloading. Qwen3's thinking is off (`enable_thinking:
  false`; `--thinking` turns it on) and a `<think>` block is removed from replies. A server that stops
  answering leaves its runs unscored (INCONCLUSIVE), not failed.
- **The gate** adds the check **training data held out**: the manifest's cases and groups against
  every validation, test and guard case. A model trained on any of them is REJECTED before a test case
  runs. A base model with no training record passes with a note. An adapter registered by hand
  (`fiden train register NAME --base MODEL --adapter DIR`, not trained by `fiden train run`) has no
  record of what it was trained on, so the check is UNVERIFIED, as for a model served at a URL, until
  you pass `--trust-unverified-model`. The check lives in the one gate path
  (`fiden.actions.run_gate`), so `fiden gate`, `fiden optimize`'s final gate and the pytest plugin all
  apply it.
- **The comparison report** ([`fiden compare`](compare.md), and the terminal, report.md, report.html and
  the pull-request comment of every gate) shows each local model in the change on a `model` row: base,
  adapter, steps, time, peak memory, rows by origin, teacher and split fingerprint. A `local` row per
  suite the candidate ran (the test cases and each guard) gives calls, prompt and completion tokens,
  tokens per second, seconds per call, and API cost $0.00. `gate.json` holds the same under `models`
  and `local_usage`. Latency, calls and tokens per run are compared paired, as for any change.
