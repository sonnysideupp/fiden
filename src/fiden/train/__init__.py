"""Post-training an open model for one component, as one more kind of change.

    fiden train export PROJECT --component qa --component-traces runs.jsonl --format sft \\
        --teacher qa_model=sonnet --out data/qa          # rows from train-split runs only
    fiden train run --data data/qa --base mlx-community/Qwen3-8B-4bit --name qa-qwen3
    echo '{"qa_model": "local:qa-qwen3@<digest>"}' > lora.json    # the change: QA's model
    fiden gate PROJECT --component qa --component-traces runs.jsonl --candidate lora.json

- `fiden.train.data`: SFT and DPO rows from recorded runs (known-good outputs: passing runs, or a
  teacher config's passing runs), with the split guard that makes a validation or test case
  impossible to include, and the data manifest.
- `fiden.train.backends`: `Trainer.train(job, out) -> TrainedAdapter`; built in: MLX LoRA. A
  trainer raises `TrainerUnavailable` when this machine can't train as configured, and
  `TrainingFailed` when a started run produced no adapter.
- `fiden.train.local`: the registry of local models and the `local:<name>` model spec, served by
  `mlx_lm.server` on 127.0.0.1 (no API key, zero API cost).
- `fiden.train.report`: what the gate shows for such a change (model, training manifest, a check that
  the training data holds no case it judges on, tokens and speed)."""

from fiden.train.backends import (
    MLXTrainer,
    TrainedAdapter,
    Trainer,
    TrainerUnavailable,
    TrainingFailed,
    TrainJob,
    make_trainer,
    register_trainer,
)
from fiden.train.data import SplitLeak, TrainOnly, split_fingerprint
from fiden.train.local import LocalChat, LocalModel, load_model, register_model

__all__ = [
    "LocalChat",
    "LocalModel",
    "MLXTrainer",
    "SplitLeak",
    "TrainJob",
    "TrainOnly",
    "TrainedAdapter",
    "Trainer",
    "TrainerUnavailable",
    "TrainingFailed",
    "load_model",
    "make_trainer",
    "register_model",
    "register_trainer",
    "split_fingerprint",
]
