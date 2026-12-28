"""Training backends: `train(job, out) -> TrainedAdapter`, one interface for wherever the weights are
trained.

A `TrainJob` says what to train (a base model, a method, a data directory written by `fiden train
export`, LoRA settings); a backend trains it and returns where the adapter is plus what happened
(steps, losses, time, peak memory). The adapter is then registered as a local model and gated like
any other change (`fiden.train.local`).

Built in: `mlx` (LoRA SFT on Apple silicon with `mlx_lm`, run as a subprocess in the Python that has
it: `$FIDEN_MLX_PYTHON`). The seam for the others is the same call:

- Unsloth or TRL on a cloud GPU: upload `job.data`, run the trainer there, download the adapter into
  `out` (`register_trainer("unsloth", ...)`);
- an inference host's fine-tuning API (Together, Fireworks): submit `job.data` as a file, poll the
  job, download the adapter (or keep its hosted id in `TrainedAdapter.meta`);

Either is a class with `name` and `train(job, out)`, registered with `register_trainer` or installed
through the `fiden.trainers` entry point group (`fiden.plugins.TRAINERS`); nothing else in fiden
changes. Tests use a fake trainer, so no real training runs in the test suite."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class TrainJob:
    base_model: str
    data: str  # a directory from `fiden train export`: train.jsonl, valid.jsonl, manifest.json
    method: str = "sft"  # "sft" or "dpo"
    rank: int = 16
    scale: float = 20.0  # mlx_lm's LoRA scale (alpha / rank)
    dropout: float = 0.0
    layers: int = -1  # transformer blocks to adapt, from the last; -1 = all
    iters: int = 200
    batch_size: int = 1
    grad_accumulation: int = 4
    learning_rate: float = 1e-4  # LoRA wants about 10x the full fine-tuning rate
    max_seq_length: int = 8192
    seed: int = 0
    mask_prompt: bool = True  # loss on the completion only
    grad_checkpoint: bool = True
    steps_per_eval: int = 50
    save_every: int = 100
    extra: dict = field(default_factory=dict)  # backend-specific options

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainedAdapter:
    adapter_path: str
    base_model: str
    backend: str
    meta: dict = field(default_factory=dict)  # steps, losses, seconds, peak memory, log path


class Trainer(Protocol):
    name: str

    def train(self, job: TrainJob, out: Path) -> TrainedAdapter: ...


def register_trainer(name: str, factory: Callable[..., Trainer]) -> None:
    """Make `--backend name` train with `factory(**options)` (`fiden.plugins.TRAINERS`)."""
    from fiden.plugins import TRAINERS

    TRAINERS.register(name, factory)


def make_trainer(name: str, **options: Any) -> Trainer:
    from fiden.plugins import TRAINERS

    factory = TRAINERS.find(name)
    if factory is None:
        raise ValueError(
            f"no training backend {name!r} (have: {', '.join(sorted(TRAINERS.names()))}); register one with "
            "fiden.train.backends.register_trainer or a `fiden.trainers` entry point"
        )
    return factory(**options)


class TrainerUnavailable(RuntimeError):
    """This machine can't train with the backend as configured (its Python lacks the library, a path
    is wrong): a configuration or environment problem, found before any training step."""


class TrainingFailed(RuntimeError):
    """Training started and did not produce an adapter. The first line of the message is the reason,
    and any lines after it are the trainer's log tail."""


# -- mlx ---------------------------------------------------------------------------------------------
WORKER = Path(__file__).with_name("mlx_worker.py")


class MLXTrainer:
    """LoRA SFT with `mlx_lm` (`mlx_lm.lora`'s own training loop), in a subprocess of `python` (the
    environment that has mlx-lm). Progress is read from a JSON event file the worker writes, not from
    mlx_lm's terminal UI."""

    name = "mlx"

    def __init__(self, python: str | None = None, run: Callable[..., Any] | None = None):
        from fiden.train.local import mlx_python

        self.python = python or mlx_python()
        self._run = run or subprocess.run

    def check(self) -> None:
        """Fail early, with the fix, when `python` cannot import mlx_lm."""
        try:
            probe = self._run([self.python, "-c", "import mlx_lm"], capture_output=True, text=True)
        except OSError as exc:  # no such interpreter, or not executable
            raise TrainerUnavailable(
                f"cannot run {self.python} ({exc.strerror or exc}): point $FIDEN_MLX_PYTHON (or --python) at "
                "the python of an environment with mlx-lm installed"
            ) from None
        if probe.returncode != 0:
            raise TrainerUnavailable(
                f"{self.python} cannot import mlx_lm: point $FIDEN_MLX_PYTHON (or --python) at an "
                "environment with mlx-lm installed"
            )

    def command(self, job: TrainJob, out: Path) -> list[str]:
        adapters = out / "adapters"
        cmd = [
            self.python, str(WORKER), "--events", str(out / "events.jsonl"), "--",
            "--model", job.base_model, "--train", "--data", job.data, "--adapter-path", str(adapters),
            "--fine-tune-type", "lora", "--num-layers", str(job.layers), "--iters", str(job.iters),
            "--batch-size", str(job.batch_size), "--grad-accumulation-steps", str(job.grad_accumulation),
            "--learning-rate", str(job.learning_rate), "--max-seq-length", str(job.max_seq_length),
            "--seed", str(job.seed), "--steps-per-report", "10", "--steps-per-eval", str(job.steps_per_eval),
            "--save-every", str(job.save_every), "--val-batches", "-1",
            "--lora-json", json.dumps({"rank": job.rank, "scale": job.scale, "dropout": job.dropout}),
        ]  # fmt: skip
        if job.mask_prompt:
            cmd.append("--mask-prompt")
        if job.grad_checkpoint:
            cmd.append("--grad-checkpoint")
        return cmd

    def train(self, job: TrainJob, out: Path) -> TrainedAdapter:
        if job.method != "sft":
            raise ValueError(
                f"the mlx backend trains SFT only, not {job.method!r}: export --format sft, or register a "
                "backend that trains preference pairs (TRL's DPOTrainer, mlx-lm-lora)"
            )
        from fiden.train.local import offline_env

        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "events.jsonl").unlink(missing_ok=True)
        self.check()
        log = out / "train.log"
        t0 = time.time()
        with open(log, "w") as fh:
            proc = self._run(self.command(job, out), stdout=fh, stderr=subprocess.STDOUT, env=offline_env())
        seconds = time.time() - t0
        events = read_events(out / "events.jsonl")
        if proc.returncode != 0:
            tail = log.read_text(errors="replace")[-2000:]
            raise TrainingFailed(f"mlx_lm training failed (exit {proc.returncode}); its log: {log}\n{tail}")
        adapters = out / "adapters"
        if not (adapters / "adapters.safetensors").exists():
            raise TrainingFailed(f"mlx_lm training wrote no adapter in {adapters}; its log: {log}")
        return TrainedAdapter(str(adapters), job.base_model, self.name, summarize(events, seconds, log))


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def summarize(events: list[dict], seconds: float, log: Path) -> dict:
    train = [e for e in events if e.get("event") == "train"]
    val = [e for e in events if e.get("event") == "val"]
    done = next((e for e in events if e.get("event") == "done"), {})
    return {
        "seconds": round(seconds, 1),
        "steps": train[-1]["iteration"] if train else None,
        "trained_tokens": train[-1].get("trained_tokens") if train else None,
        "peak_memory_gb": round(max((e.get("peak_memory", 0) for e in train), default=0) or 0, 2) or None,
        "train_loss": [[e["iteration"], round(e["train_loss"], 4)] for e in train],
        "val_loss": [[e["iteration"], round(e["val_loss"], 4)] for e in val],
        "examples": done.get("examples"),
        "log": str(log),
    }
