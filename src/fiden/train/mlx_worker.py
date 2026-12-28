"""Run by `fiden.train.backends.MLXTrainer` in the Python that has mlx-lm (not imported by fiden):

    python mlx_worker.py --events events.jsonl -- <mlx_lm.lora arguments> [--lora-json '{"rank": 16}']

mlx_lm.lora's own `train_model`, with a callback that writes each loss report as a JSON line, so
fiden reads steps, losses and peak memory without parsing a terminal UI."""

from __future__ import annotations

import json
import sys
import time
import types


def main(argv: list[str]) -> int:
    events_path = argv[argv.index("--events") + 1]
    rest = argv[argv.index("--") + 1 :]
    lora = {}
    if "--lora-json" in rest:
        i = rest.index("--lora-json")
        lora = json.loads(rest[i + 1])
        del rest[i : i + 2]

    from mlx_lm import lora as L
    from mlx_lm.tuner.callbacks import TrainingCallback

    args = vars(L.build_parser().parse_args(rest))
    for k, v in L.CONFIG_DEFAULTS.items():
        if args.get(k) is None:
            args[k] = v
    args["lora_parameters"] = {**L.CONFIG_DEFAULTS["lora_parameters"], **lora}
    args = types.SimpleNamespace(**args)

    out = open(events_path, "a")  # noqa: SIM115

    def emit(event: str, info: dict) -> None:
        out.write(json.dumps({"event": event, "time": time.time(), **info}, default=float) + "\n")
        out.flush()

    class Events(TrainingCallback):
        def on_train_loss_report(self, info):
            emit("train", info)

        def on_val_loss_report(self, info):
            emit("val", info)

    import numpy as np

    np.random.seed(args.seed)
    model, tokenizer = L.load(args.model)
    train_set, valid_set, _ = L.load_dataset(args, tokenizer)
    emit("start", {"examples": len(train_set), "valid_examples": len(valid_set)})
    L.train_model(args, model, train_set, valid_set, Events())
    emit("done", {"examples": len(train_set)})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
