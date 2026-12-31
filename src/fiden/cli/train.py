"""`fiden train`: export, run, register, models, serve."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from fiden.cli._common import (
    _component_flags,
    _component_project,
    _project,
    _settings,
    _usage_wait,
    _wait_flags,
)
from fiden.evals.gate import project_fingerprint
from fiden.optimize.engine import Optimizer


def _kv(items: list[str], flag: str) -> dict:
    """KEY=VALUE pairs (values read as JSON when they parse)."""
    out = {}
    for item in items:
        key, eq, value = item.partition("=")
        if not (eq and key):
            raise SystemExit(f"fiden: {flag} {item!r}: expected KEY=VALUE")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def _models_dir(a) -> Path:
    """The local-model registry: --workdir (or fiden.toml's work dir, else .fiden) + /models."""
    from fiden.train import local

    if os.environ.get("FIDEN_MODELS"):
        return local.root()
    workdir = getattr(a, "workdir", None)
    if workdir is None:
        st = _settings(a)
        workdir = st.workdir if st.path is not None else ".fiden"
    local.set_root(Path(workdir) / "models")
    return local.root()


def cmd_train_export(a) -> int:
    """Training rows for one component (or the whole agent) from train-split runs only."""
    from dataclasses import replace

    from fiden.train import data

    original = _project(a)
    project, recorded = _component_project(a, original)
    splits = project.splits()
    guard = data.TrainOnly(splits, original.splits() if a.component else None)
    train = [guard.check(c) for c in splits.train]
    if not train:
        raise SystemExit("fiden: the train split is empty: nothing to train on")
    opt = Optimizer(project, [], verbose=False, progress=not a.quiet, usage_wait=_usage_wait(a))
    if recorded is not None:
        from fiden.components import seed_base

        seed_base(opt, project, recorded)
    base = opt.run_suite(project.primary, project.base_config, train)
    runs = [("passing", base.traces)]
    teacher = _kv(a.teacher, "--teacher") if a.teacher else None
    made = 0
    if teacher:
        tconfig = {**project.base_config, **teacher}
        budget = a.max_runs if a.max_runs is not None else 10**9
        for r in range(a.teacher_samples):  # sample r is trial r: the cache keeps each apart
            have: dict[str, int] = {}
            for _, traces in runs:
                for t in traces:
                    if t.passed:
                        have[t.case_id] = have.get(t.case_id, 0) + 1
            todo = train if r == 0 else [c for c in train if have.get(c.id, 0) < a.min_per_case]
            todo = todo[: max(0, budget - made)]
            if not todo:
                break
            before = opt.evaluations
            # trials 0..r-1 of these cases ran in earlier samples: the cache answers them
            got = opt.run_suite(replace(project.primary, trials=r + 1), tconfig, todo)
            made += opt.evaluations - before
            traces = [t for t in got.traces if int(t.meta.get("trial", 0) or 0) == r]
            runs.insert(r, ("teacher", traces))  # teacher rows first: preferred under --per-case
            ok = sum(1 for t in traces if t.passed)
            print(f"[fiden] teacher sample {r + 1}: {ok}/{len(traces)} of {len(todo)} train cases pass "
                  f"({opt.evaluations - before} runs made)")  # fmt: skip
    rows = data.collect(runs, train, guard, a.component, a.unit)
    scorer = getattr(project.scorer, "scorer_version", None)
    manifest = data.write(
        a.out, a.format, rows, guard, component=a.component, unit=a.unit, project=original.name,
        teacher={"config": teacher, "samples": a.teacher_samples, "runs_made": made} if teacher else None,
        scorer=scorer, per_case=a.per_case, test_fingerprint=project_fingerprint(original),
    )  # fmt: skip
    n = manifest["rows"]
    print(f"{a.format} rows: {n['train']} train + {n['valid']} valid (the trainer's held-out loss; "
          f"train-split groups) from {len(manifest['cases'])} of {len(train)} train-split cases; "
          f"by origin {manifest['by_origin']}")  # fmt: skip
    print(f"split {manifest['split_fingerprint']}; manifest: {Path(a.out) / 'manifest.json'}")
    print(f"next: fiden train run --data {a.out} --base MODEL --name NAME")
    return 0


def cmd_train_run(a) -> int:
    """Train an adapter on exported rows, and register base + adapter as a local model. A refusal
    (rows that changed, an unknown backend, a Python without the backend's library, too little free
    disk) is a usage error, 64; a training run that started and failed is 70, with its reason."""
    import shutil

    from fiden import exit_codes
    from fiden.train import backends, data, local

    where = _models_dir(a)
    try:
        manifest = data.load_manifest(a.data)
        job = backends.TrainJob(
            a.base, str(Path(a.data).resolve()), method=manifest["format"], rank=a.rank, scale=a.scale,
            layers=a.layers, iters=a.iters, batch_size=a.batch_size, grad_accumulation=a.grad_accumulation,
            learning_rate=a.learning_rate, max_seq_length=a.max_seq_length, seed=a.seed,
            save_every=a.save_every or a.iters, steps_per_eval=a.steps_per_eval,
        )  # fmt: skip
        trainer = backends.make_trainer(a.backend, **({"python": a.python} if a.python else {}))
        out = where / local._name_ok(a.name)
        check = getattr(trainer, "check", None)
        if check is not None:  # the backend's environment, before anything is written
            check()
    except (ValueError, OSError, backends.TrainerUnavailable) as exc:
        raise SystemExit(f"fiden: {exc}") from None
    print(f"[fiden] training {a.backend} LoRA on {a.base}: {manifest['rows']['train']} rows, {a.iters} steps "
          f"-> {out}", flush=True)  # fmt: skip
    from fiden.provenance import output_dir

    output_dir(where)  # models: gigabytes that are not code, and must not be hashed as code
    free_gb = shutil.disk_usage(where).free / 1e9
    if free_gb < a.min_free_gb:  # training swaps a large model in and out: a full disk stops the machine
        raise SystemExit(f"fiden: only {free_gb:.1f} GB free on the disk of {where} (need --min-free-gb "
                         f"{a.min_free_gb:g}); not training")  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    try:
        trained = trainer.train(job, out)
    except (ValueError, backends.TrainerUnavailable) as exc:  # refused before a training step
        raise SystemExit(f"fiden: {exc}") from None
    except RuntimeError as exc:  # TrainingFailed, or a registered backend's own error: it ran and failed
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f"fiden: training failed: {reason}", file=sys.stderr)
        return exit_codes.INTERNAL
    model = local.register_model(
        a.name, trained.base_model, trained.adapter_path, backend=trained.backend,
        training={"job": job.to_dict(), "metrics": trained.meta, "data": manifest, "data_dir": job.data},
        serve={"chat_template_args": {"enable_thinking": bool(a.thinking)}}, where=where,
    )  # fmt: skip
    m = trained.meta
    print(f"trained: {m.get('steps')} steps in {m.get('seconds', 0) / 60:.1f} min, peak memory "
          f"{m.get('peak_memory_gb')} GB; loss {m.get('train_loss', [[0, None]])[-1][1]} (train), "
          f"{(m.get('val_loss') or [[0, None]])[-1][1]} (held-out train rows)")  # fmt: skip
    print(f'model: {model.spec}  (use it in a config, e.g. {{"qa_model": "{model.spec}"}}, and gate it)')
    return 0


def cmd_train_register(a) -> int:
    from fiden.train import local

    model = local.register_model(
        a.name, a.base, a.adapter, serve={"chat_template_args": {"enable_thinking": bool(a.thinking)}},
        where=_models_dir(a),
    )  # fmt: skip
    print(f"model: {model.spec}")
    return 0


def cmd_train_models(a) -> int:
    from fiden.train import local

    models = local.registered(_models_dir(a))
    for m in models:
        print(m.summary())
    if not models:
        print(f"no local models in {local.root()}")
    return 0


def cmd_train_serve(a) -> int:
    """Serve a local model in the foreground (agents can then use local:NAME@URL)."""
    from fiden.train import local

    _models_dir(a)
    model = local.resolve(a.name)
    server = local.LocalServer(model, port=a.port)
    url = server.start()
    print(f"serving {model.summary()} at {url}  (Ctrl-C to stop)")
    print(f"model id: local:{model.name}@{url}")
    try:
        while server.proc is not None and server.proc.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


def register(sub) -> None:
    train = sub.add_parser(
        "train", help="post-train an open model for a component: export rows, train, serve"
    )
    tsub2 = train.add_subparsers(dest="train_cmd", required=True)
    p = tsub2.add_parser(
        "export", help="SFT or DPO rows from train-split runs (known-good: passing or teacher runs)"
    )
    p.add_argument(
        "project",
        nargs="?",
        help="the project, as file.py:attr or module:attr (default: project in fiden.toml)",
    )
    p.add_argument("--split", choices=["train"], default="train",
                   help="always train: validation and test cases can never become training data")  # fmt: skip
    p.add_argument(
        "--format",
        choices=["sft", "dpo"],
        default="sft",
        help="sft (prompt, completion) or dpo (prompt, chosen, rejected) rows",
    )
    p.add_argument("--unit", choices=["llm", "component"], default="llm",
                   help="a row per model call inside the component (as the model saw it), or per component call")  # fmt: skip
    p.add_argument("--teacher", action="append", default=[], metavar="KEY=VALUE",
                   help="a teacher config change (repeat), e.g. qa_model=sonnet: its passing outputs are rows too")  # fmt: skip
    p.add_argument("--teacher-samples", type=int, default=1,
                   help="teacher passes: the first over every train case, later ones over cases still short")  # fmt: skip
    p.add_argument("--min-per-case", type=int, default=1,
                   help="passing calls a case should have before later teacher passes skip it")  # fmt: skip
    p.add_argument("--per-case", type=int, help="at most this many passing calls per case in the rows")
    p.add_argument("--max-runs", type=int, help="teacher runs to make at most (cached ones are free)")
    p.add_argument("--out", required=True, help="directory for train.jsonl, valid.jsonl, manifest.json")
    p.add_argument("--llm", help="the component judge's model, with --component (or --judge)")
    p.add_argument("--max-llm-calls", type=int, help="model calls for this command")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    _component_flags(p, optimize=False)
    _wait_flags(p)
    p.set_defaults(fn=cmd_train_export)

    p = tsub2.add_parser("run", help="train a LoRA adapter on exported rows and register it as local:NAME")
    p.add_argument("--data", required=True, help="a directory from fiden train export")
    p.add_argument("--base", required=True, help="the base model, e.g. mlx-community/Qwen3-8B-4bit")
    p.add_argument("--name", required=True, help="the local model's name: agents use local:NAME@DIGEST")
    p.add_argument("--backend", default="mlx", help="training backend (built in: mlx)")
    p.add_argument("--python", help="the Python with the backend installed (default $FIDEN_MLX_PYTHON)")
    p.add_argument("--iters", type=int, default=200, help="training steps")
    p.add_argument("--rank", type=int, default=16, help="LoRA rank")
    p.add_argument("--scale", type=float, default=20.0, help="LoRA scale")
    p.add_argument("--layers", type=int, default=-1, help="blocks to adapt from the last; -1 all")
    p.add_argument("--batch-size", type=int, default=1, help="rows per step")
    p.add_argument(
        "--grad-accumulation", type=int, default=4, help="steps whose gradients are summed per update"
    )
    p.add_argument("--learning-rate", type=float, default=1e-4, help="learning rate")
    p.add_argument(
        "--max-seq-length", type=int, default=8192, help="tokens per row at most; longer rows are truncated"
    )
    p.add_argument("--steps-per-eval", type=int, default=50, help="validation loss every N steps")
    p.add_argument("--save-every", type=int, help="checkpoint every N steps (default: only the last)")
    p.add_argument("--seed", type=int, default=0, help="random seed for training")
    p.add_argument("--thinking", action="store_true", help="serve with the chat template's thinking on")
    p.add_argument("--workdir", help="where models are kept (default: fiden.toml's work dir, else .fiden)")
    p.add_argument("--min-free-gb", type=float, default=5.0,
                   help="refuse to start with less free disk than this (default 5)")  # fmt: skip
    p.set_defaults(fn=cmd_train_run)

    p = tsub2.add_parser("register", help="register a base model (and optionally an adapter) as local:NAME")
    p.add_argument("name", help="the local model's name: agents use local:NAME")
    p.add_argument("--base", required=True, help="the base model, e.g. mlx-community/Qwen3-8B-4bit")
    p.add_argument("--adapter", help="an adapter directory (adapters.safetensors, adapter_config.json)")
    p.add_argument("--thinking", action="store_true", help="serve with the chat template's thinking on")
    p.add_argument("--workdir", help="where models are kept (default: fiden.toml's work dir, else .fiden)")
    p.set_defaults(fn=cmd_train_register)

    p = tsub2.add_parser("models", help="list the registered local models")
    p.add_argument("--workdir", help="where models are kept (default: fiden.toml's work dir, else .fiden)")
    p.set_defaults(fn=cmd_train_models)

    p = tsub2.add_parser("serve", help="serve a local model on 127.0.0.1 in the foreground")
    p.add_argument("name", help="a registered local model's name")
    p.add_argument("--port", type=int, help="port on 127.0.0.1 (default: a free one)")
    p.add_argument("--workdir", help="where models are kept (default: fiden.toml's work dir, else .fiden)")
    p.set_defaults(fn=cmd_train_serve)
