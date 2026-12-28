# Writing a plugin

fiden has five kinds of plugin, all in one registry (`fiden.plugins`). An installed package adds
one through an entry point. fiden finds it by name, and nothing else in fiden changes.

| Kind | Entry point group | What the entry point names | Used by |
| --- | --- | --- | --- |
| Trace platform | `fiden.platforms` | a `fiden.onboard.platforms.Platform` (or a function returning one) | `fiden start`, `doctor`, `verify` |
| Trace source | `fiden.sources` | a `fiden.tracing.sources.TraceSource` (or a function returning one) | `fiden import`, `fiden start --traces` |
| Sink | `fiden.sinks` | a class with `from_env(dry_run=..., scrub=..., per_minute=..., **kw)` | `fiden push`, `fiden gate --push` |
| Training backend | `fiden.trainers` | a factory `(**options) -> Trainer` | `fiden train run --backend` |
| Model provider | `fiden.llm` | a factory `(rest) -> chat model`, for `NAME:rest` specs | `--llm`, `judge = ...` |

`fiden plugins` lists every plugin with where it comes from: `builtin`, or the distribution that
installed it. `fiden plugins --check` imports each one and reports any that fail.

## The entry points

In the plugin package's `pyproject.toml`:

```toml
[project.entry-points."fiden.platforms"]
acme = "fiden_acme:PLATFORM"

[project.entry-points."fiden.sources"]
acme = "fiden_acme:SOURCE"

[project.entry-points."fiden.sinks"]
acme = "fiden_acme:AcmeSink"

[project.entry-points."fiden.trainers"]
acme = "fiden_acme:AcmeTrainer"

[project.entry-points."fiden.llm"]
acme = "fiden_acme:make_chat"
```

After `pip install`, the names work everywhere fiden takes one: `fiden import acme`, `fiden push
acme`, `--backend acme`, `--llm acme:large`. Braintrust's platform comes in through this same path
(`fiden.onboard.braintrust`), so fiden's own install exercises it.

The rules:

- **Lazy.** A plugin's module is imported only when its name is used. `fiden --help` and `fiden
  plugins` import none.
- **Built-ins win.** A plugin with a built-in's name (`langfuse`, `otlp`, ...) is listed as
  `shadowed` and not used.
- **Clear failures.** An unknown name lists the names there are. A plugin that fails to import, or
  isn't the kind its group needs, names the plugin, its package and the error, and the command exits
  64 without a traceback. Commands that offer every plugin (`fiden start`, `fiden doctor`) warn about
  a broken one and carry on without it.
- **In code.** Each kind can also be registered at run time, which replaces a plugin of the same
  name: `fiden.plugins.SINKS.register("acme", AcmeSink)`, or the older helpers
  `fiden.onboard.platforms.register`, `fiden.llm.register` and
  `fiden.train.backends.register_trainer`.

## A trace platform

A platform tells `fiden start` and `fiden verify` how to read recent traces and experiments from a
service configured by environment variables:

```python
from fiden.onboard.platforms import Platform, PlatformError, Window


def recent(window: Window):
    """The traces started in [window.since, window.until), at most window.limit of them."""
    return window.newest(read_acme_traces(window), capped=False)  # your client, returning fiden Traces


PLATFORM = Platform(
    name="acme",
    title="Acme Traces",
    secrets=("ACME_API_KEY",),  # checked for presence only, never shown
    required=(("ACME_API_KEY",),),
    setup="export ACME_API_KEY=...",
    recent=recent,
)
```

## A trace source

A source reads one file format, and optionally the service's API:

```python
import os

from fiden.tracing.sources import SourceError, TraceSource
from fiden.tracing.span import Span, Trace


def to_traces(records, feedback=None, threshold=0.5, **options):
    runs = [run for r in records for run in r.get("runs", [r])]  # rows, or what fetch returned
    return [
        Trace(
            trace_id=str(r["run_id"]),
            name="run",
            inputs=r["input"],
            output=r["output"],
            spans=[Span(span_id=str(r["run_id"]), parent_id=None, name="model", kind="llm")],
        )
        for r in runs
    ]


def fetch(options, say):
    """`fiden import acme`. `options` holds fiden import's flags; since and until are Unix times."""
    if not os.environ.get("ACME_API_KEY"):
        raise SourceError("set ACME_API_KEY")  # printed as "fiden import acme: set ACME_API_KEY"
    say("reading acme")
    return {"runs": read_acme_runs(options.since, options.until)}  # --save-raw writes this


SOURCE = TraceSource(
    name="acme",
    title="an Acme export",
    detect=lambda first: "run_id" in first or "runs" in first,  # the file's first JSON object
    to_traces=to_traces,
    fetch=fetch,
)
```

`detect` is asked after every built-in source, so an Acme file is never mistaken for one of
fiden's formats. Pass `order=` below 100 to be asked first. The built-ins use 10 to 90.

## A sink

A sink writes fiden's results back to the tool. It takes `Score`s, a gate run's record, and an
accepted prompt version. With `dry_run`, it sends nothing and lists the requests it would make:

```python
from fiden.sinks.base import PushResult


class AcmeSink:
    name = "acme"
    default_rate = 60  # requests a minute, when --rate is not given

    def __init__(self, dry_run, scrub, per_minute):
        self.dry_run, self.scrub, self.per_minute = dry_run, scrub, per_minute

    @classmethod
    def from_env(cls, *, dry_run=False, scrub=None, per_minute=60, **kw):
        return cls(dry_run, scrub, per_minute)  # read credentials here, unless dry_run

    def post_scores(self, scores):
        res = PushResult()
        for s in scores:
            res.requests.append(("POST", "/scores", f"{s.name} on {s.trace_id}"))
            if not self.dry_run:
                ...  # send it
                res.written += 1
        return res

    def post_experiment(self, record, *, include_content=False):
        return PushResult(notes=["acme has no experiments"])

    def post_prompt_version(self, version):
        return PushResult(notes=["acme has no prompt registry"])
```

Every text a sink sends goes through `self.scrub.text(...)` first, which applies the `[privacy]`
filter and a length cap. `fiden.sinks.langfuse` is a complete sink to copy from.

## A training backend

A backend trains a LoRA adapter from a directory written by `fiden train export`:

```python
from pathlib import Path

from fiden.train.backends import TrainedAdapter, TrainJob


class AcmeTrainer:
    name = "acme"

    def __init__(self, **options):  # `fiden train run --backend acme`
        self.options = options

    def train(self, job: TrainJob, out: Path) -> TrainedAdapter:
        # upload job.data, train job.base_model with job.rank, job.iters, ..., download into out
        return TrainedAdapter(adapter_path=str(out), base_model=job.base_model, backend=self.name)
```

## A model provider

A provider turns `acme:<rest>` into a chat model: anything with `complete(messages) -> str`:

```python
class AcmeChat:
    def __init__(self, model):
        self.model = model

    def complete(self, messages, *, stop=None, max_tokens=None):
        return call_acme(self.model, messages, stop=stop, max_tokens=max_tokens)


def make_chat(rest):  # `--llm acme:large` calls make_chat("large")
    return AcmeChat(rest or "default")
```

`stop` and `max_tokens` are optional. `fiden.llm.complete` cuts the reply at a stop sequence for
an adapter that doesn't take them.
