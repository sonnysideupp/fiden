"""Traces from where teams already keep them: OpenTelemetry (OTLP/JSON), Phoenix, LangSmith, Langfuse
and Braintrust, one module each (`fiden.tracing.sources.otlp`, ...), over the helpers they share
(`fiden.tracing.sources._common`) and one tree rule (`fiden.tracing.tree`).

Nobody re-instruments a production agent to try a tool, so fiden reads the traces you already have.
Each source returns fiden `Trace`s: a tree of spans with the agent's inputs and outputs, every
model and tool call, errors, timings and the model name.

- OTLP/JSON reads OpenInference (every span kind, sessions, the execution graph, inline
  annotations), the OpenTelemetry GenAI conventions (`gen_ai.*`, both the current message
  attributes and the older prompt/completion events), OpenLLMetry (`gen_ai.prompt.0.content`) and
  fiden's own export, detecting per span which one it uses. Any OTel-instrumented agent works, in
  any language.
- Phoenix reads the spans, annotations, dataset examples and experiment runs of Phoenix's REST API
  (OpenInference underneath). `fiden.tracing.phoenix_api` fetches them.
- LangSmith reads v2 run rows (`POST /api/v2/runs/query`, what `client.runs.query_v2` returns) and
  feedback, rebuilding each trace's tree and grouping its turns by thread; dumps of the deprecated
  `Client.list_runs` still import. `fiden.tracing.langsmith_api` fetches them.
- Langfuse reads v4 observation rows (`/api/public/v2/observations`) with v3 scores, rebuilding each
  trace's tree and grouping its turns by session; exports of the removed v3 API (traces with nested
  or separate observations) still import. `fiden.tracing.langfuse_api` fetches them.
- ATIF reads Agent Trajectory Interchange Format 2.0 documents (Harbor, the ATIF SDK's adapters,
  Raindrop's downloads); `fiden.tracing.atif` maps them both ways.
- Braintrust reads span rows of project logs and experiments, with their scores and expected outputs,
  and dataset records. `fiden.tracing.braintrust_api` fetches them.

Production feedback can mark a trace as failed: pass `feedback="name"` and a trace whose score of
that name is below `threshold` fails (thumbs down is 0). Traces that crashed fail regardless. Without
feedback, a trace that did not crash is left unscored rather than called a pass.

A source is a `TraceSource`, registered in `fiden.plugins.SOURCES` (the built-ins, then installed
packages' `fiden.sources` entry points): `import_file`, `detect`, `fiden import` and `fiden start
--traces` all read it. `fiden.tracing.importers` is the old module path, kept as a re-export.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fiden.tracing.span import Trace


class SourceError(RuntimeError):
    """A source's API could not be read (missing keys, an HTTP error, a bad option). `fiden import`
    prints `fiden import NAME: <message>` and exits 64; the message never holds a credential."""


@dataclass(frozen=True)
class TraceSource:
    """A trace format fiden reads.

    - `detect(first)`: whether a file whose first JSON object is `first` is in this format. Sources
      are asked in `order` (lower first; the built-ins use 10 to 90, a plugin defaults to 100), so a
      plugin never takes a file a built-in reads unless it asks to go first.
    - `to_traces(records, feedback=None, threshold=0.5, **options)`: the file's JSON records (or
      `fetch`'s result in a list) as traces. Options a source does not know are ignored.
    - `fetch(options, say)`, optional: read the service's API for `fiden import NAME`; returns the raw
      records (`--save-raw` writes them), which `to_traces` then reads. `options` holds `fiden
      import`'s flags, with `since` and `until` as Unix times; `say` prints a progress line. Raise
      `SourceError` for anything the user must fix.
    - `title`: what a file of it is called in messages ("a Langfuse export")."""

    name: str
    title: str
    detect: Callable[[dict], bool]
    to_traces: Callable[..., list[Trace]]
    fetch: Callable[[Any, Callable[[str], None]], Any] | None = None
    order: int = 100


def read_json_records(path: str | Path) -> list[Any]:
    """A JSON file (an object or an array) or JSON Lines, as a list of records."""
    text = Path(path).read_text()
    stripped = text.lstrip()
    if not stripped:
        return []
    try:
        doc = json.loads(stripped)
        return doc if isinstance(doc, list) else [doc]
    except ValueError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def read_records(path: str | Path) -> list[Any]:
    """A trace file's records: JSON or JSON Lines (`read_json_records`), or a Parquet file's rows
    (Raindrop's exports; needs `pip install pyarrow`)."""
    if Path(path).suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]  # optional: only for Parquet
        except ImportError:
            raise ValueError("reading a Parquet file needs pyarrow: pip install pyarrow") from None
        return pq.read_table(path).to_pylist()
    return read_json_records(path)


def detect(records: list[Any]) -> str:
    """Which source a list of records came from: otlp, braintrust, phoenix, langsmith, langfuse, fiden
    or an installed source (the first whose `detect` takes the first JSON object, in `order`)."""
    from fiden.plugins import SOURCES

    first = next((r for r in records if isinstance(r, dict)), {})
    for source in sorted(SOURCES.load_all(), key=lambda s: s.order):  # stable: registry order on ties
        if source.detect(first):
            return source.name
    raise ValueError(
        "unrecognized trace format: expected OTLP/JSON, an ATIF document, Braintrust rows, Phoenix spans, "
        "LangSmith runs, Langfuse traces or Raindrop events"
    )


def import_file(
    path: str | Path,
    fmt: str | None = None,
    feedback: str | None = None,
    threshold: float = 0.5,
    observations: str | Path | None = None,
) -> tuple[str, list[Trace]]:
    """(the format, the traces) of a trace file; `fmt` names the format, else it is detected.
    `observations`: Langfuse observations exported separately from the traces."""
    from fiden.plugins import SOURCES

    records = read_records(path)
    fmt = fmt or detect(records)
    source = SOURCES.find(fmt)
    if source is None:
        raise ValueError(f"unknown format {fmt!r}")
    options = {"observations": observations} if observations else {}
    return fmt, source.to_traces(records, feedback, threshold, **options)
