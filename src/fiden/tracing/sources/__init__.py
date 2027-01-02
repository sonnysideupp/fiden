"""Traces from where teams already keep them: OpenTelemetry (OTLP/JSON), Phoenix, LangSmith, Langfuse,
Braintrust, the OpenAI Agents SDK and promptfoo, one module each (`fiden.tracing.sources.otlp`, ...), over the helpers they share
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
- The OpenAI Agents SDK reads the SDK's own trace and span exports (`Trace.export()`,
  `Span.export()`, one per line, or the `{"data": [...]}` batches its exporter sends);
  `fiden.integrations.openai_agents.FidenTraceWriter` writes fiden traces from a running app.
- promptfoo reads a config (its tests, with `file://` test files next to it) or an eval's output
  file as test cases (`to_cases`), and the output file's results as traces.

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
    - `title`: what a file of it is called in messages ("a Langfuse export").
    - `to_cases(records, base=None, **options)`, optional: the file's test cases (`fiden.evals.Case`),
      for formats that hold test suites (promptfoo); `base` is the file's directory, for the files it
      names.

    While `fiden import` reads, a source may say what it left out (`fiden.tracing.sources.report`)."""

    name: str
    title: str
    detect: Callable[[dict], bool]
    to_traces: Callable[..., list[Trace]]
    fetch: Callable[[Any, Callable[[str], None]], Any] | None = None
    order: int = 100
    to_cases: Callable[..., list[Any]] | None = None


def read_json_records(path: str | Path) -> list[Any]:
    """A JSON file (an object or an array) or JSON Lines, as a list of records."""
    return parse_json_records(Path(path).read_text())


def parse_json_records(text: str) -> list[Any]:
    """JSON text (an object or an array) or JSON Lines, as a list of records."""
    stripped = text.lstrip()
    if not stripped:
        return []
    try:
        doc = json.loads(stripped)
        return doc if isinstance(doc, list) else [doc]
    except ValueError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


_SUFFIXES = (".json", ".jsonl", ".ndjson", ".yaml", ".yml", ".parquet")


def read_records(path: str | Path) -> list[Any]:
    """A trace file's records: JSON or JSON Lines (`read_json_records`), gzipped or not; YAML (needs
    `pip install pyyaml`); a Parquet file's rows (Raindrop's and Langfuse's exports; needs
    `pip install pyarrow`); or every such file in a directory, in name order (a Langfuse blob-storage
    export's `traces/`, `observations/` and `scores/` folders)."""
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file() and _data_file(p))
        return [r for f in files for r in read_records(f)]
    suffix = _suffix(path)
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]  # optional: only for Parquet
        except ImportError:
            raise ValueError("reading a Parquet file needs pyarrow: pip install pyarrow") from None
        return pq.read_table(path).to_pylist()
    raw = path.read_bytes()
    return parse_records(_gunzip(raw) if path.suffix.lower() == ".gz" else raw, suffix)


def parse_records(raw: bytes, suffix: str = "") -> list[Any]:
    """Records from a file's bytes: YAML when `suffix` says so, else JSON or JSON Lines."""
    text = raw.decode("utf-8-sig")
    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]  # optional: fiden[yaml]
        except ImportError:
            raise ValueError("reading YAML needs pyyaml: pip install 'fiden[yaml]'") from None
        try:
            docs = [d for d in yaml.safe_load_all(text) if d is not None]
        except yaml.YAMLError as exc:
            raise ValueError(f"not valid YAML: {exc}") from None
        return [x for d in docs for x in (d if isinstance(d, list) else [d])]
    return parse_json_records(text)


def _gunzip(raw: bytes) -> bytes:
    import gzip

    try:
        return gzip.decompress(raw)
    except (OSError, EOFError) as exc:
        raise ValueError(f"not a valid gzip file: {exc}") from None


def _suffix(path: Path) -> str:
    """The data suffix, under a `.gz`: `obs.jsonl.gz` is `.jsonl`."""
    parts = [s.lower() for s in path.suffixes]
    if parts and parts[-1] == ".gz":
        parts = parts[:-1]
    return parts[-1] if parts else ""


def _data_file(p: Path) -> bool:
    return not p.name.startswith(".") and _suffix(p) in _SUFFIXES


# -- URLs: read only when the user names one --------------------------------------------------------

MAX_URL_BYTES = 512 * 1024 * 1024
URL_TIMEOUT_S = 60.0


def is_url(value: str) -> bool:
    return str(value).lower().startswith(("http://", "https://"))


def fetch_url(url: str, headers: dict[str, str] | None = None, timeout: float = URL_TIMEOUT_S,
              max_bytes: int = MAX_URL_BYTES) -> tuple[bytes, str]:  # fmt: skip
    """(the body, its data suffix) of a GET of `url`: only http(s), only the headers given (an
    `Authorization` the user passed with `--header`; nothing is read from the environment), at most
    `max_bytes`. The suffix comes from the path, else the Content-Type. A header's value is never in
    an error message."""
    import urllib.error
    import urllib.parse
    import urllib.request

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise SourceError(f"not an http(s) URL: {_safe_url(url)}")
    from fiden.tracing.http_api import safe_urlopen

    req = urllib.request.Request(url, headers={"User-Agent": "fiden-import", **(headers or {})})  # noqa: S310 - safe_urlopen refuses every scheme but http(s)
    try:
        with safe_urlopen(req, timeout=timeout) as resp:  # a redirect to another origin drops the headers
            body = resp.read(max_bytes + 1)
            ctype = str(resp.headers.get("Content-Type") or "").lower()
            encoding = str(resp.headers.get("Content-Encoding") or "").lower()
    except urllib.error.HTTPError as exc:
        raise SourceError(f"GET {_safe_url(url)}: HTTP {exc.code} {exc.reason}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise SourceError(f"GET {_safe_url(url)}: {getattr(exc, 'reason', exc)}") from None
    if len(body) > max_bytes:
        raise SourceError(
            f"GET {_safe_url(url)}: larger than {max_bytes // (1024 * 1024)} MB; download it first"
        )
    path = Path(parsed.path)
    if path.suffix.lower() == ".gz" or encoding == "gzip" or body[:2] == b"\x1f\x8b":
        body = _gunzip(body)
    suffix = _suffix(path)
    if suffix not in _SUFFIXES:
        suffix = ".yaml" if "yaml" in ctype else ".parquet" if "parquet" in ctype else ".json"
    return body, suffix


def _safe_url(url: str) -> str:
    """The URL without credentials or a query (which can carry a signed token)."""
    import urllib.parse

    p = urllib.parse.urlparse(url)
    host = p.hostname or ""
    if p.port:
        host += f":{p.port}"
    return urllib.parse.urlunparse((p.scheme, host, p.path, "", "", ""))


def read_url_records(url: str, headers: dict[str, str] | None = None) -> list[Any]:
    body, suffix = fetch_url(url, headers)
    if suffix == ".parquet":
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".parquet") as f:
            f.write(body)
            f.flush()
            return read_records(f.name)
    return parse_records(body, suffix)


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
        "LangSmith runs, Langfuse traces, Raindrop events, OpenAI Agents SDK spans or a promptfoo file"
    )


@dataclass
class Loaded:
    """A file (or URL) read and its format known: what `to_traces` and `to_cases` are given."""

    fmt: str
    source: TraceSource
    records: list[Any]
    options: dict[str, Any]

    def traces(self, feedback: str | None = None, threshold: float = 0.5) -> list[Trace]:
        return self.source.to_traces(self.records, feedback, threshold, **self.options)

    def cases(self) -> list[Any]:
        if self.source.to_cases is None:
            raise ValueError(f"{self.source.title} holds no test cases")
        return self.source.to_cases(self.records, base=self.options.get("base"))


def load(
    path: str | Path,
    fmt: str | None = None,
    observations: str | Path | None = None,
    headers: dict[str, str] | None = None,
) -> Loaded:
    """Read a trace file, a directory of them, or an http(s) URL (read only because it was named;
    `headers` go with that request), and find its format: `fmt`, else detected."""
    from fiden.plugins import SOURCES
    from fiden.tracing.sources import report

    url = is_url(str(path))
    records = read_url_records(str(path), headers) if url else read_records(path)
    fmt = fmt or detect(records)
    source = SOURCES.find(fmt)
    if source is None:
        raise ValueError(f"unknown format {fmt!r}")
    if (r := report.current()) is not None:
        r.fmt, r.records = fmt, len(records)
    options: dict[str, Any] = {"observations": observations} if observations else {}
    if not url:
        options["base"] = Path(path).parent if Path(path).is_file() else Path(path)
    return Loaded(fmt, source, records, options)


def import_file(
    path: str | Path,
    fmt: str | None = None,
    feedback: str | None = None,
    threshold: float = 0.5,
    observations: str | Path | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[str, list[Trace]]:
    """(the format, the traces) of a trace file, a directory of them, or an http(s) URL (`load`).
    `observations`: Langfuse observations exported separately from the traces."""
    loaded = load(path, fmt, observations, headers)
    return loaded.fmt, loaded.traces(feedback, threshold)


def import_cases(
    path: str | Path, fmt: str | None = None, headers: dict[str, str] | None = None
) -> tuple[str, list]:
    """(the format, the test cases) of a file that holds a test suite (a source with `to_cases`)."""
    loaded = load(path, fmt, headers=headers)
    return loaded.fmt, loaded.cases()
