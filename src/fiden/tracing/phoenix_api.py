"""Read traces out of Arize Phoenix's REST API, for `fiden import phoenix`.

fiden only talks to a Phoenix you run (or Phoenix Cloud) over its public REST API; it does not
include, modify or host any Phoenix code (Phoenix is under the Elastic License 2.0).

Configuration comes only from the environment, read the way Phoenix's own client reads it
(packages/phoenix-client/src/phoenix/client/utils/config.py):

- the server: PHOENIX_ENDPOINT, else PHOENIX_COLLECTOR_ENDPOINT (a trailing `/v1/traces`, the OTLP
  path, is dropped), else PHOENIX_BASE_URL, else http://localhost:6006. A Phoenix Cloud space is
  its URL with the space's path, e.g. https://app.phoenix.arize.com/s/my-space.
- the key: PHOENIX_API_KEY, sent as `Authorization: Bearer <key>`. A Phoenix without auth needs
  none. The key appears in no message, log line, exception or repr.
- the project: `--project`, else PHOENIX_PROJECT, else PHOENIX_PROJECT_NAME, else "default".

Endpoints read (schemas/openapi.json in https://github.com/Arize-ai/phoenix, REST API v1):

- GET /v1/projects/{project}/spans: spans with flattened OpenInference attributes, `limit` up to
  1,000, newest first; the next page's cursor is `next_cursor`, null on the last page. `start_time`
  (inclusive) and `end_time` (exclusive) bound the spans' start times; `trace_id` (repeatable) and
  `attribute` (`session.id:"..."`) filter on current Phoenix (v13.0 had only the time bounds and
  ignores them), so fiden filters again on its side.
- GET /v1/projects/{project}/{span,trace,session}_annotations: annotations of up to 1,000 span, trace
  or session ids per request (`span_ids`, `trace_ids`, `session_ids`, repeatable), `limit` up to
  10,000, cursor pages as above. The ids are sent in batches that keep each URL under 6,000
  characters, below common proxy limits.
- GET /v1/datasets?name=, GET /v1/datasets/{id}, GET /v1/datasets/{id}/examples (optional): a
  dataset and its examples; an example made from a span names it in `source.span_id`.
- GET /v1/datasets/{id}/experiments and GET /v1/experiments/{id}/json (optional): a dataset's
  experiments and every run of each, with its input, reference output, output, error, trace id and
  evaluations. A run's spans are read from the experiment's own project.

Phoenix documents no rate limit for reads; requests are still spaced (`per_minute`, default 60), a
429 waits as long as its Retry-After header says, and server errors and dropped connections are
retried with exponential backoff.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from fiden.tracing.http_api import JSONAPI, APIError, count, error_detail, iso, paginate
from fiden.tracing.own import FIDEN_RUN_KEY
from fiden.tracing.sources.otlp import otel_session

DEFAULT_URL = "http://localhost:6006"
ENV_KEY = "PHOENIX_API_KEY"
ENV_URLS = ("PHOENIX_ENDPOINT", "PHOENIX_COLLECTOR_ENDPOINT", "PHOENIX_BASE_URL")
ENV_PROJECTS = ("PHOENIX_PROJECT", "PHOENIX_PROJECT_NAME")
DEFAULT_PROJECT = "default"
SPAN_PAGE, ANNOTATION_PAGE, EXPERIMENT_PAGE = 1000, 1000, 100
MAX_IDS = 1000  # per annotation or span request, the server's limit
URL_BUDGET = 6000  # characters of ids per request
_OTLP_PATH = re.compile(r"/+v1/traces/?$")

__all__ = ["PhoenixAPI", "PhoenixError", "fetch", "project_from_env"]


class PhoenixError(APIError):
    pass


class PhoenixAPI(JSONAPI):
    """A client for the endpoints above, and through `send` for the ones `fiden.sinks.phoenix` writes
    to (pacing, retries and write safety: `fiden.tracing.http_api`)."""

    error = PhoenixError
    name = "Phoenix"

    def __init__(self, base_url: str, api_key: str | None = None, **kw: Any):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        super().__init__(base_url, headers, secrets=(api_key or "",), **kw)
        self.authenticated = bool(api_key)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, **kw: Any) -> PhoenixAPI:
        env = os.environ if environ is None else environ
        url = DEFAULT_URL
        for key in ENV_URLS:
            if value := (env.get(key) or "").strip():
                url = _OTLP_PATH.sub("", value) if key == "PHOENIX_COLLECTOR_ENDPOINT" else value
                break
        if not re.match(r"^https?://", url, re.IGNORECASE):
            raise PhoenixError(f"{_which(env)} must be a URL such as {DEFAULT_URL}")
        return cls(url, (env.get(ENV_KEY) or "").strip() or None, **kw)

    def _http_message(self, path: str, exc: urllib.error.HTTPError) -> str:
        detail, hint = error_detail(exc), self.hint(exc.code)
        return (
            f"Phoenix {path}: HTTP {exc.code}"
            + (f": {detail[:300]}" if detail else "")
            + (f" ({hint})" if hint else "")
        )

    def hint(self, status: int) -> str | None:
        return {
            401: f"check {ENV_KEY}"
            if self.authenticated
            else f"this Phoenix has auth enabled: set {ENV_KEY}",
            403: "this API key may not read this project",
            404: "no such project or dataset here, or a Phoenix too old for this endpoint: upgrade it",
            422: "Phoenix rejected a parameter; a self-hosted Phoenix may be too old: upgrade it",
            429: "rate limited, and still after retrying: lower --rate or try later",
        }.get(status)

    # -- paging ---------------------------------------------------------------------------------------
    def pages(self, path: str, params: Mapping[str, Any], max_rows: int | None = None) -> Iterator[dict]:
        """Every row of a cursor-paginated endpoint, until `next_cursor` is null."""
        params = dict(params)
        return paginate(
            lambda cursor: self.get(path, {**params, **({"cursor": cursor} if cursor else {})}),
            lambda page: page.get("data") or [],
            lambda page, rows: page.get("next_cursor"),
            max_rows=max_rows, error=self.error, what=f"Phoenix {path}",
        )  # fmt: skip

    def by_ids(
        self,
        path: str,
        key: str,
        ids: Iterable[str],
        params: Mapping[str, Any],
        page: int,
        gone_ok: bool = False,
    ) -> Iterator[dict]:
        """Rows for many ids, the ids sent in batches small enough for any URL limit. With `gone_ok`, a
        batch Phoenix answers 404 (none of its ids exist any more: retention deleted them since they
        were read) is skipped."""
        for batch in _batches(sorted(set(ids)), key):
            try:
                yield from self.pages(path, {**params, key: batch, "limit": page})
            except PhoenixError as exc:
                if not (gone_ok and exc.status == 404):
                    raise

    # -- endpoints ------------------------------------------------------------------------------------
    @staticmethod
    def project_path(project: str) -> str:
        return "/v1/projects/" + urllib.parse.quote(project, safe="")

    def spans(self, project: str, max_rows: int | None = None, **filters: Any) -> Iterator[dict]:
        """`filters`: start_time, end_time, trace_id (a list), attribute (a list of `key:value`), ..."""
        return self.pages(self.project_path(project) + "/spans", {"limit": SPAN_PAGE, **filters}, max_rows)

    def spans_of_traces(self, project: str, trace_ids: Iterable[str], **filters: Any) -> Iterator[dict]:
        wanted = set(trace_ids)
        rows = self.by_ids(self.project_path(project) + "/spans", "trace_id", wanted, filters, SPAN_PAGE)
        # a Phoenix older than the trace_id filter returns every span: keep the asked-for traces only
        return (r for r in rows if str((r.get("context") or {}).get("trace_id")) in wanted)

    def annotations(self, project: str, scope: str, ids: Iterable[str]) -> Iterator[dict]:
        """`scope`: span, trace or session."""
        path = f"{self.project_path(project)}/{scope}_annotations"
        return self.by_ids(path, f"{scope}_ids", ids, {}, ANNOTATION_PAGE, gone_ok=True)

    def dataset(self, name_or_id: str) -> dict:
        """A dataset by name, else by id."""
        for d in self.pages("/v1/datasets", {"name": name_or_id, "limit": 100}):
            if d.get("name") == name_or_id:  # a server that ignores `name` lists them all
                return d
        try:
            return self.get("/v1/datasets/" + urllib.parse.quote(name_or_id, safe=""))["data"]
        except PhoenixError as exc:
            if exc.status in (404, 422):
                raise PhoenixError(f"Phoenix has no dataset named {name_or_id!r}", exc.status) from None
            raise

    def examples(self, dataset_id: str) -> list[dict]:
        path = f"/v1/datasets/{urllib.parse.quote(dataset_id, safe='')}/examples"
        return list((self.get(path).get("data") or {}).get("examples") or [])

    def experiments(self, dataset_id: str) -> Iterator[dict]:
        path = f"/v1/datasets/{urllib.parse.quote(dataset_id, safe='')}/experiments"
        return self.pages(path, {"limit": EXPERIMENT_PAGE})

    def runs(self, experiment_id: str) -> Iterator[dict]:
        """An experiment's runs (`GET /v1/experiments/{id}/runs`: id, dataset_example_id,
        repetition_number, ...)."""
        path = f"/v1/experiments/{urllib.parse.quote(experiment_id, safe='')}/runs"
        return self.pages(path, {"limit": EXPERIMENT_PAGE})

    def experiment_runs(self, experiment_id: str) -> list[dict]:
        runs = self.get(f"/v1/experiments/{urllib.parse.quote(experiment_id, safe='')}/json")
        return [r for r in runs if isinstance(r, dict)] if isinstance(runs, list) else []


def _which(env: Mapping[str, str]) -> str:
    return next((k for k in ENV_URLS if (env.get(k) or "").strip()), "the Phoenix URL")


def _batches(ids: list[str], key: str) -> Iterator[list[str]]:
    batch: list[str] = []
    size = 0
    for i in ids:
        cost = len(key) + len(urllib.parse.quote(i, safe="")) + 2
        if batch and (size + cost > URL_BUDGET or len(batch) >= MAX_IDS):
            yield batch
            batch, size = [], 0
        batch.append(i)
        size += cost
    if batch:
        yield batch


def project_from_env(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    return next((v.strip() for k in ENV_PROJECTS if (v := env.get(k) or "").strip()), DEFAULT_PROJECT)


def _trace_id(span: dict) -> str:
    return str((span.get("context") or {}).get("trace_id") or "")


def _span_id(span: dict) -> str:
    return str((span.get("context") or {}).get("span_id") or "")


def fetch(
    api: PhoenixAPI,
    project: str,
    since: float,
    until: float | None = None,
    *,
    session: str | None = None,
    trace: str | None = None,
    max_spans: int | None = None,
    annotations: bool = True,
    dataset: str | None = None,
    experiments: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """The spans of `project` started in [since, until), their span, trace and session annotations,
    and optionally a dataset's examples and its experiments' runs (with the runs' spans), as a bundle
    `from_phoenix` reads and `--save-raw` writes. A trace that began before `since` brings only its
    later spans; those whose parent is missing are counted in `meta.orphan_spans`."""
    say = progress or (lambda m: None)
    window = {"start_time": iso(since), "end_time": iso(until) if until else None}
    if trace:
        spans = list(api.spans_of_traces(project, [trace], **window))
    elif session:
        # the spans recorded in the session name its traces; then every span of those traces
        found = api.spans(project, attribute=[f"session.id:{json.dumps(session)}"], **window)
        traces = {_trace_id(s) for s in found if (s.get("attributes") or {}).get("session.id") == session}
        spans = list(api.spans_of_traces(project, traces, **window)) if traces else []
    else:
        spans = list(api.spans(project, max_spans, **window))
    n_spans, n_traces = len({_span_id(s) for s in spans}), len({_trace_id(s) for s in spans})
    say(f"{count(n_spans, 'span')} from {count(n_traces, 'trace')}")  # pages may repeat a span
    bundle: dict[str, Any] = {
        "source": "phoenix",
        "api": "v1",
        "base_url": api.host,
        "project": project,
        "fetched_at": iso(time.time()),
        "window": {k: v for k, v in window.items() if v},
        "spans": spans,
    }
    if annotations and spans:
        ids = {
            "span": {_span_id(s) for s in spans},
            "trace": {_trace_id(s) for s in spans},
            "session": {v for s in spans if (v := otel_session(s.get("attributes") or {}))},
        }
        counts = []
        for scope, wanted in ids.items():
            rows = list(api.annotations(project, scope, wanted)) if wanted else []
            bundle[f"{scope}_annotations"] = rows
            counts.append(f"{len(rows)} {scope}")
        say("annotations: " + ", ".join(counts))
    if dataset:
        bundle["datasets"] = [_dataset(api, dataset, experiments, say)]
    return bundle


def _dataset(api: PhoenixAPI, name: str, experiments: bool, say: Callable[[str], None]) -> dict:
    ds = api.dataset(name)
    entry: dict[str, Any] = {"dataset": ds, "examples": api.examples(str(ds["id"]))}
    if not experiments:
        say(f"dataset {ds.get('name')}: {count(len(entry['examples']), 'example')}")
        return entry
    entry["experiments"], run_spans, n_runs = [], [], 0
    for exp in api.experiments(str(ds["id"])):
        if FIDEN_RUN_KEY in (exp.get("metadata") or {}):
            continue  # a gate run `fiden push phoenix` wrote, not an experiment of the agent's
        runs = api.experiment_runs(str(exp["id"]))
        n_runs += len(runs)
        entry["experiments"].append({"experiment": exp, "runs": runs})
        traces = {str(r["trace_id"]) for r in runs if r.get("trace_id")}
        if traces and exp.get("project_name"):  # a run's spans live in the experiment's own project
            run_spans += api.spans_of_traces(str(exp["project_name"]), traces)
    entry["spans"] = run_spans
    say(
        f"dataset {ds.get('name')}: {count(len(entry['examples']), 'example')}, "
        f"{count(len(entry['experiments']), 'experiment')}, {count(n_runs, 'run')} "
        f"({count(len(run_spans), 'span')})"
    )
    return entry
