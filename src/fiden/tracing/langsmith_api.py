"""Read runs out of LangSmith's v2 API, for `fiden import langsmith`.

`Client.list_runs` is deprecated in the langsmith SDK (removed after 2027-02-15) for
`client.runs.query_v2`, and the server's `POST /runs/query` is going away. This reads what replaces
them, with the standard library only.

Credentials come only from the environment: LANGSMITH_API_KEY (LANGCHAIN_API_KEY as a fallback), sent
as the `X-API-Key` header, and LANGSMITH_ENDPOINT (LANGCHAIN_ENDPOINT; default
https://api.smith.langchain.com, EU: https://eu.api.smith.langchain.com). An org-scoped key also needs
LANGSMITH_WORKSPACE_ID, sent as `X-Tenant-Id`. The key appears in no message, log line, exception or
repr.

Endpoints read (https://api.smith.langchain.com/openapi.json; langsmith 0.18.3's generated client):

- GET /api/v2/sessions?name=NAME: a project's id from its name (`items`, `next_cursor`).
- POST /api/v2/runs/query: run rows for `project_ids` started in [`min_start_time`,
  `max_start_time`), newest first. `min_start_time` defaults to one day ago and the window may span at
  most 401 days, so both are always sent. Without `selects` only `id` comes back, so every field fiden
  reads is asked for. `page_size` is at most 1,000; the next page is asked for by sending the response's
  `next_cursor` back as `cursor` with the same body, and `next_cursor` is null on the last page.
  `trace_id` limits it to one trace and `trace_filter` (v2 filter syntax, e.g. `thread_id:"..."`) to
  traces whose root matches.
- GET /api/v1/feedback: feedback rows (key, score, value, correction, run, trace or thread), `limit` up
  to 100 with `offset` paging; not deprecated.

LangSmith Cloud limits each caller per endpoint in fixed windows
(https://docs.langchain.com/langsmith/cloud-rate-limits): the deprecated `POST /runs/query` allows 15
requests per 10 s per API key, any request 1,000 per 10 s, and `GET /feedback` 3,000 a minute per
workspace; the v2 query is not listed. Requests are spaced to `per_minute` (default 60) and a 429 waits
for its Retry-After header when it has one, else backs off exponentially.
"""

from __future__ import annotations

import os
import re
import time
import urllib.error
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from fiden.tracing.http_api import JSONAPI, APIError, count, error_detail, iso, paginate

DEFAULT_ENDPOINT = "https://api.smith.langchain.com"
ENV_KEY, ENV_KEY_FALLBACK = "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"
ENV_ENDPOINT, ENV_ENDPOINT_FALLBACK = "LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"
ENV_WORKSPACE = "LANGSMITH_WORKSPACE_ID"
ENV_PROJECT, ENV_PROJECT_FALLBACK = "LANGSMITH_PROJECT", "LANGCHAIN_PROJECT"
DEFAULT_PROJECT = "default"  # where the SDK traces when no project is set

# Every run field fiden reads (RunSelectField). Not SHARE_URL (anyone holding it can view the run) or
# ATTACHMENTS (pre-signed download URLs), and not EVENTS (streamed tokens) or MANIFEST.
RUN_SELECTS = [
    "ID", "NAME", "RUN_TYPE", "STATUS", "START_TIME", "END_TIME", "LATENCY_SECONDS", "FIRST_TOKEN_TIME",
    "ERROR", "EXTRA", "METADATA", "INPUTS", "OUTPUTS", "PARENT_RUN_IDS", "PROJECT_ID", "TRACE_ID",
    "THREAD_ID", "DOTTED_ORDER", "IS_ROOT", "REFERENCE_EXAMPLE_ID", "TAGS", "FEEDBACK_STATS",
    "PROMPT_TOKENS", "COMPLETION_TOKENS", "TOTAL_TOKENS", "PROMPT_COST", "COMPLETION_COST", "TOTAL_COST",
    "PROMPT_TOKEN_DETAILS", "COMPLETION_TOKEN_DETAILS", "INSERTED_AT",
]  # fmt: skip
RUN_PAGE, FEEDBACK_PAGE = 1000, 100
MAX_WINDOW_DAYS = 401
_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

__all__ = ["LangSmithAPI", "LangSmithError", "fetch", "iso"]


class LangSmithError(APIError):
    pass


def api_base(endpoint: str) -> str:
    """The host the API paths hang off: an endpoint given as `.../api` or `.../api/v1` (as the SDK
    accepts) loses the suffix."""
    base = endpoint.strip().strip("\"'").rstrip("/")
    for suffix in ("/api/v1", "/api"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


class LangSmithAPI(JSONAPI):
    """A client for the endpoints above, and through `send` for the ones `fiden.sinks.langsmith` writes
    to (pacing, retries and write safety: `fiden.tracing.http_api`)."""

    error = LangSmithError
    name = "LangSmith"

    def __init__(self, endpoint: str, api_key: str, *, workspace_id: str | None = None, **kw: Any):
        if not api_key:
            raise LangSmithError(f"set {ENV_KEY}")
        headers = {"X-API-Key": api_key, **({"X-Tenant-Id": workspace_id} if workspace_id else {})}
        kw.setdefault("per_minute", 60)
        super().__init__(api_base(endpoint), headers, secrets=(api_key,), **kw)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, **kw: Any) -> LangSmithAPI:
        env = os.environ if environ is None else environ

        def first(*names: str) -> str | None:
            return next((env[n].strip() for n in names if (env.get(n) or "").strip()), None)

        key = first(ENV_KEY, ENV_KEY_FALLBACK)
        if not key:
            raise LangSmithError(
                f"set {ENV_KEY} (a LangSmith API key) and, unless you use {DEFAULT_ENDPOINT}, {ENV_ENDPOINT}"
            )
        endpoint = first(ENV_ENDPOINT, ENV_ENDPOINT_FALLBACK) or DEFAULT_ENDPOINT
        return cls(endpoint, key.strip("\"'"), workspace_id=first(ENV_WORKSPACE), **kw)

    def _http_message(self, path: str, exc: urllib.error.HTTPError) -> str:
        detail = error_detail(exc)
        hint = {
            401: f"check {ENV_KEY}, and that {ENV_ENDPOINT} is your region (EU: https://eu.api.smith.langchain.com)",
            403: f"this key may not read this workspace; an org-scoped key also needs {ENV_WORKSPACE}",
            404: "no such project, or this LangSmith does not serve the v2 API (self-hosted: v0.16 or later)",
            422: "the request was refused as invalid (a project or trace id must be a UUID)",
            429: "rate limited, and still after retrying: lower --rate or try later",
            501: "this deployment's query backend has no v2 filters (--thread needs them)",
        }.get(exc.code)
        return (
            f"LangSmith {path}: HTTP {exc.code}"
            + (f": {detail[:300]}" if detail else "")
            + (f" ({hint})" if hint else "")
        )

    # -- endpoints ------------------------------------------------------------------------------------
    def project_id(self, project: str) -> str:
        """A tracing project's id, from its id or its exact name."""
        if _UUID.match(project):
            return project
        page = self.get("/api/v2/sessions", {"name": project, "page_size": 1})
        items = [p for p in page.get("items") or [] if isinstance(p, dict) and p.get("name") == project]
        if not items:
            raise LangSmithError(f"LangSmith has no project named {project!r} in this workspace")
        return str(items[0]["id"])

    def runs(self, body: Mapping[str, Any], max_rows: int | None = None) -> Iterator[dict]:
        """Every run of a `/api/v2/runs/query` body, following `next_cursor` to the end."""
        body = {"selects": RUN_SELECTS, "page_size": RUN_PAGE, **body}
        sent = {k: v for k, v in body.items() if v is not None}
        return paginate(
            lambda cursor: self.post("/api/v2/runs/query", {**sent, **({"cursor": cursor} if cursor else {})}),
            lambda page: page.get("items") or [],
            lambda page, rows: page.get("next_cursor"),
            max_rows=max_rows, error=self.error, what="LangSmith /api/v2/runs/query",
        )  # fmt: skip

    def feedback(self, max_rows: int | None = None, **filters: Any) -> Iterator[dict]:
        """`filters`: session (project ids), run, key, min_created_at, max_created_at, ... Offset
        pages: a page shorter than the limit is the last."""
        params = {"limit": FEEDBACK_PAGE, "offset": 0, **filters}
        start, limit = int(params["offset"] or 0), int(params["limit"])
        offset = {"at": start}

        def fetch(cursor):
            offset["at"] = start if cursor is None else cursor
            return self.get("/api/v1/feedback", {**params, "offset": offset["at"]})

        def next_offset(page, rows):  # a page shorter than the limit is the last
            return offset["at"] + len(rows) if len(rows) >= limit else None

        return paginate(fetch, lambda page: page, next_offset,
                        max_rows=max_rows, error=self.error, what="LangSmith /api/v1/feedback")  # fmt: skip


def _quote(value: str) -> str:
    """A value in v2 filter syntax, quoted."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def fetch(
    api: LangSmithAPI,
    since: float,
    until: float | None = None,
    *,
    project: str = DEFAULT_PROJECT,
    thread: str | None = None,
    trace: str | None = None,
    max_runs: int | None = None,
    feedback: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Runs of one project started in [since, until), and the feedback given on it since `since`
    (feedback often arrives after the run, so it has no upper bound), as a bundle `from_langsmith`
    reads and `--save-raw` writes. A trace that began before `since` brings only its later runs; those
    whose parent is missing are counted in `meta.orphan_spans`."""
    until_t = until if until is not None else time.time()
    if until_t - since > MAX_WINDOW_DAYS * 86400:
        raise LangSmithError(
            f"LangSmith queries at most {MAX_WINDOW_DAYS} days at a time: narrow --since/--until"
        )
    pid = api.project_id(project)
    body = {
        "project_ids": [pid],
        "min_start_time": iso(since),
        "max_start_time": iso(until_t),
        "trace_id": trace,
        "trace_filter": f"thread_id:{_quote(thread)}" if thread else None,
    }
    runs = list(api.runs(body, max_runs))
    if progress:
        n_runs, n_traces = len({r.get("id") for r in runs}), len({r.get("trace_id") for r in runs})
        progress(f"{count(n_runs, 'run')} from {count(n_traces, 'trace')}")
    rows: list[dict] = []
    if feedback:
        rows = list(api.feedback(session=[pid], min_created_at=iso(since)))
        if trace or thread or max_runs is not None:  # keep what is about the runs read
            ids = {str(r.get("id")) for r in runs} | {str(r.get("trace_id")) for r in runs}
            rows = [f for f in rows if str(f.get("run_id")) in ids or str(f.get("trace_id")) in ids
                    or (thread and f.get("feedback_thread_id") == thread)]  # fmt: skip
        if progress:
            progress(f"{len(rows)} feedback")
    return {
        "source": "langsmith",
        "api": "v2",
        "endpoint": api.host,
        "project": {"id": pid, **({"name": project} if project != pid else {})},
        "fetched_at": iso(time.time()),
        "window": {"min_start_time": body["min_start_time"], "max_start_time": body["max_start_time"]},
        "runs": runs,
        "feedback": rows,
    }
