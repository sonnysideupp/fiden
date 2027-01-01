"""Read events and their traces out of Raindrop's Query API, for `fiden import raindrop`.

fiden talks to Raindrop only over its public, documented APIs (https://www.raindrop.ai/docs; the
Query API's OpenAPI document is https://query.raindrop.ai/v1/openapi.json). The Query API is in
beta: Raindrop grants access on request.

Configuration comes only from the environment:

- the key: RAINDROP_QUERY_API_KEY, an Organization API key (Raindrop's docs: "use your
  Organization API Key for the Query API, not the Write Key"), sent as `Authorization: Bearer
  <key>`. It appears in no message, log line, exception or repr.
- the project: `--project`, else RAINDROP_PROJECT_ID, sent as `X-Raindrop-Project-Id`; without
  one Raindrop reads the org's Production project (`default`).
- the server: RAINDROP_QUERY_URL, default https://query.raindrop.ai (for a proxy or a test).

Endpoints read:

- GET /v1/events: AI events (`id`, `event_name`, `user_id`, `convo_id`, `timestamp`, `user_input`,
  `assistant_output`, `model`, `signals`, `tool_calls`, `error_spans`, `feature_flags`,
  `properties`, ...), `limit` up to 500, `order_by=+timestamp`, `timestamp[gte]` / `timestamp[lt]`,
  `user_id`, `convo_id`; pages are `{"data": [...], "meta": {"cursor", "has_more"}}`.
- GET /v1/events/{id}: one event (`--trace`).
- GET /v1/traces?event_id=: the spans of an event's trace (`span_type`, `status`, times in
  nanoseconds, `input`, `output`, tokens, `model`, `attributes`), `limit` up to 1,000, cursor pages.
- GET /v1/signals: the project's signal definitions, for each signal's sentiment (a NEGATIVE signal
  on an event is feedback of 0, a POSITIVE one of 1).

Raindrop limits each key to 400 requests a minute; fiden asks for at most 300 by default (`--rate`),
waits as long as a 429's Retry-After says, and retries server errors and dropped connections.
"""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.parse
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from fiden.tracing.http_api import JSONAPI, APIError, count, error_detail, iso, paginate

DEFAULT_URL = "https://query.raindrop.ai"
ENV_KEY = "RAINDROP_QUERY_API_KEY"
ENV_PROJECT = "RAINDROP_PROJECT_ID"
ENV_URL = "RAINDROP_QUERY_URL"
EVENT_PAGE, SPAN_PAGE, SIGNAL_PAGE = 500, 1000, 100
DEFAULT_RATE = 300  # of the 400 a minute Raindrop allows a key
FIDEN_SIGNAL_PREFIX = "fiden_"  # what `fiden push raindrop` writes; never read back as feedback


class RaindropError(APIError):
    """A Raindrop API error; the message never holds the key."""


class RaindropQueryAPI(JSONAPI):
    """A client for the Query API endpoints above (pacing, retries: `fiden.tracing.http_api`)."""

    error = RaindropError
    name = "Raindrop"

    def __init__(self, api_key: str, *, project: str | None = None, base_url: str = DEFAULT_URL, **kw: Any):
        headers = {"Authorization": f"Bearer {api_key}"}
        if project:
            headers["X-Raindrop-Project-Id"] = project
        super().__init__(base_url, headers, secrets=(api_key,), **kw)
        self.project = project or "default"

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None, *, project: str | None = None, **kw: Any
    ) -> RaindropQueryAPI:
        env = os.environ if environ is None else environ
        key = (env.get(ENV_KEY) or "").strip()
        if not key:
            raise RaindropError(f"set {ENV_KEY} to an Organization API key with Query API access "
                                "(https://app.raindrop.ai/settings/api-keys); the Query API is in beta")  # fmt: skip
        project = project or (env.get(ENV_PROJECT) or "").strip() or None
        return cls(key, project=project, base_url=(env.get(ENV_URL) or "").strip() or DEFAULT_URL, **kw)

    def _http_message(self, path: str, exc: urllib.error.HTTPError) -> str:
        detail = error_detail(exc)
        hint = {
            401: f"check {ENV_KEY} (an Organization API key, not the write key)",
            403: f"this key may not read project {self.project!r}, or it is archived or unknown",
            400: "Raindrop rejected a parameter (a malformed project slug?)",
            429: "rate limited, and still after retrying: lower --rate or try later",
        }.get(exc.code)
        return (
            f"Raindrop {path}: HTTP {exc.code}"
            + (f": {detail[:300]}" if detail else "")
            + (f" ({hint})" if hint else "")
        )

    def _pages(self, path: str, params: dict, limit: int, max_rows: int | None = None) -> Iterator[dict]:
        def fetch(cursor):
            return self.get(path, {**params, "limit": limit, "cursor": cursor})

        def next_cursor(page, rows):
            meta = page.get("meta") or {}
            return meta.get("cursor") if meta.get("has_more") else None

        yield from paginate(fetch, lambda page: page.get("data"), next_cursor, max_rows=max_rows,
                            error=RaindropError, what=f"Raindrop {path}")  # fmt: skip

    def events(self, since: float, until: float | None = None, *, user: str | None = None,
               convo: str | None = None, max_rows: int | None = None) -> Iterator[dict]:  # fmt: skip
        params: dict[str, Any] = {"order_by": "+timestamp", "timestamp[gte]": iso(since)}
        if until:
            params["timestamp[lt]"] = iso(until)
        if user:
            params["user_id"] = user
        if convo:
            params["convo_id"] = convo
        yield from self._pages("/v1/events", params, EVENT_PAGE, max_rows)

    def event(self, event_id: str) -> dict:
        got = self.get(f"/v1/events/{urllib.parse.quote(event_id, safe='')}")
        return got.get("data", got) if isinstance(got, dict) else {}

    def spans(self, event_id: str) -> list[dict]:
        return list(self._pages("/v1/traces", {"event_id": event_id}, SPAN_PAGE))

    def signals(self) -> list[dict]:
        return list(self._pages("/v1/signals", {}, SIGNAL_PAGE))


def fetch(
    api: RaindropQueryAPI,
    since: float,
    until: float | None = None,
    *,
    trace: str | None = None,
    user: str | None = None,
    convo: str | None = None,
    max_events: int | None = None,
    spans: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """The events of [since, until) (or one, `trace`), each event's spans and the signal definitions,
    as the bundle `fiden.tracing.sources.raindrop` reads and `--save-raw` writes."""
    say = progress or (lambda m: None)
    events = [api.event(trace)] if trace else list(api.events(since, until, user=user, convo=convo,
                                                            max_rows=max_events))  # fmt: skip
    say(count(len(events), "event"))
    by_event: dict[str, list[dict]] = {}
    if spans:
        for i, e in enumerate(events):
            if e.get("id"):
                by_event[str(e["id"])] = api.spans(str(e["id"]))
            if (i + 1) % 100 == 0:
                say(f"spans of {i + 1} of {len(events)} events")
        say(f"{count(sum(len(v) for v in by_event.values()), 'span')} from {count(len(by_event), 'trace')}")
    bundle: dict[str, Any] = {
        "source": "raindrop",
        "api": "query-v1",
        "base_url": api.host,
        "project": api.project,
        "fetched_at": iso(time.time()),
        "window": {
            k: v for k, v in {"since": iso(since), "until": iso(until) if until else None}.items() if v
        },
        "events": events,
        "spans": by_event,
        "signals": api.signals(),
    }
    return bundle


# -- writing: the ingest API ------------------------------------------------------------------------

INGEST_URL = "https://api.raindrop.ai"
ENV_WRITE_KEY = "RAINDROP_WRITE_KEY"
ENV_INGEST_URL = "RAINDROP_API_URL"


class RaindropIngestAPI(JSONAPI):
    """Raindrop's HTTP ingest API (`POST /v1/signals/track`), with the project's write key from
    RAINDROP_WRITE_KEY (never in a message or repr); RAINDROP_API_URL overrides the server."""

    error = RaindropError
    name = "Raindrop"

    def __init__(self, write_key: str, *, base_url: str = INGEST_URL, **kw: Any):
        super().__init__(base_url, {"Authorization": f"Bearer {write_key}"}, secrets=(write_key,), **kw)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, **kw: Any) -> RaindropIngestAPI:
        env = os.environ if environ is None else environ
        key = (env.get(ENV_WRITE_KEY) or "").strip()
        if not key:
            raise RaindropError(
                f"set {ENV_WRITE_KEY} to the project's write key (https://app.raindrop.ai/settings)"
            )
        return cls(key, base_url=(env.get(ENV_INGEST_URL) or "").strip() or INGEST_URL, **kw)

    def _http_message(self, path: str, exc: urllib.error.HTTPError) -> str:
        detail = error_detail(exc)
        hint = {401: f"check {ENV_WRITE_KEY} (the write key, not the Query API key)",
                429: "rate limited, and still after retrying: lower --rate or try later"}.get(exc.code)  # fmt: skip
        return (
            f"Raindrop {path}: HTTP {exc.code}"
            + (f": {detail[:300]}" if detail else "")
            + (f" ({hint})" if hint else "")
        )
