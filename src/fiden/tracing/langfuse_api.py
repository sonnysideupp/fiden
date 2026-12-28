"""Read traces out of Langfuse's public API (v4), for `fiden import langfuse` (and write fiden's
results back, for `fiden push langfuse`: `fiden.sinks.langfuse`).

Credentials come only from the environment: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and
LANGFUSE_HOST (default https://cloud.langfuse.com, the EU region). They are sent as HTTP Basic auth,
public key as the user and secret key as the password, as Langfuse's own SDKs do, and appear in no
message, log line, exception or repr.

Endpoints read (https://cloud.langfuse.com/generated/api/openapi.yml, info.version 4):

- GET /api/public/v2/observations: flat observation rows, newest first, `limit` up to 1,000,
  `cursor` pages (the next one in `meta.cursor`, absent on the last page; a page may be short or even
  empty and still have a cursor). Only the `core` and `basic` field groups come back by default, so
  every group fiden reads is asked for.
- GET /api/public/v3/scores: `limit` up to 100, the same cursor pages; `fields=subject` says which
  trace, observation or session each score is about.
- GET /api/public/experiment-items (optional): which experiment and dataset item a trace ran, and
  the item's expected output.

Langfuse counts these against the organisation's General bucket (30 requests a minute on Hobby, 100
on Core, 1,000 on Pro; https://langfuse.com/faq/all/api-limits), so requests are spaced to
`per_minute` (default 30) and a 429 is retried after its Retry-After header, which Langfuse calls
authoritative. Server errors and dropped connections are retried with exponential backoff.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from fiden import __version__
from fiden.limits import retry_after

DEFAULT_HOST = "https://cloud.langfuse.com"
ENV_PUBLIC, ENV_SECRET, ENV_HOST = "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"

# Every field group of an observation row fiden uses (the default is only `core,basic`).
OBSERVATION_FIELDS = "core,basic,time,io,metadata,model,usage,prompt,metrics,trace_context"
SCORE_FIELDS = "subject,details"
EXPERIMENT_ITEM_FIELDS = "core,dataset,io"
OBSERVATION_PAGE, SCORE_PAGE, EXPERIMENT_PAGE = 1000, 100, 100

# What fiden writes back (`fiden push langfuse`): scores named fiden.*, and experiment traces in the
# `fiden` environment. The importer skips both, so fiden never reads its own output as feedback.
FIDEN_SCORE_PREFIX = "fiden."
FIDEN_ENVIRONMENT = "fiden"


class LangfuseError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class LangfuseAPI:
    """A client for the endpoints above (and, through `request`, the ones `fiden.sinks.langfuse`
    writes to). `urlopen`, `sleep` and `clock` are injectable so
    tests run against a local fake server without waiting."""

    def __init__(
        self,
        host: str,
        public_key: str,
        secret_key: str,
        *,
        per_minute: float = 30,
        retries: int = 6,
        timeout: float = 60,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not public_key or not secret_key:
            raise LangfuseError(f"set {ENV_PUBLIC} and {ENV_SECRET}")
        self.host = host.rstrip("/")
        self._auth = "Basic " + base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        self._public_key = public_key  # Langfuse's SDKs also send it on its own, to route the request
        self.interval = 60.0 / per_minute if per_minute and per_minute > 0 else 0.0
        self.retries, self.timeout = retries, timeout
        self._urlopen, self._sleep, self._clock = urlopen, sleep, clock
        self._last: float | None = None
        self.requests = 0

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, **kw: Any) -> LangfuseAPI:
        env = os.environ if environ is None else environ
        missing = [k for k in (ENV_PUBLIC, ENV_SECRET) if not env.get(k)]
        if missing:
            raise LangfuseError(
                f"set {' and '.join(missing)} (a Langfuse project's API keys) and, unless you use "
                f"{DEFAULT_HOST}, {ENV_HOST}"
            )
        return cls(env.get(ENV_HOST) or DEFAULT_HOST, env[ENV_PUBLIC], env[ENV_SECRET], **kw)

    def __repr__(self) -> str:  # never the keys
        return f"LangfuseAPI({self.host!r})"

    # -- requests -------------------------------------------------------------------------------------
    def _pace(self) -> None:
        if self._last is not None and self.interval:
            wait = self._last + self.interval - self._clock()
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> dict:
        return self.request("GET", path, params)[1]

    def request(
        self,
        method: str,
        path: str,
        params: Mapping[str, Any] | None = None,
        body: Any = None,
        *,
        headers: Mapping[str, str] | None = None,
        idempotent: bool = True,
    ) -> tuple[int, dict]:
        """(HTTP status, parsed JSON body). A 429 is always retried: the request was refused, not
        applied. Server errors and dropped connections are retried only when sending the request
        again cannot apply it twice (`idempotent`): a GET, or a write keyed on an id fiden chose."""
        # a list is a repeated parameter (?environment=a&environment=b, the spec's array params)
        query = urllib.parse.urlencode(
            {k: _param(v) for k, v in (params or {}).items() if v is not None and v != "" and v != []},
            doseq=True,
        )
        url = f"{self.host}{path}" + (f"?{query}" if query else "")
        sent = {
            "Authorization": self._auth,
            "X-Langfuse-Public-Key": self._public_key,
            "Accept": "application/json",
            "User-Agent": f"fiden/{__version__}",
            **(headers or {}),
        }
        data = None
        if body is not None:
            data = json.dumps(body, default=str).encode()
            sent["Content-Type"] = "application/json"
        for attempt in range(self.retries + 1):
            self._pace()
            self.requests += 1
            req = urllib.request.Request(url, data=data, headers=sent, method=method)
            try:
                with self._urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    status = getattr(resp, "status", None) or resp.getcode()
                    return status, json.loads(raw) if raw and raw.strip() else {}
            except urllib.error.HTTPError as exc:
                retry = exc.code == 429 or (idempotent and exc.code in (500, 502, 503, 504))
                if retry and attempt < self.retries:
                    self._sleep(self._backoff(attempt, exc))
                    continue
                raise LangfuseError(_http_message(path, exc), exc.code) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if idempotent and attempt < self.retries:
                    self._sleep(min(60.0, 2.0**attempt))
                    continue
                reason = getattr(exc, "reason", exc)
                raise LangfuseError(f"{self.host}{path}: could not connect ({reason})") from None
        raise AssertionError("unreachable")

    def _backoff(self, attempt: int, exc: urllib.error.HTTPError) -> float:
        wait = min(60.0, 2.0**attempt)
        if exc.code == 429:
            resets = retry_after(exc.headers.get("retry-after") if exc.headers else None)
            if resets is not None:  # authoritative, per Langfuse: wait exactly as long as it says
                return max(0.0, resets - time.time())
        return wait

    def pages(self, path: str, params: Mapping[str, Any], max_rows: int | None = None) -> Iterator[dict]:
        """Every row of a cursor-paginated endpoint. Paging ends only when `meta.cursor` is absent:
        a short or empty page with a cursor is not the end."""
        params, n, seen = dict(params), 0, set()
        while True:
            page = self.get(path, params)
            for row in page.get("data") or []:
                yield row
                n += 1
                if max_rows is not None and n >= max_rows:
                    return
            cursor = (page.get("meta") or {}).get("cursor")
            if not cursor or cursor in seen:  # a repeated cursor would loop forever
                return
            seen.add(cursor)
            params["cursor"] = cursor

    # -- endpoints ------------------------------------------------------------------------------------
    def observations(self, max_rows: int | None = None, **filters: Any) -> Iterator[dict]:
        """`filters`: fromStartTime, toStartTime, sessionId, traceId, userId, name, environment, ..."""
        params = {"fields": OBSERVATION_FIELDS, "limit": OBSERVATION_PAGE, **filters}
        return self.pages("/api/public/v2/observations", params, max_rows)

    def scores(self, max_rows: int | None = None, **filters: Any) -> Iterator[dict]:
        """`filters`: fromTimestamp, toTimestamp, traceId or sessionId, name, environment, ..."""
        params = {"fields": SCORE_FIELDS, "limit": SCORE_PAGE, **filters}
        return self.pages("/api/public/v3/scores", params, max_rows)

    def experiment_items(self, max_rows: int | None = None, **filters: Any) -> Iterator[dict]:
        """`filters`: fromStartTime (required by the API), toStartTime, experimentId, ..."""
        params = {"fields": EXPERIMENT_ITEM_FIELDS, "limit": EXPERIMENT_PAGE, **filters}
        return self.pages("/api/public/experiment-items", params, max_rows)


def _param(v: Any) -> str | list[str]:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    return str(v)


def _http_message(path: str, exc: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(exc.read() or b"{}")
        detail = body.get("message") or body.get("error") if isinstance(body, dict) else None
    except (ValueError, OSError):
        detail = None
    hint = {
        401: f"check {ENV_PUBLIC} and {ENV_SECRET}, and that {ENV_HOST} is your project's region",
        403: "this API key may not read (or write) this project",
        404: "this Langfuse does not serve this endpoint (v4 API needed; self-hosted: upgrade)",
        429: "rate limited, and still after retrying: lower --rate or try later",
    }.get(exc.code)
    return (
        f"Langfuse {path}: HTTP {exc.code}"
        + (f": {str(detail)[:300]}" if detail else "")
        + (f" ({hint})" if hint else "")
    )


def iso(t: float) -> str:
    """A Unix time as the ISO 8601 UTC timestamp the API takes."""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1000):03d}Z"


def fetch(
    api: LangfuseAPI,
    since: float,
    until: float | None = None,
    *,
    session: str | None = None,
    trace: str | None = None,
    environment: list[str] | None = None,
    max_observations: int | None = None,
    experiments: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Observation rows started in [since, until), the scores given since `since` (feedback often
    arrives after the run, so scores have no upper bound), and optionally experiment items, as a
    bundle `from_langfuse` reads and `--save-raw` writes. A trace that began before `since` brings
    only its later observations; those whose parent is missing are counted in `meta.orphan_spans`."""
    window = {"fromStartTime": iso(since), "toStartTime": iso(until) if until else None}
    obs = list(
        api.observations(
            max_observations, **window, sessionId=session, traceId=trace, environment=environment
        )
    )
    if progress:
        n_obs, n_traces = len({o.get("id") for o in obs}), len({o.get("traceId") for o in obs})
        progress(f"{n_obs} observations from {n_traces} traces")  # pages may repeat a row
    subject = {"traceId": trace} if trace else {"sessionId": session} if session else {}
    envs = ",".join(environment) if environment else None  # a comma-separated list on this endpoint
    scores = list(api.scores(fromTimestamp=iso(since), environment=envs, **subject))
    if progress:
        progress(f"{len(scores)} scores")
    bundle: dict[str, Any] = {
        "source": "langfuse",
        "api": "v4",
        "host": api.host,
        "fetched_at": iso(time.time()),
        "window": {k: v for k, v in window.items() if v},
        "observations": obs,
        "scores": scores,
    }
    if experiments:
        items = list(api.experiment_items(**window))
        bundle["experimentItems"] = items
        if progress:
            progress(f"{len(items)} experiment items")
    return bundle
