"""The JSON-over-HTTP client under fiden's trace importers and sinks (`langfuse_api`, `langsmith_api`,
`phoenix_api`, `braintrust_api`).

Standard library only. Requests are spaced to a per-minute budget, a 429 is retried after its
Retry-After (or Retry-After-Ms) header, and server errors and dropped connections are retried with
exponential backoff; for a write, only when it is idempotent (`JSONAPI.send`). Credentials live
only in the headers a subclass builds: they appear in no message, log line, exception or repr, and
one a server echoes back in an error is masked. A redirect to another host (Braintrust hands large
query results over from object storage) drops the credential headers first.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, NamedTuple

from fiden import __version__
from fiden.limits import retry_after

RETRY_STATUSES = (429, 500, 502, 503, 504)


class APIError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Response(NamedTuple):
    status: int
    body: Any
    headers: Mapping[str, str] = MappingProxyType({})  # names in lower case


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect, but never carries a credential header to another host: a pre-signed
    object-storage URL needs none, and must never see the API key."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and _origin(newurl) != _origin(req.full_url):
            for name in list(new.headers):
                if name.lower() in _CREDENTIAL_HEADERS:
                    del new.headers[name]
            for name in list(new.unredirected_hdrs):
                if name.lower() in _CREDENTIAL_HEADERS:
                    del new.unredirected_hdrs[name]
        return new


_CREDENTIAL_HEADERS = {"authorization", "x-api-key", "x-tenant-id", "x-langfuse-public-key", "cookie"}


def _origin(url: str) -> tuple[str, str]:
    u = urllib.parse.urlsplit(url)
    return u.scheme.lower(), u.netloc.lower()


safe_urlopen = urllib.request.build_opener(_SafeRedirect).open


@dataclass
class BatchResult:
    """What a batch write did. HTTP 207 (multi-status) carries `{accepted, rejected, errors}`: some
    rows were taken and some refused. It is reported, never retried blindly (the accepted rows are
    already in, and the refused ones will be refused again)."""

    accepted: int
    rejected: int = 0
    errors: list[str] = field(default_factory=list)

    @classmethod
    def of(cls, response: Response, sent: int) -> BatchResult:
        body = response.body if isinstance(response.body, dict) else {}
        if response.status == 207 or {"accepted", "rejected"} <= set(body):
            errors = [
                str(e.get("message", e) if isinstance(e, dict) else e)[:300] for e in body.get("errors") or []
            ]
            return cls(int(body.get("accepted") or 0), int(body.get("rejected") or 0), errors)
        return cls(sent)


class JSONAPI:
    """A paced, retrying JSON client. Subclasses set `error`, build their auth headers and say what
    an HTTP error means (`_http_message`). `urlopen`, `sleep` and `clock` are injectable so tests run
    against a local fake server without waiting."""

    error: type[APIError] = APIError
    name = "API"

    def __init__(
        self,
        host: str,
        headers: Mapping[str, str],
        *,
        per_minute: float = 30,
        retries: int = 6,
        timeout: float = 60,
        urlopen: Callable[..., Any] = safe_urlopen,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        secrets: tuple[str, ...] = (),
    ):
        self.host = host.rstrip("/")
        self._headers = {"Accept": "application/json", "User-Agent": f"fiden/{__version__}", **headers}
        self.interval = 60.0 / per_minute if per_minute and per_minute > 0 else 0.0
        self.retries, self.timeout = retries, timeout
        self._urlopen, self._sleep, self._clock = urlopen, sleep, clock
        self._last: float | None = None
        self.requests = 0
        self._secrets = tuple(sorted({s for s in secrets if s}, key=len, reverse=True))

    def __repr__(self) -> str:  # never the credentials
        return f"{type(self).__name__}({self.host!r})"

    def _pace(self) -> None:
        if self._last is not None and self.interval:
            wait = self._last + self.interval - self._clock()
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def send(
        self,
        method: str,
        path: str,
        params: Mapping[str, Any] | None = None,
        body: Any = None,
        *,
        headers: Mapping[str, str] | None = None,
        idempotent: bool = True,
    ) -> Response:
        """One JSON request, with `params` in the query string (a list is a repeated parameter) and
        `body` sent as JSON; the status and the parsed body. A 429 is always retried: the request was
        refused, not applied. Server errors and dropped connections are retried only when sending it
        again cannot apply it twice (`idempotent`): a read, or a write keyed on ids the caller chose.
        A create the server numbers (a new prompt version) passes `idempotent=False`."""
        query = urllib.parse.urlencode(
            {k: _param(v) for k, v in (params or {}).items() if v is not None and v != "" and v != []},
            doseq=True,
        )
        url = f"{self.host}{path}" + (f"?{query}" if query else "")
        sent = {**self._headers, **(headers or {})}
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
                    got = {k.lower(): v for k, v in (getattr(resp, "headers", None) or {}).items()}
                    return Response(status, json.loads(raw) if raw and raw.strip() else {}, got)
            except urllib.error.HTTPError as exc:
                retry = exc.code == 429 or (idempotent and exc.code in RETRY_STATUSES)
                if retry and attempt < self.retries:
                    self._sleep(self._backoff(attempt, exc))
                    continue
                raise self.error(self._mask(self._http_message(path, exc)), exc.code) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if idempotent and attempt < self.retries:
                    self._sleep(min(60.0, 2.0**attempt))
                    continue
                reason = getattr(exc, "reason", exc)
                raise self.error(f"{self.host}{path}: could not connect ({reason})") from None
        raise AssertionError("unreachable")

    def request(
        self, method: str, path: str, params: Mapping[str, Any] | None = None, body: Any = None
    ) -> Any:
        """One JSON request, retried as a read is (`send`); the parsed body."""
        return self.send(method, path, params, body).body

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        return self.request("GET", path, params)

    def post(self, path: str, body: Any, params: Mapping[str, Any] | None = None) -> Any:
        return self.request("POST", path, params, body)

    def _backoff(self, attempt: int, exc: urllib.error.HTTPError) -> float:
        wait = min(60.0, 2.0**attempt)
        if exc.code == 429 and exc.headers:
            ms = exc.headers.get("retry-after-ms")
            try:
                return max(0.0, float(ms) / 1000)
            except (TypeError, ValueError):
                pass
            resets = retry_after(exc.headers.get("retry-after"))
            if resets is not None:  # the server knows when its window reopens: wait exactly that
                return max(0.0, resets - time.time())
        return wait

    def _mask(self, text: str) -> str:
        """`text` with every credential replaced by ***: a server may echo a header in its error."""
        for s in self._secrets:
            text = text.replace(s, "***")
        return text

    def _http_message(self, path: str, exc: urllib.error.HTTPError) -> str:
        detail = error_detail(exc)
        return f"{self.name} {path}: HTTP {exc.code}" + (f": {detail[:300]}" if detail else "")


def error_detail(exc: urllib.error.HTTPError) -> str | None:
    """The message in an error response: `message`, `error`, or RFC 9457 problem `detail`/`title`; or a
    plain-text body (Phoenix answers errors in text/plain), but not an HTML error page."""
    try:
        text = (exc.read() or b"").decode("utf-8", "replace").strip()
    except OSError:
        return None
    try:
        body = json.loads(text or "{}")
    except ValueError:
        return None if text.startswith("<") else " ".join(text.split()) or None
    if not isinstance(body, dict):
        return None
    detail = body.get("message") or body.get("error") or body.get("detail") or body.get("title")
    return str(detail) if detail else None


def _param(v: Any) -> str | list[str]:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    return str(v)


def iso(t: float) -> str:
    """A Unix time as the ISO 8601 / RFC 3339 UTC timestamp the APIs take."""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1000):03d}Z"


def count(n: int, noun: str) -> str:
    """'1 span', '3 spans': a number of things, for progress lines."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"
