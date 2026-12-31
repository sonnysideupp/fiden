"""fiden's one HTTP client: the JSON-over-HTTP client under the trace importers (`langfuse_api`,
`langsmith_api`, `phoenix_api`, `braintrust_api`), the sinks and the GitHub comment, and the
transport under fiden's model adapters (`fiden.llm`), worker, loop webhook and sign-in.

Standard library only. Requests are spaced to a per-minute budget, a 429 is retried, and server
errors and dropped connections are retried, for a write only when it is idempotent (`JSONAPI.send`),
all through the one retry loop (`retrying`: exponential backoff, or the Retry-After or
Retry-After-Ms header when it asks for longer). Every failure,
including a body cut short or one that is not JSON, comes out as the client's `APIError`.

What every request here gets (`safe_urlopen`):

- **http and https only.** A `file:` or other scheme is refused before anything is opened.
- **Credentials never follow a redirect to another origin.** A redirect that changes the scheme,
  host or port is followed without any header but a short allow-list (Accept, User-Agent, ...), so
  an `Authorization`, `X-API-Key` or cookie sent to the configured host never reaches another one
  (Braintrust hands large query results over from object storage this way: a pre-signed URL needs
  no credential).
- **A bounded Retry-After.** `retry_after_seconds` reads seconds or an HTTP date, ignores values
  that are not finite, and `JSONAPI` refuses to wait more than `max_retry_after` (300 s by default)
  rather than sleeping for whatever a server says.
- **Paging that ends.** `paginate` follows cursors (or offsets) and raises when a server repeats a
  cursor or a page, instead of looping forever or stopping silently with part of the rows.

Credentials live only in the headers a subclass builds: they appear in no message, log line,
exception or repr, and one a server echoes back in an error is masked.
"""

from __future__ import annotations

import errno
import hashlib
import http.client
import json
import math
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from types import MappingProxyType
from typing import Any, NamedTuple

SCHEMES = ("http", "https")
MAX_RETRY_AFTER = 300.0  # seconds: the longest Retry-After a client here waits out by itself
# Headers a redirect to another origin keeps; everything else (credentials included) is dropped.
_PORTABLE_HEADERS = {"accept", "accept-encoding", "accept-language", "user-agent", "content-type"}


def _origin(url: str) -> tuple[str, str, int | None]:
    u = urllib.parse.urlsplit(url)
    scheme = u.scheme.lower()
    try:
        port = u.port
    except ValueError:
        port = None
    return scheme, (u.hostname or "").lower(), port or {"http": 80, "https": 443}.get(scheme)


def check_url(url: str) -> str:
    """`url`, or ValueError when its scheme is not http or https."""
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme not in SCHEMES:
        raise ValueError(
            f"only http and https URLs are opened, not {scheme or 'a relative URL'}: {url[:200]}"
        )
    return url


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Follows redirects to http(s) only, and drops every header but `_PORTABLE_HEADERS` when the
    origin (scheme, host, port) changes: credentials are for the host they were configured for."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme.lower() not in SCHEMES:
            raise urllib.error.HTTPError(
                newurl, code, f"redirect to a non-http(s) URL refused: {msg}", headers, fp
            )
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and _origin(req.full_url) != _origin(new.full_url):
            for name in list(new.headers):
                if name.lower() not in _PORTABLE_HEADERS:
                    del new.headers[name]
            new.unredirected_hdrs.clear()
        return new


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect: a 3xx is an HTTPError. For endpoints that must stay where they were
    checked to be (a local model on loopback must not be sent anywhere else)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, f"redirect to {newurl[:200]} refused: this endpoint follows no redirect",
            headers, fp,
        )  # fmt: skip


_OPENER = urllib.request.build_opener(_SafeRedirect)
_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirect)


def safe_urlopen(
    req: urllib.request.Request | str, timeout: float | None = None, *, follow_redirects: bool = True
) -> Any:
    """`urllib.request.urlopen` with fiden's rules: http(s) only, no credentials across origins.
    `follow_redirects=False` refuses every redirect (an HTTPError with the 3xx code)."""
    url = req.full_url if isinstance(req, urllib.request.Request) else req
    check_url(url)
    opener = _OPENER if follow_redirects else _NO_REDIRECT_OPENER
    if timeout is None:
        return opener.open(req)
    return opener.open(req, timeout=timeout)


def retry_after_seconds(headers: Any, now: float | None = None) -> float | None:
    """How long a response asks to wait before retrying: `Retry-After-Ms`, else `Retry-After` in
    seconds or as an HTTP date. None when it does not say, or says something that is not a finite,
    non-negative time (`inf`, `NaN`, garbage): such a value is ignored, never obeyed."""
    if not headers:
        return None
    get = headers.get if hasattr(headers, "get") else dict(headers).get
    ms = get("retry-after-ms") or get("Retry-After-Ms")
    if ms is not None:
        try:
            x = float(str(ms).strip()) / 1000
        except ValueError:
            x = math.nan
        if math.isfinite(x) and x >= 0:
            return x
    value = get("retry-after") or get("Retry-After")
    if value is None:
        return None
    text = str(value).strip()
    try:
        x = float(text)
    except ValueError:
        try:
            when = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:  # an HTTP date is always GMT (RFC 9110)
            from datetime import UTC

            when = when.replace(tzinfo=UTC)
        x = when.timestamp() - (time.time() if now is None else now)
        return max(0.0, x)
    return x if math.isfinite(x) and x >= 0 else None


# HTTP statuses worth sending a request again for: rate limited, or the server's (or a gateway's)
# failure; 529 is Anthropic's "overloaded". The one list for every client here and in fiden.llm.
RETRY_STATUSES = (429, 500, 502, 503, 504, 529)
# A request that failed with one of these may or may not have reached the server: only an
# idempotent one is sent again. (urllib.error.HTTPError is a URLError: test for it first.)
CONNECTION_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError)


_UNREACHABLE_ERRNOS = {errno.ECONNREFUSED, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EHOSTDOWN}


def unreachable(exc: BaseException) -> bool:
    """Whether `exc` says the host could not be reached at all: the connection was refused, the name
    does not resolve, or there is no route to it. Unlike a reset or a timeout, sending again a few
    seconds later almost never helps, so clients here retry it once, not with the full backoff."""
    if isinstance(exc, urllib.error.HTTPError):
        return False
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, socket.gaierror | ConnectionRefusedError):
        return True
    return isinstance(reason, OSError) and reason.errno in _UNREACHABLE_ERRNOS


def describe(exc: BaseException) -> str:
    """A failed request's reason, in a few words (no URL, so no credential in a query string)."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    reason = getattr(exc, "reason", None) or exc
    if isinstance(reason, socket.gaierror):
        return f"could not resolve the host ({reason.strerror or reason})"
    return getattr(reason, "strerror", None) or str(reason) or type(reason).__name__


class RetryAfterTooLong(Exception):
    """The server asked to wait `asked` seconds (Retry-After), more than the client waits out by
    itself; the HTTP error it came with is `__cause__`."""

    def __init__(self, asked: float):
        super().__init__(f"Retry-After {asked:,.0f} s")
        self.asked = asked


def backoff(attempt: int, asked: float | None = None, *, cap: float = 60.0) -> float:
    """Seconds to wait before sending again after try `attempt` (0 is the first) failed: 1, 2, 4, ...
    up to `cap`, or what the server asked (Retry-After) when that is longer."""
    wait = min(cap, 2.0**attempt)
    return wait if asked is None else max(wait, asked)


def retrying[T](
    call: Callable[[int], T],
    *,
    retries: int,
    retry_on: Callable[[Exception], bool],
    max_retry_after: float = MAX_RETRY_AFTER,
    sleep: Callable[[float], None] | None = None,
    on_retry: Callable[[int, float, Exception], None] | None = None,
) -> T:
    """`call(attempt)`, sent again up to `retries` times while it raises an exception `retry_on`
    accepts, after `backoff` (honoring an HTTP error's Retry-After). The last exception is raised
    as it is; a Retry-After over `max_retry_after` is not waited out but raised at once as
    `RetryAfterTooLong` (from the HTTP error), so a long limit is the caller's to report or wait for.
    `on_retry(attempt, wait, exc)` is told before each wait, so a caller can say why it is waiting.
    This is fiden's one retry loop: `JSONAPI.send` and the model adapters (`fiden.llm`) use it."""
    for attempt in range(retries + 1):
        try:
            return call(attempt)
        except Exception as exc:
            if attempt >= retries or not retry_on(exc):
                raise
            asked = retry_after_seconds(exc.headers) if isinstance(exc, urllib.error.HTTPError) else None
            if asked is not None and asked > max_retry_after:
                raise RetryAfterTooLong(asked) from exc
            wait = backoff(attempt, asked)
            if on_retry is not None:
                on_retry(attempt, wait, exc)
            (sleep or time.sleep)(wait)
    raise AssertionError("unreachable")


class APIError(RuntimeError):
    """A request that failed. `network` is True when no usable response came back at all (refused,
    unresolved, reset, timed out): a network failure, which the command line exits 70 for, where a
    refusal by the service (a bad key, an unknown project) is the user's to fix (64)."""

    def __init__(self, message: str, status: int | None = None, network: bool = False):
        super().__init__(message)
        self.status, self.network = status, network


class Response(NamedTuple):
    status: int
    body: Any
    headers: Mapping[str, str] = MappingProxyType({})  # names in lower case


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
        max_retry_after: float = MAX_RETRY_AFTER,
        notify: Callable[[str], None] | None = None,
    ):
        self.host = check_url(host.rstrip("/")) if "://" in host else host.rstrip("/")
        from fiden import __version__  # here: fiden/__init__ imports modules that import this one

        self._headers = {"Accept": "application/json", "User-Agent": f"fiden/{__version__}", **headers}
        self.interval = 60.0 / per_minute if per_minute and per_minute > 0 else 0.0
        self.retries, self.timeout, self.max_retry_after = retries, timeout, max_retry_after
        self._urlopen, self._sleep, self._clock = urlopen, sleep, clock
        self._notify = notify or (lambda line: print(line, file=sys.stderr, flush=True))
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
        check_url(url)

        def once(attempt: int) -> tuple[int, bytes, dict[str, str]]:
            self._pace()
            self.requests += 1
            req = urllib.request.Request(url, data=data, headers=sent, method=method)  # noqa: S310 - safe_urlopen refuses every scheme but http(s)
            with self._urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
                status = getattr(resp, "status", None) or resp.getcode()
                got = {k.lower(): v for k, v in (getattr(resp, "headers", None) or {}).items()}
            return status, raw, got

        unreached = [0]  # tries that could not reach the host at all

        def retry_on(exc: Exception) -> bool:
            if isinstance(exc, urllib.error.HTTPError):  # refused, not applied: a 429 is always sent again
                return exc.code == 429 or (idempotent and exc.code in RETRY_STATUSES)
            if unreachable(exc):  # refused, no such host, no route: never applied, and retried once
                unreached[0] += 1
                return unreached[0] <= 1
            # reset, timed out, or a body cut short (IncompleteRead): the request may or may not
            # have been applied, so only an idempotent one is sent again
            return idempotent and isinstance(exc, CONNECTION_ERRORS)

        def on_retry(attempt: int, wait: float, exc: Exception) -> None:
            of = 1 if unreachable(exc) else self.retries
            self._notify(f"[fiden] {self.name} {path}: {describe(exc)}; retrying ({min(attempt + 1, of)}/{of}) "
                         f"in {wait:.0f}s…")  # fmt: skip

        try:
            status, raw, got = retrying(
                once,
                retries=self.retries,
                retry_on=retry_on,
                max_retry_after=self.max_retry_after,
                sleep=self._sleep,
                on_retry=on_retry,
            )
        except RetryAfterTooLong as long:
            code = getattr(long.__cause__, "code", None)
            what = "rate limited" if code == 429 else "unavailable"
            raise self.error(
                f"{self.name} {path}: HTTP {code}, {what} for {long.asked:,.0f} s (Retry-After), more "
                f"than the {self.max_retry_after:,.0f} s this client waits; try again later",
                code,
            ) from None
        except urllib.error.HTTPError as exc:
            raise self.error(self._mask(self._http_message(path, exc)), exc.code) from None
        except CONNECTION_ERRORS as exc:
            reason = getattr(exc, "reason", None) or f"{type(exc).__name__}: {exc}"
            # the specific cause when there is one (a name that does not resolve), as the retry line said it
            what = (describe(exc) if isinstance(reason, socket.gaierror)
                    else f"could not connect or read the response ({reason})")  # fmt: skip
            raise self.error(self._mask(f"{self.name} {path}: {what}"), network=True) from None
        return Response(status, self._parse(path, status, raw), got)

    def _parse(self, path: str, status: int, raw: bytes) -> Any:
        if not raw or not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            looks = "an HTML page (a login page or proxy?)" if raw.lstrip()[:1] == b"<" else "not JSON"
            raise self.error(f"{self.name} {path}: HTTP {status} but the body is {looks}", status) from None

    def request(
        self, method: str, path: str, params: Mapping[str, Any] | None = None, body: Any = None
    ) -> Any:
        """One JSON request, retried as a read is (`send`); the parsed body."""
        return self.send(method, path, params, body).body

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        return self.request("GET", path, params)

    def post(self, path: str, body: Any, params: Mapping[str, Any] | None = None) -> Any:
        return self.request("POST", path, params, body)

    def _mask(self, text: str) -> str:
        """`text` with every credential replaced by ***: a server may echo a header in its error."""
        for s in self._secrets:
            text = text.replace(s, "***")
        return text

    def _http_message(self, path: str, exc: urllib.error.HTTPError) -> str:
        detail = error_detail(exc)
        return f"{self.name} {path}: HTTP {exc.code}" + (f": {detail[:300]}" if detail else "")


def paginate(
    fetch: Callable[[Any], Any],
    rows: Callable[[Any], Any],
    next_cursor: Callable[[Any, list], Any],
    *,
    max_rows: int | None = None,
    error: type[APIError] = APIError,
    what: str = "paging",
    max_pages: int = 100_000,
) -> Iterator[Any]:
    """Every row of a paged endpoint. `fetch(cursor)` gets one page (cursor None first), `rows(page)`
    its rows (a list), `next_cursor(page, rows)` the next cursor, or None/"" on the last page. An
    offset endpoint is the same with `next_cursor` returning the next offset.

    Paging never loops and never ends quietly with part of the rows: a page that is not the shape
    expected, a cursor seen before after a page with rows, the same rows twice in a row (a server
    that ignores `offset`), or more than `max_pages` pages raise `error`. A repeated cursor after an
    empty page is the end: there is nothing more at that position."""
    cursor, seen, last, n = None, set(), None, 0
    for _ in range(max_pages):
        page = fetch(cursor)
        try:
            items = rows(page)
        except (AttributeError, KeyError, TypeError):  # a list where an object was expected, ...
            items = False
        if items is None:
            items = []
        if not isinstance(items, list):
            raise error(f"{what}: unexpected response (no list of rows in it); {n} rows read before it")
        digest = (
            hashlib.sha256(json.dumps(items, sort_keys=True, default=str).encode()).hexdigest()
            if items
            else None
        )
        if digest is not None and digest == last:
            raise error(f"{what}: the server sent the same page twice (does it ignore the paging parameter?); "
                        f"stopped after {n} rows, so the result would be partial")  # fmt: skip
        last = digest
        for row in items:
            yield row
            n += 1
            if max_rows is not None and n >= max_rows:
                return
        try:
            nxt = next_cursor(page, items)
        except (AttributeError, KeyError, TypeError):
            nxt = None
        if nxt is None or nxt == "":
            return
        key = json.dumps(nxt, sort_keys=True, default=str)
        if key in seen:
            if not items:
                return
            raise error(f"{what}: the server repeated a cursor; stopped after {n} rows, so the result "
                        "would be partial")  # fmt: skip
        seen.add(key)
        cursor = nxt
    raise error(f"{what}: more than {max_pages:,} pages; stopped after {n} rows")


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
