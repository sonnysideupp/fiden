"""What fiden's two standard-library HTTP servers (`fiden collect`, `fiden review`) share about
reading a request: the body, bounded by the bytes actually read, and whether a state-changing
request came from where it should.

- `read_body` takes a `Content-Length` body or a chunked one (decoded while it streams), and stops
  at `limit` bytes either way: a negative, malformed or repeated length, or a body that would pass
  the limit, is a `BodyError` with the status to answer (400, 411, 413, 501). After a `BodyError`
  the rest of the body is unread, so the connection must be closed (`BodyError.close`).
- `same_origin` refuses a request a web page in the developer's browser made: an `Origin` that is
  not the server's own (another site, or another port on localhost), or (on a loopback server) a `Host` that is not a loopback name, which is how
  DNS rebinding reaches a local port.
"""

from __future__ import annotations

import urllib.parse
from typing import Any

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class BodyError(Exception):
    """A request body fiden will not read: `status` is the HTTP status to answer with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.close = True  # the unread rest of the body must not be parsed as the next request


def read_body(handler: Any, limit: int, *, required: bool = False) -> bytes:
    """The request body of a `BaseHTTPRequestHandler`, at most `limit` bytes. With `required`, a
    request with neither Content-Length nor chunked encoding is refused (411)."""
    headers = handler.headers
    encoding = (headers.get("Transfer-Encoding") or "").strip().lower()
    if encoding:
        if encoding != "chunked":
            raise BodyError(501, f"Transfer-Encoding {encoding!r} is not supported")
        if headers.get("Content-Length") is not None:
            raise BodyError(400, "both Content-Length and Transfer-Encoding: chunked")
        return _chunked(handler.rfile, limit)
    lengths = headers.get_all("Content-Length") or []
    if not lengths:
        if required:
            raise BodyError(411, "a Content-Length (or a chunked body) is required")
        return b""
    if len({v.strip() for v in lengths}) != 1:
        raise BodyError(400, "conflicting Content-Length headers")
    text = lengths[0].strip()
    if not (text.isascii() and text.isdigit()):  # "-1", "+5", "1e3", "0x10", "²": never read "to the end"
        raise BodyError(400, "bad Content-Length")
    digits = text.lstrip("0") or "0"
    if len(digits) > len(str(limit)):  # over the limit, and int() refuses past 4,300 digits
        raise BodyError(413, f"body over {limit} bytes")
    n = int(digits)
    if n > limit:
        raise BodyError(413, f"body over {limit} bytes")
    data = handler.rfile.read(n)
    if len(data) < n:
        raise BodyError(400, "the body is shorter than its Content-Length")
    return data


def _chunked(rfile: Any, limit: int) -> bytes:
    out = bytearray()
    while True:
        line = rfile.readline(1026)
        if not line.endswith(b"\n"):
            raise BodyError(400, "bad chunk size line")
        size_text = line.split(b";", 1)[0].strip()
        try:
            size = int(size_text, 16)
        except ValueError:
            raise BodyError(400, "bad chunk size") from None
        if size < 0 or size_text.startswith((b"-", b"+")):
            raise BodyError(400, "bad chunk size")
        if size == 0:
            break
        if len(out) + size > limit:
            raise BodyError(413, f"body over {limit} bytes")
        chunk = rfile.read(size)
        if len(chunk) < size or rfile.readline(3).strip():
            raise BodyError(400, "a chunk is cut short")
        out += chunk
    for _ in range(100):  # trailers, until the empty line
        line = rfile.readline(8192)
        if line in (b"\r\n", b"\n", b""):
            return bytes(out)
    raise BodyError(400, "too many trailer lines")


def _host_name(value: str) -> str:
    value = value.strip().lower()
    if value.startswith("["):  # [::1]:4318
        return value[1:].split("]", 1)[0]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def same_origin(headers: Any, bound: str) -> str | None:
    """Why a state-changing request must be refused, or None when it may go on. `bound` is the
    address the server listens on."""
    host = headers.get("Host") or ""
    loopback = bound in LOOPBACK
    if loopback and _host_name(host) not in LOOPBACK:
        return f"wrong Host {host[:100]!r} for a server on {bound}"
    origin = headers.get("Origin")
    if origin is not None:
        o = urllib.parse.urlsplit(origin)
        if origin == "null" or not o.hostname:
            return "a request from an opaque origin"
        if (o.netloc or "").lower() != host.strip().lower():  # a page on another site (or port)
            return f"a request from {origin[:100]}, not from {host[:100]}"
    return None
