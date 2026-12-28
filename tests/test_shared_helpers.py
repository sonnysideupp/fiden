"""The helpers that used to be written out several times, one copy each now: `fiden.text.clip` (every
truncation), `fiden.text.html_text` (every HTML escape), `fiden.tracing.http_api.retrying` (every
HTTP retry loop) and `fiden.httpd.LOOPBACK`."""

import ast
import io
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

from fiden.text import clip, display_width, html_text
from fiden.tracing.http_api import RETRY_STATUSES, RetryAfterTooLong, backoff, retrying

SRC = Path(__file__).resolve().parents[1] / "src" / "fiden"


# -- clip -----------------------------------------------------------------------------------------------


def test_clip_is_never_longer_than_n():
    for n in range(1, 30):
        for text in ("x" * 40, "a b " * 20, "é" * 40):
            assert len(clip(text, n)) <= n
    assert clip("abcdef", 4) == "abc…" and clip("abcd", 4) == "abcd" and clip("abc", None) == "abc"


def test_clip_reads_any_value_and_keeps_lines_only_when_asked():
    assert clip(None) == "" and clip({"k": [1, "é"]}) == '{"k": [1, "é"]}'
    assert clip("a\n\n  b\tc") == "a b c"
    assert clip("a\nb\nc", 4, one_line=False) == "a\nb…"


def test_clip_at_a_word_drops_the_partial_word_and_trailing_punctuation():
    assert clip("the quick brown fox, jumps", 20, words=True) == "the quick brown…"
    assert clip("hello world, again", 13, words=True) == "hello world…"  # no space near: the comma goes
    assert clip("abcdefghij klmnop", 12, words=True) == "abcdefghij…"
    assert clip("averyveryverylongword more", 10, words=True) == "averyvery…"  # no space near: a hard cut


def test_clip_more_tells_a_model_how_much_was_cut():
    assert clip("x" * 12, 10, more=True) == "x" * 10 + " … [2 more characters]"
    assert clip("x" * 10, 10, more=True) == "x" * 10


def test_clip_in_columns_counts_wide_characters_twice():
    assert display_width("日本") == 4 and display_width("é") == 1
    cut = clip("日本語のテキスト", 7, columns=True)
    assert cut == "日本語…" and display_width(cut) <= 7
    assert clip("abc", 3, columns=True) == "abc"


# -- html_text ------------------------------------------------------------------------------------------


def test_html_text_escapes_for_text_and_either_quote():
    assert html_text("""<a href="x" title='y'>&</a>""") == (
        "&lt;a href=&quot;x&quot; title=&#x27;y&#x27;&gt;&amp;&lt;/a&gt;"
    )
    assert html_text(None) == "" and html_text({"a": "<"}) == "{&quot;a&quot;: &quot;&lt;&quot;}"


# -- one copy of each -----------------------------------------------------------------------------------


def _assigned(name: str) -> list[str]:
    out = []
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                out.append(str(path.relative_to(SRC)))
    return out


def test_loopback_and_the_retry_statuses_are_defined_once():
    assert _assigned("LOOPBACK") == ["httpd.py"]
    assert _assigned("RETRY_STATUSES") == ["tracing/http_api.py"]


def test_no_module_writes_its_own_html_escape_or_ellipsis_cut():
    escapes, cuts = [], []
    for path in SRC.rglob("*.py"):
        rel = str(path.relative_to(SRC))
        text = path.read_text()
        if rel != "text.py" and (
            '.replace("<", "&lt;")' in text or "html.escape(" in text or "from html import" in text
        ):
            escapes.append(rel)
        for node in ast.walk(ast.parse(text)):  # text[:n] + "…" (or "...") outside fiden.text
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Add)
                and isinstance(node.left, ast.Subscript)
                and isinstance(node.left.slice, ast.Slice)
                and isinstance(node.right, ast.Constant)
                and node.right.value in ("…", "...")
                and rel != "text.py"
            ):
                cuts.append(f"{rel}:{node.lineno}")
    assert escapes == [] and cuts == []


# -- retrying -------------------------------------------------------------------------------------------


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("http://x", code, "err", headers, io.BytesIO(b""))


def test_backoff_is_exponential_capped_and_never_shorter_than_retry_after():
    assert [backoff(a) for a in range(8)] == [1, 2, 4, 8, 16, 32, 60, 60]
    assert backoff(0, 5.0) == 5.0 and backoff(3, 1.0) == 8.0  # the longer of the two


def test_retrying_retries_what_it_is_told_and_raises_the_last_error():
    slept, calls = [], []

    def flaky(attempt):
        calls.append(attempt)
        if attempt < 2:
            raise _http_error(503)
        return "ok"

    on = lambda e: isinstance(e, urllib.error.HTTPError) and e.code in RETRY_STATUSES  # noqa: E731
    assert retrying(flaky, retries=3, retry_on=on, sleep=slept.append) == "ok"
    assert calls == [0, 1, 2] and slept == [1.0, 2.0]

    def always(attempt):
        raise _http_error(500)

    with pytest.raises(urllib.error.HTTPError):
        retrying(always, retries=2, retry_on=on, sleep=slept.append)

    def refused(attempt):
        raise _http_error(401)

    slept.clear()
    with pytest.raises(urllib.error.HTTPError) as e:
        retrying(refused, retries=5, retry_on=on, sleep=slept.append)
    assert e.value.code == 401 and slept == []  # not a retried status: raised at once


def test_retrying_honors_retry_after_and_refuses_to_sleep_past_the_limit():
    slept = []
    seq = iter([_http_error(429, "7"), "done"])

    def call(attempt):
        x = next(seq)
        if isinstance(x, Exception):
            raise x
        return x

    on = lambda e: True  # noqa: E731
    assert retrying(call, retries=3, retry_on=on, sleep=slept.append) == "done" and slept == [7.0]

    def limited(attempt):
        raise _http_error(429, "3600")

    with pytest.raises(RetryAfterTooLong) as e:
        retrying(limited, retries=3, retry_on=on, max_retry_after=60, sleep=slept.append)
    assert e.value.asked == 3600 and e.value.__cause__.code == 429 and slept == [7.0]


def test_a_model_call_with_a_long_retry_after_reports_when_it_resets(monkeypatch):
    import importlib

    from fiden.errors import Unavailable

    llm = importlib.import_module("fiden.llm")  # the module; `fiden.llm` is also a function

    calls = []

    def urlopen(req, timeout=None, **kw):
        calls.append(req.full_url)
        raise _http_error(429, "7200")

    monkeypatch.setattr(llm, "safe_urlopen", urlopen)
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("slept instead of reporting the reset"))
    with pytest.raises(Unavailable) as e:
        llm._post("https://api.example/v1", {}, {}, timeout=5)
    assert len(calls) == 1 and e.value.resets_at is not None
