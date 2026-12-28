import datetime as dt
import decimal
import enum
from dataclasses import dataclass, field

import pytest

from fiden.tracing.codec import OpaqueValue, decode, encode, plain


class Color(enum.Enum):
    RED = 1


@dataclass
class Result:
    columns: list[str]
    rows: list[tuple]
    error: str | None = None
    extra: dict = field(default_factory=dict)


def test_roundtrip_preserves_python_types():
    value = {
        "r": Result(["a"], [(1, "x"), (2, None)], None, {"k": {1, 2}}),
        "when": dt.datetime(2026, 1, 2, 3, 4),
        "day": dt.date(2026, 1, 2),
        "money": decimal.Decimal("1.50"),
        "color": Color.RED,
        "pairs": {1: "one"},
        "nan": float("inf"),
    }
    back = decode(encode(value))
    assert back == value
    assert isinstance(back["r"], Result) and isinstance(back["r"].rows[0], tuple)


def test_opaque_values_refuse_to_decode():
    enc = encode(object())
    with pytest.raises(OpaqueValue):
        decode(enc)


def test_plain_is_readable_json():
    assert plain(encode({"r": Result(["a"], [(1,)])})) == {
        "r": {"columns": ["a"], "rows": [[1]], "error": None, "extra": {}}
    }


def test_long_strings_are_capped():
    assert len(encode("x" * 50_000)) < 21_000


def test_trace_summary_hides_numeric_bulk():
    from fiden.tracing.span import Span, Trace

    t = Trace(
        "t",
        "run",
        spans=[Span("1", None, "gen", "llm", output=encode({"text": "SELECT 1", "lp": [0.1] * 50}))],
    )
    text = t.summary()
    assert "SELECT 1" in text and "<50 numbers>" in text and "0.1, 0.1" not in text


def test_trace_summary_nests_spans_and_names_unscored_verdicts():
    from fiden.tracing.span import Span, Trace

    spans = [  # in start order: the tool ran after its sibling began, under the model call
        Span("g", None, "chat", "llm", output=encode("call it"), start=1),
        Span("s", None, "search", "tool", output=encode("hits"), start=2),
        Span("k", "g", "refund", "tool", error="boom", start=3),
        Span("x", "gone", "orphan", "tool", start=4, attrs={"status": "cancelled"}),
    ]
    t = Trace("t", "run", spans=spans, outcome={"passed": None, "feedback": {"thumbs": 1.0}})
    lines = t.summary().splitlines()
    assert lines[-4:] == [
        "- llm:chat -> call it", "  - tool:refund -> ERROR boom", "- tool:search -> hits",
        "- tool:orphan -> CANCELLED",
    ]  # fmt: skip
    assert "verdict: UNSCORED" in lines  # feedback alone is not a verdict
    t.outcome = {"passed": None, "unavailable": True, "detail": "usage limit"}
    assert "verdict: NOT RUN (usage limit)" in t.summary()
    t.outcome = {"passed": False}
    assert "verdict: FAIL" in t.summary()


def test_pydantic_models_are_recorded_as_data_and_rebuilt():
    pydantic = __import__("pytest").importorskip("pydantic")

    class Flight(pydantic.BaseModel):
        number: str
        price: float

    globals()["Flight"] = Flight  # importable by path, as a real module-level model is
    Flight.__qualname__ = "Flight"
    enc = encode([Flight(number="AA1", price=320.0)])
    assert plain(enc) == [{"number": "AA1", "price": 320.0}]
    assert decode(enc) == [Flight(number="AA1", price=320.0)]
