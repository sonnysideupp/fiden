import datetime as dt
import decimal
import enum
from dataclasses import dataclass, field

import pytest

from proofloop.trace.codec import OpaqueValue, decode, encode, plain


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
