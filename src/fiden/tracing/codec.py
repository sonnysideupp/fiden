"""Lossless-enough JSON encoding for values that cross a component boundary.

Recorded tool outputs are fed back to the agent during replay, so they must come back as the same
Python types the agent saw (a dataclass, a tuple, a datetime), not as plain JSON. Values are tagged
on the way out and rebuilt on the way in. Anything that can't be rebuilt is stored as its repr and
marked opaque: fine to read in a report, never replayed."""

from __future__ import annotations

import dataclasses
import datetime as dt
import decimal
import enum
import importlib
from typing import Any

MAX_STR = 20_000  # long strings (whole prompts) are kept, but capped so one span can't bloat a store

OPAQUE = "__opaque__"


def _type_path(obj: Any) -> str:
    cls = type(obj)
    return f"{cls.__module__}:{cls.__qualname__}"


def _import(path: str) -> Any:
    module, _, qualname = path.partition(":")
    obj: Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def encode(value: Any, _depth: int = 0, max_str: int | None = MAX_STR) -> Any:
    """`value` tagged for JSON. Strings longer than `max_str` are cut (None: never, for a value that
    must come back whole, such as an output passed to a scorer in another process)."""
    if _depth > 40:
        return {OPAQUE: "<max depth>"}
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return (
            value
            if value == value and value not in (float("inf"), float("-inf"))
            else {"__float__": repr(value)}
        )
    if isinstance(value, str):
        return (
            value
            if max_str is None or len(value) <= max_str
            else value[:max_str] + f"... [{len(value) - max_str} chars cut]"
        )
    if isinstance(value, list):
        return [encode(v, _depth + 1, max_str) for v in value]
    if isinstance(value, tuple):
        return {"__tuple__": [encode(v, _depth + 1, max_str) for v in value]}
    if isinstance(value, set | frozenset):
        return {"__set__": [encode(v, _depth + 1, max_str) for v in sorted(value, key=repr)]}
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {"__dict__": {k: encode(v, _depth + 1, max_str) for k, v in value.items()}}
        return {
            "__pairs__": [
                [encode(k, _depth + 1, max_str), encode(v, _depth + 1, max_str)] for k, v in value.items()
            ]
        }
    if isinstance(value, dt.datetime):
        return {"__datetime__": value.isoformat()}
    if isinstance(value, dt.date):
        return {"__date__": value.isoformat()}
    if isinstance(value, decimal.Decimal):
        return {"__decimal__": str(value)}
    if isinstance(value, bytes):
        return {OPAQUE: f"<{len(value)} bytes>"}
    if isinstance(value, enum.Enum):
        return {"__enum__": _type_path(value), "name": value.name}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {
            f.name: encode(getattr(value, f.name), _depth + 1, max_str) for f in dataclasses.fields(value)
        }
        return {"__dataclass__": _type_path(value), "fields": fields}
    dump = getattr(value, "model_dump", None)  # a pydantic model: its data, rebuilt with model_validate
    if callable(dump) and not isinstance(value, type):
        try:
            return {
                "__pydantic__": _type_path(value),
                "fields": encode(dump(mode="json"), _depth + 1, max_str),
            }
        except Exception:  # noqa: BLE001, S110 - a model that can't dump is kept as its repr, below
            pass
    return {OPAQUE: repr(value)[:2000], "type": _type_path(value)}


class OpaqueValue(Exception):
    """Raised when a recorded value can't be rebuilt, so replay must not pretend it can."""


def decode(value: Any) -> Any:
    if isinstance(value, list):
        return [decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "__dict__" in value:
        return {k: decode(v) for k, v in value["__dict__"].items()}
    if "__tuple__" in value:
        return tuple(decode(v) for v in value["__tuple__"])
    if "__set__" in value:
        return {decode(v) for v in value["__set__"]}
    if "__pairs__" in value:
        return {decode(k): decode(v) for k, v in value["__pairs__"]}
    if "__datetime__" in value:
        return dt.datetime.fromisoformat(value["__datetime__"])
    if "__date__" in value:
        return dt.date.fromisoformat(value["__date__"])
    if "__decimal__" in value:
        return decimal.Decimal(value["__decimal__"])
    if "__float__" in value:
        return float(value["__float__"])
    if "__enum__" in value:
        return _import(value["__enum__"])[value["name"]]
    if "__dataclass__" in value:
        cls = _import(value["__dataclass__"])
        fields = {k: decode(v) for k, v in value["fields"].items()}
        init = {f.name for f in dataclasses.fields(cls) if f.init}
        obj = cls(**{k: v for k, v in fields.items() if k in init})
        for k, v in fields.items():
            if k not in init:
                object.__setattr__(obj, k, v)
        return obj
    if "__pydantic__" in value:
        try:
            return _import(value["__pydantic__"]).model_validate(decode(value["fields"]))
        except Exception as exc:  # the class moved or no longer validates the data
            raise OpaqueValue(value["__pydantic__"]) from exc
    if OPAQUE in value:
        raise OpaqueValue(value[OPAQUE])
    return {k: decode(v) for k, v in value.items()}  # an untagged dict (hand-written trace files)


def plain(value: Any) -> Any:
    """A readable JSON view of an encoded value (for reports, clustering and LLM prompts)."""
    if isinstance(value, list):
        return [plain(v) for v in value]
    if not isinstance(value, dict):
        return value
    for tag in ("__tuple__", "__set__"):
        if tag in value:
            return [plain(v) for v in value[tag]]
    if "__dict__" in value:
        return {k: plain(v) for k, v in value["__dict__"].items()}
    if "__pairs__" in value:
        return {str(plain(k)): plain(v) for k, v in value["__pairs__"]}
    if "__dataclass__" in value or "__pydantic__" in value:
        return (
            plain(value["fields"])
            if "__pydantic__" in value
            else {k: plain(v) for k, v in value["fields"].items()}
        )
    for tag in ("__datetime__", "__date__", "__decimal__", "__float__"):
        if tag in value:
            return value[tag]
    if "__enum__" in value:
        return value["name"]
    if OPAQUE in value:
        return value[OPAQUE]
    return {k: plain(v) for k, v in value.items()}
