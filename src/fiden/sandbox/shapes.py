"""Response shapes: whether a tool's responses changed schema, judged from many of them.

`fiden.sandbox.sync` stops serving recordings of a tool whose responses changed shape, so the agent
is never handed a response production no longer returns. That is a destructive step, so it needs
evidence of a real schema change, not of different data. Three things make data look like schema:

- **Data-keyed maps.** `{"Jokic": {"id": 1}}` and `{"Curry": {"id": 2}}` have the same schema: a map
  from a name to `{id}`. Its keys are data. A dict is read as a map when its keys look like data
  (numbers, dates, ids, text with spaces: `data_key`), or when, among the responses of one release,
  its keys churn: most of a response's keys appear in no other response of that release (a record's
  fields recur; a map's keys do not). A map's entries are compared as one value shape (`{}`).
- **Optional fields.** A field that is null, or missing, in some responses is optional: being absent
  from a new response is no evidence. A field is *required* when it is there in at least
  `REQUIRED` of the responses whose parent object is.
- **Lists.** Their elements are compared as one shape (`[]`); an empty list (or map) says nothing
  about them, so elements are never "removed" or "added", only retyped.

A response is flattened into the paths it has (`$.resolved{}.id`) and the types at each path
(`object`, `list`, `str`, `number`, `bool`, a codec tag: `datetime`, `dataclass:mod.Cls`; null is
compatible with any type). Two sets of responses (the old releases', the new traffic's) differ in
schema when:

- **removed**: a path required in the old responses is in none of the new ones (its parent is);
- **added**: a path required in the new responses is in none of the old ones (its parent is);
- **retyped**: a path whose non-null types in the old and the new responses have none in common.

A change is *confirmed* when both sides have at least `min_samples` responses that bear on it (where
its parent is present); otherwise it is *possible*, reported and acted on by nobody. Only a confirmed
change supersedes, and only the old recordings that show it (`breaks`): one that has a removed path,
lacks an added one, or has a retyped path with only the old types."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

REQUIRED = 0.9  # a path present in at least this share of the responses whose parent is there
MIN_SAMPLES = 3  # responses on each side before a change is confirmed
_MAX_DEPTH = 12
_MAX_ITEMS = 50  # list elements and map entries read per value
_TAGS = ("__datetime__", "__date__", "__decimal__", "__float__", "__enum__")

Path = tuple[str, ...]  # ".key" (a record's field), "[]" (a list's elements), "{}" (a map's values)

_IDENT = re.compile(r"[A-Za-z_$@][A-Za-z0-9_\-$@.:]{0,63}")
_NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)*")
_HEXID = re.compile(r"(?=[0-9a-fA-F-]*\d)[0-9a-fA-F-]{8,}")
_DATE = re.compile(r"\d{4}-\d{2}(?:-\d{2})?(?:[T ][\d:.]+Z?)?")


def data_key(key: str) -> bool:
    """A key that is data, not a field name: a number, a date, a hex id or UUID, or anything that is
    not identifier-like (spaces, punctuation, an empty string)."""
    if _NUMBER.fullmatch(key) or _DATE.fullmatch(key) or _HEXID.fullmatch(key):
        return True
    return not _IDENT.fullmatch(key)


def render(path: Path) -> str:
    return "$" + "".join(path)


def _entries(value: dict) -> tuple[str, Any] | None:
    """(kind, payload) of an encoded dict: ("object", {key: value}), ("map", [values]), or a scalar
    tag ("tag", name) or a typed object ("typed", (type name, {field: value}))."""
    if "__dict__" in value and len(value) == 1 and isinstance(value["__dict__"], dict):
        return "object", value["__dict__"]
    if "__pairs__" in value and len(value) == 1:  # non-string keys: a map by construction
        return "map", [p[1] for p in value["__pairs__"] if isinstance(p, list | tuple) and len(p) == 2]
    for tag in ("__dataclass__", "__pydantic__"):
        if tag in value:
            fields = value.get("fields")
            inner = _entries(fields) if isinstance(fields, dict) else None  # pydantic's are an encoded dict
            body = inner[1] if inner is not None and inner[0] == "object" else {}
            return "typed", (f"{tag.strip('_')}:{value[tag]}", body)
    for tag in _TAGS:
        if tag in value:
            return "tag", tag.strip("_")
    if "__opaque__" in value:
        return "tag", "opaque"
    return "object", value


class _Walk:
    """Flatten encoded values into {path: types}, reading the dicts at `maps` (and those whose keys all
    look like data) as maps; collects each record's key set by path for map detection."""

    def __init__(self, maps: set[Path]):
        self.maps = maps
        self.keysets: dict[Path, list[frozenset[str]]] = defaultdict(list)

    def __call__(self, value: Any) -> dict[Path, set[str]]:
        out: dict[Path, set[str]] = defaultdict(set)
        self._walk(value, (), out, 0)
        return dict(out)

    def _walk(self, value: Any, path: Path, out: dict[Path, set[str]], depth: int) -> None:
        if depth > _MAX_DEPTH:
            return
        if value is None:
            out[path].add("null")
        elif isinstance(value, bool):
            out[path].add("bool")
        elif isinstance(value, int | float):
            out[path].add("number")
        elif isinstance(value, str):
            out[path].add("str")
        elif isinstance(value, list):
            out[path].add("list")
            for v in value[:_MAX_ITEMS]:
                self._walk(v, (*path, "[]"), out, depth + 1)
        elif isinstance(value, dict):
            kind, body = _entries(value) or ("object", value)
            if kind == "tag":
                out[path].add(str(body))
            elif kind == "map":
                out[path].add("object")
                for v in list(body)[:_MAX_ITEMS]:
                    self._walk(v, (*path, "{}"), out, depth + 1)
            elif kind in ("object", "typed"):
                name, items = ("object", body) if kind == "object" else body
                out[path].add(name)
                self._object(items, path, out, depth)
        else:
            out[path].add(type(value).__name__)

    def _object(self, items: dict, path: Path, out: dict[Path, set[str]], depth: int) -> None:
        if ("__tuple__" in items or "__set__" in items) and len(items) == 1:  # a tuple or set: a list
            out[path].discard("object")
            self._walk(items.get("__tuple__", items.get("__set__")), path, out, depth)
            return
        keys = [k for k in items if isinstance(k, str)]
        if path in self.maps or (keys and all(data_key(k) for k in keys)):
            for k in keys[:_MAX_ITEMS]:
                self._walk(items[k], (*path, "{}"), out, depth + 1)
            return
        self.keysets[path].append(frozenset(keys))
        for k in keys:
            self._walk(items[k], (*path, "." + k), out, depth + 1)


def _churns(keysets: list[frozenset[str]]) -> bool:
    """Whether these key sets (one record position, one release) are a map's: on average, most of a
    response's keys appear in no other response."""
    sets = [ks for ks in keysets if ks]
    if len(sets) < 2:
        return False
    freq = Counter(k for ks in sets for k in ks)
    unique = [sum(freq[k] == 1 for k in ks) / len(ks) for ks in sets]
    return sum(unique) / len(unique) > 0.5


def find_maps(groups: Mapping[str, Iterable[Any]], rounds: int = 8) -> set[Path]:
    """The dict positions that are maps, judged within each group (a release's responses): the keys of
    one release churning is evidence of data; two releases with different keys is not."""
    values = {g: list(vs) for g, vs in groups.items()}
    maps: set[Path] = set()
    for _ in range(rounds):  # a map found changes the paths under it: look again below it
        fresh: set[Path] = set()
        for vs in values.values():
            walk = _Walk(maps)
            for v in vs:
                walk(v)
            fresh |= {p for p, ks in walk.keysets.items() if p not in maps and _churns(ks)}
        if not fresh:
            break
        maps |= fresh
    return maps


@dataclass
class Change:
    kind: str  # removed, added, retyped
    path: Path
    old: list[str] = field(default_factory=list)  # the old side's non-null types
    new: list[str] = field(default_factory=list)
    evidence: tuple[int, int] = (0, 0)  # responses that bear on it: (old, new)

    def describe(self) -> str:
        p = render(self.path)
        if self.kind == "retyped":
            return f"{p} changed type ({'/'.join(self.old)} -> {'/'.join(self.new)})"
        return f"field {p} {self.kind}"


@dataclass
class ShapeDiff:
    confirmed: list[Change] = field(default_factory=list)
    possible: list[Change] = field(default_factory=list)  # too few responses to act on
    maps: set[Path] = field(default_factory=set)
    old_samples: int = 0
    new_samples: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.confirmed)

    def breaks(self, value: Any) -> Change | None:
        """The confirmed change this (old) response shows, if any: it would hand the agent a shape
        production no longer returns."""
        paths = _Walk(self.maps)(value)
        for c in self.confirmed:
            parent_there = c.path[:-1] in paths or not c.path[:-1]
            if c.kind == "removed" and c.path in paths:
                return c
            if c.kind == "added" and parent_there and c.path not in paths:
                return c
            if c.kind == "retyped" and c.path in paths:
                have = paths[c.path] - {"null"}
                if have and not have & set(c.new):
                    return c
        return None


def _profile(values: list[Any], maps: set[Path]) -> tuple[Counter, dict[Path, Counter]]:
    """(responses each path is in, the types seen at each path by response)."""
    walk = _Walk(maps)
    present: Counter = Counter()
    types: dict[Path, Counter] = defaultdict(Counter)
    for v in values:
        flat = walk(v)
        present[()] += 1
        for p, ts in flat.items():
            if p:
                present[p] += 1
            types[p].update(ts)
    return present, types


def compare(old: Mapping[str, Iterable[Any]], new: Mapping[str, Iterable[Any]],
            min_samples: int = MIN_SAMPLES) -> ShapeDiff:  # fmt: skip
    """The schema changes between two sets of encoded responses of one tool, each grouped by release
    (see the module doc)."""
    old_g = {f"old:{k}": list(v) for k, v in old.items()}
    new_g = {f"new:{k}": list(v) for k, v in new.items()}
    maps = find_maps({**old_g, **new_g})
    old_v = [v for vs in old_g.values() for v in vs]
    new_v = [v for vs in new_g.values() for v in vs]
    out = ShapeDiff(maps=maps, old_samples=len(old_v), new_samples=len(new_v))
    if not old_v or not new_v:
        return out
    po, to = _profile(old_v, maps)
    pn, tn = _profile(new_v, maps)
    reported: set[Path] = set()
    for path in sorted(set(po) | set(pn), key=lambda p: (len(p), p)):
        if not path or any(path[:i] in reported for i in range(1, len(path))):
            continue
        parent = path[:-1]
        co, cn, par_o, par_n = po.get(path, 0), pn.get(path, 0), po.get(parent, 0), pn.get(parent, 0)
        change = None
        if co and cn:
            t_old = sorted(set(to[path]) - {"null"})
            t_new = sorted(set(tn[path]) - {"null"})
            if t_old and t_new and not set(t_old) & set(t_new):
                change = Change("retyped", path, t_old, t_new, (co, cn))
        elif path[-1] in ("[]", "{}"):  # elements of a list or map that is now always empty: no schema
            pass
        elif co and not cn and par_n and co / par_o >= REQUIRED:
            change = Change("removed", path, sorted(set(to[path]) - {"null"}), [], (par_o, par_n))
        elif cn and not co and par_o and cn / par_n >= REQUIRED:
            change = Change("added", path, [], sorted(set(tn[path]) - {"null"}), (par_o, par_n))
        if change is None:
            continue
        reported.add(path)
        enough = min(change.evidence) >= min_samples
        (out.confirmed if enough else out.possible).append(change)
    return out


def shape_of(value: Any) -> Any:
    """One response's structure without its data (for display and counting): its paths and their
    types, data-keyed maps folded (`{}`), list elements merged (`[]`)."""
    return {render(p): sorted(ts) for p, ts in sorted(_Walk(set())(value).items())}


__all__ = ["MIN_SAMPLES", "REQUIRED", "Change", "ShapeDiff", "compare", "data_key", "find_maps", "render",
           "shape_of"]  # fmt: skip
