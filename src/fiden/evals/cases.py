"""Test cases, deterministic train / validation / test splits that keep near-duplicates together, and
building cases from production traces: whole runs (`cases_from_traces`) or one component's calls
inside them (`cases_from_spans`)."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from fiden.tracing.codec import plain
from fiden.tracing.span import Trace


@dataclass
class Case:
    id: str
    inputs: dict  # passed to the target as keyword arguments
    expected: Any = None  # whatever the scorer needs (gold answer, gold SQL, rubric)
    tags: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # e.g. variant_of, source trace id

    @property
    def group(self) -> str:
        """Variants and near-duplicates of one case are one statistical unit, not independent samples."""
        return self.meta.get("group") or self.meta.get("variant_of") or self.id

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Case:
        return cls(d["id"], d["inputs"], d.get("expected"), list(d.get("tags", [])), dict(d.get("meta", {})))


SPLITS = ("train", "val", "test")
# eval/heldout: val or test by hash (never train). dev: train or val by hash (never test).
_PINS = {"train": "train", "val": "val", "test": "test", "eval": "eval", "heldout": "eval", "dev": "dev"}


def _bucket(key: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()
    return int(digest[:12], 16) / 16**12


def _shingles(text: str, k: int = 4) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + k]) for i in range(max(1, len(words) - k + 1))} if words else set()


def similarity(a: str, b: str) -> float:
    """Jaccard similarity of word 4-gram sets: 1.0 for copies, ~0.5+ for light rewordings."""
    sa, sb = _shingles(a), _shingles(b)
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def case_text(c: Case) -> str:
    """Default text a case is compared by: its string inputs and expected value."""
    parts = [v for v in c.inputs.values() if isinstance(v, str)]
    if isinstance(c.expected, str):
        parts.append(c.expected)
    elif isinstance(c.expected, dict):
        parts += [v for v in c.expected.values() if isinstance(v, str)]
    return "\n".join(parts)


_PRIME = (1 << 61) - 1


def near_duplicates(texts: dict[str, str], threshold: float, bands: int = 32, rows: int = 3) -> list[tuple]:
    """Pairs of keys whose texts have Jaccard similarity >= threshold. MinHash LSH finds candidate pairs
    in near-linear time (a pair at the 0.6 default is found with probability > 0.999); each candidate
    is then checked exactly, so no reported pair is a false positive."""
    rng = random.Random(0)
    coeffs = [(rng.randrange(1, _PRIME), rng.randrange(_PRIME)) for _ in range(bands * rows)]
    sh = {k: _shingles(t) for k, t in texts.items()}
    buckets: dict[tuple, list[str]] = {}
    for k, s in sh.items():
        if not s:
            continue
        xs = [int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "big") for x in s]
        sig = [min((a * x + b) % _PRIME for x in xs) for a, b in coeffs]
        for band in range(bands):
            buckets.setdefault((band, *sig[band * rows : (band + 1) * rows]), []).append(k)
    seen, out = set(), []
    for keys in buckets.values():
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                pair = (a, b) if a < b else (b, a)
                if pair in seen:
                    continue
                seen.add(pair)
                sa, sb = sh[a], sh[b]
                j = len(sa & sb) / len(sa | sb)
                if j >= threshold:
                    out.append((*pair, j))
    return out


Embedder = Callable[[list[str]], list[list[float]]]


def semantic_duplicates(
    texts: dict[str, str], embed: Embedder, threshold: float, bands: int = 16, rows: int = 8
) -> list[tuple]:
    """Pairs of keys whose embeddings have cosine similarity >= threshold: paraphrases that share few
    words. Random-hyperplane LSH proposes candidate pairs (a pair at cosine 0.92 is found with
    probability > 0.99); each is then checked exactly."""
    keys = [k for k, t in texts.items() if t.strip()]
    if len(keys) < 2:
        return []
    vecs = []
    for v in embed([texts[k] for k in keys]):
        v = [float(x) for x in v]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vecs.append([x / norm for x in v])
    rng = random.Random(0)
    planes = [[rng.gauss(0, 1) for _ in vecs[0]] for _ in range(bands * rows)]
    buckets: dict[tuple, list[int]] = {}
    for i, v in enumerate(vecs):
        bits = [sum(a * b for a, b in zip(v, p, strict=True)) >= 0 for p in planes]
        for band in range(bands):
            buckets.setdefault((band, *bits[band * rows : (band + 1) * rows]), []).append(i)
    seen, out = set(), []
    for idx in buckets.values():
        for n, i in enumerate(idx):
            for j in idx[n + 1 :]:
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                cos = sum(a * b for a, b in zip(vecs[i], vecs[j], strict=True))
                if cos >= threshold:
                    a, b = sorted((keys[i], keys[j]))
                    out.append((a, b, cos))
    return out


def fastembed_embedder(model: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    """A local embedder (no text leaves the machine). Needs the optional `fastembed` package."""
    from fastembed import TextEmbedding  # optional dependency

    encoder = TextEmbedding(model)
    return lambda texts: [list(map(float, v)) for v in encoder.embed(texts, batch_size=64)]


@dataclass
class Splits:
    """train: what the optimizer learns from. val: what picks between candidates. test: judged once, at
    the gate. Near-duplicate cases share a group and a split; `excluded` lists training cases dropped
    because they nearly copy a validation or test case."""

    train: list[Case]
    val: list[Case]
    test: list[Case]
    excluded: list[tuple[str, str]] = field(default_factory=list)  # (case id, reason)
    merged: int = 0  # near-duplicate case groups merged into one
    fractions: tuple[float, float, float] | None = None  # what the split aimed for
    pinned: bool = False  # every case pins its split (meta["split"]): the fractions place none of them

    def warnings(self, min_groups: int = 10) -> list[str]:
        """Splits too small to show anything, or far below their share: hash assignment of whole
        groups is lumpy on small case sets (40 cases at 0.6/0.2/0.2 can give a 4-case test split)."""
        n = {s: len({c.group for c in self[s]}) for s in SPLITS}
        total = sum(n.values())
        out = []
        if not total:
            return out
        want = None
        if self.fractions is not None:
            f = [x / sum(self.fractions) for x in self.fractions]
            want = dict(zip(SPLITS, f, strict=True))
        for s in ("val", "test"):
            expected = want[s] * total if want else None
            lopsided = expected is not None and expected >= 4 and n[s] < 0.6 * expected
            if n[s] < min_groups or lopsided:
                why = f"{s} has {n[s]} case groups" + (
                    f" (its share would be {expected:.0f})" if lopsided else ""
                )
                out.append(why)
        if not out:
            return out
        line = "; ".join(out) + f" of {total}: "
        if self.pinned or self.fractions is None:  # the project fixes its splits: fractions move nothing
            line += (
                f"a {'test' if n['test'] < min_groups else 'small'} split can't tell a real gain from chance. "
                + ("The cases pin their splits (meta[\"split\"]): pin more of them to val and test, or add cases"
                   if self.pinned else "The project fixes its splits: add cases to the held-out ones")
            )  # fmt: skip
        elif total >= 3 * min_groups:
            share = max(min_groups / total, 0.2)
            suggested = (1 - 2 * share, share, share)
            same = want is not None and all(
                abs(a - b) < 0.005 for a, b in zip(want.values(), suggested, strict=True)
            )
            line += (
                f"a {'test' if n['test'] < min_groups else 'small'} split can't tell a real gain from chance. "
                + (
                    "Try another split_salt (these fractions are right; the hash fell unevenly)"
                    if same
                    else f"Try fractions ({suggested[0]:.2f}, {share:.2f}, {share:.2f}) or another split_salt"
                )
                + ", chosen now from sizes alone, before any run"
            )
        else:
            line += f"too few groups for {min_groups}+ per held-out split; add cases"
        return [line]

    def __iter__(self):
        return iter((self.train, self.val, self.test))

    def __getitem__(self, name: str) -> list[Case]:
        return {"train": self.train, "val": self.val, "test": self.test, "heldout": self.test}[name]

    def summary(self) -> list[str]:
        n = {s: (len(self[s]), len({c.group for c in self[s]})) for s in SPLITS}
        lines = [", ".join(f"{s} {c} cases / {g} groups" for s, (c, g) in n.items())]
        if self.merged:
            lines.append(f"{self.merged} near-duplicate groups merged so they share a split")
        if self.excluded:
            lines.append(f"{len(self.excluded)} training cases dropped as near-copies of val/test cases")
        # A stratum big enough that a random split should have put some of it in val/test, but didn't.
        groups: dict[str, set[str]] = {}
        for c in self.train + self.val + self.test:
            groups.setdefault(_stratum(c), set()).add(c.group)
        held = {_stratum(c) for c in self.val + self.test}
        missing = sorted(s for s, g in groups.items() if s and len(g) >= 5 and s not in held)
        if missing:
            lines.append(f"strata with 5+ groups but no val/test cases: {', '.join(missing[:10])}")
        lines += [f"warning: {w}" for w in self.warnings()]
        return lines

    def listing(self) -> list[str]:
        """Every group with its split and case ids, for checking where cases landed."""
        out = []
        for s in SPLITS:
            by: dict[str, list[str]] = {}
            for c in self[s]:
                by.setdefault(c.group, []).append(c.id)
            out += [f"{s}\t{g}\t{', '.join(ids)}" for g, ids in sorted(by.items())]
        return out


def _stratum(c: Case) -> str:
    return str(c.meta.get("stratum") or (c.tags[0] if c.tags else ""))


def split(
    cases: list[Case],
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    salt: str = "fiden",
    text: Callable[[Case], str] | None = case_text,
    max_similarity: float = 0.6,
    embed: Embedder | None = None,
    max_cosine: float = 0.92,
    recorded: dict[str, tuple[str, str]] | None = None,
) -> Splits:
    """Deterministic train / validation / test split.

    - Cases are split by group (`variant_of`), and near-duplicates (`text` similarity >= max_similarity)
      are merged into one group, so no case has a near-copy in another split and near-copies are not
      counted as independent samples. Pass text=None to skip similarity merging. With `embed`,
      paraphrases (embedding cosine >= max_cosine) are merged too, not only reworded copies.
    - A case may pin its split with meta["split"]: "train", "val", "test", "heldout"/"eval" (val or
      test by hash) or "dev" (train or val by hash): e.g. generated cases train and select, real
      production cases judge.
    - A training-eligible case that nearly copies a test-eligible one is dropped rather than merged.
    - Assignment is a hash of the group, not a shuffle.
    - `recorded` (case id -> (split, group), as first assigned: `scheme` and
      `fiden.evals.evidence.EvidenceStore.split_records`) is kept: a recorded case never moves, so a
      case once used for testing is never later trained on, even when a case added later is a
      near-copy that merges groups (which changes the hash a group's split is drawn from). A new case
      joins the split of the recorded cases it nearly copies; one that nearly copies recorded cases of
      two splits is left out (listed in `excluded`). A pin moves a recorded case only between val and
      test."""
    if len(fractions) != 3 or min(fractions) < 0 or sum(fractions) <= 0:
        raise ValueError(f"fractions must be three non-negative numbers, got {fractions}")
    tr, va, _ = (f / sum(fractions) for f in fractions)
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("case ids must be unique")

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pins: dict[str, str] = {}  # root -> pin
    for c in cases:
        p = c.meta.get("split")
        if p is not None and p not in _PINS:
            raise ValueError(f"{c.id}: split must be one of {sorted(_PINS)}, not {p!r}")
        p = _PINS.get(p) if p else None
        root = find(c.group)
        if p and pins.setdefault(root, p) != p:
            raise ValueError(f"group {c.group} is pinned to both {pins[root]} and {p}")

    def combine(a: str | None, b: str | None) -> str | None:
        if a is None or a == b:
            return b
        if b is None:
            return a
        pair = {a, b}
        if pair in ({"train", "val"}, {"train", "dev"}):
            return "train"  # both allow training; train is the stricter for a near-copy of training
        if pair == {"val", "dev"}:
            return "val"
        if "train" in pair or "dev" in pair:
            return None  # a training-eligible case near a test-eligible one: conflict for the caller
        return "test" if "test" in pair else ("val" if "val" in pair else "eval")

    dropped: set[str] = set()  # roots of excluded training groups
    merged = 0
    if text is not None:
        group_of = {c.id: c.group for c in cases}
        texts = {c.id: text(c) for c in cases}
        pairs = near_duplicates(texts, max_similarity)
        if embed is not None:
            pairs += semantic_duplicates(texts, embed, max_cosine)
        for a, b, _sim in sorted(pairs, key=lambda x: -x[2]):
            ra, rb = find(group_of[a]), find(group_of[b])
            if ra == rb or ra in dropped or rb in dropped:
                continue
            pa, pb = pins.get(ra), pins.get(rb)
            if pa and pb and combine(pa, pb) is None:  # drop the training-eligible side, keep the judging one
                dropped.add(ra if pa in ("train", "dev") else rb)
                continue
            parent[rb] = ra
            merged += 1
            p = combine(pa, pb)
            pins.pop(rb, None)
            if p:
                pins[ra] = p

    units: dict[str, list[Case]] = {}
    excluded: list[tuple[str, str]] = []
    for c in cases:
        root = find(c.group)
        if root in dropped:
            excluded.append((c.id, "near-copy of a val/test case"))
        else:
            units.setdefault(root, []).append(c)

    out = {s: [] for s in SPLITS}
    recorded = recorded or {}
    for root, members in units.items():
        known = {m.id: recorded[m.id] for m in members if m.id in recorded}
        if known:
            _place_recorded(members, known, pins.get(root), out, excluded)
            continue
        key = min(m.group for m in members)  # stable under unrelated additions
        pin = pins.get(root)
        if pin in SPLITS:
            side = pin
        elif pin == "eval":
            side = "val" if _bucket(key, salt + ":eval") < va / max(1 - tr, 1e-9) else "test"
        elif pin == "dev":
            side = "train" if _bucket(key, salt + ":dev") < tr / max(tr + va, 1e-9) else "val"
        else:
            u = _bucket(key, salt)
            side = "train" if u < tr else ("val" if u < tr + va else "test")
        groups = {m.group for m in members}
        for m in members:
            if len(groups) > 1:
                m = replace(m, meta={**m.meta, "group": key})
            out[side].append(m)
    pinned = bool(units) and all(pins.get(root) in SPLITS for root in units)
    return Splits(out["train"], out["val"], out["test"], excluded, merged, tuple(fractions), pinned)


def scheme(salt: str, fractions: tuple[float, float, float]) -> str:
    """What a recorded split assignment is valid for: the salt and the fractions (changing either is
    asking for a new split)."""
    return f"{salt}:{','.join(f'{f:g}' for f in fractions)}"


def _place_recorded(members: list[Case], known: dict[str, tuple[str, str]], pin: str | None,
                    out: dict[str, list[Case]], excluded: list[tuple[str, str]]) -> None:  # fmt: skip
    """A unit with recorded cases: each recorded case keeps its split and group (a pin moves it only
    between val and test); new cases join the recorded split, or are left out when the recorded
    cases they nearly copy are on two splits."""
    held = ("val", "test")

    def side_of(split_: str) -> str:
        if pin in SPLITS and pin != split_ and split_ in held and pin in held:
            return pin
        return split_

    sides = {side_of(sp) for sp, _ in known.values()}
    group = min(g for _, g in known.values())
    merged = len({m.group for m in members}) > 1  # as `split` writes it: a merged unit's group is explicit

    def labelled(m: Case, g: str) -> Case:
        return m if m.group == g and not merged else replace(m, meta={**m.meta, "group": g})

    for m in members:
        if m.id in known:
            sp, g = known[m.id]
            out[side_of(sp)].append(labelled(m, g))
        elif len(sides) == 1:
            out[next(iter(sides))].append(labelled(m, group))
        else:
            excluded.append((m.id, f"near-copy of recorded cases on two splits ({', '.join(sorted(sides))})"))


def assignments(s: Splits) -> dict[str, tuple[str, str]]:
    """case id -> (split, group) of every case `s` placed."""
    return {c.id: (name, c.group) for name in SPLITS for c in s[name]}


def save_cases(cases: list[Case], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(c.to_dict(), default=str) + "\n" for c in cases))


def load_cases(path: str | Path) -> list[Case]:
    return [Case.from_dict(json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def cases_from_traces(traces: list[Trace], only_failed: bool = True) -> list[Case]:
    """Turn production traces into regression cases. Expected values come from the trace outcome
    (a label, a user correction) when there is one; the source trace is kept for replay. A trace's
    `meta["group"]` (an imported session) becomes the case's group, so the turns of one conversation
    share a split and count as one unit in the gate's bootstrap."""
    out = []
    for t in traces:
        if only_failed and not (t.error or t.passed is False):
            continue
        inputs = plain(t.inputs)
        if not isinstance(inputs, dict):
            inputs = {"input": inputs}
        out.append(
            Case(
                id=t.case_id or f"trace-{t.trace_id}",
                inputs=inputs,
                expected=t.outcome.get("expected"),
                tags=list(t.outcome.get("tags", [])),
                meta={
                    "source_trace": t.trace_id,
                    **({"group": t.meta["group"]} if t.meta.get("group") else {}),
                },
            )
        )
    return out


def _picked(t: Trace, which: str) -> bool:
    if which not in ("failed", "passed", "all"):
        raise ValueError(f"which must be 'failed', 'passed' or 'all', not {which!r}")
    if t.outcome.get("unavailable"):  # never ran: says nothing about the component
        return False
    failed = bool(t.error) or t.passed is False
    if which == "failed":
        return failed
    return which == "all" or (not failed and t.passed is True)


def cases_from_spans(
    traces: list[Trace],
    component: str,
    which: str = "all",
    cases: list[Case] | Splits | None = None,
    calls: str = "each",
) -> list[Case]:
    """One case per recorded call to `component` (an agent, an LLM call, any `@component`), from runs
    that `which` picks: "failed", "passed" or "all".

    A case runs the whole system again from the run's own inputs, with everything before that call
    held fixed (`Cassette.upstream(trace, component, call)`, built from `meta["source_trace"]`), so
    the component gets its exact recorded boundary inputs and the upstream components cost nothing.
    `inputs` are therefore the run's inputs (the project's own `build` runs the case); the call's
    boundary inputs and recorded output are in `meta["component"]`. Expected values come from the
    source case, else from the trace's outcome; the run's verdict and failure label are kept in meta.

    `cases` (the project's cases, or its `Splits`) gives each case the group of the case its run
    came from, so all calls from one case and its variants stay one statistical unit; with `Splits`
    each case is also pinned to its source case's split, so a component case from a test run is
    never trained on. `calls="first"` keeps only each run's first call to the component."""
    if calls not in ("each", "first"):
        raise ValueError(f"calls must be 'each' or 'first', not {calls!r}")
    from fiden.tracing.recorder import component_spans

    pins: dict[str, str] = {}
    if isinstance(cases, Splits):
        pins = {c.id: name for name in SPLITS for c in cases[name]}
        cases = [*cases.train, *cases.val, *cases.test]
    by_id = {c.id: c for c in cases or []}
    out = []
    for t in traces:
        if not _picked(t, which):
            continue
        spans = component_spans(t, component)
        source = by_id.get(t.case_id or "")
        inputs = source.inputs if source is not None else plain(t.inputs)
        if not isinstance(inputs, dict):
            inputs = {"input": inputs}
        base_id = t.case_id or f"trace-{t.trace_id}"
        for k, span in enumerate(spans[:1] if calls == "first" else spans):
            meta = {
                "group": source.group if source is not None else base_id,
                "source_trace": t.trace_id,
                "source_case": t.case_id,
                "source_passed": t.passed,
                "component": {"name": component, "call": k, "inputs": span.inputs, "output": span.output,
                              **({"error": span.error} if span.error else {})},
            }  # fmt: skip
            label = (t.outcome.get("labels") or {}).get("failure")
            if label:
                meta["source_failure"] = label
            if t.case_id in pins:
                meta["split"] = pins[t.case_id]
            out.append(
                Case(
                    id=f"{base_id}/{component}/{t.trace_id[:8]}" + (f"#{k}" if k else ""),
                    inputs=dict(inputs),
                    expected=source.expected if source is not None else t.outcome.get("expected"),
                    tags=list(source.tags) if source is not None else list(t.outcome.get("tags", [])),
                    meta=meta,
                )
            )
    return out
