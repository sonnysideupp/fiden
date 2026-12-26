"""Metamorphic test generation: new cases derived from existing ones by a transformation whose effect
on the right answer is known.

- `substitute`: swap an entity (a team, a season, a product id) consistently in the input and in the
  expected value. The relation: the answer for the new input is the expected value with the same swap
  (for SQL, the gold query with the same literal swapped, re-executed by the scorer).
- `paraphrase`: rewrite the input without changing its meaning. The relation: same expected value.

Variants record `variant_of`, so they are split and resampled together with their source case and an
optimizer can never be trained on a variant of a validation or test case."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Iterable
from typing import Any

from proofloop.evals.cases import Case

Generator = Callable[[Case], list[Case]]


def _replace(value: Any, old: str, new: str, word: bool) -> Any:
    if isinstance(value, str):
        if word:
            return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", new, value)
        return value.replace(old, new)
    if isinstance(value, list):
        return [_replace(v, old, new, word) for v in value]
    if isinstance(value, dict):
        return {k: _replace(v, old, new, word) for k, v in value.items()}
    return value


def _contains(value: Any, token: str, word: bool) -> bool:
    text = json.dumps(value, default=str)
    return bool(re.search(rf"(?<!\w){re.escape(token)}(?!\w)", text)) if word else token in text


def substitute(
    pools: dict[str, list[list[str]]],
    per_case: int = 2,
    seed: int = 0,
    word: bool = True,
) -> Generator:
    """`pools` maps a slot name to interchangeable entities; each entity is a list of surface forms that
    must all change together, e.g. {"team": [["CHI", "Chicago Bears", "Bears"], ["BUF", "Buffalo Bills",
    "Bills"]]}. A case gets variants only for entities it actually mentions, in every form of it that
    appears, so input and expected stay consistent."""
    rng = random.Random(seed)

    def gen(case: Case) -> list[Case]:
        out = []
        for slot, entities in pools.items():
            present = [e for e in entities if any(_contains(case.inputs, f, word) for f in e)]
            if len(present) != 1:
                continue  # none, or several (swapping one could collide with another): skip
            src = present[0]
            others = [
                e for e in entities if e is not src and not any(_contains(case.inputs, f, word) for f in e)
            ]
            for dst in rng.sample(others, min(per_case, len(others))):
                inputs, expected = case.inputs, case.expected
                # longest forms first so "Chicago Bears" is swapped before "Bears"
                for old, new in sorted(zip(src, dst, strict=True), key=lambda p: -len(p[0])):
                    inputs = _replace(inputs, old, new, word)
                    expected = _replace(expected, old, new, word)
                vid = f"{case.id}~{slot}:{dst[0]}"
                out.append(
                    Case(
                        vid,
                        inputs,
                        expected,
                        [*case.tags, "metamorphic", f"swap:{slot}"],
                        {
                            **case.meta,
                            "variant_of": case.group,
                            "relation": f"swap {slot} {src[0]}->{dst[0]}",
                        },
                    )
                )
        return out

    return gen


def paraphrase(llm, field: str, per_case: int = 1) -> Generator:
    """LLM rewrites `inputs[field]` keeping its meaning; expected is unchanged."""

    def gen(case: Case) -> list[Case]:
        text = case.inputs.get(field)
        if not isinstance(text, str):
            return []
        prompt = (
            f"Rewrite the request below {per_case} different way(s). Keep every name, number, date and "
            "constraint exactly; change only wording and word order. One rewrite per line, nothing else.\n\n"
            f"Request: {text}"
        )
        lines = [ln.strip(" -•\t") for ln in llm.complete([{"role": "user", "content": prompt}]).splitlines()]
        out = []
        for i, line in enumerate([ln for ln in lines if ln and ln != text][:per_case]):
            out.append(
                Case(
                    f"{case.id}~para{i}",
                    {**case.inputs, field: line},
                    case.expected,
                    [*case.tags, "metamorphic", "paraphrase"],
                    {**case.meta, "variant_of": case.group, "relation": "paraphrase"},
                )
            )
        return out

    return gen


def expand(cases: Iterable[Case], *generators: Generator, keep_original: bool = True) -> list[Case]:
    out, seen = [], set()
    for c in cases:
        if keep_original:
            out.append(c)
            seen.add(c.id)
        for g in generators:
            for v in g(c):
                if v.id not in seen:
                    seen.add(v.id)
                    out.append(v)
    return out
