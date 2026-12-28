"""Synthesize new test cases that cover what the hand-written ones don't.

Hand-written cases cover the failures someone already noticed. To find the ones nobody has seen, declare
the axes a case varies along (for an interviewer: round type, stage, what the candidate does, which
failure the moment probes) and generate one case per row of a covering array, so every pair of axis
values appears at least once. An LLM writes each case; a structural check and an optional critic
from another model family reject cases that are malformed, unrealistic or unpassable; near-duplicates
of existing cases are dropped.

Generated cases are marked `split="train"`: the optimizer learns from them, while real cases can be
pinned to validation and test (`split="heldout"`) so the verdict is still on real traffic."""

from __future__ import annotations

import itertools
import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from fiden.evals.cases import Case, similarity
from fiden.llm import ChatModel, extract_json


@dataclass
class Axis:
    name: str
    values: list[str]
    describe: str = ""


def covering_array(
    axes: list[Axis],
    strength: int = 2,
    seed: int = 0,
    allowed: Callable[[dict], bool] | None = None,
    candidates: int = 60,
) -> list[dict]:
    """Rows (one value per axis) such that every combination of `strength` axis values that `allowed`
    permits appears in some row. Greedy: each new row is the random candidate covering the most
    uncovered combinations (typically within ~1.3x of the smallest possible array)."""
    rng = random.Random(seed)
    allowed = allowed or (lambda row: True)
    strength = max(1, min(strength, len(axes)))

    def combos(row: dict) -> set[tuple]:
        return {
            tuple((a.name, row[a.name]) for a in group) for group in itertools.combinations(axes, strength)
        }

    uncovered: set[tuple] = set()
    for group in itertools.combinations(axes, strength):
        for values in itertools.product(*(a.values for a in group)):
            partial = dict(zip((a.name for a in group), values, strict=True))
            # keep a combination only if some full row containing it is allowed
            for _ in range(200):
                row = {a.name: partial.get(a.name, rng.choice(a.values)) for a in axes}
                if allowed(row):
                    uncovered.add(tuple(zip((a.name for a in group), values, strict=True)))
                    break
    rows: list[dict] = []
    while uncovered:
        target = rng.choice(sorted(uncovered))
        best, best_gain = None, 0
        for _ in range(candidates):
            row = {a.name: rng.choice(a.values) for a in axes}
            row.update(dict(target))
            if not allowed(row):
                continue
            gain = len(combos(row) & uncovered)
            if gain > best_gain:
                best, best_gain = row, gain
        if best is None:
            uncovered.discard(target)  # no allowed row found for it within the budget
            continue
        rows.append(best)
        uncovered -= combos(best)
    return rows


GEN_PROMPT = """{brief}

Write {n} new test case(s), one for each specification below. Each must be a realistic, specific moment \
that differs from the existing cases listed (different content, not a reworded copy).

## Specifications
{specs}

## Output format
{schema}

## Existing cases (do not repeat these)
{existing}

Reply with a JSON array of {n} object(s), in the order of the specifications, and nothing else."""

CRITIC_PROMPT = """You review generated test cases for an AI system before they are used to grade it.

{brief}

Reject a case if it is unrealistic, contradicts itself or the facts it relies on, or if its pass/fail \
rubric is ambiguous or could not be met by an ideal reply. Keep cases that are hard but fair.

## Cases
{cases}

Reply with JSON only: [{{"index": 0, "keep": true or false, "why": "one sentence"}}, ...] covering every case."""


@dataclass
class Generated:
    accepted: list[Case] = field(default_factory=list)
    rejected: list[tuple[dict, str]] = field(default_factory=list)  # (raw case or spec, reason)

    def summary(self) -> str:
        reasons: dict[str, int] = {}
        for _, why in self.rejected:
            key = why.split(":", 1)[0]
            reasons[key] = reasons.get(key, 0) + 1
        return f"{len(self.accepted)} accepted, {len(self.rejected)} rejected " + json.dumps(reasons)


class CaseGenerator:
    """`to_case(raw, spec, index)` turns one generated JSON object into a Case, raising ValueError with a
    reason when it is malformed (unknown ids, wrong shape, a rubric regex that doesn't compile...)."""

    def __init__(
        self,
        llm: ChatModel,
        brief: str,
        schema: str,
        to_case: Callable[[dict, dict, int], Case],
        critic: ChatModel | None = None,
        batch: int = 4,
        max_similarity: float = 0.5,
        describe: Callable[[Case], str] | None = None,
        id_prefix: str = "gen",
        mark: Callable[[Case, dict, int], Case] | None = None,
    ):
        """`mark(case, spec, index)` replaces the default marking (a "generated" tag, the spec in
        meta, pinned to train): `fiden tests generate --to-power` marks held-out cases its own way."""
        self.llm, self.brief, self.schema, self.to_case = llm, brief, schema, to_case
        self.critic, self.batch, self.max_similarity = critic, batch, max_similarity
        self.describe = describe or (lambda c: json.dumps(c.inputs, default=str)[:600])
        self.id_prefix = id_prefix
        self.mark = mark

    def generate(self, specs: list[dict], existing: list[Case] = (), log=print) -> Generated:
        out = Generated()
        known = [self.describe(c) for c in existing]
        for start in range(0, len(specs), self.batch):
            chunk = specs[start : start + self.batch]
            raws = self._ask(chunk, known)
            if raws is None:
                out.rejected += [(s, "generation: unparseable reply") for s in chunk]
                continue
            built: list[tuple[dict, Case]] = []
            for i, (spec, raw) in enumerate(zip(chunk, raws, strict=False)):
                try:
                    case = self.to_case(raw, spec, start + i)
                except (ValueError, KeyError, TypeError) as exc:
                    out.rejected.append((raw, f"structure: {exc}"))
                    continue
                if self.mark is not None:
                    case = self.mark(case, spec, start + i)
                else:
                    case.id = case.id or f"{self.id_prefix}-{start + i:03d}"
                    case.tags = [*case.tags, "generated"]
                    case.meta = {**case.meta, "generated": True, "spec": spec, "split": "train"}
                built.append((raw, case))
            for raw, case in self._critique(built, out):
                text = self.describe(case)
                close = max((similarity(text, k) for k in known), default=0.0)
                if close > self.max_similarity:
                    out.rejected.append((raw, f"duplicate: {close:.2f} similar to an existing case"))
                    continue
                known.append(text)
                out.accepted.append(case)
            log(f"[fiden] generated {min(start + self.batch, len(specs))}/{len(specs)}: {out.summary()}")
        return out

    def _ask(self, chunk: list[dict], known: list[str]) -> list[dict] | None:
        specs = "\n".join(
            f"{i + 1}. " + ", ".join(f"{k}: {v}" for k, v in s.items()) for i, s in enumerate(chunk)
        )
        prompt = GEN_PROMPT.format(
            brief=self.brief,
            n=len(chunk),
            specs=specs,
            schema=self.schema,
            existing="\n".join(f"- {k[:300]}" for k in known[-40:]) or "(none)",
        )
        try:
            raws = extract_json(self.llm.complete([{"role": "user", "content": prompt}]))
        except (ValueError, RuntimeError):
            return None
        return raws if isinstance(raws, list) else [raws]

    def _critique(self, built: list[tuple[dict, Case]], out: Generated) -> list[tuple[dict, Case]]:
        if self.critic is None or not built:
            return built
        shown = "\n\n".join(f"### Case {i}\n{self.describe(c)}" for i, (_, c) in enumerate(built))
        try:
            verdicts = extract_json(
                self.critic.complete(
                    [{"role": "user", "content": CRITIC_PROMPT.format(brief=self.brief, cases=shown)}]
                )
            )
        except (ValueError, RuntimeError):
            return built  # a broken critic must not silently drop everything
        reject = {
            v["index"]: v.get("why", "")
            for v in verdicts
            if isinstance(v, dict) and isinstance(v.get("index"), int) and v.get("keep") is False
        }
        kept = []
        for i, (raw, case) in enumerate(built):
            if i in reject:
                out.rejected.append((raw, f"critic: {reject[i]}"))
            else:
                kept.append((raw, case))
        return kept
