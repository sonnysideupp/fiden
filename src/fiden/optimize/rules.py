"""Rule induction (after DSPy's InferRules): turn failure types into explicit numbered rules and keep
them in a delimited block at the end of an instruction. A rules edit leaves the rest of the prompt
verbatim and replaces only the block, so a later induction refines the rules instead of piling up
more, and reverting it (or the simplify step) is exact.

Used by `ReflectiveProposer(rules=True)` and `GEPAProposer(rules=True)`."""

from __future__ import annotations

from fiden.behavior import section
from fiden.cluster import Cluster
from fiden.llm import ChatModel, extract_json
from fiden.optimize.text import RULES, block, strip_block, with_block

RULES_PROMPT = """You are improving an AI agent by writing explicit rules into one of its instructions. \
Below is the instruction, the rules it already has (if any), and failed runs from its training cases, \
grouped by failure type{passing}.

Write at most {n} short numbered rules that, followed, would prevent the largest failure groups without \
breaking what passes now. Keep an existing rule that still holds, reword one that is wrong, and drop \
none that passing runs rely on. A rule states a general behavior: never name a specific test question, \
entity or expected answer.

{behavior}## Parameter `{param}`
{describe}

## Instruction (without its rules)
{text}

## Current rules
{rules}

## Failure groups
{clusters}

Reply with JSON only: {{"rules": ["<rule>", ...], "rationale": "<which failures they address>"}}"""


def render_rules(rules: list[str]) -> str:
    return "Rules:\n" + "\n".join(f"{i}. {r.strip()}" for i, r in enumerate(rules, 1))


def induce_rules(
    llm: ChatModel,
    clusters: list[Cluster],
    param: str,
    text: str,
    describe: str = "",
    behavior: str | None = None,
    n: int = 6,
    examples: int = 2,
    passing: list[str] | None = None,
) -> tuple[str, str] | None:
    """(the instruction with its rules block rewritten, rationale), or None without a usable reply."""
    if not clusters:
        return None
    blocks = []
    for c in clusters:
        shown = "\n\n".join(t.summary(1200) for t in c.traces[:examples])
        seen = "".join(f"\nseen: {e}" for e in c.evidence)
        blocks.append(f"### {c.label} ({c.size} failures){seen}\n{shown}")
    if passing:
        blocks.append("### Passing now (keep these working)\n" + "\n\n".join(passing))
    prompt = RULES_PROMPT.format(
        n=n,
        passing=", and some that pass" if passing else "",
        behavior=section(behavior),
        param=param,
        describe=describe or "(no description)",
        text=strip_block(text, RULES),
        rules=block(text, RULES) or "(none)",
        clusters="\n\n".join(blocks),
    )
    try:
        spec = extract_json(llm.complete([{"role": "user", "content": prompt}]))
    except (ValueError, RuntimeError):
        return None
    rules = spec.get("rules") if isinstance(spec, dict) else spec if isinstance(spec, list) else None
    rules = [str(r).strip() for r in rules or [] if str(r).strip()][:n]
    if not rules:
        return None
    rationale = str(spec.get("rationale", "")) if isinstance(spec, dict) else ""
    return with_block(text, RULES, render_rules(rules)), rationale
