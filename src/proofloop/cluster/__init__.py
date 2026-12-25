"""Group failing traces into failure types, so fixes target a pattern rather than one example.

Two stages. A deterministic signature groups failures that broke the same way (same component, same
error class, same scorer verdict) with numbers, quoted literals and ids masked. Optionally an LLM then
names each group and merges groups that are the same underlying problem, working only from a few
examples per group (cheap, and bounded no matter how many traces there are)."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from proofloop.llm import ChatModel, extract_json
from proofloop.tracing.span import Trace

_MASKS = [
    (re.compile(r"'[^']*'|\"[^\"]*\""), "<lit>"),
    (re.compile(r"\b[0-9a-f]{8,}\b"), "<id>"),
    (re.compile(r"\b\d+(\.\d+)?\b"), "<n>"),
    (re.compile(r"\s+"), " "),
]


def normalize(text: str) -> str:
    for pattern, repl in _MASKS:
        text = pattern.sub(repl, text)
    return text.strip()[:160]


def signature(t: Trace) -> str:
    """Where and how a trace failed. The *last* errored span is used: earlier errors may have been
    recovered from (an agent retrying after a tool error), the last one is what the run ended on."""
    if t.error:
        return f"crash: {normalize(t.error)}"
    errored = t.errored_spans()
    label = t.outcome.get("labels", {}).get("failure")
    if label:
        return f"labelled: {label}"
    if errored:
        s = errored[-1]
        err_class = s.error.split(":", 1)[0]
        last_status = (
            "recovered"
            if any(
                x.kind == s.kind and x.name == s.name and not x.error for x in t.spans[t.spans.index(s) + 1 :]
            )
            else "final"
        )
        if last_status == "final":
            return f"{s.kind}:{s.name} {err_class}: {normalize(s.error.split(':', 1)[-1])[:80]}"
    detail = t.outcome.get("detail") or "wrong output"
    return f"wrong: {normalize(detail)[:80]}"


@dataclass
class Cluster:
    key: str
    label: str
    traces: list[Trace] = field(default_factory=list)
    description: str = ""
    keys: list[str] = field(default_factory=list)  # signatures merged into this cluster

    @property
    def size(self) -> int:
        return len(self.traces)

    @property
    def case_ids(self) -> list[str]:
        return sorted({t.case_id for t in self.traces if t.case_id})

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "description": self.description,
            "size": self.size,
            "cases": self.case_ids,
            "signatures": self.keys or [self.key],
        }


def cluster_failures(traces: list[Trace], llm: ChatModel | None = None, examples: int = 3) -> list[Cluster]:
    failed = [t for t in traces if t.error or t.passed is False]
    groups: dict[str, list[Trace]] = defaultdict(list)
    for t in failed:
        groups[signature(t)].append(t)
    clusters = [Cluster(k, k, v, keys=[k]) for k, v in groups.items()]
    if llm is not None and clusters:
        clusters = _label(clusters, llm, examples)
    return sorted(clusters, key=lambda c: -c.size)


def _label(clusters: list[Cluster], llm: ChatModel, examples: int) -> list[Cluster]:
    blocks = []
    for i, c in enumerate(clusters):
        shown = "\n\n".join(t.summary(1200) for t in c.traces[:examples])
        blocks.append(f"## Group {i} ({c.size} failures, signature: {c.key})\n{shown}")
    prompt = (
        "These are groups of failed runs of an AI agent, grouped by a mechanical signature. Name the "
        "underlying failure type of each group in a few words (what the agent got wrong, not the symptom), "
        "describe it in one sentence, and merge groups that are the same problem.\n"
        'Reply with JSON only: [{"groups": [0, 3], "label": "...", "description": "..."}, ...] covering '
        "every group exactly once.\n\n" + "\n\n".join(blocks)
    )
    try:
        spec = extract_json(llm.complete([{"role": "user", "content": prompt}]))
    except (ValueError, RuntimeError):
        return clusters
    merged, used = [], set()
    for item in spec if isinstance(spec, list) else []:
        idx = [
            i
            for i in item.get("groups", [])
            if isinstance(i, int) and 0 <= i < len(clusters) and i not in used
        ]
        if not idx:
            continue
        used.update(idx)
        parts = [clusters[i] for i in idx]
        merged.append(
            Cluster(
                parts[0].key,
                str(item.get("label") or parts[0].label),
                [t for p in parts for t in p.traces],
                str(item.get("description") or ""),
                [p.key for p in parts],
            )
        )
    merged.extend(c for i, c in enumerate(clusters) if i not in used)  # anything the model skipped
    return merged
