"""Proposers turn what the optimizer knows so far into candidate configs.

- SweepProposer: change one discrete knob of the current best (coordinate search). Cheap, and it covers
  retrieval settings, retry budgets and model choice per component.
- ReflectiveProposer: show an LLM the failing training traces, grouped by failure type, plus the current
  config, and ask for a targeted edit (GEPA-style reflective mutation). It may rewrite text params and
  change knobs; its rationale is kept for the report. With `rules=True` it also turns the failure
  types into numbered rules appended to one instruction (`fiden.optimize.rules`).
- GEPAProposer (`fiden.optimize.gepa`): full GEPA, a Pareto pool evolved on training minibatches.
- FewShotProposer (`fiden.optimize.fewshot`): MIPROv2-style demos plus instruction variants.

Proposers only ever see training-split traces."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from fiden.behavior import section
from fiden.cluster import cluster_failures
from fiden.llm import ChatModel, extract_json
from fiden.optimize.space import SearchSpace, config_key

if TYPE_CHECKING:
    from fiden.optimize.engine import OptState


@dataclass
class Candidate:
    config: dict
    origin: str
    rationale: str = ""
    parent: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return config_key(self.config)


class Proposer(Protocol):
    name: str

    def propose(self, state: OptState) -> list[Candidate]: ...


class SweepProposer:
    name = "sweep"

    def __init__(self, params: list[str] | None = None):
        self.params = params

    def propose(self, state: OptState) -> list[Candidate]:
        best = state.best.config
        out = []
        for p in state.space.params:
            if p.text or p.choices is None or (self.params is not None and p.name not in self.params):
                continue
            for value in p.choices:
                if value == best.get(p.name):
                    continue
                cfg = {**best, p.name: value}
                out.append(Candidate(cfg, self.name, f"set {p.name} = {value!r}", state.best.key))
        return out


REFLECT_PROMPT = """You are improving an AI agent by editing its configuration. Below are the agent's \
optimizable parameters, the current configuration, and failed runs from its training cases, grouped \
by failure type.

Propose {n} different edits most likely to fix the largest failure groups without breaking cases that \
pass now, and that move it toward its intended behavior when one is given. Fix general causes: never mention a specific test question, entity or expected answer in an \
edit (it would not generalize and will be rejected on validation cases). Keep text edits minimal: add or \
reword the rules that address a failure; keep everything else verbatim.

{behavior}## Parameters
{space}

## Current configuration
{config}

## Score on training cases: {score:.1%} ({failed} failures)

## Failure groups
{clusters}

Reply with JSON only:
[{{"changes": {{"<param>": <new value>, ...}}, "targets": "<failure group(s) addressed>", "rationale": "<why this fixes it>"}}]"""


class ReflectiveProposer:
    name = "reflect"

    def __init__(
        self,
        llm: ChatModel,
        n: int = 2,
        examples_per_cluster: int = 2,
        max_clusters: int = 6,
        params: list[str] | None = None,
        rules: bool = False,
    ):
        self.llm, self.n, self.examples, self.max_clusters, self.params = (
            llm,
            n,
            examples_per_cluster,
            max_clusters,
            params,
        )
        self.rules = rules

    def _space(self, space: SearchSpace) -> SearchSpace:
        if self.params is None:
            return space
        return SearchSpace([p for p in space.params if p.name in self.params])

    def propose(self, state: OptState) -> list[Candidate]:
        failures = state.best.result.failures()
        if not failures:
            return []
        space = self._space(state.space)
        # all runs, not only failures: patterns passing runs share are not offered as causes
        clusters = cluster_failures(state.best.result.traces)[: self.max_clusters]
        behavior = getattr(state, "behavior", None)
        blocks = []
        for c in clusters:
            shown = "\n\n".join(t.summary(1500) for t in c.traces[: self.examples])
            seen = "".join(f"\nseen: {e}" for e in c.evidence)
            blocks.append(f"### {c.label} ({c.size} failures){seen}\n{shown}")
        visible = {k: v for k, v in state.best.config.items() if k in space.names}
        prompt = REFLECT_PROMPT.format(
            n=self.n,
            space=space.describe(),
            config=json.dumps(visible, indent=2),
            score=state.best.result.mean,
            failed=len(failures),
            clusters="\n\n".join(blocks),
            behavior=section(behavior),
        )
        out = self._rules(state, space, clusters) if self.rules else []
        try:
            spec = extract_json(self.llm.complete([{"role": "user", "content": prompt}]))
        except (ValueError, RuntimeError) as exc:
            state.log(f"reflect: no usable proposal ({exc})")
            return out
        items = spec if isinstance(spec, list) else [spec]
        for item in items:
            changes = item.get("changes") if isinstance(item, dict) else None
            if not isinstance(changes, dict) or not changes:
                state.log(f"reflect: dropped a proposal with no changes: {str(item)[:200]}")
                continue
            unknown = sorted(set(changes) - set(space.names))
            if unknown:
                state.log(f"reflect: ignored changes to non-parameters {unknown}")
            changes = {k: v for k, v in changes.items() if k in space.names}
            if not changes:
                continue
            cfg = {**state.best.config, **changes}
            if cfg == state.best.config:
                state.log("reflect: dropped a proposal identical to the current config")
                continue
            try:
                state.space.validate(cfg, state.base_config)
            except ValueError as exc:
                state.log(f"reflect: rejected proposal ({exc})")
                continue
            rationale = f"{item.get('targets', '')}: {item.get('rationale', '')}".strip(": ")
            out.append(Candidate(cfg, self.name, rationale, state.best.key, {"prompt_chars": len(prompt)}))
        state.log(f"reflect: {len(out)} usable of {len(items)} proposed")
        return out

    def _rules(self, state: OptState, space: SearchSpace, clusters) -> list[Candidate]:
        """Rule induction: the failure types as numbered rules in the most implicated instruction."""
        from fiden.optimize.rules import induce_rules
        from fiden.optimize.text import implicated, text_params

        params = text_params(space)
        if not params:
            return []
        p = implicated(params, state.best.result.failures()) or params[0]
        current = str(state.best.config.get(p.name) or "")
        made = induce_rules(
            self.llm,
            clusters,
            p.name,
            current,
            p.describe,
            getattr(state, "behavior", None),
            examples=self.examples,
        )
        if made is None:
            state.log("reflect: no usable rules")
            return []
        text, why = made
        cfg = {**state.best.config, p.name: text}
        try:
            state.space.validate(cfg, state.base_config)
        except ValueError as exc:
            state.log(f"reflect: rejected rules ({exc})")
            return []
        if cfg == state.best.config:
            return []
        return [Candidate(cfg, self.name, f"rules for {p.name}: {why}".strip(": "), state.best.key,
                          {"op": "rules"})]  # fmt: skip
