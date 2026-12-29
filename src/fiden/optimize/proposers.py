"""Proposers turn what the optimizer knows so far into candidate configs.

- SweepProposer: change one discrete knob of the current best (coordinate search). Cheap, and it covers
  retrieval settings, retry budgets and model choice per component.
- ReflectiveProposer: show an LLM the failing training traces, grouped by failure type, plus the current
  config, and ask for a targeted edit (GEPA-style reflective mutation). Each type is shown through a
  few of its runs with the spans its evidence implicates in full (`fiden.optimize.context`). It edits text params (append,
  or replace one exact span; fiden applies the edits to the current text, so the model never has to
  copy a long prompt back out) or writes a short one in full, and changes knobs; its rationale is kept
  for the report. Every proposed text passes `fiden.optimize.text.vet_text` (no placeholder for the
  text, no accidental drastic cut) before it is raced. With `rules=True` it also turns the failure
  types into numbered rules appended to one instruction (`fiden.optimize.rules`).
- GEPAProposer (`fiden.optimize.gepa`): full GEPA, a Pareto pool evolved on training minibatches.
- FewShotProposer (`fiden.optimize.fewshot`): MIPROv2-style demos plus instruction variants.
- CodeProposer (`fiden.optimize.code`): a coding agent edits the agent's source in a git worktree;
  the candidate is the commit (`Candidate.code`), run from its own checkout.

Proposers only ever see training-split traces."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from fiden.behavior import section
from fiden.cluster import cluster_failures
from fiden.llm import ChatModel, extract_json
from fiden.optimize.context import failure_context
from fiden.optimize.space import SearchSpace, config_key
from fiden.optimize.text import apply_edits, vet_config

if TYPE_CHECKING:
    from fiden.optimize.engine import OptState


def candidate_key(config: dict, code: str | None = None) -> str:
    """A candidate's identity in the search: its config, and the commit it runs on when that is not
    the base checkout."""
    return config_key(config) + (f"@{code[:12]}" if code else "")


@dataclass
class Candidate:
    config: dict
    origin: str
    rationale: str = ""
    parent: str | None = None
    meta: dict = field(default_factory=dict)
    # the commit whose checkout runs this candidate (a code change, `fiden.optimize.code`); None: the
    # project as loaded. Its config is the config run there.
    code: str | None = None

    @property
    def key(self) -> str:
        return candidate_key(self.config, self.code)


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

## How to write an edit
- A knob, or a short text written out in full: `"changes": {{"<param>": <new value>}}`.
- A text parameter: `"edits": {{"<param>": [...]}}`, applied in order to its current text, which stays \
as it is everywhere you do not edit it. `{{"append": "<text>"}}` adds text at the end; \
`{{"replace": "<span copied exactly from the current text, occurring once>", "with": "<new text>"}}` \
rewrites that span (`"with": ""` deletes it). Do not copy the rest of the text out, and never write a \
placeholder such as "<existing text>" or "rest unchanged" in a value: it would replace the whole text.

Reply with JSON only:
[{{"changes": {{...}}, "edits": {{...}}, "targets": "<failure group(s) addressed>", "rationale": "<why this fixes it>"}}]"""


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
        span_chars: int = 6000,
        total_chars: int = 30_000,
        blame=None,
    ):
        """`span_chars`, `total_chars`: the failure context's budgets (`fiden.optimize.context`);
        `blame`: a `fiden.blame.Blame`, so each failure type also shows the component it blames."""
        self.llm, self.n, self.examples, self.max_clusters, self.params = (
            llm,
            n,
            examples_per_cluster,
            max_clusters,
            params,
        )
        self.rules = rules
        self.span_chars, self.total_chars, self.blame = span_chars, total_chars, blame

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
        traces = state.best.result.traces
        clusters = cluster_failures(traces, blame=self.blame)[: self.max_clusters]
        behavior = getattr(state, "behavior", None)
        context = failure_context(traces, clusters=clusters, blame=self.blame, examples=self.examples,
                                  span_chars=self.span_chars, total_chars=self.total_chars)  # fmt: skip
        visible = {k: v for k, v in state.best.config.items() if k in space.names}
        prompt = REFLECT_PROMPT.format(
            n=self.n,
            space=space.describe(),
            config=json.dumps(visible, indent=2),
            score=state.best.result.mean,
            failed=len(failures),
            clusters=context,
            behavior=section(behavior),
        )
        out = self._rules(state, space, clusters) if self.rules else []
        ruled = len(out)
        try:
            spec = extract_json(self.llm.complete([{"role": "user", "content": prompt}]))
        except (ValueError, RuntimeError) as exc:
            state.log(f"reflect: no usable proposal ({exc})")
            return out
        items = spec if isinstance(spec, list) else [spec]
        for item in items:
            proposal = self._proposal(state, space, item)
            if proposal is None:
                continue
            cfg, rationale, edited = proposal
            meta = {"prompt_chars": len(prompt), **({"edits": edited} if edited else {})}
            out.append(Candidate(cfg, self.name, rationale, state.best.key, meta))
        state.log(
            f"reflect: {len(out) - ruled} usable of {len(items)} proposed"
            + (f", plus {ruled} from failure rules" if ruled else "")
        )
        return out

    def _proposal(self, state: OptState, space: SearchSpace, item) -> tuple[dict, str, list[str]] | None:
        """One reply item as (config, rationale, text params changed by edits), or None (logged why)."""
        changes = item.get("changes") if isinstance(item, dict) else None
        edits = item.get("edits") if isinstance(item, dict) else None
        changes = changes if isinstance(changes, dict) else {}
        edits = edits if isinstance(edits, dict) else {}
        if not changes and not edits:
            state.log(f"reflect: dropped a proposal with no changes: {str(item)[:200]}")
            return None
        unknown = sorted((set(changes) | set(edits)) - set(space.names))
        if unknown:
            state.log(f"reflect: ignored changes to non-parameters {unknown}")
        changes = {k: v for k, v in changes.items() if k in space.names}
        rationale = f"{item.get('targets', '')}: {item.get('rationale', '')}".strip(": ")
        edited = []
        for name, ops in edits.items():
            if name not in space.names:
                continue
            if not space[name].text:
                state.log(f"reflect: rejected proposal: {name} is not a text parameter, so it takes no edits")
                return None
            if name in changes:
                state.log(f"reflect: {name} has both a new value and edits; the edits are applied")
            try:
                changes[name] = apply_edits(str(state.best.config.get(name) or ""), ops)
            except ValueError as exc:
                state.log(f"reflect: rejected proposal: edit of {name} can't be applied ({exc})")
                return None
            edited.append(name)
        if not changes:
            return None
        cfg = {**state.best.config, **changes}
        if cfg == state.best.config:
            state.log("reflect: dropped a proposal identical to the current config")
            return None
        try:
            state.space.validate(cfg, state.base_config)
        except ValueError as exc:
            state.log(f"reflect: rejected proposal ({exc})")
            return None
        if (why := vet_config(state.space, state.best.config, cfg, rationale)) is not None:
            state.log(f"reflect: rejected proposal: {why}")
            return None
        return cfg, rationale, edited

    def _rules(self, state: OptState, space: SearchSpace, clusters) -> list[Candidate]:
        """Rule induction: the failure types as numbered rules in the most implicated instruction."""
        from fiden.optimize.rules import induce_rules
        from fiden.optimize.text import implicated, text_params, vet_text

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
        if (bad := vet_text(current, text, why)) is not None:
            state.log(f"reflect: rejected rules for {p.name}: {bad}")
            return []
        return [Candidate(cfg, self.name, f"rules for {p.name}: {why}".strip(": "), state.best.key,
                          {"op": "rules"})]  # fmt: skip
