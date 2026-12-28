"""Few-shot demos plus instruction proposal, searched jointly (after MIPROv2: Opsahl-Ong et al., 2024,
"Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs").

1. **Bootstrap demos** from the current best's *passing* training runs: the input, the agent's final
   output and (by default) a compact excerpt of the steps that produced it, for each free-text
   parameter. Only training cases are used, and only those in the demo half of the training split
   (by case group), so a demo is never scored on its own case during the search.
2. **Demo sets**: no demos, the first `max_demos` in order, then random subsets (MIPROv2's
   zero-shot, unshuffled and shuffled bootstrapped sets).
3. **Instruction variants**, one LLM call per parameter, grounded the MIPROv2 way: a summary of the
   program (the search space, the shape of a run), a sample of training inputs with the agent's
   outputs and the scorer's feedback, the intended behavior and the current instruction, each
   variant written under a different prompting tip. Variant 0 is the current instruction.
4. **Search** over (instruction variant x demo set) per parameter on minibatches of the other half
   of the training split: successive halving (every combination on a small minibatch, the better
   half on a twice larger one, and so on to the whole half), plus a factored model in the spirit of
   Optuna's univariate TPE that MIPROv2 uses: after each rung, the combination of the best value of
   each dimension (by its marginal mean so far) is added if it was not sampled.
5. The finalists are scored on every training case and handed to the engine, which validates them
   and gates the winner like any other candidate.

Which parameters get demos: instruction-like ones, not identity fields. A parameter with a declared
`<param>__examples` holder, or declared with `Param(demos=True)`, always may; one declared
`demos=False` never does. Otherwise:
- a name with an identity word (`role`, `name`, `title`, `persona`, `label`) gets none: an agent may
  render it as "You are {role}" or use it as a coworker's name;
- a name with an instruction word (`instruction(s)`, `prompt`, `system`, `description`, `goal`,
  `task`) gets them;
- any other text parameter gets them when its base text is at least `min_demo_chars` long (200).
Every text parameter still gets instruction variants.

Where demos go (reversible). If the space declares a text parameter `<param>__examples`, the demos
are written there and the instruction is left alone; the agent decides where they go in its
prompt. Otherwise they are appended to the instruction as a delimited block:

    <instruction>

    [fiden:examples]
    Examples of correct runs:
    ...
    [/fiden:examples]

`fiden.optimize.text.strip_block(text, "examples")` takes it out again, and a later search replaces
the block instead of adding a second one.

Deviations from MIPROv2: search runs on training minibatches, not on the validation set (fiden
keeps validation for its own selection); no separate dataset-summary call (the sample is put in the
proposal prompt directly, one call per parameter instead of two); labeled (unbootstrapped) demos are
not used, since fiden cases' expected values are scorer inputs, not necessarily outputs."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import re
from dataclasses import dataclass

from fiden.behavior import section
from fiden.errors import Unavailable
from fiden.llm import ChatModel, extract_json
from fiden.optimize.proposers import Candidate
from fiden.optimize.space import Param, SearchSpace, config_key
from fiden.optimize.text import EXAMPLES, feedback, strip_block, text_params, vet_text, with_block
from fiden.tracing.codec import plain
from fiden.tracing.span import Trace

TIPS = [
    "Spell out the domain rules the failing runs broke, as general rules.",
    "Keep the instruction clear and concise.",
    "Make the instruction informative and descriptive about the task and its inputs.",
    'Include a persona relevant to the task ("You are a ...").',
    "Describe a high-stakes setting in which the task must be done right.",
    "Be creative: try a different way of framing the task.",
]

PROPOSE_PROMPT = """You are writing instructions for one component of an AI agent. Below is a summary \
of the agent, a sample of its training inputs with what it answered and the scorer's feedback, and \
the current instruction.

## The agent
Optimizable parameters:
{space}
A run's steps look like: {shape}

## Training inputs, outputs and feedback
{data}

{behavior}## Current instruction (`{param}`{about})
{text}

Write {n} different new instructions for `{param}`, each following its tip:
{tips}

Each must work for inputs not shown here: never mention a specific input, entity or expected answer \
from the sample. Each must be at most {max_chars} characters long (the current one is {length}): a \
longer one is discarded. Reply with JSON only: ["<instruction 1>", "<instruction 2>", ...]"""


@dataclass
class Demo:
    case_id: str
    input: str
    output: str
    excerpt: str = ""

    def render(self, n: int) -> str:
        lines = [f"Example {n}", f"Input: {self.input}"]
        if self.excerpt:
            lines.append(f"Steps: {self.excerpt}")
        lines.append(f"Output: {self.output}")
        return "\n".join(lines)


def _short(value, n: int) -> str:
    value = plain(value)
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def _label(span) -> str:
    """ "llm:generate", or the name alone when it already starts with its kind ("llm:Support Rep")."""
    return span.name if span.name.startswith(f"{span.kind}:") else f"{span.kind}:{span.name}"


def _excerpt(t: Trace, param: Param | None, n: int) -> str:
    comp = (param.component or "").lower() if param else ""
    spans = [s for s in t.spans if comp and (comp in s.name.lower() or s.name.lower() in comp)]
    spans = spans or [s for s in t.spans if s.kind in ("llm", "tool")]
    parts = [f"{_label(s)} -> {_short(s.output, 200)}" for s in spans if not s.error]
    return _short(" | ".join(parts), n) if parts else ""


def bootstrap_demos(
    traces: list[Trace],
    allowed: set[str] | frozenset[str],
    param: Param | None = None,
    excerpt: bool = True,
    max_chars: int = 500,
) -> list[Demo]:
    """One demo per allowed case with a passing run (the first): never a failing, crashed, unscored or
    unrun one, never a case outside `allowed`."""
    out: dict[str, Demo] = {}
    for t in traces:
        o = t.outcome or {}
        if (
            t.case_id is None
            or t.case_id not in allowed
            or t.case_id in out
            or t.error
            or o.get("unavailable")
            or o.get("scorer_error")
            or o.get("passed") is not True
        ):
            continue
        out[t.case_id] = Demo(
            t.case_id,
            _short(t.inputs, max_chars),
            _short(t.output, max_chars),
            _excerpt(t, param, max_chars) if excerpt else "",
        )
    return list(out.values())


def render_demos(demos: list[Demo]) -> str:
    if not demos:
        return ""
    return "Examples of correct runs:\n\n" + "\n\n".join(d.render(i) for i, d in enumerate(demos, 1))


def apply_demos(config: dict, param: Param, instruction: str, demos: list[Demo], space: SearchSpace) -> dict:
    """The config with `instruction` for `param` and these demos where the convention puts them (see
    the module doc). Demos that would exceed the parameter's max_chars are dropped from the end."""
    cfg = dict(config)
    holder = f"{param.name}__examples"
    if holder in space.names and space[holder].text:
        cfg[param.name] = instruction
        limit = space[holder].max_chars
        while demos and len(render_demos(demos)) > limit:
            demos = demos[:-1]
        cfg[holder] = render_demos(demos)
        return cfg
    base = strip_block(instruction, EXAMPLES)
    while demos and len(with_block(base, EXAMPLES, render_demos(demos))) > param.max_chars:
        demos = demos[:-1]
    cfg[param.name] = with_block(base, EXAMPLES, render_demos(demos))
    return cfg


IDENTITY_WORDS = frozenset({"role", "name", "title", "persona", "label"})
INSTRUCTION_WORDS = frozenset(
    {"instruction", "instructions", "prompt", "system", "description", "goal", "task"}
)


def _words(name: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Za-z][a-z]*", name)}


def takes_demos(space: SearchSpace, param: Param, base_config: dict, min_chars: int) -> bool:
    """Whether demos may go into `param` (see the module doc)."""
    holder = f"{param.name}__examples"
    if holder in space.names and space[holder].text:
        return True
    if param.demos is not None:
        return param.demos
    words = _words(param.name)
    if words & IDENTITY_WORDS:
        return False
    if words & INSTRUCTION_WORDS:
        return True
    return len(strip_block(str(base_config.get(param.name) or ""), EXAMPLES)) >= min_chars


def demo_half(cases, share: float = 0.5) -> tuple[set[str], list[str]]:
    """Training cases split by group: (ids whose runs may be demos, ids to search on). A group is never
    in both, so a near-duplicate of a demo is not scored either."""
    groups = sorted(
        {c.group for c in cases}, key=lambda g: hashlib.sha256(f"fewshot:{g}".encode()).hexdigest()
    )
    n_demo = min(len(groups) - 1, max(1, round(len(groups) * share))) if len(groups) > 1 else 0
    demo_groups = set(groups[:n_demo])
    return {c.id for c in cases if c.group in demo_groups}, [
        c.id for c in cases if c.group not in demo_groups
    ]


class FewShotProposer:
    name = "fewshot"
    searches = True

    def __init__(
        self,
        llm: ChatModel | None = None,
        n_instructions: int = 4,
        n_demo_sets: int = 4,
        max_demos: int = 3,
        minibatch: int = 4,
        eta: int = 2,
        max_trials: int = 16,
        finalists: int = 2,
        excerpt: bool = True,
        demo_share: float = 0.5,
        params: list[str] | None = None,
        sample: int = 8,
        seed: int = 0,
        min_demo_chars: int = 200,
    ):
        self.llm = llm
        self.n_instructions = n_instructions if llm is not None else 0
        self.n_demo_sets = n_demo_sets
        self.max_demos = max_demos
        self.minibatch = minibatch
        self.eta = max(2, eta)
        self.max_trials = max_trials
        self.finalists = finalists
        self.excerpt = excerpt
        self.demo_share = demo_share
        self.params = params
        self.sample = sample
        self.min_demo_chars = min_demo_chars
        self.rng = random.Random(seed)
        self._done: set[str] = set()
        self.runs: list[dict] = []  # one entry per search, for the report

    # -- the parts -------------------------------------------------------------------------------
    def _demo_sets(self, demos: list[Demo]) -> list[list[Demo]]:
        sets: list[list[Demo]] = [[]]
        if demos:
            sets.append(demos[: self.max_demos])
        seen = {tuple(d.case_id for d in s) for s in sets}
        for _ in range(self.n_demo_sets * 4):
            if len(sets) >= self.n_demo_sets + 1 or len(demos) <= 1:
                break
            pick = self.rng.sample(demos, min(self.max_demos, len(demos)))
            key = tuple(d.case_id for d in pick)
            if key not in seen:
                seen.add(key)
                sets.append(pick)
        return sets

    def _instructions(self, state, param: Param, current: str) -> list[str]:
        variants = [current]
        if self.llm is None or self.n_instructions <= 0:
            return variants
        traces = [t for t in state.best.result.traces if t.case_id in state.train.ids]
        failing = [t for t in traces if t.passed is False][: self.sample // 2]
        passing = [t for t in traces if t.passed][: self.sample - len(failing)]
        data = "\n\n".join(
            f"input: {_short(t.inputs, 300)}\noutput: {_short(t.output, 300)}\nfeedback: {feedback(t)}"
            for t in failing + passing
        )
        shape = " -> ".join(dict.fromkeys(_label(s) for s in (traces[0].spans if traces else [])))
        tips = [TIPS[i % len(TIPS)] for i in range(self.n_instructions)]
        about = f", for its {param.component}" if param.component else ""
        prompt = PROPOSE_PROMPT.format(
            space=state.space.describe(),
            shape=shape or "(no spans recorded)",
            data=data or "(no runs)",
            behavior=section(state.behavior),
            param=param.name,
            about=about,
            text=current,
            max_chars=param.max_chars,
            length=len(current),
            n=self.n_instructions,
            tips="\n".join(f"{i}. {t}" for i, t in enumerate(tips, 1)),
        )
        try:
            spec = extract_json(self.llm.complete([{"role": "user", "content": prompt}]))
        except (Unavailable, ValueError, RuntimeError) as exc:
            state.log(f"fewshot: no instruction variants for {param.name} ({exc})")
            return variants
        for i, v in enumerate(spec if isinstance(spec, list) else [], 1):
            text = v.get("instruction") if isinstance(v, dict) else v
            ok = isinstance(text, str) and text.strip() and len(text) <= param.max_chars
            if not ok or text.strip() in variants:
                continue
            # the tip it was written under is its intent ("clear and concise" may cut a long prompt)
            if (why := vet_text(current, text.strip(), tips[i - 1] if i <= len(tips) else "")) is not None:
                state.log(f"fewshot: dropped instruction variant {i} for {param.name}: {why}")
                continue
            variants.append(text.strip())
        return variants[: self.n_instructions + 1]

    # -- the search ------------------------------------------------------------------------------
    def propose(self, state) -> list[Candidate]:
        tr = state.train
        if tr is None:
            state.log("fewshot: needs training access (state.train); run it through the Optimizer")
            return []
        if state.best.key in self._done:
            return []
        self._done.add(state.best.key)
        params = text_params(state.space, self.params)
        if not params:
            state.log("fewshot: no free-text parameter to put instructions or demos in")
            return []
        demo_ids, search_ids = demo_half(tr.cases, self.demo_share)
        dims: list[tuple[Param, list[str], list[list[Demo]]]] = []
        no_demos = [
            p.name for p in params if not takes_demos(state.space, p, state.base_config, self.min_demo_chars)
        ]
        if no_demos:
            state.log(f"fewshot: no demos in {', '.join(no_demos)} (an identity field, or base text under "
                      f"{self.min_demo_chars} chars; Param(demos=True) allows them): instruction variants only")  # fmt: skip
        for p in params:
            demos = (
                []
                if p.name in no_demos
                else bootstrap_demos(state.best.result.traces, demo_ids & tr.ids, p, self.excerpt)
            )
            current = strip_block(str(state.best.config.get(p.name) or ""), EXAMPLES)
            dims.append((p, self._instructions(state, p, current), self._demo_sets(demos)))
            state.log(f"fewshot: {p.name}: {len(demos)} demos from passing training runs, "
                      f"{len(dims[-1][1])} instruction variants, {len(dims[-1][2])} demo sets")  # fmt: skip

        def config(combo) -> dict:
            cfg = dict(state.best.config)
            for (p, variants, sets), (i, j) in zip(dims, combo, strict=True):
                cfg = apply_demos(cfg, p, variants[i], sets[j], state.space)
            return cfg

        n_grid, trials = self._sample(dims)
        order = list(search_ids)
        self.rng.shuffle(order)
        if not order:
            state.log("fewshot: too few training case groups to search apart from the demos")
            return []

        def keep(done: int, finalists: int | None = None) -> int:
            """Runs kept back so `finalists` combinations already run on `done` training cases can still be
            run on every training case and then validated (MIPROv2's search must not eat its finalists'
            validation)."""
            n = self.finalists if finalists is None else finalists
            return n * (tr.val_runs + tr.runs(len(tr.ids) - done))

        alive = list(dict.fromkeys(trials))
        results: dict[tuple, dict[str, float]] = {}
        trail: dict[tuple, list[tuple[int, float]]] = {}  # combination -> (cases, mean) per rung
        size = min(self.minibatch, len(order))
        stopped = False
        rungs = []
        done_ids: list[str] = []  # the cases of the last rung that scored anything
        while alive and order:
            ids = order[:size]
            hold = keep(len(ids))
            evaluated = []
            for combo in alive:
                cfg = config(combo)
                try:
                    state.space.validate(cfg, state.base_config)
                except ValueError:
                    continue
                if not tr.affordable(tr.runs(len(ids)), hold):
                    stopped = True
                    break
                results[combo] = tr.run(cfg, ids).scores()
                evaluated.append(combo)
            if stopped and not evaluated:
                break
            done_ids = ids
            suggested = self._suggest(dims, evaluated, results, ids)
            if suggested is not None and suggested not in evaluated and not stopped:
                cfg = config(suggested)
                try:
                    state.space.validate(cfg, state.base_config)
                    if tr.affordable(tr.runs(len(ids)), hold):
                        results[suggested] = tr.run(cfg, ids).scores()
                        evaluated.append(suggested)
                except ValueError:
                    pass
            for c in evaluated:
                trail.setdefault(c, []).append((len(ids), _mean(results[c], ids)))
            ranked = sorted(evaluated, key=lambda c: -_mean(results[c], ids))
            rungs.append({"cases": len(ids), "evaluated": len(evaluated),
                          "best": round(_mean(results[ranked[0]], ids), 4) if ranked else None})  # fmt: skip
            state.log(f"fewshot: rung of {len(ids)} cases, {len(evaluated)} combinations"
                      + (f", best {_mean(results[ranked[0]], ids):.1%}" if ranked else ""))  # fmt: skip
            alive = ranked
            if stopped or size >= len(order):
                break
            alive = ranked[: max(self.finalists, math.ceil(len(ranked) / self.eta))]
            size = min(len(order), size * self.eta)
        alive = [c for c in alive if c in results]
        ids = done_ids  # what the survivors were last scored on
        identity = config_key(state.best.config)
        # the current best on the same cases (its training runs are known): a finalist must beat it
        floor = _mean(tr.run(state.best.config, ids).scores(), ids) if alive and tr.affordable(
            tr.runs(len(ids)), keep(len(ids))
        ) else None  # fmt: skip
        out = []
        for combo in alive:
            if len(out) >= self.finalists:
                break
            cfg = config(combo)
            if config_key(cfg) == identity or state.seen(config_key(cfg)):
                continue
            if floor is not None and _mean(results[combo], ids) <= floor:
                continue
            missing = len(tr.ids) - len(ids)
            # this one's validation, and the full run and validation of each finalist still to come
            later = keep(len(ids), self.finalists - len(out) - 1) + tr.val_runs
            if tr.affordable(tr.runs(missing), later):
                tr.full(cfg)  # the engine reuses this instead of racing it again
            parts = []
            meta = {}
            for (p, _variants, sets), (i, j) in zip(dims, combo, strict=True):
                holder = f"{p.name}__examples"
                changed = any(cfg.get(k) != state.best.config.get(k) for k in (p.name, holder))
                if changed:  # name only what this finalist changes
                    parts.append(f"{p.name}: instruction variant {i}, {len(sets[j])} demos")
                meta[p.name] = {
                    "instruction_variant": i,
                    "demo_set": j,
                    "demo_cases": [d.case_id for d in sets[j]],
                }
            out.append(
                Candidate(
                    cfg,
                    self.name,
                    "; ".join(parts) + f" (search score {_mean(results[combo], ids):.1%})",
                    state.best.key,
                    {"combination": meta},
                )
            )
        finalist_keys = {c.key for c in out}
        self.runs.append({"best": state.best.key, "combinations": n_grid, "tried": len(results),
                          "rungs": rungs, "finalists": [c.meta for c in out],
                          "scored": self._scored(dims, trail, config, finalist_keys),
                          "ingredients": _ingredients(dims, trail)})  # fmt: skip
        state.log(f"fewshot: {len(results)} of {n_grid} combinations tried; {len(out)} finalists")
        return out

    def _sample(self, dims) -> tuple[int, list[tuple]]:
        """(size of the grid, up to max_trials distinct combinations drawn from it). A combination is a
        tuple of (instruction variant, demo set) per parameter; the first is always the current
        instructions with no demos, the reference every other is measured against (and the "neither"
        row of the report's ingredient table)."""
        per = [[(i, j) for i in range(len(v)) for j in range(len(s))] for _, v, s in dims]
        total = math.prod(len(x) for x in per)
        reference = tuple((0, 0) for _ in dims)
        picked: dict[tuple, None] = {reference: None}
        if total <= 4 * self.max_trials:
            grid = [c for c in itertools.product(*per) if c != reference]
            self.rng.shuffle(grid)
            picked.update(dict.fromkeys(grid))
            return total, list(picked)[: self.max_trials]
        while len(picked) < min(self.max_trials, total):
            picked[tuple(self.rng.choice(x) for x in per)] = None
        return total, list(picked)

    @staticmethod
    def _scored(dims, trail, config, finalist_keys) -> list[dict]:
        """Every combination the search scored: what it changes and its mean on each rung, best last
        rung first. What the report's combination table shows."""
        rows = []
        for combo, marks in trail.items():
            rows.append(
                {
                    "instructions": {
                        p.name: i for (p, _v, _s), (i, _j) in zip(dims, combo, strict=True) if i
                    },
                    "demos": {  # param -> [demo set, how many demos in it]
                        p.name: [j, len(sets[j])]
                        for (p, _v, sets), (_i, j) in zip(dims, combo, strict=True)
                        if sets[j]
                    },
                    "scores": [{"cases": n, "mean": round(m, 4)} for n, m in marks],
                    "finalist": config_key(config(combo)) in finalist_keys,
                }
            )
        rows.sort(key=lambda r: (-r["scores"][-1]["cases"], -r["scores"][-1]["mean"]))
        return rows

    @staticmethod
    def _suggest(dims, evaluated, results, ids):
        """The combination of each dimension's best value by marginal mean (a univariate model)."""
        if len(evaluated) < 2:
            return None
        pick = []
        for d in range(len(dims)):
            best = []
            for axis in (0, 1):
                marg: dict[int, list[float]] = {}
                for c in evaluated:
                    marg.setdefault(c[d][axis], []).append(_mean(results[c], ids))
                best.append(max(marg, key=lambda v: (sum(marg[v]) / len(marg[v]), -v)))
            pick.append((best[0], best[1]))
        return tuple(pick)

    def summary(self) -> dict:
        return {"searches": self.runs}


def _ingredients(dims, trail) -> list[dict]:
    """Mean first-rung score (every combination ran on those same cases) of the combinations with
    neither new instructions nor demos, instructions only, demos only, and both: the search's own
    evidence on whether demos or instructions did the work. Suggestive only: the combinations differ
    in more than this, and the first rung is small."""
    groups: dict[str, list[float]] = {}
    first = min((m[0][0] for m in trail.values()), default=0)
    for combo, marks in trail.items():
        if marks[0][0] != first:  # first scored on a later rung (a suggested combination): other cases
            continue
        new_text = any(i for i, _j in combo)
        demos = any(sets[j] for (_p, _v, sets), (_i, j) in zip(dims, combo, strict=True))
        kind = {(False, False): "neither", (True, False): "instructions only",
                (False, True): "demos only", (True, True): "both"}[(new_text, demos)]  # fmt: skip
        groups.setdefault(kind, []).append(marks[0][1])
    return [
        {
            "kind": k,
            "combinations": len(groups[k]),
            "cases": first,
            "mean": round(sum(groups[k]) / len(groups[k]), 4),
        }
        for k in ("neither", "instructions only", "demos only", "both")
        if k in groups
    ]


def _mean(scores: dict[str, float], ids) -> float:
    vals = [scores[i] for i in ids if i in scores]
    return sum(vals) / len(vals) if vals else 0.0
