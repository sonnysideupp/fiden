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
from dataclasses import dataclass

from fiden.behavior import section
from fiden.errors import Unavailable
from fiden.llm import ChatModel, extract_json
from fiden.optimize.proposers import Candidate
from fiden.optimize.space import Param, SearchSpace, config_key
from fiden.optimize.text import EXAMPLES, feedback, strip_block, text_params, with_block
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
from the sample. Reply with JSON only: ["<instruction 1>", "<instruction 2>", ...]"""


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


def _excerpt(t: Trace, param: Param | None, n: int) -> str:
    comp = (param.component or "").lower() if param else ""
    spans = [s for s in t.spans if comp and (comp in s.name.lower() or s.name.lower() in comp)]
    spans = spans or [s for s in t.spans if s.kind in ("llm", "tool")]
    parts = [f"{s.kind}:{s.name} -> {_short(s.output, 200)}" for s in spans if not s.error]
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
        shape = " -> ".join(dict.fromkeys(f"{s.kind}:{s.name}" for s in (traces[0].spans if traces else [])))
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
            n=self.n_instructions,
            tips="\n".join(f"{i}. {t}" for i, t in enumerate(tips, 1)),
        )
        try:
            spec = extract_json(self.llm.complete([{"role": "user", "content": prompt}]))
        except (Unavailable, ValueError, RuntimeError) as exc:
            state.log(f"fewshot: no instruction variants for {param.name} ({exc})")
            return variants
        for v in spec if isinstance(spec, list) else []:
            text = v.get("instruction") if isinstance(v, dict) else v
            ok = isinstance(text, str) and text.strip() and len(text) <= param.max_chars
            if ok and text.strip() not in variants:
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
        for p in params:
            demos = bootstrap_demos(state.best.result.traces, demo_ids & tr.ids, p, self.excerpt)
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
        keep = self.finalists * tr.val_runs
        alive = list(dict.fromkeys(trials))
        results: dict[tuple, dict[str, float]] = {}
        size = min(self.minibatch, len(order))
        stopped = False
        rungs = []
        while alive and order:
            ids = order[:size]
            evaluated = []
            for combo in alive:
                cfg = config(combo)
                try:
                    state.space.validate(cfg, state.base_config)
                except ValueError:
                    continue
                if not tr.affordable(tr.runs(len(ids)), keep):
                    stopped = True
                    break
                results[combo] = tr.run(cfg, ids).scores()
                evaluated.append(combo)
            if stopped and not evaluated:
                break
            suggested = self._suggest(dims, evaluated, results, ids)
            if suggested is not None and suggested not in evaluated and not stopped:
                cfg = config(suggested)
                try:
                    state.space.validate(cfg, state.base_config)
                    if tr.affordable(tr.runs(len(ids)), keep):
                        results[suggested] = tr.run(cfg, ids).scores()
                        evaluated.append(suggested)
                except ValueError:
                    pass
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
        identity = config_key(state.best.config)
        # the current best on the same cases (its training runs are known): a finalist must beat it
        floor = _mean(tr.run(state.best.config, ids).scores(), ids) if alive and tr.affordable(
            tr.runs(len(ids)), keep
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
            if tr.affordable(tr.runs(missing), keep):
                tr.full(cfg)  # the engine reuses this instead of racing it again
            parts = []
            meta = {}
            for (p, _variants, sets), (i, j) in zip(dims, combo, strict=True):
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
        self.runs.append({"best": state.best.key, "combinations": n_grid, "tried": len(results),
                          "rungs": rungs, "finalists": [c.meta for c in out]})  # fmt: skip
        state.log(f"fewshot: {len(results)} of {n_grid} combinations tried; {len(out)} finalists")
        return out

    def _sample(self, dims) -> tuple[int, list[tuple]]:
        """(size of the grid, up to max_trials distinct combinations drawn from it). A combination is a
        tuple of (instruction variant, demo set) per parameter; the first is always the current
        instructions with no demos changed, the reference every other is measured against."""
        per = [[(i, j) for i in range(len(v)) for j in range(len(s))] for _, v, s in dims]
        total = math.prod(len(x) for x in per)
        if total <= 4 * self.max_trials:
            grid = list(itertools.product(*per))
            self.rng.shuffle(grid)
            return total, grid[: self.max_trials]
        picked: dict[tuple, None] = {}
        while len(picked) < self.max_trials:
            picked[tuple(self.rng.choice(x) for x in per)] = None
        return total, list(picked)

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


def _mean(scores: dict[str, float], ids) -> float:
    vals = [scores[i] for i in ids if i in scores]
    return sum(vals) / len(vals) if vals else 0.0
