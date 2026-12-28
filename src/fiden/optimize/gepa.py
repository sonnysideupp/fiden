"""GEPA: reflective prompt evolution with a Pareto candidate pool (Agrawal et al., 2025, "GEPA:
Reflective Prompt Evolution Can Outperform Reinforcement Learning"; design after gepa-ai/gepa).

The proposer keeps a pool of candidate configs, each with its score on every instance of a Pareto
set. Each iteration:

1. **Select a parent** from the Pareto front: for every instance, the candidates with the best score
   on it; candidates dominated by others on all their instances are pruned, and the rest are sampled
   in proportion to how many instances they are best on. A candidate that is best on a few hard
   cases survives even when its average is lower, which keeps distinct strategies alive.
2. **Pick one text parameter** to change: round-robin per candidate, or (`components="targeted"`)
   the one whose component the failing spans point at.
3. **Reflect on a minibatch** of training cases: the parent's runs on them (inputs, output, spans), the
   scorer's feedback (`outcome.detail`, an LLM judge's rationale, its failure label) and the intended
   behavior go to an LLM, which writes a new text for that parameter (with `rules=True`, numbered
   rules from the minibatch's failure types instead; see `fiden.optimize.rules`).
4. **Accept on the minibatch**: the child runs on the same minibatch and joins the pool only if its
   total score there beats the parent's. Accepted children are scored on the whole Pareto set.
5. **Merge** (system-aware crossover): after an accepted mutation, a merge is scheduled. Two Pareto
   candidates that descend from a common ancestor and changed *different* parameters are combined
   parameter by parameter (each side's changes kept; where both changed one, the better parent's
   value). The merge is scored on a few instances where the parents differ and joins the pool if it
   scores at least as well there as the better parent.

How it fits fiden. The Pareto set and the minibatches are the **training** split, through
`state.train` (a `TrainAccess`), which refuses any other case; GEPA never sees a validation or test
outcome. Every rollout counts against `max_runs`; the runs needed to validate the finalists and to
gate are kept back. When the search stops, the best pool members by training mean go to the engine
as candidates: their training result is reused (no race) and they go through fiden's validation
selection and the held-out gate unchanged. The paper selects its final candidate by the Pareto-set
average; here that choice is made on validation by the engine.

Deviations from the paper, deliberately:
- The Pareto set is the training split itself (gepa-ai/gepa's default when no valset is given),
  because validation is reserved for the engine's selection. `pareto_size` subsamples it.
- The parent's minibatch scores are read from its Pareto-set runs instead of re-running it (same
  config, same cases: with the result cache that is what a re-run would return). A mutation costs
  only the child's minibatch runs.
- Minibatches whose parent already scores perfectly are skipped without a model call (gepa-ai's
  `skip_perfect_score`).
- Only free-text parameters are mutated; discrete knobs are the sweep's job (merge still combines any
  parameter two lineages changed)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from fiden.behavior import section
from fiden.cluster import cluster_failures
from fiden.errors import Unavailable
from fiden.evals.runner import RunResult
from fiden.llm import ChatModel
from fiden.optimize.proposers import Candidate
from fiden.optimize.rules import induce_rules
from fiden.optimize.space import Param, config_key
from fiden.optimize.text import feedback, fenced, implicated, text_params, vet_text

REFLECT_PROMPT = """I gave an assistant the following instruction (the `{param}` parameter of an AI agent{about}):
```
{text}
```

Below are runs of the agent on some of its training inputs: the input, the agent's steps and output, \
and feedback on how the output could be better.

{records}

{behavior}{others}Your task is to write a new instruction for the assistant.
Read the inputs carefully, identify their format and infer a detailed description of the task.
Read every output and its feedback. Identify the niche, domain-specific facts about the task and put \
them in the instruction: they may not be available to the assistant later. If the assistant used a \
general strategy that worked, include it too.
Fix general causes: never mention a specific input, entity or expected answer from these runs (it \
would not generalize, and is rejected on held-out cases).
The new instruction must be at most {max_chars} characters long (the current one is {length}): a longer \
one is rejected. Prefer replacing what does not work over adding to it.

Reply with one line `Rationale: <what you changed and why>`, then the new instruction within ``` blocks."""

SHORTEN_PROMPT = """This instruction (the `{param}` parameter of an AI agent) is {length} characters long, \
but the parameter takes at most {max_chars}. Rewrite it in at most {target} characters. Keep every rule, \
fact and constraint it states; cut repetition, filler and wording, not substance.
```
{text}
```

Reply with the shortened instruction within ``` blocks."""


@dataclass
class Member:
    """One candidate in the pool, with its runs on the Pareto set."""

    idx: int
    config: dict
    result: RunResult
    parents: tuple[int, ...] = ()
    op: str = "seed"  # seed | mutate | merge
    component: str | None = None
    rationale: str = ""
    rollouts_at: int = 0  # the proposer's rollouts spent when it was found
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return config_key(self.config)

    def mean(self, ids) -> float:
        vals = [self.scores[i] for i in ids if i in self.scores]
        return sum(vals) / len(vals) if vals else 0.0


# -- Pareto selection (pure functions, tested directly) ----------------------------------------------
def pareto_fronts(scores: list[dict[str, float]], ids) -> dict[str, set[int]]:
    """For each instance, the candidates with the best score on it."""
    fronts: dict[str, set[int]] = {}
    for i in ids:
        vals = [(k, s[i]) for k, s in enumerate(scores) if i in s]
        if vals:
            top = max(v for _, v in vals)
            fronts[i] = {k for k, v in vals if v == top}
    return fronts


def remove_dominated(fronts: dict[str, set[int]], means: list[float]) -> set[int]:
    """The candidates left after pruning dominated ones: a candidate is dominated when every front it is
    on also holds another surviving candidate. Weakest first, one at a time (as gepa-ai/gepa does), so
    of two candidates tied everywhere the one with the higher mean (then the later one) survives."""
    programs = sorted({k for f in fronts.values() for k in f}, key=lambda k: (means[k], k))
    dominated: set[int] = set()
    changed = True
    while changed:
        changed = False
        for y in programs:
            if y in dominated:
                continue
            others = set(programs) - dominated - {y}
            if all(f & others for f in fronts.values() if y in f):
                dominated.add(y)
                changed = True
                break
    return set(programs) - dominated


def front_weights(scores: list[dict[str, float]], ids) -> dict[int, int]:
    """Surviving Pareto candidates -> how many instances each is best on."""
    fronts = pareto_fronts(scores, ids)
    means = [(sum(s.get(i, 0.0) for i in ids) / max(len(ids), 1)) for s in scores]
    keep = remove_dominated(fronts, means)
    return {k: sum(k in f for f in fronts.values()) for k in sorted(keep)}


def select_parent(scores: list[dict[str, float]], ids, rng: random.Random) -> int:
    weights = front_weights(scores, ids)
    if not weights:
        return 0
    ks = list(weights)
    return rng.choices(ks, weights=[weights[k] for k in ks])[0]


# -- merge --------------------------------------------------------------------------------------------
def ancestors(parents: list[tuple[int, ...]], i: int) -> set[int]:
    out: set[int] = set()
    todo = list(parents[i])
    while todo:
        k = todo.pop()
        if k not in out:
            out.add(k)
            todo.extend(parents[k])
    return out


def nearest_common_ancestor(parents: list[tuple[int, ...]], i: int, j: int) -> int | None:
    """The closest candidate both i and j descend from: a common ancestor that is not itself an ancestor
    of another common ancestor (the latest one, if merges leave several). The merge base, as in git: a
    farther one would count edits both lineages inherited as changes one side made."""
    common = ancestors(parents, i) & ancestors(parents, j)
    lowest = [a for a in common if not any(a in ancestors(parents, b) for b in common if b != a)]
    return max(lowest) if lowest else None


def merge_configs(
    anc: dict, a: dict, b: dict, names: list[str], a_better: bool | None, rng: random.Random
) -> dict:
    """Parameter by parameter: the side that changed it from the common ancestor wins; when both did,
    the better parent's value (a coin flip on a tie)."""
    out = dict(a)
    for n in names:
        va, vb, v0 = a.get(n), b.get(n), anc.get(n)
        if va == vb:
            continue
        if va == v0:
            out[n] = vb
        elif vb == v0:
            out[n] = va
        else:
            pick_a = a_better if a_better is not None else rng.random() < 0.5
            out[n] = va if pick_a else vb
    return out


def merge_pairs(
    configs: list[dict],
    parents: list[tuple[int, ...]],
    means: list[float],
    front: set[int],
    names: list[str],
) -> list[tuple[int, int, int]]:
    """(i, j, nearest common ancestor) for Pareto candidates i < j from different lineages (neither
    descends from the other) whose nearest common ancestor scores no better than either and where one
    changed a parameter (since that ancestor) the other left as it was."""
    out = []
    members = sorted(front)
    for x, i in enumerate(members):
        ai = ancestors(parents, i)
        for j in members[x + 1 :]:
            if i in ancestors(parents, j) or j in ai:
                continue
            a = nearest_common_ancestor(parents, i, j)
            if a is None or means[a] > min(means[i], means[j]):
                continue
            ci, cj, c0 = configs[i], configs[j], configs[a]
            if any(
                (c0.get(n) == ci.get(n) != cj.get(n)) or (c0.get(n) == cj.get(n) != ci.get(n)) for n in names
            ):
                out.append((i, j, a))
    return out


def merge_subsample(si: dict[str, float], sj: dict[str, float], k: int, rng: random.Random) -> list[str]:
    """Up to k instances both parents were scored on: where i is better, where j is, and ties (up to
    two of each, in that order), then the rest."""
    shared = sorted(set(si) & set(sj))
    buckets = [
        [x for x in shared if si[x] > sj[x]],
        [x for x in shared if sj[x] > si[x]],
        [x for x in shared if si[x] == sj[x]],
    ]
    picked: list[str] = []
    for b in buckets:
        picked += rng.sample(b, min(2, len(b), k - len(picked)))
    rest = [x for x in shared if x not in picked]
    picked += rng.sample(rest, min(len(rest), k - len(picked)))
    return picked


class EpochSampler:
    """Minibatches drawn without replacement from a reshuffled list each epoch."""

    def __init__(self, ids: list[str], size: int, rng: random.Random):
        self.ids, self.size, self.rng = list(ids), max(1, size), rng
        self._order: list[str] = []

    def next(self) -> list[str]:
        if len(self._order) < self.size:
            fresh = list(self.ids)
            self.rng.shuffle(fresh)
            self._order += [x for x in fresh if x not in self._order]
        batch, self._order = self._order[: self.size], self._order[self.size :]
        return batch

    @property
    def per_epoch(self) -> int:
        return max(1, -(-len(self.ids) // self.size))


class GEPAProposer:
    name = "gepa"
    searches = True  # it spends rollouts itself, through state.train

    def __init__(
        self,
        llm: ChatModel,
        minibatch: int = 3,
        max_iterations: int | None = None,
        max_rollouts: int | None = None,
        merge: bool = True,
        max_merges: int = 5,
        merge_subsample: int = 5,
        components: str = "round_robin",
        rules: bool = False,
        finalists: int = 3,
        pareto_size: int | None = None,
        params: list[str] | None = None,
        skip_perfect: bool = True,
        seed: int = 0,
        default_iterations: int = 30,
    ):
        if components not in ("round_robin", "targeted"):
            raise ValueError(f"components must be 'round_robin' or 'targeted', not {components!r}")
        self.llm = llm
        self.minibatch = minibatch
        self.max_iterations = max_iterations
        self.max_rollouts = max_rollouts
        self.merge = merge
        self.max_merges = max_merges
        self.merge_k = merge_subsample
        self.components = components
        self.rules = rules
        self.finalists = finalists
        self.pareto_size = pareto_size
        self.params = params
        self.skip_perfect = skip_perfect
        self.default_iterations = default_iterations
        self.rng = random.Random(seed)
        self.pool: list[Member] = []
        self._next_param: dict[int, int] = {}
        self._pareto: list[str] = []
        self._sampler: EpochSampler | None = None
        self._tried_merges: set[tuple[int, int, int]] = set()
        self._tried: set[str] = set()  # child configs already measured on a minibatch
        self._llm_spent = False
        self.stats = {
            "iterations": 0,
            "proposed": 0,
            "accepted": 0,
            "rejected": 0,
            "skipped_perfect": 0,
            "reflection_failed": 0,
            "shortened": 0,  # over-long rewrites shortened by a second call, then used
            "too_long": 0,  # over-long rewrites that stayed too long, dropped
            "vetoed": 0,  # rewrites that were a placeholder or an unintended drastic cut (vet_text)
            "merges_tried": 0,
            "merges_accepted": 0,
            "rollouts": 0,
        }
        self.merges_due = 0

    # -- pool --------------------------------------------------------------------------------------
    def _add(self, tr, config: dict, **kw) -> Member:
        before = tr.used
        result = tr.run(config, self._pareto)
        self.stats["rollouts"] += tr.used - before
        m = Member(len(self.pool), config, result, rollouts_at=self.stats["rollouts"], **kw)
        m.scores = {k: v for k, v in result.scores().items() if k in set(self._pareto)}
        self.pool.append(m)
        parent_next = self._next_param.get(kw["parents"][0], 0) if kw.get("parents") else 0
        self._next_param[m.idx] = parent_next
        return m

    def _keys(self) -> set[str]:
        return {m.key for m in self.pool}

    def _means(self) -> list[float]:
        return [m.mean(self._pareto) for m in self.pool]

    def _seed(self, state) -> bool:
        tr = state.train
        if not self._pareto:
            ids = [c.id for c in tr.cases]
            if self.pareto_size and self.pareto_size < len(ids):
                ids = sorted(self.rng.sample(ids, self.pareto_size))
            self._pareto = ids
            self._sampler = EpochSampler([c.id for c in tr.cases], self.minibatch, self.rng)
        if state.best.key in self._keys():
            return True
        missing = len(self._pareto) - len(
            {t.case_id for t in state.best.result.traces} & set(self._pareto)
        )  # fmt: skip
        if not tr.affordable(tr.runs(missing)):
            return False
        self._add(tr, dict(state.best.config), op="seed", rationale="the current best")
        return True

    # -- budget ------------------------------------------------------------------------------------
    def _limits(self, state) -> tuple[int | None, int | None]:
        iters = self.max_iterations
        if iters is None and self.max_rollouts is None and state.train.remaining() is None:
            iters = self.default_iterations
            state.log(f"gepa: no run budget set: stopping after {iters} iterations (max_iterations=)")
        return iters, self.max_rollouts

    def _can(self, state, runs: int) -> bool:
        tr = state.train
        if self.max_rollouts is not None and self.stats["rollouts"] + runs > self.max_rollouts:
            return False
        return tr.affordable(runs, keep=self._keep(state))

    def _keep(self, state) -> int:
        """Runs kept back for validating finalists: one per pool member that beats the current best so
        far, plus one for whatever is found next, up to `finalists`."""
        best = next((m.mean(self._pareto) for m in self.pool if m.key == state.best.key), 0.0)
        better = sum(m.mean(self._pareto) > best for m in self.pool)
        return min(self.finalists, better + 1) * state.train.val_runs

    # -- the search --------------------------------------------------------------------------------
    def propose(self, state) -> list[Candidate]:
        tr = state.train
        if tr is None:
            state.log("gepa: needs training access (state.train); run it through the Optimizer")
            return []
        params = text_params(state.space, self.params)
        if not params:
            state.log("gepa: no free-text parameter to evolve")
            return []
        if not self._seed(state):
            state.log("gepa: budget too small to score the current best on the training cases")
            return []
        iters, _ = self._limits(state)
        stall = 0  # iterations in a row that ran nothing new (perfect minibatches, repeated edits)
        patience = 2 * self._sampler.per_epoch + 2
        while not self._llm_spent:
            if iters is not None and self.stats["iterations"] >= iters:
                break
            if stall >= patience:
                state.log(f"gepa: {stall} iterations in a row found nothing new to run; stopping")
                break
            self.stats["iterations"] += 1
            spent = self.stats["rollouts"]
            if self.merge and self.merges_due > 0:
                self.merges_due -= 1
                if self._merge_step(state, params):
                    stall = 0
                    continue
            outcome = self._mutate_step(state, params)
            if outcome == "budget":
                state.log(f"gepa: run budget reached after {self.stats['rollouts']} rollouts")
                break
            stall = 0 if self.stats["rollouts"] > spent else stall + 1
        return self._finalists(state)

    def _component(self, parent: Member, params: list[Param], failures) -> Param:
        if self.components == "targeted":
            hit = implicated(params, failures)
            if hit is not None:
                return hit
        i = self._next_param.get(parent.idx, 0)
        self._next_param[parent.idx] = i + 1
        return params[i % len(params)]

    def _mutate_step(self, state, params: list[Param]) -> str:
        tr = state.train
        k = select_parent([m.scores for m in self.pool], self._pareto, self.rng)
        parent = self.pool[k]
        batch = self._sampler.next()
        before = tr.used
        pres = tr.run(parent.config, batch)  # normally already run: the Pareto set is train
        self.stats["rollouts"] += tr.used - before
        pscores = pres.scores()
        if self.skip_perfect and pscores and all(v >= 1.0 for v in pscores.values()):
            self.stats["skipped_perfect"] += 1
            return "perfect"
        if not self._can(state, tr.runs(len(batch))):
            return "budget"
        param = self._component(parent, params, pres.failures())
        proposal = self._reflect(state, parent, param, pres)
        if proposal is None:
            return "no proposal"
        text, rationale = proposal
        cfg = {**parent.config, param.name: text}
        try:
            state.space.validate(cfg, state.base_config)
        except ValueError as exc:
            state.log(f"gepa: rejected an edit of {param.name} ({exc})")
            return "invalid"
        if (why := vet_text(str(parent.config.get(param.name) or ""), text, rationale)) is not None:
            self.stats["vetoed"] += 1
            state.log(f"gepa: rejected an edit of {param.name}: {why}")
            return "invalid"
        if cfg == parent.config or config_key(cfg) in self._keys() | self._tried:
            return "duplicate"
        self._tried.add(config_key(cfg))
        self.stats["proposed"] += 1
        before = tr.used
        cres = tr.run(cfg, batch)
        self.stats["rollouts"] += tr.used - before
        cscores = cres.scores()
        shared = [i for i in batch if i in pscores and i in cscores]
        old, new = sum(pscores[i] for i in shared), sum(cscores[i] for i in shared)
        head = f"gepa: #{parent.idx} -> edit {param.name} on {len(shared)} cases: {old:.2f} -> {new:.2f}"
        if not shared or new <= old:
            self.stats["rejected"] += 1
            state.log(head + ", rejected")
            return "rejected"
        rest = len(set(self._pareto) - set(batch))
        if not self._can(state, tr.runs(rest)):
            state.log(head + ", accepted on the minibatch but no budget to score it on train")
            return "budget"
        m = self._add(tr, cfg, parents=(parent.idx,), op="mutate", component=param.name, rationale=rationale)
        self.stats["accepted"] += 1
        state.log(head + f", accepted as #{m.idx} (train {m.mean(self._pareto):.1%})")
        if self.merge and self.stats["merges_tried"] + self.merges_due < self.max_merges:
            self.merges_due += 1
        return "accepted"

    def _reflect(self, state, parent: Member, param: Param, run: RunResult) -> tuple[str, str] | None:
        current = parent.config.get(param.name) or ""
        try:
            if self.rules:
                clusters = cluster_failures(run.traces)
                passing = [t.summary(600) for t in run.scored if t.passed][:2]
                out = induce_rules(
                    self.llm, clusters, param.name, current, param.describe, state.behavior, passing=passing
                )
                if out is None:
                    self.stats["reflection_failed"] += 1
                return out
            records = "\n\n".join(
                f"### Run {n}\n{t.summary(1500)}\nfeedback: {feedback(t)}"
                for n, t in enumerate(run.traces, 1)
            )
            others = [
                f"- {k}: {str(v)[:300]!r}"
                for k, v in parent.config.items()
                if k in state.space.names and k != param.name
            ]
            about = f", for its {param.component}" if param.component else ""
            if param.describe:
                about += f": {param.describe}"
            prompt = REFLECT_PROMPT.format(
                param=param.name,
                about=about,
                text=current,
                max_chars=param.max_chars,
                length=len(current),
                records=records,
                behavior=section(state.behavior),
                others=("The agent's other settings (not yours to change):\n" + "\n".join(others) + "\n\n")
                if others
                else "",
            )
            reply = self.llm.complete([{"role": "user", "content": prompt}])
        except Unavailable as exc:
            if str(exc).startswith("budget:"):
                state.log(f"gepa: model budget spent ({exc}); stopping the search")
                self._llm_spent = True
                return None
            self.stats["reflection_failed"] += 1
            state.log(f"gepa: reflection failed ({exc})")
            return None
        except (ValueError, RuntimeError) as exc:
            self.stats["reflection_failed"] += 1
            state.log(f"gepa: reflection failed ({exc})")
            return None
        text = fenced(reply)
        if not text:
            self.stats["reflection_failed"] += 1
            state.log("gepa: reflection reply had no ``` block; skipped")
            return None
        rationale = ""
        for line in reply.splitlines():
            if line.lower().startswith("rationale:"):
                rationale = line.split(":", 1)[1].strip()
                break
        if len(text) > param.max_chars:
            text = self._shorten(state, param, text)
            if text is None:
                return None
        return text, rationale[:300]

    def _shorten(self, state, param: Param, text: str) -> str | None:
        """One call asking for an over-long rewrite in fewer characters (cheaper than another reflection,
        which would need the runs again), or None if it is still too long."""
        long = len(text)
        prompt = SHORTEN_PROMPT.format(
            param=param.name,
            length=long,
            max_chars=param.max_chars,
            target=int(param.max_chars * 0.9),
            text=text,
        )
        try:
            short = fenced(self.llm.complete([{"role": "user", "content": prompt}]))
        except Unavailable as exc:
            if str(exc).startswith("budget:"):
                state.log(f"gepa: model budget spent ({exc}); stopping the search")
                self._llm_spent = True
            short = None
        except (ValueError, RuntimeError):
            short = None
        if short and len(short) <= param.max_chars:
            self.stats["shortened"] += 1
            state.log(
                f"gepa: {param.name} rewrite was {long} chars (limit {param.max_chars}); shortened to {len(short)}"
            )
            return short
        self.stats["too_long"] += 1
        got = f"still {len(short)}" if short else "no usable reply"
        state.log(
            f"gepa: {param.name} rewrite was {long} chars (limit {param.max_chars}), shortening gave {got}; dropped"
        )
        return None

    def _merge_step(self, state, params: list[Param]) -> bool:
        tr = state.train
        means = self._means()
        front = set(front_weights([m.scores for m in self.pool], self._pareto))
        names = state.space.names
        pairs = [
            x
            for x in merge_pairs(
                [m.config for m in self.pool], [m.parents for m in self.pool], means, front, names
            )
            if x not in self._tried_merges
        ]
        self.rng.shuffle(pairs)
        for i, j, a in pairs:
            self._tried_merges.add((i, j, a))
            mi, mj = self.pool[i], self.pool[j]
            better = None if means[i] == means[j] else means[i] > means[j]
            cfg = merge_configs(self.pool[a].config, mi.config, mj.config, names, better, self.rng)
            if config_key(cfg) in self._keys():
                continue
            try:
                state.space.validate(cfg, state.base_config)
            except ValueError:
                continue
            sub = merge_subsample(mi.scores, mj.scores, self.merge_k, self.rng)
            if not sub or not self._can(state, tr.runs(len(sub))):
                return False
            self.stats["merges_tried"] += 1
            before = tr.used
            res = tr.run(cfg, sub)
            self.stats["rollouts"] += tr.used - before
            s = res.scores()
            new = sum(s.get(x, 0.0) for x in sub)
            best_parent = max(sum(mi.scores[x] for x in sub), sum(mj.scores[x] for x in sub))
            head = f"gepa: merge #{i} + #{j} (common ancestor #{a}) on {len(sub)} cases: {new:.2f} vs {best_parent:.2f}"
            if new < best_parent:
                state.log(head + ", rejected")
                return True
            if not self._can(state, tr.runs(len(set(self._pareto) - set(sub)))):
                state.log(head + ", accepted but no budget to score it on train")
                return False
            changed = [n for n in names if cfg.get(n) != self.pool[a].config.get(n)]
            m = self._add(
                tr,
                cfg,
                parents=(i, j),
                op="merge",
                rationale=f"merge of #{i} and #{j} ({', '.join(changed)})",
            )
            self.stats["merges_accepted"] += 1
            state.log(head + f", accepted as #{m.idx} (train {m.mean(self._pareto):.1%})")
            return True
        return False

    # -- the hand-off ------------------------------------------------------------------------------
    @staticmethod
    def _step(m: Member, why: bool = True) -> str:
        """One pool member's own step: "#3 edit qa_goal: <rationale>", "#4 merge of #2 and #3 (...)"."""
        if m.op == "merge":
            return f"#{m.idx} {m.rationale or 'merge'}"
        head = f"#{m.idx} edit {m.component}"
        return head + (f": {m.rationale}" if why and m.rationale else "")

    def _lineage(self, m: Member) -> list[str]:
        """Every step from the seed to `m`, through both parents of a merge, oldest first."""
        idx = ancestors([x.parents for x in self.pool], m.idx) | {m.idx}
        return [self._step(self.pool[k]) for k in sorted(idx) if self.pool[k].op != "seed"]

    def _describe(self, m: Member) -> str:
        """`m`'s own step first (so a log line or report row says which candidate this is), then what it
        was built on, briefly."""
        before = sorted(
            k for k in ancestors([x.parents for x in self.pool], m.idx) if self.pool[k].op != "seed"
        )
        own = self._step(m)
        if not before:
            return own[:600]
        built = "; built on " + ", ".join(self._step(self.pool[k], why=False) for k in before)
        return own[: max(120, 600 - len(built))] + built

    def _root(self, state, m: Member) -> str | None:
        """The nearest ancestor the engine has already evaluated (its lineage in the report)."""
        for k in sorted(ancestors([x.parents for x in self.pool], m.idx), reverse=True):
            if state.seen(self.pool[k].key):
                return self.pool[k].key
        return state.best.key

    def _finalists(self, state) -> list[Candidate]:
        best_mean = next((m.mean(self._pareto) for m in self.pool if m.key == state.best.key), None)
        ranked = sorted(self.pool, key=lambda m: -m.mean(self._pareto))
        weights = front_weights([m.scores for m in self.pool], self._pareto)
        out = []
        for m in ranked:
            if len(out) >= self.finalists:
                break
            if m.op == "seed" or state.seen(m.key):
                continue
            if best_mean is not None and m.mean(self._pareto) <= best_mean:
                continue
            steps = self._lineage(m)
            out.append(
                Candidate(
                    dict(m.config),
                    self.name,
                    self._describe(m),
                    self._root(state, m),
                    {
                        "op": m.op,
                        "component": m.component,
                        "pool_index": m.idx,
                        "parents": list(m.parents),
                        "lineage": steps,
                        "pareto_wins": weights.get(m.idx, 0),
                        "found_after_rollouts": m.rollouts_at,
                    },
                )
            )
        state.log(
            f"gepa: pool of {len(self.pool)} after {self.stats['iterations']} iterations and "
            f"{self.stats['rollouts']} rollouts; {len(out)} finalists for validation"
        )
        return out

    def summary(self) -> dict:
        means = self._means()
        weights = front_weights([m.scores for m in self.pool], self._pareto) if self.pool else {}
        return {
            **self.stats,
            "pareto_set": len(self._pareto),
            "minibatch": self.minibatch,
            "pool": [
                {
                    "index": m.idx,
                    "op": m.op,
                    "parents": list(m.parents),
                    "component": m.component,
                    "train_mean": round(means[m.idx], 4),
                    "pareto_wins": weights.get(m.idx, 0),
                    "found_after_rollouts": m.rollouts_at,
                    "key": m.key,
                }
                for m in self.pool
            ],
        }
