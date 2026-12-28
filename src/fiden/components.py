"""Testing one component of a multi-agent system on its own.

A component is anything a run records as a named span: an `@fd.agent` sub-agent, an `@fd.llm` call,
any `@fd.component`. Testing one means running the whole system again from recorded runs with
everything *before* that component held fixed: the upstream components are replayed from the
recording (by name and exact inputs), so the component gets exactly the inputs it got then and the
upstream costs nothing, while the component and everything after it run live
(`Cassette.upstream`). The project's own `build` runs these cases; no separate entry point to the
component is needed.

- `component_suite(project, "qa", traces, scorer)`: one case per recorded call to `qa`
  (`cases_from_spans`), each with its cassette, in the split of the case its run came from.
- `component_judge(llm, "qa", criteria)`: an LLM judge that grades one call of the component (its
  input and its output) against the component's own role, not the whole task. `draft_rubric` writes
  the criteria from the component's prompt texts (its parameters in the search space) and
  BEHAVIOR.md; they are kept in a file a person can read and edit, and the judge can be checked
  against labels like any other (`fiden judge ... --component qa`).
- `component_project(project, "qa", traces, scorer)`: a project to optimize that one component:
  search and validation on its own cases (cheap: upstream replayed), the gate on its test cases plus
  the end-to-end test set as a guard, which must stay non-inferior. Only the component's parameters
  may change.
- `seed_base`: the recorded runs themselves are the base config's runs of these cases (same inputs,
  same config), so the base side costs no agent run."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from fiden.behavior import section
from fiden.evals.cases import Case, cases_from_spans
from fiden.evals.gate import project_fingerprint
from fiden.evals.scoring import Score
from fiden.judge.scorer import LLMJudge, _text, fit
from fiden.optimize.space import Param, SearchSpace
from fiden.project import Project, Suite
from fiden.tracing.codec import plain
from fiden.tracing.recorder import Cassette, component_spans
from fiden.tracing.span import Span, Trace
from fiden.tracing.tree import mentions


def component_params(project: Project, component: str) -> list[Param]:
    """The search-space parameters that configure `component` (`Param(component=...)`)."""
    return [p for p in project.space.params if p.component == component]


def role_text(project: Project, component: str) -> str:
    """The component's prompt texts in the base config: its role, goal, instructions (every text value
    of its parameters but the model choice)."""
    parts = []
    for p in component_params(project, component):
        value = project.base_config.get(p.name)
        if not p.model and isinstance(value, str) and value.strip():
            what = f" ({p.describe})" if p.describe else ""
            parts.append(f"### {p.name}{what}\n{value.strip()}")
    return "\n\n".join(parts)


RUBRIC_PROMPT = """You write the criteria an LLM judge uses to grade ONE call of ONE component of an \
AI agent system: the component's input and the output it returned, against that component's own \
role, not the whole system's task.

The component is "{component}". These are its instructions, as the system gives them to it:

{role}

{behavior}Write 3 to 7 criteria, one per line, each starting with "- ". Each must be a pass/fail \
check a grader can make from the component's input and output alone: what the output must contain \
or do, what it must not do, and the form it must have. Grade the output, not the process. Do not add \
requirements its instructions and the intended behavior don't support. Reply with the criteria only."""


def draft_rubric(llm, project: Project, component: str) -> list[str]:
    """Criteria for judging `component`'s output, drafted by `llm` from its prompt texts (the
    base config's values of its parameters) and the project's BEHAVIOR.md."""
    role = role_text(project, component)
    if not role:
        raise ValueError(
            f"no text parameter configures {component!r}: give the rubric yourself (--rubric FILE)"
        )
    prompt = RUBRIC_PROMPT.format(component=component, role=role, behavior=section(project.behavior))
    lines = parse_rubric(llm.complete([{"role": "user", "content": prompt}]))
    if not lines:
        raise ValueError(f"the model drafted no criteria for {component!r}")
    return lines


def parse_rubric(text: str) -> list[str]:
    """Criteria from a rubric file or reply: one per "- " line (other lines are ignored)."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(("- ", "* ")) and line[2:].strip():
            out.append(line[2:].strip())
    return out


def rubric_file(project: Project, component: str) -> Path:
    return Path(project.workdir) / "components" / component / "rubric.md"


def load_rubric(path: str | Path, llm, project: Project, component: str) -> tuple[list[str], bool]:
    """The criteria in `path`, or drafted and written there when the file does not exist yet:
    (criteria, drafted now). The file is the rubric from then on, so it stays fixed while a search
    runs (it is part of the judge's version) and a person can review or edit it."""
    path = Path(path)
    if path.exists():
        lines = parse_rubric(path.read_text())
        if not lines:
            raise ValueError(f"{path}: no criteria (one per line, starting with '- ')")
        return lines, False
    if llm is None:
        raise ValueError(f"{path} does not exist and there is no model to draft it (--judge or --llm)")
    lines = draft_rubric(llm, project, component)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = (
        f"# Rubric for the component {component!r}\n\n"
        "Drafted by fiden from the component's prompt texts and BEHAVIOR.md. Review it: the component "
        "judge grades each of its outputs on these lines (one criterion per '- ' line). Editing it "
        "changes the judge's version, and so the gate's fingerprint.\n\n"
    )
    path.write_text(head + "".join(f"- {line}\n" for line in lines))
    return lines, True


# -- grading one call ---------------------------------------------------------------------------------
def _call(case: Case) -> int:
    return int((case.meta.get("component") or {}).get("call", 0))


def _subtree(trace: Trace, span: Span) -> list[Span]:
    ids, out = {span.span_id}, []
    for s in trace.spans[trace.spans.index(span) + 1 :]:
        if s.parent_id in ids:
            ids.add(s.span_id)
            out.append(s)
    return out


def _render(component: str):
    def render(case: Case, output: Any, trace: Trace | None) -> str:
        spans = component_spans(trace, component) if trace is not None else []
        k = _call(case)
        if len(spans) <= k:
            return f"The component {component!r} was not called."
        span = spans[k]
        tools = [s for s in _subtree(trace, span) if s.kind in ("tool", "retriever")]
        results = fit([f"ERROR {s.error}" if s.error else _text(s.output, 10**9) for s in tools], 16000)
        steps = "\n".join(
            f"- {s.name}({_text(s.inputs, 1500)})\n  -> {r}" for s, r in zip(tools, results, strict=True)
        )
        return (
            f"One call of the component {component!r} inside a larger agent system. Grade only what "
            "this component returned, against its own role, given its input.\n\n"
            f"Its input:\n{_text(span.inputs, 20000)}\n\n"
            + (f"Tool calls it made, in order:\n{steps}" if steps else "It made no tool calls.")
        )

    render.__qualname__ = f"component_judge.render[{component}]"
    return render


class ComponentJudge:
    """Grades the `call`-th call to one component in a run (the case says which: `meta["component"]
    ["call"]`), by its input and output, with an LLM judge. A run where the component was not
    called, or raised, fails without a model call."""

    def __init__(self, judge: LLMJudge, component: str):
        self.judge, self.component = judge, component
        self.scorer_version = hashlib.sha256(
            f"component:{component}:{judge.scorer_version}".encode()
        ).hexdigest()[:16]

    def bind_workdir(self, workdir) -> None:
        self.judge.bind_workdir(workdir)

    def span(self, case: Case, trace: Trace | None) -> Span | None:
        spans = component_spans(trace, self.component) if trace is not None else []
        k = _call(case)
        return spans[k] if len(spans) > k else None

    def __call__(self, case: Case, output: Any, trace: Trace | None = None) -> Score:
        span = self.span(case, trace)
        if span is None:
            return Score(
                0.0, False, f"{self.component} was not called", {"failure": f"{self.component} not called"}
            )
        if span.error:
            return Score(0.0, False, f"{self.component} raised: {span.error[:300]}",
                         {"failure": f"{self.component} raised"})  # fmt: skip
        # graded against the role, not the end-to-end answer key: no reference answer
        view = Case(
            case.id, case.inputs, None, case.tags, {k: v for k, v in case.meta.items() if k != "rubric"}
        )
        return self.judge(view, plain(span.output), trace)


def component_judge(llm, component: str, criteria: list[str], policy: str | None = None, cache: bool = True):
    """A scorer that grades one call of `component` against `criteria` (see `draft_rubric`), with the
    system's intended behavior as policy. Its version covers the model, the criteria and the policy."""
    if isinstance(llm, str):
        from fiden.llm import make_llm

        llm = make_llm(llm)
    head = (
        f"This is the output of one call of the component {component!r}, not of the whole system: "
        "judge it by these criteria for that component."
    )
    judge = LLMJudge(llm, None, [head, *criteria], policy, _render(component), cache)
    return ComponentJudge(judge, component)


def component_view(trace: Trace, component: str, call: int = 0) -> Trace | None:
    """`trace` seen as one call of `component`: that call's inputs and output in place of the run's,
    the run's outcome kept. For labeling and calibrating a component judge (`fiden judge ...
    --component NAME`): labels attach to what the component returned. None when it has no such call."""
    spans = component_spans(trace, component)
    if len(spans) <= call:
        return None
    span = spans[call]
    view = Trace.from_dict(trace.to_dict())
    view.inputs, view.output, view.error = span.inputs, span.output, span.error
    return view


# -- suites and projects -------------------------------------------------------------------------------
def component_suite(
    project: Project,
    component: str,
    traces: list[Trace],
    scorer,
    which: str = "all",
    calls: str = "each",
    name: str | None = None,
) -> Suite:
    """A suite of `component`'s recorded calls (`cases_from_spans`), each run by the project's own
    build with everything upstream of the call replayed (`Cassette.upstream`). Cases keep their
    source case's group and split."""
    cases = cases_from_spans(traces, component, which, project.splits(), calls)
    recorded = any(component_spans(t, component) for t in traces)
    if not cases and not recorded and any(mentions(t, component) for t in traces):
        raise ValueError(
            f"{component!r} ran in these traces, but only a framework's or an import's spans show it: fiden can "
            f"replay and test a component it recorded by name. Wrap it (@fd.agent(name={component!r}), "
            "fd.component, or fiden.integrations.langgraph.instrument for a graph's nodes) and record runs again"
        )
    by_id = {t.trace_id: t for t in traces}
    cassettes = {c.id: Cassette.upstream(by_id[c.meta["source_trace"]], component, _call(c)) for c in cases}
    return Suite(name or f"component:{component}", cases, scorer, None, cassettes, trials=1)


def base_runs(project: Project, traces: list[Trace]) -> tuple[list[Trace], int]:
    """(the traces made with the project's base config, how many others were left out). A component
    case's base side is its recorded run (`seed_base`), so the runs must be the base config's."""
    kept = [t for t in traces if plain(t.meta.get("config")) == project.base_config]
    return kept, len(traces) - len(kept)


def component_project(
    project: Project,
    component: str,
    traces: list[Trace],
    scorer,
    which: str = "all",
    calls: str = "each",
) -> Project:
    """`project` narrowed to optimizing one component, from recorded runs of its base config on
    every split:

    - cases: the component's calls in those runs, pinned to their source case's split and group
      (train calls come from train runs only, test calls from test runs);
    - each case runs the whole system with the upstream replayed, the component and what follows live;
    - scorer: `scorer` (usually a `component_judge`) on the component's own output;
    - search space: only the component's parameters;
    - guards: the project's test cases end to end, unreplayed, as "end-to-end", plus the project's
      own guards. Its runs count as one more look at that test set (the gate ledger records the
      candidate under the project's own test fingerprint too)."""
    params = component_params(project, component)
    if not params:
        raise ValueError(
            f"no parameter of the search space configures {component!r}: mark its params with "
            f"Param(..., component={component!r})"
        )
    suite = component_suite(project, component, traces, scorer, which, calls)
    if not suite.cases:
        raise ValueError(f"no recorded call to {component!r} in these traces")
    test = project.splits().test
    e2e = Suite(
        "end-to-end",
        list(test),
        project.scorer,
        trials=project.trials,
        ledger=project_fingerprint(project, test),
    )
    return Project(
        f"{project.name}:{component}",
        project.build,
        dict(project.base_config),
        suite.cases,
        scorer,
        SearchSpace(params),
        guards=[e2e, *project.guards],
        fractions=project.fractions,
        case_text=None,  # every case is pinned to its source case's split and group
        split_salt=project.split_salt,
        trials=1,  # each recorded run is its own case: more runs of a case are more cases
        workers=project.workers,
        cassettes=suite.cassettes,
        code_version=project.code(),
        workdir=project.workdir,
        behavior=project.behavior,
    )


def _progress(name: str):
    import sys

    def show(done: int, total: int) -> None:
        if done == total or done % 10 == 0:
            print(f"[fiden] scoring the recorded {name} runs: {done}/{total}", file=sys.stderr, flush=True)

    return show


def seed_base(opt, project: Project, traces: list[Trace]) -> int:
    """Store the recorded runs as the base config's runs of `project`'s component cases (in `opt`'s
    result cache), scored by the project's scorer: a case is its recorded call with the upstream
    held fixed, so the recorded run is exactly such a run of the base config. Only for a split whose
    every case comes from a base-config run; returns how many runs were seeded (no agent runs)."""
    from fiden.evals.rescore import rescore

    if opt.cache is None or (project.trials or 1) != 1:
        return 0
    by_id = {t.trace_id: t for t in traces}
    seeded = 0
    splits = project.splits()
    for name in ("train", "val", "test"):
        part = splits[name]
        if not part:
            continue
        if opt.cached(project.primary, project.base_config, part) is not None:
            continue
        sources = [by_id.get(c.meta.get("source_trace")) for c in part]
        if any(s is None or plain(s.meta.get("config")) != project.base_config for s in sources):
            continue
        copies = []
        for c, src in zip(part, sources, strict=True):
            t = Trace.from_dict(src.to_dict())
            t.case_id = c.id
            t.meta = {**t.meta, "trial": 0, "seeded_from": src.trace_id}
            copies.append(t)
        rescore(copies, part, project.scorer, workers=project.workers or 1, progress=_progress(name))
        opt.cache.store(opt.cache.keys(project, project.primary, project.base_config, part, 1), copies)
        seeded += len(copies)
    return seeded
