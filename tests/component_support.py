"""A two-agent support crew for component tests: a drafter answers, a reviewer passes the draft on
(or, on "picky" tickets, leaks its review notes into it). "hard" tickets defeat a small drafter;
"picky" ones a small reviewer with the default prompt. A correct reply is "answer: <last word>"."""

from __future__ import annotations

import fiden as fd
from fiden.evals import Case
from fiden.optimize import Param, SearchSpace

LIVE = {"drafter": 0, "reviewer": 0}  # calls that really ran (not replayed or swapped)
BASE = {"drafter_model": "small", "reviewer_model": "small", "reviewer_prompt": "review it"}


class Crew:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    @fd.agent(name="drafter")
    def draft(self, question: str) -> str:
        LIVE["drafter"] += 1
        if "hard" in question and self.cfg["drafter_model"] != "strong":
            return "answer: a guess"
        return f"answer: {question.split()[-1]}"

    @fd.agent(name="reviewer")
    def review(self, question: str, draft: str) -> str:
        LIVE["reviewer"] += 1
        weak = self.cfg["reviewer_model"] != "strong" and self.cfg["reviewer_prompt"] != "final only"
        if "picky" in question and weak:
            return f"NOTES: unverified. {draft}"
        return draft

    def run(self, question: str) -> str:
        return self.review(question, self.draft(question))


def build(cfg: dict):
    return Crew(cfg).run


def score(case: Case, output, trace=None) -> fd.Score:
    if output == case.expected:
        return fd.Score(1.0, True)
    return fd.Score(0.0, False, labels={"failure": "notes leaked" if "NOTES" in output else "wrong answer"})


def reviewer_score(case: Case, output, trace=None) -> fd.Score:
    """The reviewer's own output: a reply, not notes."""
    spans = [s for s in trace.spans if s.name == "reviewer" and not s.attrs.get("observed")]
    if not spans:
        return fd.Score(0.0, False, "reviewer not called")
    reply = fd.tracing.plain(spans[0].output)
    return fd.Score(
        float("NOTES" not in reply), "NOTES" not in reply, "notes leaked" if "NOTES" in reply else ""
    )


def ticket(i: int) -> str:
    kind = ["plain", "hard", "picky", "picky", "hard picky"][i % 5]
    return f"{kind} ticket {i} about w{i}"


def cases(n: int = 60) -> list[Case]:
    return [
        Case(f"t{i}", {"question": ticket(i)}, f"answer: w{i}", meta={"split": _split(i)}) for i in range(n)
    ]


def _split(i: int) -> str:
    return ["train", "train", "val", "test", "test"][(i // 5) % 5]


SPACE = SearchSpace(
    [
        Param("drafter_model", ["small", "strong"], model=True, component="drafter"),
        Param("reviewer_model", ["small", "strong"], model=True, component="reviewer"),
        Param("reviewer_prompt", ["review it", "final only"], component="reviewer", text=False),
    ]
)


def project(workdir, **kw) -> fd.Project:
    return fd.Project(
        "crew", build, dict(BASE), cases(), score, SPACE, code_version="test", workdir=str(workdir),
        case_text=None, **kw,
    )  # fmt: skip


def record(p: fd.Project, cfg: dict | None = None, which: list[Case] | None = None, trials: int = 1):
    """Recorded runs, as `fiden eval --traces` would save them."""
    from fiden.evals.runner import evaluate

    return evaluate(p.build, cfg or p.base_config, which or p.cases, p.scorer, trials=trials).traces
