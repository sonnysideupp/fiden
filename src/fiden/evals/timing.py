"""Where a gate's or an optimization's time went: per phase, the wall time, the agent runs made and
reused from the result cache, the judge calls made and answered from the verdict cache, and the
concurrency achieved (seconds of agent runs per second of wall time, and the most at once)."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from fiden.tracing.span import Trace


@dataclass
class Phase:
    name: str
    wall_s: float = 0.0
    runs_made: int = 0
    runs_reused: int = 0
    runs_rescored: int = 0  # of the reused: stored runs scored again because only the scorer changed
    judge_made: int = 0
    judge_cached: int = 0
    agent_s: float = 0.0  # seconds of agent runs, summed over concurrent runs
    score_s: float = 0.0  # seconds of scoring, summed likewise
    eval_s: float = 0.0  # wall seconds spent evaluating (concurrency is measured over these)
    waited_s: float = 0.0  # of those, waiting for a usage limit to reset
    peak_runs: int = 0
    peak_scoring: int = 0
    # runs made again although a run of the same config, case and trial was cached, by what changed
    stale: dict[str, int] = field(default_factory=dict)

    @property
    def concurrency(self) -> float | None:
        """Agent runs in flight on average while runs were being made, waits excluded."""
        busy = self.eval_s - self.waited_s
        return self.agent_s / busy if self.runs_made and busy > 0 else None

    def to_dict(self) -> dict:
        return {**self.__dict__, "concurrency": self.concurrency}

    def line(self, shown: set[str] | None = None) -> str:
        """The phase in one line. `shown`: the moved files already named on an earlier line (each is
        named once; `_once`)."""
        parts = [f"{self.name}: {_secs(self.wall_s)}"]
        runs = self.runs_made + self.runs_reused
        if runs:
            rescored = (
                f", {self.runs_rescored} of them re-scored after a scorer change"
                if self.runs_rescored
                else ""
            )
            parts.append(f"{runs} runs ({self.runs_made} made, {self.runs_reused} reused{rescored})")
        if self.stale:
            parts.append(_stale_line(_once(self.stale, shown if shown is not None else set())))
        if self.judge_made or self.judge_cached:
            parts.append(f"judge calls {self.judge_made} made, {self.judge_cached} cached")
        if self.concurrency is not None:
            parts.append(f"{self.concurrency:.1f} runs at once on average (peak {self.peak_runs})")
        if self.waited_s:
            parts.append(f"{_secs(self.waited_s)} waiting for a usage limit")
        return "; ".join(parts)


_WHAT = ("code version", "scorer", "suite", "error rules", "fiden")  # what `fiden.optimize.cache` names


def _once(stale: dict[str, int], shown: set[str]) -> dict[str, int]:
    """`stale` with the files a code version change moved (`code version a, now b (README.md
    changed)`, `fiden.evals.runtime`) left out where an earlier line named them, and recorded in
    `shown` where this one does."""
    import re

    out: dict[str, int] = {}
    for why, n in stale.items():
        m = re.match(r"(code version \S+, now \S+) \((.*?)\)(;.*)?$", why)
        if m is not None:
            if m.group(2) in shown:
                why = m.group(1) + (m.group(3) or "")
            else:
                shown.add(m.group(2))
        out[why] = out.get(why, 0) + n
    return out


def _stale_line(stale: dict[str, int]) -> str:
    """One clause for the runs made again although a run was cached: the reason itself when there is
    one, else a count by what changed. A search that tries many code versions has one reason per
    pair of versions, and listing each made a line no one could read."""
    n = sum(stale.values())
    if len(stale) == 1:
        return f"{n} runs made before were not reused: {next(iter(stale))}"
    moved: dict[str, int] = {}
    for why in stale:
        for part in why.split("; "):
            what = next((w for w in _WHAT if part.startswith(w + " ")), "another environment")
            moved[what] = moved.get(what, 0) + 1
    changes = ", ".join(f"{w} changed {k} time{'s' if k != 1 else ''}" if k > 1 else f"{w} changed"
                        for w, k in moved.items())  # fmt: skip
    return f"{n} runs made before were not reused ({changes})"


def _secs(s: float) -> str:
    return f"{s / 60:.1f} min" if s >= 90 else f"{s:.1f} s"


@dataclass
class Timing:
    """Phases in the order they started. `phase(name)` (a context) and `switch(name)` say which phase
    the clock and the runs are charged to; time in a nested phase is not counted in the outer one."""

    phases: dict[str, Phase] = field(default_factory=dict)
    current: str | None = None
    _mark: float = field(default_factory=time.monotonic, repr=False)

    def get(self, name: str) -> Phase:
        if name not in self.phases:
            self.phases[name] = Phase(name)
        return self.phases[name]

    def _accrue(self) -> None:
        now = time.monotonic()
        if self.current is not None:
            self.get(self.current).wall_s += now - self._mark
        self._mark = now

    def switch(self, name: str | None) -> None:
        """From now on, charge `name` (None: nothing)."""
        self._accrue()
        self.current = name

    @contextmanager
    def phase(self, name: str):
        self._accrue()
        before, self.current = self.current, name
        try:
            yield self.get(name)
        finally:
            self._accrue()
            self.current = before

    def add(self, made: list[Trace], reused: int, stats: dict | None) -> None:
        """Runs made (with the evaluation's `stats`) and reused, into the current phase."""
        p = self.get(self.current or "other")
        p.runs_made += len(made)
        p.runs_reused += reused
        p.judge_made += sum(t.meta.get("verdict") == "judged" for t in made)
        p.judge_cached += sum(t.meta.get("verdict") == "cached" for t in made)
        st = stats or {}
        p.agent_s += st.get("agent_s", 0.0)
        p.score_s += st.get("score_s", 0.0)
        p.eval_s += st.get("wall_s", 0.0)
        p.waited_s += st.get("waited_s", 0.0)
        p.peak_runs = max(p.peak_runs, st.get("peak_runs", 0))
        p.peak_scoring = max(p.peak_scoring, st.get("peak_scoring", 0))

    def stale(self, reasons: dict[str, int]) -> None:
        """Runs about to be made again, by why the cached ones were not reused, into the current phase."""
        p = self.get(self.current or "other")
        for why, n in reasons.items():
            p.stale[why] = p.stale.get(why, 0) + n

    def rescored(self, n: int) -> None:
        """Stored runs scored again instead of made again (only the scorer changed), into the current phase."""
        if n:
            p = self.get(self.current or "other")
            p.runs_rescored += n

    def select(self, prefix: str) -> Timing:
        return Timing({k: v for k, v in self.phases.items() if k.startswith(prefix)})

    @property
    def total(self) -> Phase:
        t = Phase("total")
        for p in self.phases.values():
            for k in ("wall_s", "runs_made", "runs_reused", "runs_rescored", "judge_made", "judge_cached", "agent_s", "score_s",
                      "eval_s", "waited_s"):  # fmt: skip
                setattr(t, k, getattr(t, k) + getattr(p, k))
            t.peak_runs, t.peak_scoring = max(t.peak_runs, p.peak_runs), max(t.peak_scoring, p.peak_scoring)
            for why, n in p.stale.items():
                t.stale[why] = t.stale.get(why, 0) + n
        return t

    def to_dict(self) -> dict:
        from fiden import concurrency

        return {
            "phases": [p.to_dict() for p in self.phases.values()],
            "total": self.total.to_dict(),
            "providers": concurrency.report(),
        }

    def lines(self) -> list[str]:
        return lines(self.to_dict())


def lines(timing: dict) -> list[str]:
    """Report lines from a `Timing.to_dict()` (as saved in gate.json / run.json)."""
    phases = [Phase(**{k: v for k, v in p.items() if k != "concurrency"}) for p in timing.get("phases", [])]
    t = Timing({p.name: p for p in phases})
    shown: set[str] = set()  # the moved files are named on the first line that has them
    out = [p.line(shown) for p in phases]
    if len(phases) > 1:
        out.append(t.total.line(shown))
    for name, r in (timing.get("providers") or {}).items():
        out.append(
            f"model calls via {name}: {r['calls']}, at most {r['peak']} at once (limit {r['max']}"
            + (f", throttled {r['throttled']}x" if r["throttled"] else "")
            + ")"
        )
    return out
