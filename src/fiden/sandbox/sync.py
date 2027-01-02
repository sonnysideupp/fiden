"""Keeping the sandbox in step with production.

Production changes under the sandbox: a new release ships, the agent starts calling a new tool, a
tool's responses change shape (a field added, a type changed). Each makes some of the sandbox stale,
and a gate run in a stale sandbox measures the old world. `sync(sandbox, traces)` reads new production
traffic and, explicitly:

1. **adds its recordings** (new fixtures, from complete calls only);
2. **marks what changed**: a release not seen before, a tool not seen before (served by the default
   policy until you give it one: listed for review), a tool whose responses changed schema (a field
   removed, added or retyped, judged over many responses by `fiden.sandbox.shapes.compare`: different
   data, data-keyed maps, optional fields and empty lists are not a change, and a change needs
   `min_samples` responses on each side). For a confirmed change, the tool's recordings from earlier
   releases that show it are *superseded*: kept on disk, no longer served, so the agent is never
   handed a response that production no longer returns (a call only they could answer is unmatched,
   and says so). A change seen in too few responses is reported as possible and supersedes nothing;
3. **marks the fidelity score stale**, with the reasons. The gate returns INCONCLUSIVE in a stale
   sandbox until the score is measured again (`measure`, or `fiden sandbox fidelity`).

`fiden sandbox sync` runs it by hand; `fiden monitor` calls `monitor_hook` on every run with the new
traffic it read, which syncs the project's sandbox when there is one (and, with `[sandbox]
remeasure = true` and a project whose recordings are a Sandbox, measures the score again)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.sandbox.shapes import MIN_SAMPLES, compare
from fiden.tracing.production import production
from fiden.tracing.span import Trace


@dataclass
class SyncReport:
    runs: int = 0  # new production runs read
    fixtures: int = 0  # recordings added
    releases: list[str] = field(default_factory=list)  # releases not seen before
    new_tools: list[str] = field(default_factory=list)
    unconfigured: list[str] = field(default_factory=list)  # new tools the sandbox has no policy for
    changed_shapes: dict[str, int] = field(default_factory=dict)  # tool -> confirmed schema changes
    shape_changes: dict[str, list[str]] = field(default_factory=dict)  # tool -> what changed
    possible_shapes: dict[str, list[str]] = field(default_factory=dict)  # seen in too few responses to act on
    superseded: int = 0  # recordings no longer served (a tool's responses changed shape)
    stale: list[str] = field(default_factory=list)  # why the fidelity score must be measured again
    measured: dict | None = None  # the new score, when it was measured again

    @property
    def changed(self) -> bool:
        return bool(self.releases or self.new_tools or self.changed_shapes)

    def to_dict(self) -> dict:
        return {"runs": self.runs, "fixtures": self.fixtures, "releases": self.releases, "new_tools": self.new_tools,
                "unconfigured": self.unconfigured, "changed_shapes": self.changed_shapes,
                "shape_changes": self.shape_changes, "possible_shapes": self.possible_shapes,
                "superseded": self.superseded, "stale": self.stale,
                **({"measured": self.measured} if self.measured else {})}  # fmt: skip

    def summary(self) -> str:
        if not self.runs:
            return "no new production runs"
        parts = [f"{self.runs} new runs, {self.fixtures} recordings added"]
        if self.releases:
            parts.append(f"new release {', '.join(self.releases)}")
        if self.new_tools:
            todo = (
                f" ({', '.join(self.unconfigured)} served by the default policy: give them one)"
                if self.unconfigured
                else ""
            )
            parts.append(f"new tools {', '.join(self.new_tools)}{todo}")
        for tool, n in self.changed_shapes.items():
            what = "; ".join((self.shape_changes.get(tool) or [])[:3])
            parts.append(f"{tool} responses changed shape ({what or f'{n} change' + 's' * (n > 1)})")
        if self.superseded:
            parts.append(f"{self.superseded} recordings of the old shapes superseded")
        for tool, maybe in self.possible_shapes.items():
            parts.append(f"{tool} responses may have changed shape ({'; '.join(maybe[:2])}), in too few "
                         "responses to act on: nothing superseded")  # fmt: skip
        if self.stale:
            parts.append("fidelity stale: measure it again (fiden sandbox fidelity)" if not self.measured else
                         f"fidelity measured again: {self.measured.get('share', 0):.0%}")  # fmt: skip
        return "; ".join(parts)


def sync(sandbox: Any, traces: Iterable[Trace], measure: Callable[[], Any] | None = None,
         source: str | None = None, min_samples: int = MIN_SAMPLES) -> SyncReport:  # fmt: skip
    """Bring the sandbox up to date with new production traffic (see the module doc). `measure`, when
    given, measures the fidelity score again if anything went stale (e.g. `lambda: fidelity.measure(
    sandbox, project.build, project.scorer, cases=project.cases)`). `min_samples`: responses of a tool
    on each side (earlier releases, the new traffic) before a schema change supersedes recordings."""
    known = sandbox.manifest["traces"]
    new = [t for t in traces if t.trace_id not in known]
    out = SyncReport(runs=len(new))
    if not new:
        return out
    seen_releases = set(sandbox.manifest["releases"])
    tools = sandbox.manifest["tools"]
    seen_tools = set(tools)
    rel_of = {t.trace_id: production(t).release for t in new}
    for rel in dict.fromkeys(r for r in rel_of.values() if r):
        if rel not in seen_releases:
            out.releases.append(rel)
    added = sandbox.add(new, source=source)
    out.fixtures = added["fixtures"]
    out.new_tools = sorted(n for n in added["tools"] if n not in seen_tools)
    # a tool whose responses changed schema: its recordings from earlier releases that show the change
    # stop being served
    new_rel = {r for r in rel_of.values() if r}
    label = ", ".join(sorted(new_rel)) or "new traffic"
    for name in sorted(n for n in added["tools"] if n in seen_tools):
        mine = [f for f in sandbox.fixtures if f.tool == name and not f.error and not f.superseded]
        fresh = [f for f in mine if f.trace_id in rel_of]
        old = [f for f in mine if f.trace_id not in rel_of and f.release not in new_rel]
        if not fresh or not old:
            continue
        diff = compare(_by_release(old), _by_release(fresh), min_samples)
        row = tools[name]
        row.pop("stale_shapes", None)  # (what earlier versions kept)
        if diff.possible:
            out.possible_shapes[name] = [c.describe() for c in diff.possible]
        if not diff.changed:
            continue
        out.changed_shapes[name] = len(diff.confirmed)
        out.shape_changes[name] = [c.describe() for c in diff.confirmed]
        row["schema_changes"] = [
            *dict.fromkeys([*(row.get("schema_changes") or []), *out.shape_changes[name]])
        ]
        for f in old:
            change = diff.breaks(f.output)
            if change is not None:
                f.superseded = f"{name} responses changed shape in release {label}: {change.describe()}"
                out.superseded += 1
    out.unconfigured = [name for name in out.new_tools if name not in sandbox.tools]
    for name in out.unconfigured:
        tools[name]["review"] = (
            "new in production: served by the default policy until the sandbox is given one"
        )
    if out.releases:
        out.stale.append(f"new release {', '.join(out.releases)} in production")
    if out.new_tools:
        out.stale.append(f"new tool{'s' * (len(out.new_tools) > 1)} {', '.join(out.new_tools)}")
    for name in out.changed_shapes:
        out.stale.append(f"{name} responses changed shape")
    stale = sandbox.manifest.setdefault("stale", [])
    for s in out.stale:
        if s not in stale:
            stale.append(s)
    sandbox._changed()
    sandbox.save()
    if out.stale and measure is not None:
        rep = measure()
        out.measured = rep.to_dict(rows=False) if hasattr(rep, "to_dict") else rep
    return out


def _by_release(fixtures: list) -> dict[str, list]:
    out: dict[str, list] = defaultdict(list)
    for f in fixtures:
        out[f.release or "(no release)"].append(f.output)
    return out


def sandbox_of(project: Any) -> Any:
    """The project's Sandbox, if its recordings are one."""
    from fiden.sandbox.environment import Sandbox

    cas = getattr(project, "cassettes", None)
    return cas if isinstance(cas, Sandbox) else None


def monitor_hook(
    workdir: str | Path, traces: list[Trace], project: Any = None, remeasure: bool = False
) -> dict | None:
    """What `fiden monitor` calls with the traffic it read: syncs the project's sandbox (or the one in
    `workdir/sandbox`) when there is one. None when there is none, or nothing new."""
    from fiden.sandbox.environment import Sandbox

    sandbox = sandbox_of(project) if project is not None else None
    if sandbox is None:
        path = Path(workdir) / "sandbox"
        if not (path / "manifest.json").exists():
            return None
        sandbox = Sandbox(path)
    if not traces:
        return None
    measure = None
    if remeasure and project is not None and sandbox_of(project) is sandbox:
        from fiden.sandbox.fidelity import measure as _measure

        def measure():
            return _measure(sandbox, project.build, project.scorer, cases=_all_cases(project))

    rep = sync(sandbox, traces, measure, source="fiden monitor")
    return rep.to_dict() if rep.runs else None


def _all_cases(project: Any) -> list:
    return [*project.cases, *(c for g in getattr(project, "guards", []) for c in g.cases)]


__all__ = ["SyncReport", "monitor_hook", "sandbox_of", "sync"]
