"""`fiden sandbox`: build the sandbox from production traces, measure its fidelity, keep it in sync."""

from __future__ import annotations

import json
from pathlib import Path

from fiden.cli._common import _path, _settings
from fiden.tracing.store import TraceStore


def _load(a):
    """(sandbox, project or None): the project's Sandbox when its recordings are one, else the one in
    the work dir (tools served by the default policy, or fiden.toml's none)."""
    from fiden.sandbox import Sandbox
    from fiden.sandbox.sync import sandbox_of

    st = _settings(a)
    project = None
    if getattr(a, "project", None) or st.project:
        from fiden.cli._common import _project

        project = _project(a)
    sb = sandbox_of(project) if project is not None else None
    if sb is None:
        sb = Sandbox(Path(getattr(a, "dir", None) or Path(st.workdir) / "sandbox"))
    return sb, project


def _traces(a):
    st = _settings(a)
    path = _path(getattr(a, "traces", None), st.traces, "production traces file (--traces)")
    if not path.exists():
        raise SystemExit(f"fiden: {path}: no such file")
    return path, TraceStore(path).load()


def _cases(project) -> list:
    return [*project.cases, *(c for g in project.guards for c in g.cases)]


def cmd_sandbox(a) -> int:
    sb, project = _load(a)
    if a.action == "build":
        path, traces = _traces(a)
        added = sb.add(traces, source=str(path))
        sb.save()
        if a.json:
            print(json.dumps(added, indent=1))
            return 0
        print(f"{added['runs']} production runs, {added['fixtures']} recordings added to {sb.path}")
        for why, n in sorted(added["skipped"].items(), key=lambda kv: -kv[1]):
            print(f"  {n} calls not served back: {why}")
        if added.get("withdrawn"):
            print(f"  {added['withdrawn']} earlier recordings withdrawn: with this traffic they show a size cap "
                  f"at {', '.join(f'{c:,}' for c in sb.manifest.get('caps') or [])} characters")  # fmt: skip
        _print_tools(sb)
        if not sb.manifest.get("fidelity"):
            print("next: fiden sandbox fidelity (replays the production config on these runs)")
        return 0
    if a.action == "status":
        if not sb.exists:
            raise SystemExit(f"fiden: no sandbox at {sb.path}: fiden sandbox build --traces PRODUCTION.jsonl")
        state = sb.fidelity_state()
        if a.json:
            print(json.dumps({"manifest": sb.manifest, "state": state}, indent=1, default=str))
            return 0
        m = sb.manifest
        print(f"sandbox {sb.path}: {len(m['traces'])} production runs, {len(sb.fixtures)} recordings, "
              f"releases {', '.join(sorted(m['releases'])) or '(none recorded)'}")  # fmt: skip
        _print_tools(sb)
        score = state["score"]
        if score:
            from fiden.sandbox.fidelity import _n

            print(f"fidelity {score['share']:.0%} (95% CI {score['low']:.0%}-{score['high']:.0%}) on {_n(score)}, "
                  f"measured {score.get('measured_at')}" + (f" on {score['release']}" if score.get("release") else ""))  # fmt: skip
            if (score.get("variation") or {}).get("assumed"):
                print(f"  {score['variation']['assumed']} cases ran once in production: their run-to-run variation "
                      "is assumed nil (measure it: fiden sandbox fidelity --retest N)")  # fmt: skip
        else:
            print("fidelity never measured: fiden sandbox fidelity")
        for s in state["stale"]:
            print(f"STALE {s}")
        return 0
    if project is None:
        raise SystemExit(
            "fiden sandbox fidelity needs the project (its build and scorer): pass it or set project"
        )
    if a.action == "fidelity":
        from fiden.evals.gate import GatePolicy
        from fiden.sandbox.fidelity import measure, shift_problem, under_floor

        policy = GatePolicy.from_settings(_settings(a))
        floor, limit = policy.min_fidelity, policy.max_shift
        rep = measure(sb, project.build, project.scorer, cases=_cases(project), release=a.release, limit=a.n,
                      repeats=a.repeats, retest=a.retest, workers=project.workers)  # fmt: skip
        if a.json:
            print(json.dumps(rep.to_dict(), indent=1, default=str))
        else:
            print(rep.summary())
            if rep.shift is not None:
                sh = rep.shift
                print(f"  pass-rate shift (sandbox - production): {sh['mean']:+.1%} (95% CI {sh['low']:+.1%} to "
                      f"{sh['high']:+.1%})")  # fmt: skip
            for kind, n in rep.divergence.items():
                print(f"  {n} not reproduced, first diverging at: {kind}")
            shown = [r for r in rep.rows if r.get("divergence") and (not r["reproduced"] or r["divergence"]["kind"]
                                                                      in ("model input", "tool result"))]  # fmt: skip
            for r in shown[:5]:
                print(f"    {r['case']}: {r['divergence']['kind']}: {r['divergence']['detail'][:200]}")
        score = rep.to_dict(rows=False)
        problems = ([under_floor(score, floor)] if (rep.low or 0) < floor else []) + [
            p for p in [shift_problem(score, limit)] if p
        ]
        if not a.json and rep.runs:
            for p in problems:
                print(f"a gate in this sandbox has no verdict: {p}")
        return 0 if rep.runs and not problems else 2
    if a.action == "sync":
        from fiden.sandbox.fidelity import measure
        from fiden.sandbox.sync import sync

        path, traces = _traces(a)

        def remeasure():
            return measure(sb, project.build, project.scorer, cases=_cases(project), workers=project.workers)

        synced = sync(sb, traces, remeasure if a.measure else None, source=str(path))
        print(json.dumps(synced.to_dict(), indent=1) if a.json else synced.summary())
        return 0
    raise SystemExit(f"fiden sandbox: unknown action {a.action!r}")


def _print_tools(sb) -> None:
    for name, row in sorted(sb.manifest["tools"].items()):
        pol = sb.policy(name).describe()
        flags = []
        if row.get("review"):
            flags.append("NEW: review its policy")
        if row.get("schema_changes"):
            gone = sum(1 for f in sb.fixtures if f.tool == name and f.superseded)
            flags.append(f"responses changed shape ({'; '.join(row['schema_changes'][:2])}): {gone} old "
                         "recording(s) superseded")  # fmt: skip
        print(f"  {name}: {row['fixtures']} recordings of {row['calls']} calls, {len(row['shapes'])} response "
              f"shape(s); served by {' -> '.join(pol['backends'])}" + (f" [{'; '.join(flags)}]" if flags else ""))  # fmt: skip


def register(sub) -> None:
    p = sub.add_parser(
        "sandbox", help="the sandbox built from production traces: build, status, fidelity, sync"
    )
    p.add_argument("action", choices=["build", "status", "fidelity", "sync"],
                   help="build: compile production traces into recordings; status: tools, recordings, the "
                        "score, what is stale; fidelity: measure the score; sync: add new traffic, mark what "
                        "changed")  # fmt: skip
    p.add_argument("project", nargs="?", help="the project (default: project in fiden.toml)")
    p.add_argument("--traces", help="production traces (build, sync; default: traces in fiden.toml)")
    p.add_argument(
        "--dir", help="the sandbox's directory when the project does not give one (default .fiden/sandbox)"
    )
    p.add_argument(
        "--release", help="fidelity: the release whose runs to replay (default: the latest; 'all')"
    )
    p.add_argument("-n", type=int, default=200, help="fidelity: at most this many runs (default 200)")
    p.add_argument("--repeats", type=int, default=2,
                   help="fidelity: replays of each production run (default 2: measures the agent's sampling)")  # fmt: skip
    p.add_argument("--retest", type=int, default=0,
                   help="fidelity: runs per case of the production config with real tools, which measure "
                        "production's run-to-run variation where it ran a case once (default 0)")  # fmt: skip
    p.add_argument(
        "--measure", action="store_true", help="sync: measure the fidelity again when anything went stale"
    )
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    p.set_defaults(fn=cmd_sandbox)
