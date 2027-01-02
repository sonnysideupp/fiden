"""fiden's tools for coding agents, over MCP.

Each tool is a thin wrapper over a library function (`fiden.actions`, `fiden.cluster`, `fiden.judge`,
`fiden.history`); none re-implements a verdict. The rules the tools keep:

- **Read-only by default.** Only `evaluate` and `gate` run the agent (and so its model calls and an
  LLM judge's), and only `update_issue` changes anything (the local Issues inbox, with confirm=true). Both refuse without `confirm=true` and a `max_runs` budget that covers the most runs
  they could make, and both run in the background: they return a run id at once, and
  `show_report(run_id, wait_seconds=...)` reads the result. Nothing here calls a model to cluster,
  draft or propose.
- **Project code runs only when asked, and only the project's.** Loading a project, a judge view or
  a code check imports Python, which runs it. The tools that do (`show_project`, `power_check`,
  `optimize_dry_run`, `judge_audit`, `judge_agreement` with `check`) are not marked read-only and
  refuse without `confirm=true`. What they may load is the project fiden.toml names, or a
  `file.py:attr` inside the project root; a module by name only when it is the configured project.
  Every path a tool takes (traces, labels, candidate files, reports) must be inside the root (or
  the work dir), so a client cannot read or run files elsewhere on the machine.
- **Over HTTP**, the server listens on loopback unless told otherwise, and any other address needs a
  bearer token (`fiden mcp --transport streamable-http --host 0.0.0.0 --token-env FIDEN_MCP_TOKEN`).
- **Summaries and ids, not raw traces.** Trace contents may hold customer data. Tools return counts,
  ids and short excerpts; `show_trace(raw=true)` returns a whole trace only when asked. Every excerpt
  goes through the same filter as fiden's model calls (`[privacy]` in fiden.toml), since the agent
  reading it is a model too.
- **Structured results.** Each result carries `structured_content` (the JSON its output schema
  describes) and, for the model, a one-line summary followed by the same JSON as text.
- **The gate decides, and says only that.** Only an ACCEPTED verdict is evidence that a change
  helps; REJECTED and INCONCLUSIVE are both no. A gate's result, however it is read here (`gate`,
  `show_report`, `list_runs`), is its verdict, a coarse reason and the change it judged: never a score,
  an interval or a test case, since every bit of those the proposing agent sees is a bit it can fit the
  test set to. A sealed project's gate runs in a process of its own that never hands this one a
  held-out case (`fiden.sealed`). People read the full report with `fiden gate` in a terminal (an
  unsealed project), or `fiden seal report`."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import math
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field

from fiden import actions, history
from fiden import settings as settings_mod
from fiden.errors import Refused
from fiden.evals.gate import GatePolicy
from fiden.httpd import LOOPBACK
from fiden.mcp.jobs import DONE, RUNNING, Busy, Jobs, valid_id
from fiden.text import clip
from fiden.tracing.codec import plain
from fiden.tracing.span import Trace
from fiden.tracing.store import TraceStore

INSTRUCTIONS = """fiden certifies changes to an AI agent's config and prompts on held-out test cases.
Work in this order: power_check (can a gate decide at all?), failure_clusters and show_trace (what
fails, and why), show_project (the base config and the parameters a candidate may change), then
write a candidate as changes to the base config, evaluate it on validation, and gate it once.
The gate refuses, spending nothing, a candidate with no evaluate(split="val") result on the current
code or one worse than the base config's there: evaluate it on val first (free of test looks).
Only a gate verdict of ACCEPTED is evidence of an improvement; REJECTED and INCONCLUSIVE both mean
no. A gate answers with its verdict and a coarse reason only: no scores, no test cases. list_issues and show_issue read the production Issues inbox
(fiden monitor keeps it); update_issue changes one (confirm=true). evaluate and gate run the agent: they need confirm=true and a
max_runs budget, start in the background, and return a run id for show_report. show_project,
power_check, optimize_dry_run and judge_audit import the project's Python code to read it: they need
confirm=true too (they run nothing else), and load only the project fiden.toml names or a file inside
the project root."""

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
# imports the project's Python (or a view or check file): it runs that code, so it is not read-only
LOADS_CODE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
SPEND = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True
)

ProjectArg = Annotated[
    str | None,
    Field(
        description="A fiden Project as `file.py:attr` or `module:attr`; default: `project` in fiden.toml."
    ),
]
TracesArg = Annotated[
    str | None, Field(description="A traces file (JSON Lines); default: `traces` in fiden.toml.")
]
RunIdArg = Annotated[
    str | None, Field(description="Read the traces of an `evaluate` run instead of a traces file.")
]
CandidateArg = Annotated[
    dict[str, Any] | None,
    Field(description='The candidate as changes to the base config, e.g. {"instructions": "..."}.'),
]
CandidateFileArg = Annotated[
    str | None,
    Field(description="A JSON file with the candidate config (all of it, or only its changes)."),
]
ConfirmArg = Annotated[
    bool,
    Field(description="Must be true: this runs the agent, which spends its model calls (and a judge's)."),
]
LoadConfirmArg = Annotated[
    bool,
    Field(
        description="Must be true: this imports the project's Python code (and any view or check file), "
        "which runs it. Only the project fiden.toml names, or a file inside the project root, is loaded."
    ),
]
MaxRunsArg = Annotated[
    int | None,
    Field(ge=1, description="Agent runs this call may make; it refuses to start when it could need more."),
]


# -- output schemas -------------------------------------------------------------------------------
class RunEntry(BaseModel):
    id: str
    kind: str
    at: str | None = Field(description="When it ran (ISO 8601, local time).")
    status: str = Field(description="done, running, failed or interrupted.")
    verdict: str | None = None
    summary: str
    change: dict[str, Any] | None = None


class ListRunsOut(BaseModel):
    summary: str
    runs: list[RunEntry]


class ReportOut(BaseModel):
    summary: str
    id: str | None = None
    kind: str | None = None
    status: str
    verdict: str | None = None
    details: dict[str, Any] = Field(description="The report: checks, intervals, change, cost, power.")
    markdown: str | None = Field(None, description="report.md, when include_markdown is true.")
    files: list[str] = []


class ClusterOut(BaseModel):
    label: str
    size: int = Field(description="Failed runs of this type.")
    fail_rate: float | None = Field(None, description="Failed runs over all runs of its cases, if re-run.")
    description: str = ""
    case_ids: list[str]
    case_count: int
    trace_ids: list[str] = Field(description="Example traces: read one with show_trace.")
    evidence: list[str] = Field(description="Span patterns these failures share, against passing runs.")
    example: str = Field(description="One failure's error or scorer detail, shortened and redacted.")
    error_class: str | None = Field(
        None, description="Where these failures came from: tool, tool_args, model, harness or quality."
    )


class ClustersOut(BaseModel):
    summary: str
    traces: int
    failed: int
    clusters: list[ClusterOut]


class TraceOut(BaseModel):
    summary: str
    trace_id: str
    name: str
    case_id: str | None
    passed: bool | None
    crashed: bool
    duration_s: float
    spans: int
    errored_spans: int
    text: str = Field(description="The run as readable lines, spans trimmed, redacted.")
    raw: dict[str, Any] | None = Field(None, description="The whole trace (redacted), only with raw=true.")


class AuditOut(BaseModel):
    summary: str
    judged: int
    stats: dict[str, Any]
    blind: list[dict[str, Any]] = Field(description="Failed verdicts citing facts the judge never saw.")
    text: str


class AgreementOut(BaseModel):
    summary: str
    planned: int
    labeled: int
    graders: dict[str, Any]
    human_pass_rate: dict[str, Any] | None


class PowerOut(BaseModel):
    summary: str
    can_decide: Literal["yes", "possible", "unknown", "unlikely", "no"]
    source: str = Field(description="earlier gate, cached base runs, or split sizes.")
    test_groups: int
    total_groups: int
    splits: list[str]
    fingerprint: str
    power: dict[str, Any]
    advice: str | None
    note: str | None
    guards: list[dict[str, Any]] = Field(default_factory=list, description="Each guard suite: its groups, how "
                                         "many worse groups it absorbs, and whether one worse group already "
                                         "fails it (tight: a candidate that breaks any of its cases is "
                                         "INCONCLUSIVE, not ACCEPTED).")  # fmt: skip


class ProjectOut(BaseModel):
    summary: str
    name: str
    base_config: dict[str, Any]
    params: list[dict[str, Any]] = Field(description="What a candidate may change, with allowed values.")
    trials: int
    guards: list[str]
    splits: list[str]
    fingerprint: str
    gate_runs: int = Field(description="Agent runs a gate takes at most.")


class DryRunOut(BaseModel):
    summary: str
    agent_runs: dict[str, Any]
    max_runs: int | None
    runs_at_most: int | None
    searching_proposers: list[str]
    model_calls: dict[str, Any]
    per_run: dict[str, Any] | None
    agent_usd_at_most: float | None
    power: dict[str, Any]
    too_small: str | None = None


class IssueBrief(BaseModel):
    id: str
    title: str
    severity: str = Field(description="low, medium, high or critical.")
    status: str = Field(description="open, acknowledged, resolved, regressed or ignored.")
    trend: str | None = Field(None, description="new, rising, steady, falling, quiet or resolved.")
    rate: float | None = Field(None, description="Share of scored runs in the recent window it failed.")
    rate_ci: list[float | None] = Field(description="Its exact 95% interval.")
    users: int | None = Field(
        None, description="Distinct users affected (hashed ids; a lower bound). None: unknown."
    )
    events: int | None = None
    tags: list[str]
    confidence: str = Field(
        description="How often its failures are real to people (human labels), or uncalibrated."
    )
    caused_by: str = Field(
        description="The deploy its rate rose at, with the adjusted p, or why none is named."
    )
    first_seen: str | None = None
    last_seen: str | None = None


class IssuesOut(BaseModel):
    summary: str
    updated_at: str | None
    issues: list[IssueBrief]


class IssueOut(BaseModel):
    summary: str
    issue: dict[str, Any] = Field(
        description="The whole issue: stats, detection, confidence, caused_by, blame, "
        "examples (ids and redacted excerpts), history."
    )


class StartedOut(BaseModel):
    summary: str
    run_id: str
    kind: str
    status: str
    runs_at_most: int
    change: dict[str, Any]


# -- helpers --------------------------------------------------------------------------------------
def _finite(value: Any) -> Any:
    """JSON has no NaN or infinity: they become null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def _jsonable(value: Any) -> Any:
    """Plain JSON (what a config holds that JSON can't write, as text)."""
    return _finite(json.loads(json.dumps(value, default=str)))


def _result(out: BaseModel) -> CallToolResult:
    data = _finite(out.model_dump(mode="json"))
    return CallToolResult(
        content=[TextContent(type="text", text=out.summary), TextContent(type="text", text=json.dumps(data))],
        structured_content=data,
    )


def _when(at) -> str | None:
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(float(at)))
    except (TypeError, ValueError):
        return None


class _Scrub:
    """The privacy filter fiden's model calls use, for text from traces that a tool returns."""

    def __init__(self, st) -> None:
        from fiden.redact import Redactor

        self.r = Redactor(st.pii, st.pii_patterns) if (st.pii or st.pii_patterns) else None

    def __call__(self, value: Any) -> Any:
        if self.r is None:
            return value
        if isinstance(value, str):
            return self.r.redact(value)
        if isinstance(value, dict):
            return {k: self(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [self(v) for v in value]
        return value


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _clusters(clusters, scrub: _Scrub, examples: int, cases: int = 20) -> list[ClusterOut]:
    return [
        ClusterOut(
            label=scrub(clip(c.label, 200)),
            size=c.size,
            fail_rate=c.fail_rate,
            description=scrub(clip(c.description, 400)),
            case_ids=c.case_ids[:cases],
            case_count=len(c.case_ids),
            trace_ids=[t.trace_id for t in c.traces[:examples]],
            evidence=[scrub(clip(e, 200)) for e in c.evidence],
            example=scrub(clip(c.example, 200)),
            error_class=c.error_class,
        )
        for c in clusters
    ]


def _gate_brief(d: dict | None) -> dict | None:
    """A gate's result as a proposing agent may see it: its verdict, a coarse reason and the change it
    judged (`fiden.sealed.gate.coarse_record`). No score, interval, check detail or test case."""
    from fiden.sealed.gate import agent_view

    return agent_view(d)


def _run_json_brief(run: dict) -> dict:
    base, best = run.get("base_config") or {}, run.get("best_config") or {}
    return {
        "project": run.get("project"),
        "accepted": run.get("accepted"),
        "verdict": (_gate_brief(run.get("gate")) or {}).get("verdict"),
        "change": {k: v for k, v in best.items() if base.get(k) != v},
        "gate": _gate_brief(run.get("gate")),
        "power": run.get("power"),
        "stopped": run.get("stopped"),
        "cost": run.get("cost"),
        "claims": run.get("claims"),
        "fingerprint": run.get("fingerprint"),
        "splits": run.get("splits"),
        "candidates_tried": len(run.get("history") or []),
    }


# report.md of a run with a test gate holds its per-case results: never handed to a proposing agent
WITHHELD = ("withheld: this report holds the held-out test set's per-case results, which a proposing agent "
            "must not see; a person reads it in a terminal")  # fmt: skip


def _gated(folder: Path) -> bool:
    """Whether the run in `folder` (gate --out or optimize --out) judged anything on the test split."""
    if (folder / "gate.json").is_file():
        return True
    with contextlib.suppress(OSError, ValueError):
        return bool(json.loads((folder / "run.json").read_text()).get("gate"))
    return False


def _entry_line(rec: dict) -> str:
    kind, v = rec.get("kind"), rec.get("verdict")
    if kind == "gate":
        brief = _gate_brief(rec) or {}
        return f"{brief.get('verdict')}: {str(brief.get('reason', '')).replace('_', ' ')}"
    if kind == "eval" and rec.get("n") is not None:
        return f"{rec.get('split')}: {rec.get('passed')}/{rec.get('n')} passed"
    if kind == "optimize":
        return f"{v or 'no verdict'}" + (f"; report {rec['report']}" if rec.get("report") else "")
    return str(v or kind)


# -- the server -----------------------------------------------------------------------------------
def build_server(settings_path: str | Path | None = None, root: str | Path | None = None) -> MCPServer:
    """An MCP server over the fiden project found from `root` (default: the current directory) or
    named by `settings_path` (a fiden.toml). Settings and the project are read again on every call, so
    edits to fiden.toml, cases or the config are seen without a restart."""
    root = Path(root or Path.cwd()).resolve()
    jobs = Jobs()
    server = MCPServer("fiden", instructions=INSTRUCTIONS, version=_version(), log_level="WARNING")

    def tool(**kw):
        """`server.tool`, with fiden's refusals (`fiden.errors.Refused`: a damaged store, a file that
        is not traces) reaching the client as the tool's error, with what to do about them. The SDK
        reports any other exception only as "Error executing tool NAME"."""
        register = server.tool(**kw)

        def decorate(fn):
            @functools.wraps(fn)
            def refusing(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                except Refused as exc:
                    raise ToolError(str(exc).removeprefix("fiden: ")) from None

            return register(refusing)

        return decorate

    def settings():
        try:
            return settings_mod.load(start=root, path=settings_path)
        except ValueError as exc:
            raise ToolError(f"fiden.toml: {exc}") from None

    def allowed_roots(st=None) -> list[Path]:
        roots = [root]
        if st is not None and getattr(st, "workdir", None):
            roots.append(Path(st.workdir).resolve())
        return roots

    def resolve(p: str | Path, st=None) -> Path:
        """A path a client named, inside the project root (or the work dir), symlinks resolved."""
        p = Path(p).expanduser()
        full = (p if p.is_absolute() else root / p).resolve()
        if not any(full.is_relative_to(r) for r in allowed_roots(st)):
            raise ToolError(
                f"{p} is outside the project root {root}: only files inside it are read or loaded"
            )
        return full

    def code_spec(st, spec: str, what: str) -> str:
        """`spec` if it may be imported: a `file.py:attr` inside the root, or the module spec fiden.toml
        names itself. A module named by a client is refused: importing it would run it."""
        target, sep, attr = spec.partition(":")
        if target.endswith(".py"):
            return f"{resolve(target)}{sep}{attr}"
        if spec == st.project:
            return spec
        raise ToolError(f"{what} {spec!r}: name a file inside the project root (path/file.py:attr); a module "
                        "is loaded only when it is the project fiden.toml names")  # fmt: skip

    def need_confirm(confirm: bool, what: str) -> None:
        if not confirm:
            raise ToolError(f"{what} imports and runs Python code (the project, or the file named). "
                            "Call again with confirm=true to load it.")  # fmt: skip

    def open_project(st, spec: str | None):
        if spec:
            spec = code_spec(st, spec, "project")
        try:
            return actions.configured_project(st, spec, fresh=True)
        except (ValueError, TypeError, ImportError, AttributeError, OSError, SyntaxError) as exc:
            raise ToolError(f"could not load the project: {type(exc).__name__}: {exc}") from None

    def load_attr(st, spec: str, default: str):
        from fiden.project import load_attr as load

        spec = code_spec(st, spec, default)
        try:
            return load(spec, default, fresh=True)
        except (ImportError, AttributeError, OSError, SyntaxError) as exc:
            raise ToolError(f"could not load {spec}: {type(exc).__name__}: {exc}") from None

    def traces_of(st, traces: str | None, run_id: str | None) -> tuple[list[Trace], Path]:
        if traces and run_id:
            raise ToolError("pass traces or run_id, not both")
        if run_id:
            if not valid_id(run_id):
                raise ToolError(f"{run_id!r} is not a run id: list_runs shows the ids")
            file = jobs.traces_path(st.workdir, run_id)
            if file is None or not file.is_file():
                raise ToolError(f"run {run_id} has no traces (only evaluate runs keep them)")
        else:
            if not (traces or st.traces):
                raise ToolError("no traces file: pass traces, or set `traces` in fiden.toml")
            file = resolve(traces, st) if traces else Path(st.traces)
            if not file.is_file():
                raise ToolError(f"no traces file at {file}")
        return TraceStore(file).load(), file

    def candidate_of(candidate: dict | None, candidate_file: str | None, st=None) -> dict:
        if candidate is not None and candidate_file:
            raise ToolError("pass candidate or candidate_file, not both")
        if candidate_file:
            try:
                data = json.loads(resolve(candidate_file, st).read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise ToolError(f"could not read {candidate_file}: {exc}") from None
            if not isinstance(data, dict):
                raise ToolError(f"{candidate_file} must hold a JSON object (a config)")
            return data
        return dict(candidate or {})

    def full(p, changes: dict) -> dict:
        try:
            return actions.full_config(p, changes)
        except ValueError as exc:
            raise ToolError(f"the candidate is outside the search space: {exc}") from None

    def spend_first(what: str, confirm: bool) -> None:
        """Before the project is even loaded (that runs its code): confirm=true or nothing."""
        if not confirm:
            raise ToolError(
                f"{what} loads the project and runs the agent, spending its model calls (and an LLM judge's). "
                "Call again with confirm=true (and max_runs: with confirm=true alone, it says how many runs "
                "it needs, and runs nothing)."
            )

    def spend_check(what: str, needed: int, confirm: bool, max_runs: int | None) -> None:
        if not confirm or max_runs is None:
            raise ToolError(
                f"{what} runs the agent up to {needed} times, spending its model calls (and an LLM judge's). "
                f"Call again with confirm=true and max_runs={needed} (or more) to start it."
            )
        if max_runs < needed:
            raise ToolError(f"{what} could need {needed} agent runs, more than max_runs={max_runs}; "
                            f"nothing was run. Raise max_runs to {needed} to start it.")  # fmt: skip
        busy = jobs.running()
        if busy is not None:
            raise ToolError(f"run {busy} is still going; one run at a time (read it with show_report)")

    def start(st, kind: str, params: dict, fn) -> dict:
        try:
            return jobs.start(st.workdir, kind, params, fn)
        except Busy as exc:
            raise ToolError(
                f"run {exc} is still going; one run at a time (read it with show_report)"
            ) from None

    def project_or_none(st, spec: str | None):
        if spec or st.project:
            return open_project(st, spec)
        return None

    # -- reading ---------------------------------------------------------------------------------
    @tool(annotations=READ)
    def list_runs(
        kind: Annotated[
            Literal["gate", "optimize", "eval", "checks", "loop"] | None, Field(description="Only this kind.")
        ] = None,
        limit: Annotated[int, Field(ge=1, le=200)] = 20,
    ) -> Annotated[CallToolResult, ListRunsOut]:
        """Recent gate, optimize and eval runs (from the CLI, the loop or this server), newest first,
        each with its id, verdict and change. Read one in full with show_report."""
        st = settings()
        entries: dict[str, RunEntry] = {}
        when: dict[str, float] = {}  # sorted on the time itself: ISO seconds tie
        for rec in history.load(st.workdir, kind):
            rid = history.record_id(rec)
            when[rid] = float(rec.get("at") or 0)
            verdict = (
                (_gate_brief(rec) or {}).get("verdict") if rec.get("kind") == "gate" else rec.get("verdict")
            )
            entries[rid] = RunEntry(id=rid, kind=rec.get("kind", "?"), at=_when(rec.get("at")), status=DONE,
                                    verdict=verdict, summary=_entry_line(rec),
                                    change=rec.get("change"))  # fmt: skip
        for job in jobs.list(st.workdir):
            if kind and job["kind"] != kind:
                continue
            res = job.get("result") or {}
            when.setdefault(job["id"], float(job.get("started") or 0))
            entries[job["id"]] = RunEntry(
                id=job["id"], kind=job["kind"], at=_when(job.get("started")), status=job["status"],
                verdict=res.get("verdict"), change=res.get("change"),
                summary=res.get("summary") or job.get("error") or f"{job['status']} (started from MCP)",
            )  # fmt: skip
        runs = sorted(entries.values(), key=lambda e: when[e.id], reverse=True)[:limit]
        line = f"{len(runs)} runs" + (f" of kind {kind}" if kind else "")
        if runs:
            line += f"; latest: {runs[0].kind} {runs[0].id}: {runs[0].summary}"
        return _result(ListRunsOut(summary=line, runs=runs))

    @tool(annotations=READ)
    def show_report(
        run_id: Annotated[str | None, Field(description="An id from list_runs, evaluate or gate.")] = None,
        path: Annotated[
            str | None, Field(description="Or a report: a gate.json, run.json, report.md or their directory.")
        ] = None,
        include_markdown: Annotated[
            bool, Field(description="Also return report.md (optimize runs).")
        ] = False,
        wait_seconds: Annotated[
            int, Field(ge=0, le=600, description="For a running run: wait up to this long for it to finish.")
        ] = 0,
    ) -> Annotated[CallToolResult, ReportOut]:
        """A gate, optimize or eval report: the verdict, every check, the paired interval, the change,
        changed test cases and cost. For a run started here, its status; wait_seconds blocks until it
        finishes (or the wait ends)."""
        if bool(run_id) == bool(path):
            raise ToolError("pass run_id or path")
        if run_id and not valid_id(run_id):
            raise ToolError(f"{run_id!r} is not a run id: list_runs shows the ids")
        st = settings()
        files: list[str] = []
        markdown = None
        if run_id:
            job = jobs.get(st.workdir, run_id)
            if job is not None:
                if job["status"] == RUNNING and wait_seconds:
                    jobs.wait(run_id, wait_seconds)
                    job = jobs.get(st.workdir, run_id) or job
                res = job.get("result") or {}
                if job["status"] == RUNNING:
                    took = time.time() - float(job.get("started") or time.time())
                    line = f"{job['kind']} {run_id} is running ({took:.0f}s so far); call again with wait_seconds"
                elif job["status"] == DONE:
                    line = res.get("summary") or f"{job['kind']} {run_id} finished"
                else:
                    line = (
                        f"{job['kind']} {run_id} {job['status']}: {job.get('error') or 'the server stopped'}"
                    )
                details: dict = (_gate_brief(res) or {}) if job["kind"] == "gate" else dict(res)
                details.update(params=job.get("params"), error=job.get("error"))
                return _result(ReportOut(summary=line, id=run_id, kind=job["kind"], status=job["status"],
                                         verdict=details.get("verdict") if job["kind"] == "gate" else res.get("verdict"),
                                         details=details))  # fmt: skip
            rec = next((r for r in history.load(st.workdir) if history.record_id(r) == run_id), None)
            if rec is None:
                raise ToolError(f"no run {run_id}: list_runs shows the ids")
            gate_rec = rec.get("kind") == "gate"
            if gate_rec:
                details = _gate_brief(rec) or {}
            else:  # an optimize record's test-gate numbers are the gate's: left out
                details = {k: v for k, v in rec.items() if k not in ("base_mean", "cand_mean", "delta", "ci")}
            report = Path(rec["report"]) if rec.get("report") else None
            if report is not None and (report.parent / "run.json").is_file():
                details["run"] = _run_json_brief(json.loads((report.parent / "run.json").read_text()))
                files.append(str(report.parent / "run.json"))
            if report is not None and report.is_file():
                files.append(str(report))
                if include_markdown:
                    markdown = WITHHELD if _gated(report.parent) else report.read_text()
            verdict = (
                details.get("verdict")
                if gate_rec
                else (details.get("run") or {}).get("verdict", rec.get("verdict"))
            )
            out = ReportOut(summary=f"{rec.get('kind')} {run_id}: {_entry_line(rec)}", id=run_id,
                            kind=rec.get("kind"), status=DONE, verdict=verdict, details=details,
                            markdown=markdown, files=files)  # fmt: skip
            return _result(out)
        target = resolve(path, st)
        if not target.exists():
            raise ToolError(f"nothing at {target}")
        folder = target if target.is_dir() else target.parent
        named = {target.name} if target.is_file() else {"run.json", "gate.json", "report.md"}
        details = {}
        kind = None
        if "run.json" in named and (folder / "run.json").is_file():
            details = _run_json_brief(json.loads((folder / "run.json").read_text()))
            kind = "optimize"
            files.append(str(folder / "run.json"))
        elif "gate.json" in named and (folder / "gate.json").is_file():
            details = _gate_brief(json.loads((folder / "gate.json").read_text())) or {}
            kind = "gate"
            files.append(str(folder / "gate.json"))
        if (folder / "report.md").is_file() and ("report.md" in named or kind == "optimize"):
            files.append(str(folder / "report.md"))
            if include_markdown or target.name == "report.md":
                markdown = WITHHELD if _gated(folder) else (folder / "report.md").read_text()
        if not files:
            raise ToolError(f"no gate.json, run.json or report.md at {target}")
        verdict = details.get("verdict")
        line = f"{kind or 'report'} at {folder}: {verdict or 'see markdown'}"
        if kind == "gate" and details.get("reason"):
            line = f"{verdict}: {details['reason'].replace('_', ' ')}"
        return _result(ReportOut(summary=line, kind=kind, status=DONE, verdict=verdict, details=details,
                                 markdown=markdown, files=files))  # fmt: skip

    @tool(annotations=READ)
    def failure_clusters(
        traces: TracesArg = None,
        run_id: RunIdArg = None,
        min_fail_rate: Annotated[
            float | None,
            Field(
                ge=0, le=1, description="Only cases failing at least this share of their runs (re-run cases)."
            ),
        ] = None,
        limit: Annotated[int, Field(ge=1, le=100, description="Failure types to return.")] = 10,
        examples: Annotated[int, Field(ge=1, le=20, description="Example trace ids per type.")] = 3,
    ) -> Annotated[CallToolResult, ClustersOut]:
        """The failure types in a set of traces, largest first: each with its count, the cases and
        example trace ids, and the span patterns that set its failures apart from passing runs. Groups
        by failure signature without calling a model."""
        from fiden.cluster import cluster_failures

        st = settings()
        loaded, file = traces_of(st, traces, run_id)
        clusters = cluster_failures(loaded, min_fail_rate=min_fail_rate)
        failed = sum(c.size for c in clusters)
        top = ", ".join(f"{c.size} {clip(c.label, 60)}" for c in clusters[:3])
        scrub = _Scrub(st)
        line = f"{failed} failed of {len(loaded)} traces in {_n(len(clusters), 'failure type')}" + (
            f"; largest: {scrub(top)}" if clusters else ""
        )
        out = ClustersOut(summary=line, traces=len(loaded), failed=failed,
                          clusters=_clusters(clusters[:limit], scrub, examples))  # fmt: skip
        return _result(out)

    @tool(annotations=READ)
    def show_trace(
        trace_id: Annotated[str, Field(min_length=4, description="A trace id, or a unique prefix of one.")],
        traces: TracesArg = None,
        run_id: RunIdArg = None,
        max_chars: Annotated[int, Field(ge=200, le=50_000, description="Longest text to return.")] = 3000,
        raw: Annotated[
            bool, Field(description="Also return the whole trace, every span (redacted).")
        ] = False,
    ) -> Annotated[CallToolResult, TraceOut]:
        """One run: its input, output, verdict and a line per span (outputs trimmed), redacted like
        fiden's model calls. raw=true adds the whole trace; ask for it only when the lines are not
        enough, since traces may hold customer data."""
        st = settings()
        loaded, file = traces_of(st, traces, run_id)
        hits = [t for t in loaded if t.trace_id == trace_id] or [
            t for t in loaded if t.trace_id.startswith(trace_id)
        ]
        ids = sorted({t.trace_id for t in hits})
        if not ids:
            raise ToolError(f"no trace {trace_id} in {file}")
        if len(ids) > 1:
            raise ToolError(
                f"{trace_id} matches {len(ids)} traces ({', '.join(ids[:5])}…): give more of the id"
            )
        t = hits[-1]
        scrub = _Scrub(st)
        whole = None
        if raw:
            d = dataclasses.asdict(t)
            for item in [d, *d["spans"]]:
                item["inputs"], item["output"] = plain(item.get("inputs")), plain(item.get("output"))
            whole = scrub(json.loads(json.dumps(d, default=str)))
        verdict = {True: "passed", False: "failed", None: "unscored"}[t.passed]
        line = (
            f"trace {t.trace_id} ({t.name}) {'crashed' if t.error else verdict}, {len(t.spans)} spans, "
            + (f"{t.duration_s:.1f}s" + (f", case {t.case_id}" if t.case_id else ""))
        )
        out = TraceOut(summary=line, trace_id=t.trace_id, name=t.name, case_id=t.case_id, passed=t.passed,
                       crashed=bool(t.error), duration_s=t.duration_s, spans=len(t.spans),
                       errored_spans=len(t.errored_spans()), text=scrub(t.summary(max_chars)), raw=whole)  # fmt: skip
        return _result(out)

    # -- the issues inbox ------------------------------------------------------------------------
    def issue_store(st):
        from fiden.issues import IssueStore, IssueStoreError

        store = IssueStore(st.workdir)
        try:
            return store, store.load()
        except IssueStoreError as exc:
            raise ToolError(str(exc)) from None

    def brief(iss, scrub: _Scrub) -> IssueBrief:
        from fiden.cli.issues import caused_text, confidence_text

        st = iss.stats or {}
        return IssueBrief(id=iss.id, title=scrub(clip(iss.title, 200)), severity=iss.severity, status=iss.status,
                          trend=st.get("trend"), rate=st.get("rate"), rate_ci=list(st.get("rate_ci") or [None, None]),
                          users=st.get("users"), events=st.get("events"), tags=iss.all_tags,
                          confidence=confidence_text(iss.confidence), caused_by=caused_text(iss.caused_by or {}),
                          first_seen=_when(iss.first_seen), last_seen=_when(iss.last_seen))  # fmt: skip

    def whole(iss, scrub: _Scrub) -> dict:
        d = _jsonable(iss.to_dict())
        d["title"], d["description"] = scrub(d["title"]), scrub(d["description"])
        d["examples"] = [{**e, "detail": scrub(clip(e.get("detail") or "", 300)), "input": scrub(clip(e.get("input") or "", 200))}
                         for e in d.get("examples") or []]  # fmt: skip
        return d

    @tool(annotations=READ)
    def list_issues(
        status: Annotated[
            Literal["active", "all", "open", "acknowledged", "resolved", "regressed", "ignored"],
            Field(
                description="Which issues: active (open, acknowledged or regressed; the default) or one status."
            ),
        ] = "active",
        min_severity: Annotated[
            Literal["low", "medium", "high", "critical"] | None,
            Field(description="Only this severity and above."),
        ] = None,
        tag: Annotated[str | None, Field(description="Only issues with this tag.")] = None,
        limit: Annotated[int, Field(ge=1, le=200, description="Issues to return.")] = 20,
    ) -> Annotated[CallToolResult, IssuesOut]:
        """The Issues inbox that fiden monitor keeps: failure types and drift alarms in production traffic,
        most important first, each with its share of runs (and 95% interval), users affected, trend,
        severity, how often its failures are real to people (human-label precision, or uncalibrated) and
        the deploy its rate rose at. Reads the inbox file; computes nothing and calls no model."""
        from fiden.issues import SEVERITIES

        st = settings()
        _, s = issue_store(st)
        rows = s.ordered()
        if status != "all":
            want = ("open", "acknowledged", "regressed") if status == "active" else (status,)
            rows = [i for i in rows if i.status in want]
        if min_severity:
            rows = [i for i in rows if SEVERITIES.index(i.severity) >= SEVERITIES.index(min_severity)]
        if tag:
            rows = [i for i in rows if tag in i.all_tags]
        scrub = _Scrub(st)
        shown = [brief(i, scrub) for i in rows[:limit]]
        top = "; ".join(f"{b.id} {b.severity} {clip(b.title, 50)}" for b in shown[:3])
        line = (f"{_n(len(rows), status + ' issue' if status != 'all' else 'issue')}" + (f": {top}" if shown else "")
                if s.issues else "no issues yet: fiden monitor finds them in production traffic")  # fmt: skip
        return _result(IssuesOut(summary=line, updated_at=_when(s.updated_at), issues=shown))

    @tool(annotations=READ)
    def show_issue(
        issue_id: Annotated[str, Field(min_length=1, description="An issue id (ISS-3, or 3).")],
    ) -> Annotated[CallToolResult, IssueOut]:
        """One issue in full: its numbers over the window with intervals, the daily series, the drift
        test's alarm (and its stated false-alarm rate), confidence from human labels, the deploy it is
        associated with (the test, both builds' rates and the adjusted p), fiden blame's component or
        the command to compute it, example trace ids (read one with show_trace) and its history."""
        st = settings()
        _, s = issue_store(st)
        try:
            iss = s.find(issue_id)
        except KeyError as exc:
            raise ToolError(str(exc.args[0])) from None
        b = brief(iss, _Scrub(st))
        line = f"{iss.id} ({iss.severity}, {iss.status}): {b.title}; {b.confidence}; caused by: {b.caused_by}"
        return _result(IssueOut(summary=line, issue=whole(iss, _Scrub(st))))

    @tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                                             open_world_hint=False))  # fmt: skip
    def update_issue(
        issue_id: Annotated[str, Field(min_length=1, description="An issue id (ISS-3, or 3).")],
        action: Annotated[
            Literal["ack", "resolve", "ignore", "reopen"] | None,
            Field(
                description="ack (someone is on it), resolve (fixed: the monitor confirms or reopens it), "
                "ignore (no more alerts), reopen; or none to only add a note or tags."
            ),
        ] = None,
        note: Annotated[str | None, Field(max_length=500, description="Why; kept in its history.")] = None,
        add_tags: Annotated[list[str] | None, Field(description="Tags to add.")] = None,
        remove_tags: Annotated[list[str] | None, Field(description="Tags to remove.")] = None,
        confirm: Annotated[
            bool, Field(description="Must be true: this changes the issue for everyone reading the inbox.")
        ] = False,
    ) -> Annotated[CallToolResult, IssueOut]:
        """Change one issue's status (ack, resolve, ignore, reopen), note or tags, as a person would in
        fiden issues or fiden ui; the change is kept in its history with who made it ("mcp"). It changes
        only the local inbox file (nothing is sent anywhere) and needs confirm=true. A resolve is
        confirmed by the monitor once it sees the rate back at the reference, or the issue regresses."""
        if not confirm:
            raise ToolError("update_issue changes the inbox for everyone: call again with confirm=true")
        if not (action or note or add_tags or remove_tags):
            raise ToolError("nothing to change: give an action, a note or tags")
        from fiden.issues import IssueStoreError

        st = settings()
        store, _ = issue_store(st)
        try:
            iss = store.act(issue_id, action, "mcp", note or "", tags=add_tags or [], untag=remove_tags or [])
        except KeyError as exc:
            raise ToolError(str(exc.args[0])) from None
        except (ValueError, IssueStoreError) as exc:
            raise ToolError(str(exc)) from None
        line = f"{iss.id} is {iss.status}" + (
            f"; tags {', '.join(iss.all_tags)}" if add_tags or remove_tags else ""
        )
        return _result(IssueOut(summary=line, issue=whole(iss, _Scrub(st))))

    # -- the judge -------------------------------------------------------------------------------
    @tool(annotations=LOADS_CODE)
    def judge_audit(
        traces: TracesArg = None,
        project: ProjectArg = None,
        view: Annotated[
            str | None,
            Field(
                description="file.py:fn, a function trace -> the text your judge is given (an outside judge)."
            ),
        ] = None,
        failed_only: Annotated[bool, Field(description="Only failed verdicts.")] = False,
        limit: Annotated[int | None, Field(ge=1, description="Only the last N traces.")] = None,
        threshold: Annotated[float, Field(gt=0, le=1, description="Share of facts a view must carry.")] = 0.9,
        examples: Annotated[int, Field(ge=0, le=50)] = 5,
        confirm: LoadConfirmArg = False,
    ) -> Annotated[CallToolResult, AuditOut]:
        """Does the judge see what the agent saw? For each judged trace, compares the facts (numbers,
        ids) in the tool results and the output with the text the judge was given, and counts failed
        verdicts that cite facts the judge never saw. Needs no labels and calls no model."""
        from fiden.judge.audit import audit
        from fiden.monitor import judge_view

        st = settings()
        need_confirm(confirm, "judge_audit")
        loaded, _ = traces_of(st, traces, None)
        if failed_only:
            loaded = [t for t in loaded if t.outcome.get("passed") is False]
        if limit:
            loaded = loaded[-limit:]
        if view:
            fn = load_attr(st, view, "view")
        else:
            p = project_or_none(st, project)
            fn, _ = judge_view(st, p)
            if fn is None:
                raise ToolError("no judge view: pass view (file.py:fn, trace -> the text your judge is given), "
                                "or a project whose scorer is an fd.llm_judge")  # fmt: skip
        report = audit(loaded, fn, threshold)
        if not report.traces:
            raise ToolError("no judged traces (traces with a pass/fail outcome) to audit")
        stats = report.summary()
        scrub = _Scrub(st)
        worst = sorted((t for t in report.traces if t.blind), key=lambda t: -len(t.blind))[:examples]
        blind = [{"trace_id": t.trace_id, "facts": scrub(t.blind[:10])} for t in worst]
        line = (
            f"{stats['judged']} judged traces; "
            + (
                f"the judge sees {stats['evidence_shown_mean']:.0%} of tool-result facts on average; "
                if stats["evidence_shown_mean"] is not None
                else ""
            )
            + f"{stats['failed_blind']} of {stats['failed']} failed verdicts cite facts the judge never saw"
        )
        out = AuditOut(summary=line, judged=stats["judged"], stats=stats, blind=blind,
                       text=scrub(report.render(examples)))  # fmt: skip
        return _result(out)

    @tool(annotations=LOADS_CODE)
    def judge_agreement(
        traces: TracesArg = None,
        labels: Annotated[
            str | None, Field(description="Labels file; default: `labels` in fiden.toml.")
        ] = None,
        check: Annotated[
            str | None, Field(description="file.py:fn, the code check the label plan used, if any.")
        ] = None,
        confirm: Annotated[
            bool, Field(description="Must be true with `check`: loading the check file runs it.")
        ] = False,
    ) -> Annotated[CallToolResult, AgreementOut]:
        """How often the production judge, the reference judge (and a code check) agree with people,
        estimated over all outputs from the weighted labels of the label plan (`fiden judge plan`).
        Reads existing labels and votes; calls no model."""
        from fiden.judge import LabelStore
        from fiden.judge.triage import Plan, agreement_report, load_votes

        st = settings()
        plan = Plan.load(Path(st.workdir) / "label_plan.json")
        if plan is None:
            raise ToolError("no label plan: run `fiden judge reference` and `fiden judge plan`, then label in "
                            "`fiden review`")  # fmt: skip
        loaded, _ = traces_of(st, traces, None)
        if check:
            need_confirm(confirm, "judge_agreement with check")
        label_file = resolve(labels, st) if labels else Path(st.labels)
        report = agreement_report(
            plan,
            {t.trace_id: t for t in loaded},
            LabelStore(label_file).load(),
            load_votes(Path(st.workdir) / "reference.jsonl"),
            load_attr(st, check, "check") if check else None,
        )
        d = report.to_dict()
        parts = [f"{report.labeled} of {report.planned} planned outputs labeled"]
        parts += [
            f"{name}: {ag['value']:.0%} agreement, kappa {ag['kappa']:.2f}" if ag else f"{name}: no overlap"
            for name, ag in d["graders"].items()
        ]
        return _result(AgreementOut(summary="; ".join(parts), **d))

    # -- before spending -------------------------------------------------------------------------
    @tool(annotations=LOADS_CODE)
    def show_project(
        project: ProjectArg = None, confirm: LoadConfirmArg = False
    ) -> Annotated[CallToolResult, ProjectOut]:
        """The project's base config and its search space: the parameters a candidate may change, with
        their allowed values. A candidate for evaluate or gate is a dict of changes to the base config."""
        from fiden.evals.gate import project_fingerprint

        st = settings()
        need_confirm(confirm, "show_project")
        p = open_project(st, project)
        params = [
            _jsonable({k: v for k, v in dataclasses.asdict(x).items() if v is not None and v != ""})
            for x in p.space.params
        ]
        names = [x["name"] for x in params]
        line = f"{p.name}: {len(params)} parameters a candidate may change ({', '.join(names)}); " + (
            "; ".join(p.splits().summary()[:1])
        )
        out = ProjectOut(summary=line, name=p.name, base_config=_jsonable(p.base_config), params=params,
                         trials=p.trials, guards=[g.name for g in p.guards], splits=p.splits().summary(),
                         fingerprint=project_fingerprint(p), gate_runs=actions.gate_runs(p))  # fmt: skip
        return _result(out)

    @tool(annotations=LOADS_CODE)
    def power_check(
        project: ProjectArg = None, confirm: LoadConfirmArg = False
    ) -> Annotated[CallToolResult, PowerOut]:
        """Will a gate on this project be able to decide? From an earlier gate's base results, else the
        cached base-config runs on train and validation, else the split sizes. can_decide "no" or
        "unlikely" means no change can be certified here: add test cases instead of gating. Runs nothing."""
        st = settings()
        need_confirm(confirm, "power_check")
        check = actions.power_check(open_project(st, project))
        return _result(PowerOut(**check.to_dict()))

    @tool(annotations=LOADS_CODE)
    def optimize_dry_run(
        project: ProjectArg = None,
        rounds: Annotated[int, Field(ge=1, le=100)] = 3,
        max_candidates: Annotated[int, Field(ge=1, le=200)] = 8,
        proposers: Annotated[
            list[Literal["sweep", "reflect", "gepa", "fewshot"]] | None,
            Field(min_length=1, description="The proposers to plan for; default: sweep."),
        ] = None,
        max_runs: Annotated[int | None, Field(ge=1, description="The agent-run budget to plan with.")] = None,
        confirm: LoadConfirmArg = False,
    ) -> Annotated[CallToolResult, DryRunOut]:
        """What `fiden optimize` would cost with these settings: the most agent runs by phase, the cap the
        budget sets, per-run tokens and cost from cached runs, and whether the gate could decide at the
        end. Runs nothing and calls no model."""
        st = settings()
        need_confirm(confirm, "optimize_dry_run")
        p = open_project(st, project)
        est = actions.optimize_estimate(p, rounds=rounds, max_candidates=max_candidates, proposers=list(proposers or ["sweep"]),
                                        max_runs=max_runs, settings=st)  # fmt: skip
        runs, total, usd = est["runs_at_most"], est["agent_runs"]["max_total"], est["agent_usd_at_most"]
        if runs is None:
            line = "no run cap: the gepa and fewshot searches run until max_runs, so set one"
        elif runs < total:
            line = f"at most {runs:,} agent runs (the budget; the search could use {total:,} uncapped)"
        else:
            line = f"at most {runs:,} agent runs"
        if usd is not None:
            line += f", about ${usd:,.2f} for the agent's own calls"
        elif runs is not None:
            line += "; cost per run unknown until the base config has run (an eval on train and val)"
        line += f"; can the gate decide: {est['power']['can_decide']}"
        if est.get("too_small"):
            line += f"; {est['too_small']}"
        return _result(DryRunOut(summary=line, **est))

    # -- spending --------------------------------------------------------------------------------
    @tool(annotations=SPEND)
    def evaluate(
        candidate: CandidateArg = None,
        candidate_file: CandidateFileArg = None,
        split: Annotated[
            Literal["train", "val"], Field(description="train or val; the test split is the gate's alone.")
        ] = "val",
        repeat_failures: Annotated[
            int, Field(ge=0, le=5, description="Re-run each failing case this many more times.")
        ] = 0,
        confirm: ConfirmArg = False,
        max_runs: MaxRunsArg = None,
        project: ProjectArg = None,
    ) -> Annotated[CallToolResult, StartedOut]:
        """Score a candidate (default: the base config) on the train or validation split, in the
        background; returns a run id. show_report gives its pass rate and failure types, and
        failure_clusters / show_trace read its traces by run_id. Use it to try ideas before the gate:
        each gate on a new candidate uses up one of the test set's limited judgments, and the gate
        refuses a candidate until evaluate on val has recorded its result on the current code and
        found it no worse than the base config (on val, a candidate's run also scores the base config
        when its result is not recorded yet: the result's val_check says how they compare)."""
        st = settings()
        spend_first("evaluate", confirm)
        p = open_project(st, project)
        changes = candidate_of(candidate, candidate_file, st)
        config = full(p, changes)
        cases = p.splits()[split]
        needed = len(cases) * p.trials * (1 + repeat_failures)
        from fiden.evals import valcheck

        base_too = (split == "val" and valcheck.config_id(config) != valcheck.config_id(p.base_config)
                    and valcheck.latest(p, dict(p.base_config)) is None)  # fmt: skip
        if base_too:  # the base config on val too, for the gate's val check (usually from the cache)
            needed += len(cases) * p.trials
        spend_check("evaluate", needed, confirm, max_runs)
        scrub = _Scrub(st)

        def work(run_id: str) -> dict:
            from fiden.evals.stats import wilson

            store = TraceStore(jobs.traces_path(st.workdir, run_id))
            store.path.parent.mkdir(parents=True, exist_ok=True)
            saved: set[str] = set()

            def keep(t) -> None:
                store.save(t)
                saved.add(t.trace_id)

            run = actions.run_eval(
                p, config, split, repeat_failures=repeat_failures, on_trace=keep, run_id=run_id
            )
            store.save_all(t for t in run.traces if t.trace_id not in saved)  # cached runs
            vc = base_run = None
            if split == "val" and valcheck.config_id(config) != valcheck.config_id(p.base_config):
                base_run = actions.val_check_base(p, config)  # the base config's, when none is recorded
                vc = valcheck.check(p, config)
            base_line = (f"; the base config too, for the val check: {base_run.runs} runs made, "
                         f"{base_run.cached} cached" if base_run is not None else "")  # fmt: skip
            lo, hi = wilson(run.passed, run.n)
            clusters = [c.model_dump() for c in _clusters(run.clusters[:10], scrub, 3)]
            return {
                "summary": f"{split}: {run.passed}/{run.n} passed = {run.passed / max(run.n, 1):.1%} "
                f"(95% CI {lo:.1%}-{hi:.1%}); {_n(len(run.clusters), 'failure type')}; "
                f"{run.runs} runs made, {run.cached} cached{base_line}"
                + (f"; {vc.line()}" if vc is not None else ""),
                **({"val_check": vc.to_dict()} if vc is not None else {}),
                **(
                    {"base_runs": {"runs": base_run.runs, "cached": base_run.cached}}
                    if base_run is not None
                    else {}
                ),
                "split": split,
                "change": actions.change_of(p, config),
                "passed": run.passed,
                "n": run.n,
                "pass_rate": run.passed / run.n if run.n else None,
                "ci": [lo, hi],
                "mean": run.result.mean,
                "unscored": run.result.unscored,
                "runs": run.runs,
                "cached": run.cached,
                "failure_types": clusters,
                "errors": run.errors,
                "flaky": run.flaky,
                "repeating": run.repeating,
                "traces": str(store.path),
            }

        rec = start(
            st, "eval", {"split": split, "change": actions.change_of(p, config), "max_runs": max_runs}, work
        )
        line = (f"evaluate {rec['id']} started on {split} ({needed} runs at most); "
                f"read it with show_report(run_id={rec['id']!r}, wait_seconds=...)")  # fmt: skip
        return _result(StartedOut(summary=line, run_id=rec["id"], kind="eval", status=rec["status"],
                                  runs_at_most=needed, change=actions.change_of(p, config)))  # fmt: skip

    @tool(annotations=SPEND)
    def gate(
        candidate: CandidateArg = None,
        candidate_file: CandidateFileArg = None,
        confirm: ConfirmArg = False,
        max_runs: MaxRunsArg = None,
        expected_fingerprint: Annotated[
            str | None,
            Field(
                description="The test-set fingerprint to hold the gate to (default: run.json beside the file)."
            ),
        ] = None,
        sequential: Annotated[
            bool,
            Field(
                description="Stop as soon as the evidence is clear either way (a group-sequential sign test at "
                "the same alpha). Default false: stop only once the fixed gate's verdict is certain."
            ),
        ] = False,
        skip_val_check: Annotated[
            bool,
            Field(
                description="Gate a candidate with no recorded validation result on this code, or a worse one than "
                "the base config's. Default false: the gate refuses such a candidate before it spends a look, "
                'and says to run evaluate(split="val") first. Recorded with the verdict.'
            ),
        ] = False,
        project: ProjectArg = None,
    ) -> Annotated[CallToolResult, StartedOut]:
        """The held-out gate: base config against the candidate on the test cases and every guard suite,
        in the background; returns a run id for show_report. Cached base runs are reused, and the
        candidate's test groups run in batches that stop once the verdict is certain. The result is a
        verdict and a coarse reason, nothing more: ACCEPTED (the only one that supports claiming an
        improvement), REJECTED or INCONCLUSIVE. Every gate uses up one of the test set's limited
        queries, so gate a candidate once, after evaluating it on validation: by default the gate refuses,
        spending nothing, a candidate without a recorded evaluate(split="val") result on this code, or whose
        validation mean is below the base config's (skip_val_check=true overrides that, on the record)."""
        from fiden.evals import valcheck
        from fiden.sealed.gate import coarse, request

        st = settings()
        spend_first("the gate", confirm)
        p = open_project(st, project)
        changes = candidate_of(candidate, candidate_file, st)
        config = full(p, changes)
        change = actions.change_of(p, config)
        if not change:
            raise ToolError("the candidate changes nothing in the base config: there is nothing to gate")
        expected = expected_fingerprint or (
            actions.fingerprint_beside(resolve(candidate_file, st)) if candidate_file else None
        )
        sealed = p.sealed is not None
        try:  # before anything runs: a refused gate spends no look
            vc = valcheck.require(p, config, skip=skip_val_check, mcp=True,
                                  looks=valcheck.sealed_looks(st) if sealed else "", sealed=sealed)  # fmt: skip
        except valcheck.ValCheckRefused as exc:
            raise ToolError(str(exc)) from None
        needed = actions.gate_runs(p)
        spend_check("the gate", needed, confirm, max_runs)

        def work(run_id: str) -> dict:
            if sealed:  # in the sealed gate's own process: this one never holds a held-out case
                v = request(st, mode="config", project=project, candidate=change, max_runs=max_runs, run_id=run_id,
                            early_stop="sequential" if sequential else "exact")  # fmt: skip
                return {**v.to_dict(), "change": change, "summary": v.line(), "val_check": vc.to_dict()}
            run = actions.run_gate(p, config, expected_fingerprint=expected, run_id=run_id,
                                   early_stop="sequential" if sequential else "exact",
                                   policy=GatePolicy.from_settings(st))  # fmt: skip
            verdict, reason, message = coarse(run)
            line = f"{verdict}: {reason.replace('_', ' ')}: {message}"
            return {"verdict": verdict, "reason": reason, "message": message, "change": change, "sealed": False,
                    "summary": line, "val_check": vc.to_dict()}  # fmt: skip

        params = {
            "change": change,
            "max_runs": max_runs,
            "expected_fingerprint": expected,
            "sequential": sequential,
            "skip_val_check": skip_val_check,
        }
        rec = start(st, "gate", params, work)
        line = (f"gate {rec['id']} started ({needed} runs at most); "
                f"read the verdict with show_report(run_id={rec['id']!r}, wait_seconds=...)")  # fmt: skip
        return _result(StartedOut(summary=line, run_id=rec["id"], kind="gate", status=rec["status"],
                                  runs_at_most=needed, change=change))  # fmt: skip

    return server


def _version() -> str:
    from fiden import __version__

    return __version__


def serve(settings_path: str | None = None, transport: str = "stdio", host: str = "127.0.0.1",
          port: int = 8000, token: str | None = None) -> None:  # fmt: skip
    """Run the server: stdio for a local coding agent (the default), or streamable HTTP. Over HTTP
    it listens on loopback by default; any other address needs `token`, a bearer token every request
    must carry (`Authorization: Bearer <token>`). A token on loopback is checked too."""
    server = build_server(settings_path)
    if transport == "stdio":
        server.run()
        return
    if host not in LOOPBACK and not token:
        raise ValueError(
            f"fiden mcp on {host} would let anyone who can reach it run the project's code: pass a bearer "
            "token (--token-env NAME, a variable holding a long random secret), or listen on 127.0.0.1"
        )
    if not token:
        server.run(transport="streamable-http", host=host, port=port)
        return
    import uvicorn

    app = bearer_auth(server.streamable_http_app(host=host), token)
    uvicorn.run(app, host=host, port=port, log_level="warning")


def bearer_auth(app, token: str):
    """An ASGI app that answers 401 to any HTTP request without `Authorization: Bearer <token>`."""
    import hmac

    expected = f"Bearer {token}".encode()

    async def guarded(scope, receive, send):
        if scope["type"] == "http":
            got = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(got, expected):
                body = b'{"error": "missing or wrong bearer token"}'
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json"), (b"www-authenticate", b"Bearer"),
                                        (b"content-length", str(len(body)).encode())]})  # fmt: skip
                await send({"type": "http.response.body", "body": body})
                return
        await app(scope, receive, send)

    return guarded
