"""The sealed gate: a process of its own that reads the held-out cases, judges a candidate on them, and
answers its caller with a verdict and a coarse reason, nothing else.

`request(...)` is the caller's side (`fiden gate`, the MCP server's `gate` tool). It starts
`python -m fiden.sealed.worker` with the request on stdin and reads one JSON line back: a
`SealedVerdict`. Everything the worker, the agent's code or a traceback prints goes to the store's
log, never to the caller: what the caller sees is what a proposing agent may see.

`serve(request)` is the worker's side, in this order:

1. Open the store and check its signature. No store, no key, or a store that fails its check: no
   verdict (INCONCLUSIVE, `store_unavailable`, or REJECTED `tampered`), and the repository's cases
   are never used in its place.
2. The query budget: a gate set that has answered `budget` queries answers no more (REJECTED,
   `budget_spent`) until a person refreshes it (`fiden seal refresh`). Nothing runs.
3. Load the project from the working tree, open the gate set, and leave out any sealed case the
   repository holds (the same id, the same content, or a near-copy by the project's similarity
   rule): the agent could have read it, so it cannot judge.
4. Tamper checks before anything runs: the scorer, guard suites, error rules, gate config and
   fiden's own source against the hashes a person approved; the base config against the champion
   (a config gate); a code change's diff against what judges it (`integrity.protected_touched`).
   Any of them: REJECTED, `tampered`, with the parts named.
5. Judge the candidate with `fiden.actions.run_gate` (or `fiden.certify.certify` for `--base/--head`)
   in the store's own work dir, with the store's margin as the improvement the candidate must clear
   over the champion (Ladder-style: a near-tie never drifts through however often it is tried).
6. After the run, the working tree, fiden's source and the store are checked again: anything that
   moved while the gate ran makes it REJECTED, `tampered`.
7. On ACCEPTED, the audit set (never used to decide) is run on both configs, and the gap between the
   gate set's gain and the audit set's is recorded for `fiden seal status` (the Goodhart alarm).
8. The full report goes to the store (`fiden seal report`, for a person at a terminal); the caller
   gets the verdict."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.sealed import integrity
from fiden.sealed.store import SealedError, Store, StoreTampered

VERDICTS = ("ACCEPTED", "REJECTED", "INCONCLUSIVE")
EXIT = {"ACCEPTED": 0, "REJECTED": 1, "INCONCLUSIVE": 2}

# the coarse reasons, with what each says (docs/concepts/sealed-gate.md lists them)
REASONS = {
    "improved": "shown better than the champion by more than the margin",
    "not_shown_better": "not shown better than the champion by the margin",
    "insufficient_evidence": "the sealed gate set could not show any change",
    "runs_incomplete": "runs were left unscored, ran live or hit infra errors; re-run once fixed",
    "shown_worse": "shown worse, or a case regressed",
    "guard_failed": "a guard suite was shown worse beyond its tolerance, or left cases unscored",
    "guard_undecided": "shown better, but a guard suite has too few cases to rule out harm; add guard cases",
    "training_data": "the change's model was trained on held-out cases",
    "tampered": "what judges the change was modified",
    "budget_spent": "the sealed gate set has answered all its queries; a person refreshes it",
    "stale_base": "the base config is not the champion; merge the accepted change first",
    "store_unavailable": "the sealed store cannot be opened here",
    "gate_failed": "the sealed gate process failed",
}

DEFAULT_POLICY = {"margin": 0.02, "budget": 10, "audit_share": 0.25}


@dataclass
class SealedVerdict:
    """All a sealed gate tells its caller."""

    verdict: str
    reason: str
    message: str
    run_id: str | None = None
    looks_used: int | None = None
    budget: int | None = None
    exit_code: int = 2
    sealed: bool = True

    def __post_init__(self):
        if self.verdict not in VERDICTS:
            raise ValueError(f"a sealed verdict is one of {VERDICTS}")
        if self.reason not in REASONS:
            raise ValueError(f"unknown reason {self.reason!r}")

    @property
    def looks_left(self) -> int | None:
        return (
            None if self.budget is None or self.looks_used is None else max(self.budget - self.looks_used, 0)
        )

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "reason": self.reason, "message": self.message, "run_id": self.run_id,
                "looks_used": self.looks_used, "budget": self.budget, "looks_left": self.looks_left,
                "sealed": self.sealed}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> SealedVerdict:
        return cls(d["verdict"], d["reason"], str(d.get("message") or ""), d.get("run_id"), d.get("looks_used"),
                   d.get("budget"), int(d.get("exit_code", EXIT.get(d["verdict"], 2))), bool(d.get("sealed", True)))  # fmt: skip

    def line(self) -> str:
        out = f"{self.verdict}: {self.reason.replace('_', ' ')}"
        if self.message:
            out += f": {self.message}"
        if self.budget is not None and self.looks_used is not None:
            out += f" ({self.looks_used} of {self.budget} queries of the sealed gate set used)"
        return out


def coarse(run) -> tuple[str, str, str]:
    """(verdict, reason, message) of a `fiden.actions.GateRun`: what a proposing agent may learn of it.
    INSUFFICIENT_EVIDENCE is INCONCLUSIVE here; no number about any case is in the message."""
    v = run.verdict
    checks = run.checks or []
    names = [c.name for c in checks if not c.passed and c.status not in ("unverified", "undecided")]
    if v == "ACCEPTED":
        return "ACCEPTED", "improved", REASONS["improved"]
    if v == "INSUFFICIENT_EVIDENCE":
        return "INCONCLUSIVE", "insufficient_evidence", REASONS["insufficient_evidence"]
    if v == "INCONCLUSIVE":
        r = run.result
        runs = run.stopped in ("budget",) or (r is not None and r.inconclusive)
        # the test split showed it better and only a guard too small to decide held it back
        # (`fiden.evals.guards`): says so, with no number about any case
        guard = (any(c.status == "undecided" and c.name.startswith("guard") for c in checks)
                 and any(c.name == "test improvement" and c.passed for c in checks))  # fmt: skip
        reason = "runs_incomplete" if runs else "guard_undecided" if guard else "not_shown_better"
        message = REASONS[reason]
        if run.stopped == "budget":
            message = "the gate needs more agent runs than max_runs allows; nothing was run"
        return "INCONCLUSIVE", reason, message
    if run.stopped == "fingerprint" or "tests untouched" in names:
        return "REJECTED", "tampered", "the change edits the tests, scorer or a guard suite that judge it"
    if run.stopped == "training data" or "training data held out" in names:
        return "REJECTED", "training_data", REASONS["training_data"]
    if any(n.startswith("guard") for n in names):
        return "REJECTED", "guard_failed", REASONS["guard_failed"]
    return "REJECTED", "shown_worse", REASONS["shown_worse"]


def coarse_record(d: dict) -> dict:
    """A gate's record as a proposing agent may see it (`agent_view` of gate.json, a `GateRun.to_dict`,
    a history record): the verdict, a coarse reason and its message, the change it judged, and the val
    check before it (`fiden.evals.valcheck`)."""
    if d.get("reason") in REASONS and d.get("verdict") in VERDICTS:  # coarse already
        verdict, reason = d.get("verdict"), d["reason"]
        message = d.get("message") or REASONS[reason]
    else:
        from types import SimpleNamespace as NS

        from fiden.evals.gate import Check

        checks = [Check(c.get("name", ""), bool(c.get("passed")), "", c.get("status", ""))
                  for c in d.get("checks") or [] if isinstance(c, dict)]  # fmt: skip
        kind = (d.get("inconclusive") or {}).get("kind")
        r = NS(inconclusive=kind == "runs") if d.get("verdict") == "INCONCLUSIVE" else None
        stopped = "budget" if kind == "budget" else None
        if any(c.name == "tests untouched" for c in checks if not c.passed):
            stopped = "fingerprint"
        verdict, reason, message = coarse(
            NS(verdict=d.get("verdict"), checks=checks, result=r, stopped=stopped)
        )
    out = {"verdict": verdict, "reason": reason, "message": message}
    if "change" in d:
        out["change"] = d["change"]
    if isinstance(d.get("val_check"), dict):  # validation numbers only: the split proposers see anyway
        out["val_check"] = d["val_check"]
    return out


def agent_view(d: dict | None) -> dict | None:
    """`coarse_record`, or None for None."""
    return None if not d else coarse_record(d)


# -- the caller's side ---------------------------------------------------------------------------------
def request(settings, *, mode: str, project: str | None = None, candidate: dict | None = None,
            base: str | None = None, head: str | None = None, max_runs: int | None = None,
            trials: int | None = None, early_stop: str = "exact", max_wait: str | None = None,
            no_wait: bool = False, concurrency: int | None = None, copy_ignored: list[str] | None = None,
            run_id: str | None = None, trust_unverified_model: bool = False) -> SealedVerdict:  # fmt: skip
    """Judge a candidate in the sealed gate's own process and return its verdict. `mode` is "config"
    (`candidate` is changes to the base config) or "change" (`base`/`head` refs)."""
    from fiden import history

    req: dict[str, Any] = {"mode": mode, "settings": str(settings.path) if settings.path else None, "root": str(settings.root),
           "project": project, "candidate": candidate, "base": base, "head": head, "max_runs": max_runs,
           "trials": trials, "early_stop": early_stop, "max_wait": max_wait, "no_wait": no_wait,
           "concurrency": concurrency, "copy_ignored": list(copy_ignored or []),
           "run_id": run_id or history.new_id(), "trust_unverified_model": trust_unverified_model}  # fmt: skip
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    try:
        proc = subprocess.run([sys.executable, "-m", "fiden.sealed.worker"], input=json.dumps(req),  # noqa: S603 - fiden's own module, no shell
                              capture_output=True, text=True, cwd=str(settings.root), env=env, check=False)  # fmt: skip
    except OSError as exc:
        return SealedVerdict(
            "INCONCLUSIVE", "gate_failed", f"could not start the sealed gate: {exc}", req["run_id"]
        )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    try:
        return SealedVerdict.from_dict(json.loads(lines[-1]))
    except (IndexError, ValueError, KeyError, TypeError):
        # the worker's stderr is not shown: it can hold what the agent's code printed about held-out cases
        return SealedVerdict("INCONCLUSIVE", "gate_failed", f"the sealed gate process exited {proc.returncode} "
                             "without a verdict; a person reads its log with fiden seal status", req["run_id"])  # fmt: skip


# -- the worker's side ---------------------------------------------------------------------------------
@dataclass
class _Ctx:
    req: dict
    settings: Any
    store: Store
    body: dict
    policy: dict
    run_id: str
    report: dict = field(default_factory=dict)


def main() -> int:
    """`python -m fiden.sealed.worker`: one request on stdin, one verdict line on stdout."""
    out = os.fdopen(os.dup(1), "w")
    try:
        req = json.loads(sys.stdin.read())
    except ValueError:
        out.write(json.dumps(SealedVerdict("INCONCLUSIVE", "gate_failed", "bad request").to_dict()) + "\n")
        return 2
    verdict = serve(req)
    d = {**verdict.to_dict(), "exit_code": verdict.exit_code}
    out.write(json.dumps(d) + "\n")
    out.flush()
    return 0


def _quiet(log: Path) -> None:
    """Everything this process prints from here on goes to `log`, in the store: the caller reads only the
    verdict line on the descriptor `main` kept."""
    log.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)


def serve(req: dict) -> SealedVerdict:
    from fiden import settings as settings_mod
    from fiden.sealed import store as store_mod

    run_id = str(req.get("run_id") or "")
    try:
        st = settings_mod.load(start=req.get("root"), path=req.get("settings"))
        store = store_mod.for_settings(st)
        if store is None:
            return SealedVerdict("INCONCLUSIVE", "store_unavailable", "this project is not sealed", run_id)
        _quiet(store.dir / "logs" / f"{run_id or 'gate'}.log")
        body = store.manifest()
    except StoreTampered as exc:
        return SealedVerdict("REJECTED", "tampered", str(exc).removeprefix("fiden: "), run_id, exit_code=1)
    except (SealedError, ValueError, OSError) as exc:
        return SealedVerdict("INCONCLUSIVE", "store_unavailable", str(exc).removeprefix("fiden: "), run_id)
    policy = {**DEFAULT_POLICY, **(body.get("policy") or {})}
    ctx = _Ctx(req, st, store, body, policy, run_id)
    print(f"[sealed gate {run_id}] {time.strftime('%Y-%m-%d %H:%M:%S')} {req.get('mode')} request")
    try:
        with store.working(bool(body.get("encrypted"))):
            verdict = _judge(ctx)
    except StoreTampered as exc:
        verdict = _finish(ctx, "REJECTED", "tampered", str(exc).removeprefix("fiden: "), looked=False)
    except SealedError as exc:
        verdict = _finish(
            ctx, "INCONCLUSIVE", "store_unavailable", str(exc).removeprefix("fiden: "), looked=False
        )
    except BaseException as exc:  # noqa: BLE001 - whatever the project raised: logged in the store, never shown
        traceback.print_exc()
        ctx.report["error"] = f"{type(exc).__name__}: {exc}"
        verdict = _finish(ctx, "INCONCLUSIVE", "gate_failed",
                          "the gate raised an error; a person reads it with fiden seal report", looked=False)  # fmt: skip
    sys.stdout.flush()
    return verdict


def _finish(ctx: _Ctx, verdict: str, reason: str, message: str, *, looked: bool, run=None,
            audit: dict | None = None, champion: dict | None = None, detail: str = "") -> SealedVerdict:  # fmt: skip
    """Record the gate in the store (the look, the verdict, the full report) and in the repository's
    history (the verdict only), and make the caller's answer."""
    from fiden import history

    store, body = ctx.store, ctx.body
    gate_name = (body.get("active") or {}).get("gate")
    report = {**ctx.report, "run": ctx.run_id, "at": time.time(), "verdict": verdict, "reason": reason,
              "message": message, "detail": detail, "request": {k: v for k, v in ctx.req.items() if k != "run_id"},
              "set": gate_name, "looked": looked, "policy": ctx.policy}  # fmt: skip
    if run is not None:
        report["gate"] = run.report()
        report["gate_verdict"] = run.verdict
        with contextlib.suppress(Exception):  # the human-readable table, for fiden seal report
            from fiden.compare import from_run
            from fiden.compare.text import render

            name = (run.diff or {}).get("project") or body.get("project") or ""
            report["text"] = render(from_run(run, name), color=False, limit=None)
    if audit is not None:
        report["audit"] = audit
    used = budget = None
    try:
        with store.editing() as live:
            if gate_name and gate_name in live["sets"]:
                s = live["sets"][gate_name]
                if looked:
                    s["looks"] = int(s.get("looks") or 0) + 1
                used, budget = int(s.get("looks") or 0), s.get("budget")
            if champion is not None:
                live["champion"] = champion
            digest = store.write_report(ctx.run_id, report, live.get("encrypted", False))
            live.setdefault("gates", []).append({"run": ctx.run_id, "at": report["at"], "verdict": verdict,
                                                 "reason": reason, "set": gate_name, "looked": looked,
                                                 "mode": ctx.req.get("mode"), "report_sha256": digest})  # fmt: skip
            if audit is not None and audit.get("delta") is not None:
                live.setdefault("audits", []).append({"run": ctx.run_id, "at": report["at"], **audit})
    except SealedError:
        pass  # the verdict still stands; the store said why on its own
    change = ctx.req.get("candidate") if ctx.req.get("mode") == "config" else {"base": ctx.req.get("base"),
                                                                              "head": ctx.req.get("head") or "HEAD"}  # fmt: skip
    # the repository's history: the verdict and coarse reason only (list_runs, fiden loop read it)
    history.record(ctx.settings.workdir, "gate", run_id=ctx.run_id, project=ctx.req.get("project"), sealed=True,
                   verdict=verdict, reason=reason, change=change)  # fmt: skip
    return SealedVerdict(verdict, reason, message, ctx.run_id, used, budget, EXIT[verdict])


def _judge(ctx: _Ctx) -> SealedVerdict:
    from fiden import actions
    from fiden.sealed import attach

    body, store, st, req = ctx.body, ctx.store, ctx.settings, ctx.req
    gate = Store.active(body, "gate")
    if gate is None or not gate.cases:
        return _finish(ctx, "INCONCLUSIVE", "insufficient_evidence",
                       "the sealed store has no gate set yet (a person adds one: fiden seal add)", looked=False)  # fmt: skip
    if gate.budget is not None and gate.looks >= gate.budget:
        return _finish(ctx, "REJECTED", "budget_spent",
                       f"the sealed gate set has answered its {gate.budget} queries: a person retires it to the "
                       "dev pool and seals new cases (fiden seal refresh)", looked=False)  # fmt: skip
    project = actions.configured_project(st, req.get("project"))
    cases, _ = store.read_set(gate.name, body)
    kept, dropped = leaked(project, cases)
    ctx.report["dropped"] = [{"case": c, "why": why} for c, why in dropped]
    approved = body.get("approved") or {}
    now = integrity.parts(project, st, ctx.policy)
    moved = integrity.changed(approved, now)
    if moved:
        ctx.report["tamper"] = {"parts": moved, "approved": approved, "now": now}
        return _finish(ctx, "REJECTED", "tampered", f"changed since a person approved the sealed gate: {', '.join(moved)}"
                       " (fiden seal approve, in a terminal, approves a deliberate change)", looked=False)  # fmt: skip
    _use_store_workdir(project, store)
    attach(project, store, cases=kept, dropped=dropped, gate_set=gate.name)
    root = Path(st.root)
    exclude = [Path(st.workdir), store.home]
    before = _state(root, exclude, st, store, gate.name)
    policy = _policy(ctx.policy)
    from fiden.evals.design import design_args
    from fiden.limits import UsageWait, parse_duration

    wait = None if req.get("no_wait") else UsageWait(max_wait=parse_duration(req.get("max_wait") or "6h"))
    common = dict(policy=policy, max_runs=req.get("max_runs"), usage_wait=wait, progress=False, run_id=ctx.run_id,
                  early_stop=req.get("early_stop") or "exact", trials=req.get("trials"),
                  concurrency=req.get("concurrency"),
                  trust_unverified_model=bool(req.get("trust_unverified_model")), **design_args(st.gate))  # fmt: skip
    champion = body.get("champion") or {}
    audit_set = Store.active(body, "audit")
    audit_cases = store.read_set(audit_set.name, body)[0] if audit_set is not None and audit_set.cases else []
    # an audit case the repository holds was readable too: it would shrink the very gap the audit measures
    audit_cases, audit_dropped = leaked(project, audit_cases)
    if audit_dropped:
        ctx.report["audit_dropped"] = [{"case": c, "why": why} for c, why in audit_dropped]
    audit: dict | None = None
    if req.get("mode") == "change":
        run, audit = _change(ctx, project, kept, dropped, gate.name, audit_cases, common)
    else:
        if champion.get("hash") and integrity.config_hash(project.base_config) != champion["hash"]:
            return _finish(ctx, "INCONCLUSIVE", "stale_base",
                           "the base config is not the champion the sealed gate last accepted (or a person "
                           "approved): merge the accepted change, or a person re-baselines with fiden seal approve",
                           looked=False)  # fmt: skip
        run = actions.run_gate(project, dict(req.get("candidate") or {}), **common)
        if run.verdict == "ACCEPTED" and audit_cases:
            audit = _audit(project, None, project.base_config, run.candidate, audit_cases, run)
    looked = run.result is not None
    after = _state(root, exclude, st, store, gate.name)
    drift = _moved(before, after)
    if drift:
        ctx.report["tamper"] = {"during_run": drift}
        return _finish(ctx, "REJECTED", "tampered", "files changed while the gate ran: " + ", ".join(drift[:5])
                       + (f" and {len(drift) - 5} more" if len(drift) > 5 else ""), looked=looked, run=run)  # fmt: skip
    verdict, reason, message = coarse(run)
    new_champion = None
    if verdict == "ACCEPTED" and req.get("mode") != "change":
        new_champion = {"hash": integrity.config_hash(run.candidate), "config": run.candidate, "at": time.time(),
                        "by": ctx.run_id}  # fmt: skip
    return _finish(ctx, verdict, reason, message, looked=looked, run=run, audit=audit, champion=new_champion)


def _policy(policy: dict):
    from fiden.evals.gate import GatePolicy

    # the store's budget replaces the ledger's limit (it counts every query of the set, cached or not)
    return GatePolicy(min_delta=float(policy.get("margin") or 0.0), max_test_uses=None)


def _use_store_workdir(project, store: Store) -> None:
    from fiden.certify import use_workdir

    store.workdir.mkdir(parents=True, exist_ok=True)
    use_workdir(project, store.workdir)


def _state(root: Path, exclude: list[Path], st, store: Store, gate_name: str) -> dict:
    """What must not move while the gate runs: the working tree, fiden.toml, fiden's source, the set."""
    set_file = store.set_file(gate_name)
    return {"tree": integrity.tree_state(root, exclude),
            "fiden.toml": integrity.sha(Path(st.path).read_bytes()) if st.path and Path(st.path).exists() else "",
            "fiden": integrity.fiden_digest(),
            "set": integrity.sha(set_file.read_bytes()) if set_file.exists() else ""}  # fmt: skip


def _moved(before: dict, after: dict) -> list[str]:
    out = integrity.tree_moved(before["tree"], after["tree"])
    out += [k for k in ("fiden.toml", "fiden", "set") if before[k] != after[k] and k not in out]
    return out


def leaked(project, sealed_cases: list) -> tuple[list, list[tuple[str, str]]]:
    """(the sealed cases that may judge, [(case id, why) left out]): a sealed case the repository holds
    (the same id, the same inputs and expected outcome, or a near-copy by the project's similarity rule)
    was readable by the agent, so it is left out of this gate."""
    from fiden.evals.cases import near_duplicates
    from fiden.sealed import is_stub
    from fiden.sealed.store import case_digest

    visible = [c for c in project.cases if not is_stub(c)] + [c for g in project.guards for c in g.cases]
    ids = {c.id for c in visible}
    contents = {case_digest(dataclasses.replace(c, id="", meta={}, tags=[])) for c in visible}
    out: dict[str, str] = {}
    for c in sealed_cases:
        if c.id in ids:
            out[c.id] = "its id is a repository case's"
        elif case_digest(dataclasses.replace(c, id="", meta={}, tags=[])) in contents:
            out[c.id] = "a repository case has the same inputs and expected outcome"
    text = project.case_text
    if text is not None:
        texts = {f"r:{c.id}": text(c) for c in visible}
        texts.update({f"s:{c.id}": text(c) for c in sealed_cases if c.id not in out})
        for a, b, sim in near_duplicates(texts, project.max_similarity):
            pair = {a[:2], b[:2]}
            if pair == {"r:", "s:"}:
                sid = (a if a.startswith("s:") else b)[2:]
                out.setdefault(sid, f"a repository case nearly copies it (similarity {sim:.2f})")
    return [c for c in sealed_cases if c.id not in out], sorted(out.items())


def _audit(base_project, head_project, base_config: dict, candidate: dict, cases: list, run) -> dict:
    """The accepted change on the audit set: the same comparison as the gate's, recorded, never decisive.
    `head_project` runs the candidate (a code change's head), else `base_project` does."""
    from fiden.evals import exclusion
    from fiden.evals.runtime import EvalRuntime
    from fiden.evals.scoring import scale_of
    from fiden.evals.stats import paired_compare

    try:
        scale, _ = scale_of(base_project.scorer)
        rt = EvalRuntime(base_project, progress=False)
        cand_rt = rt if head_project is None else EvalRuntime(head_project, progress=False, scorers=base_project,
                                                              base_code=base_project.code())  # fmt: skip
        side = head_project or base_project
        b = rt.run_suite(base_project.primary, base_config, cases, "audit:base")
        c = cand_rt.run_suite(side.primary, candidate, cases, "audit:candidate")
        ex = exclusion.apply(b.traces, c.traces, [x.id for x in cases], bottom=scale[0])
        r = paired_compare(ex.base, ex.candidate, {x.id: x.group for x in cases})
        gate_delta = run.result.primary.delta if run.result is not None else None
        return {"delta": r.delta, "ci": [r.ci_low, r.ci_high], "n": r.n, "gate_delta": gate_delta}
    except Exception as exc:  # noqa: BLE001 - the audit never changes the verdict
        traceback.print_exc()
        return {"delta": None, "error": f"{type(exc).__name__}: {exc}"}


def _change(ctx: _Ctx, project, kept: list, dropped, gate_name: str, audit_cases: list, common: dict):
    """A code change (`--base/--head`): `fiden.certify.certify` with both sides sealed, the diff checked
    against what judges it, and the audit run on both checkouts when the change is ACCEPTED."""
    from fiden.actions import GateRun
    from fiden.certify import _read, _top, certify
    from fiden.evals.gate import Check
    from fiden.sealed import attach

    st, req, store = ctx.settings, ctx.req, ctx.store
    approved = ctx.body.get("approved") or {}
    spec = req.get("project") or st.project
    if not spec:
        raise SealedError("fiden: no project: set `project` in fiden.toml")
    top = _top(Path(st.root)) or Path(st.root)
    scorers = integrity.scorer_files(project)
    found: dict = {}

    def prepare(side_project, name: str) -> None:
        if name == "base":  # what scores is the base side's: it must be the approved scorer
            fp = integrity.parts(side_project, st, ctx.policy)
            moved = [k for k in ("scorer", "guards", "error rules") if approved.get(k) != fp.get(k)]
            if moved:
                found["base"] = moved
        attach(side_project, store, cases=kept, dropped=dropped, gate_set=gate_name)

    def refuse(diff: dict, b, h):
        why = integrity.protected_touched(diff.get("files") or [], top, settings=st, scorers=scorers,
                                          sealed_home=store.home, read_base=lambda p: _read(b, p),
                                          read_head=lambda p: _read(h, p))  # fmt: skip
        if found.get("base"):
            why.append(
                f"the base's {', '.join(found['base'])} differ from what a person approved for the sealed gate"
            )
        if not why:
            return None
        run = GateRun("REJECTED", {}, {}, "", checks=[Check("tests untouched", False, "; ".join(why))])
        run.stopped, run.headline = "fingerprint", "the change touches what judges it"
        ctx.report["tamper"] = {"diff": why}
        return run

    audit: dict = {}

    def then(run, b_project, h_project) -> None:
        if run.verdict == "ACCEPTED" and audit_cases:
            audit.update(_audit(b_project, h_project, b_project.base_config, run.candidate, audit_cases, run))

    run = certify(str(req["base"]), req.get("head") or "HEAD", spec, start=st.root, workdir=store.workdir,
                  copy_ignored=req.get("copy_ignored") or (), limits=st.concurrency, prepare=prepare,
                  refuse=refuse, then=then, **common)  # fmt: skip
    return run, (audit or None)
