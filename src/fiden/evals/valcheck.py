"""The val check: a candidate config's result on the validation split, before a gate spends a look on it.

A gate's looks at the test set are scarce (a sealed gate set answers `budget` queries, 10 by
default; an unsealed test set `GatePolicy.max_test_uses`), and validation is free of them. So `fiden
gate --candidate` and the MCP `gate` tool refuse, by default, to judge a config whose validation
result this project has not recorded, or whose result is worse than the base config's: the first is
a look spent blind, the second one a gate most likely rejects. `--skip-val-check` (MCP:
`skip_val_check=true`) gates it anyway, and gate.json records that it did.

What counts as a recorded result: one side of the comparison is a config on a code version, scored on
the whole validation split as it is now. Its key is

- the config, as the result cache reads it (`fiden.provenance.config_identity`);
- the code version the runs are keyed on (`Project.code()`): an edit to the agent's code or prompts
  is a new version, whose earlier results say nothing about it;
- the validation split's fingerprint: its cases (ids, inputs, expected outcomes) and the scorer.

`fiden eval --split val` (and MCP `evaluate` on val) records every full validation run here, and
scores the base config too when a candidate is evaluated and the base's result is not recorded (its
runs usually come from the result cache). `fiden optimize` (and `fiden loop`, which runs it)
records the base config and the best candidate it found, so `fiden gate --candidate` on what it
wrote passes. Records are kept in the work dir's `val_evals.jsonl`, one line each.

A candidate is worse when its mean validation score is below the base config's on the same cases;
a tie passes. The check is advice for whoever proposes changes, not a verdict: its numbers come from
the validation split, which proposers see anyway.

It does not apply where it cannot: a project with no validation split (`fiden doctor` says so), a
code change (`fiden gate --base/--head`: `fiden eval` scores one checkout, not a change between
two), a component gate (`--component`), a gate continued on added evidence (`--continue`: its
look is already spent), and an unsealed re-gate of a candidate that had a look at the test set
already (it carries that verdict, re-reads those runs or spends the alpha left, opening no fresh
look). `fiden optimize`'s own gate judges what its validation chose and is not asked. A sealed gate
is checked every time: each one spends a query."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fiden import jsonl
from fiden.errors import Refused

LEDGER = "val_evals.jsonl"
FLAG = "--skip-val-check"
MCP_FLAG = "skip_val_check=true"


class ValCheckRefused(Refused):
    """A gate refused before it spent a look: the candidate has no recorded validation result, or a
    worse one than the base config's. The message says what to run first."""


def config_id(config: dict) -> str:
    """A config as the result cache reads it (a `local:` model counts as the weights it serves)."""
    from fiden.provenance import config_identity, config_json

    return hashlib.sha256(config_json(config_identity(config)).encode()).hexdigest()[:16]


def val_fingerprint(project) -> str | None:
    """The validation split's cases (id, inputs and expected outcome: not `meta`, which holds the
    split's own bookkeeping) and the scorer; None when the project has no validation split."""
    from fiden.evals.gate import scorer_text
    from fiden.provenance import config_json

    val = list(project.splits().val)
    if not val:
        return None
    h = hashlib.sha256()
    for c in sorted(val, key=lambda c: c.id):
        h.update(config_json([c.id, c.inputs, c.expected]).encode())
    h.update(scorer_text(project.scorer).encode())
    return h.hexdigest()[:16]


def key(project, config: dict) -> dict:
    """What a recorded validation result of `config` must match to count for it now."""
    return {"config": config_id(config), "code": project.code(), "val": val_fingerprint(project)}


def _ledger(project) -> Path:
    return Path(project.workdir) / LEDGER


def record(project, config: dict, result, source: str) -> dict | None:
    """Record `result` (a `RunResult` of `config` on the validation split) when it covers the whole
    split and scored any of it; returns the record, or None when it was not written (partial, nothing
    scored, no split, unwritable)."""
    val = list(project.splits().val)
    if not val or result is None:
        return None
    ran = {t.case_id for t in result.traces}
    if not {c.id for c in val} <= ran:
        return None
    scored = result.scored
    if not scored:  # nothing could be run or scored (a usage limit, an outage): it says nothing
        return None
    rec = {"at": time.time(), "source": source, **key(project, config), "n": len(scored),
           "cases": len(val), "mean": result.mean, "passed": sum(1 for t in scored if t.passed)}  # fmt: skip
    try:
        jsonl.append(_ledger(project), rec)
    except OSError:  # writing never fails the run it records
        return None
    return rec


def latest(project, config: dict) -> dict | None:
    """The newest recorded validation result of `config` that counts for it now, or None."""
    import json

    path = _ledger(project)
    if not path.exists():
        return None
    want = key(project, config)
    if want["val"] is None:
        return None
    found = None
    for line in jsonl.lines(path):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if all(rec.get(k) == v for k, v in want.items()):
            found = rec
    return found


@dataclass
class ValCheck:
    """The val check of one gate. `status`: passed, missing (no recorded result for the candidate),
    missing_base (none for the base config), worse, no_val_split, or not_applicable (a kind of gate
    the check does not cover, `why`). `skipped`: the gate went ahead with --skip-val-check."""

    status: str
    candidate: dict | None = None  # the candidate's record
    base: dict | None = None  # the base config's record
    skipped: bool = False
    why: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("passed", "no_val_split", "not_applicable")

    @property
    def delta(self) -> float | None:
        if self.candidate is None or self.base is None:
            return None
        return float(self.candidate["mean"]) - float(self.base["mean"])

    def numbers(self) -> str:
        """Both sides' validation means, when both are recorded."""
        if self.candidate is None or self.base is None:
            return ""
        c, b = float(self.candidate["mean"]), float(self.base["mean"])
        return f"base {b:.1%}, candidate {c:.1%}, {(c - b) * 100:+.1f} pts over {self.candidate.get('cases')} cases"

    def line(self) -> str:
        """One line for a person or an agent reading the gate's output."""
        if self.status == "no_val_split":
            return "val check: not applied: the project has no validation split"
        if self.status == "not_applicable":
            return f"val check: not applied: {self.why}"
        if self.candidate is not None and self.base is not None:
            word = "passed" if self.status == "passed" else "worse than the base config"
            out = f"val check: {word}: validation mean {self.numbers()}"
        elif self.status == "missing_base":
            out = "val check: the base config has no recorded validation result on this code"
        else:
            out = "val check: the candidate has no recorded validation result on this code"
        return out + (f" (gated anyway: {FLAG})" if self.skipped and not self.ok else "")

    def to_dict(self) -> dict[str, Any]:
        """What gate.json records."""
        out: dict[str, Any] = {"status": self.status, "skipped": self.skipped}
        for side in ("candidate", "base"):
            rec = getattr(self, side)
            if rec is not None:
                out[side] = {k: rec.get(k) for k in ("mean", "n", "cases", "passed", "at", "source")}
        if self.delta is not None:
            out["delta"] = self.delta
        if self.why:
            out["why"] = self.why
        return out


def check(project, config: dict) -> ValCheck:
    """The val check of `config` (a full config) on `project`, as it stands now."""
    if val_fingerprint(project) is None:
        return ValCheck("no_val_split")
    cand = latest(project, config)
    base = latest(project, dict(project.base_config))
    if cand is None:
        return ValCheck("missing", base=base)
    if base is None:
        return ValCheck("missing_base", candidate=cand)
    status = "worse" if float(cand["mean"]) < float(base["mean"]) else "passed"
    return ValCheck(status, cand, base)


def refusal(vc: ValCheck, *, candidate: str = "CANDIDATE.json", mcp: bool = False,
            looks: str = "") -> str:  # fmt: skip
    """The message a refused gate gives: why, the free check to run instead, and the override."""
    flag = MCP_FLAG if mcp else FLAG
    run = ('evaluate(candidate=..., split="val") and read it with show_report' if mcp
           else f"fiden eval --split val --config {candidate}")  # fmt: skip
    spend = f"spend one of the test set's limited looks{looks}"
    head = "the gate refused" if mcp else "fiden gate: refused"
    if vc.status == "worse":
        return (f"{head}, nothing was run: the candidate is worse than the base config on validation "
                f"({vc.numbers()}), so a gate would most likely reject it and {spend} for nothing. "
                f"Improve it on validation first ({run}, which spends no look); {flag} gates it anyway.")  # fmt: skip
    who = "the base config" if vc.status == "missing_base" else "the candidate"
    return (f"{head}, nothing was run: {who} has no recorded validation result on this code, and a "
            f"gate would {spend} on a candidate nobody checked. Check it on validation first, which spends no "
            f"look: {run} (it scores the base config too). {flag} gates it anyway.")  # fmt: skip


def require(project, config: dict, *, skip: bool = False, candidate: str = "CANDIDATE.json", mcp: bool = False,
            looks: str = "", sealed: bool = False) -> ValCheck:  # fmt: skip
    """The val check of a gate about to spend a look: raises `ValCheckRefused` unless it passes or
    does not apply, or `skip` (the override, recorded in the returned check) is set.

    An unsealed gate of a candidate that had a look at this test set already is not checked: it opens
    no fresh look (it carries an ACCEPTED verdict across a commit its runs never read, reads the same
    runs again, or spends what is left of that candidate's alpha). A sealed gate is always checked:
    every gate of it spends one of the set's queries."""
    if not sealed:
        from fiden.actions import looked_before

        if looked_before(project, config):
            return not_applicable(
                "this candidate had a look at this test set already, so this gate opens no fresh one"
            )
    vc = check(project, config)
    if vc.ok:
        return vc
    if skip:
        vc.skipped = True
        return vc
    raise ValCheckRefused(refusal(vc, candidate=candidate, mcp=mcp, looks=looks))


def not_applicable(why: str) -> ValCheck:
    return ValCheck("not_applicable", why=why)


def sealed_looks(settings) -> str:
    """ " (N of M sealed queries left)" for a sealed project's refusal message; "" when unknown."""
    from fiden.sealed.store import SealedError, Store, for_settings

    try:
        store = for_settings(settings)
        g = Store.active(store.manifest(verify=False), "gate") if store is not None else None
    except (SealedError, OSError, ValueError, KeyError):
        return ""
    if g is None or g.budget is None:
        return ""
    return f" ({max(int(g.budget) - int(g.looks or 0), 0)} of {g.budget} sealed queries left)"
