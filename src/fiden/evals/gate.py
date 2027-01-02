"""The merge gate: is a candidate config really better than the baseline, on cases it never saw?

A candidate passes only if every check holds:
- it improves the test score, by the design's improvement test. paired-v2 (the default): a stratified
  permutation test (each case's runs relabelled between the arms) shows the mean group difference
  above the margin at alpha (the bootstrap CI is reported, not decided on). paired-v1: the paired
  confidence interval's lower bound is above the margin AND the exact one-sided sign test on groups
  better vs worse is significant at 1 - confidence (a bootstrap interval alone is lenient on few
  groups: 4 better and 0 worse can clear it, at p = 0.0625);
- no test case is shown worse: per case, an exact one-sided test that the candidate's trials score
  lower than the base's (Fisher's on pass/fail), Benjamini-Hochberg over every case at
  `regression_q`, and at most `max_regressions` cases flagged ("case regressions"). A significance
  test, not a share: on a flaky agent the share of groups worse by chance is a property of the agent,
  not of the change, so a limit on that share blocked real gains and grew stricter as the test set
  grew. With one run per case on a side no single case can be flagged; the improvement test (and
  `harm`) is then what rejects a net loss;
- every guard suite (other components, end-to-end, safety) is non-inferior: its CI's lower bound (the
  bootstrap's, floored by a Wilson bound on one observation per group so it can't collapse when no
  group got worse) at or above -`guard_margin` (`fiden.evals.guards`);
- the cases and scorers it was judged on are byte-for-byte the ones fixed before optimizing
  (an optimizer that can rewrite its tests will "pass" them);
- the runs replayed cleanly enough to trust: at most `max_replay_miss_rate` (10%) of replayable calls
  fell back to live execution, on either side. A run that mostly ran live measured something other
  than the recorded cases, so too many misses make the verdict INCONCLUSIVE, not REJECTED: nothing was
  shown either way, and the fix is better recordings, not a different candidate;
- at most `max_infra_rate` (10%) of each suite's cases (the test split and every guard, separately)
  were kept out on either side by a typed infra cause (`fiden.evals.exclusion`: a provider's typed
  error in a model call, a replay miss, a scorer that declared itself unavailable; never message
  text, never a scorer that raised on the output, which is a failure of that output). A case kept out
  on the candidate's side only counts as a loss for it; on the base's side, it leaves the comparison.
  Above the limit there is no verdict (INCONCLUSIVE);
- the test set has not judged so many candidates that passing it is luck (every look at a test set
  leaks a little: pick the best of enough candidates on it and one will pass by chance).

When test cases go unscored, the verdict is INCONCLUSIVE as well. When even a perfect candidate could not have cleared the improvement check (too few test groups the
base config fails), the verdict is INSUFFICIENT_EVIDENCE, not REJECTED: the change was not shown to
be worse, the test split could not show anything (see `fiden.evals.power`).

The gate answers one of three things (`GateResult.finding`), decided in one place
(`GateResult.verdict`):
- better (ACCEPTED): every check above holds;
- worse, or not safe (REJECTED): the test split shows harm (`_harm`: the design's improvement test
  mirrored. paired-v2: the stratified permutation test's p-value for "worse" at most its harm level,
  `PairedV2.harm_alpha`, half the gate's alpha by default: stricter than acceptance, since a false
  "worse" kills a change that may be fine; paired-v1: the CI's upper bound below 0 and the one-sided sign test on worse vs better groups
  significant. Or a must-pass or per-case regression test, which are significance tests, flags
  a case), a guard is shown worse beyond its tolerance (its CI's upper bound below -`guard_margin`
  and the sign test on its worse vs better groups significant) or left cases unscored, or an
  integrity check fails (the tests changed, the
  test set is used up, a model trained on the cases that judge it, a continuation that shows it
  worse or rules out the effect it was planned for);
- inconclusive (INCONCLUSIVE, or INSUFFICIENT_EVIDENCE when no change could have been accepted):
  neither. A change that is not shown better but not shown worse either (a wide interval, an early
  stop because the improvement test could not pass, a confidence interval that still holds the gain
  the change was planned or measured to make, even when an early look or the e-process read the
  groups so far as worse, or a continuation with no alpha left to accept with) is no evidence against
  it, nor is a guard suite too small to rule out harm or show it (UNDECIDED: not shown non-inferior,
  not shown worse; gate.json's `inconclusive.kind` is "guard" when the test split showed the change
  better, with how many guard groups would decide it): `GateResult.undecided` says so, with the
  smallest gain the test split detects (the plan `fiden power --plan` makes, from the base config's
  runs), about how many groups would settle a gain the size of the observed one (and of `effect`,
  when one was measured elsewhere), and the next step. So are runs that left test cases
  unscored, ran live or hit infra errors: re-running them finishes the gate.
Only ACCEPTED exits 0, so nothing unproven merges by default."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field

from fiden import attribution
from fiden.attribution import ErrorRules
from fiden.evals import exclusion
from fiden.evals.cases import Case
from fiden.evals.evidence import EvidenceStore, config_hash  # noqa: F401 - config_hash: its old home
from fiden.evals.guards import floored, groups_needed, guard_check, undecided_line
from fiden.evals.paired import PermTest
from fiden.evals.power import Power, best_case
from fiden.evals.runner import RunResult
from fiden.evals.scoring import Scorer, check_scale
from fiden.evals.sequential import EarlyStop
from fiden.evals.stats import PairedResult, paired_compare, paired_diffs, shows_improvement, sign_alpha
from fiden.provenance import error_rules_version

_DATA = (str, int, float, bool, type(None), tuple, list, dict, set, frozenset)
_MAX_OBJECTS = 20_000  # objects one fingerprint follows at most (a guard against pathological graphs)


def _data_text(value) -> str | None:
    """A stable text for plain data a scorer reads (gold answers, thresholds), whole, or None for
    anything else (connections, modules, models): those are not part of what can be fingerprinted."""
    if not isinstance(value, _DATA):
        return None
    if isinstance(value, (set, frozenset)):
        value = sorted(value, key=repr)
    try:
        return json.dumps(value, sort_keys=True, default=repr)
    except (TypeError, ValueError):
        return repr(value)


def _user(obj) -> bool:
    """Code of the user's own (not the standard library, an installed package or fiden): its source
    is read, and what it reaches is followed."""
    from fiden.provenance import user_file

    code = getattr(inspect.unwrap(obj) if inspect.isfunction(obj) else obj, "__code__", None)
    if code is not None:
        return user_file(code.co_filename) is not None
    if inspect.ismodule(obj):
        return user_file(getattr(obj, "__file__", None)) is not None
    if inspect.isclass(obj):
        return any(_user(v) for v in vars(obj).values() if inspect.isfunction(v))
    return False


def _source(fn) -> str:
    """A function's source, or (no source file: exec'd, a notebook cell gone) its bytecode and
    constants, which are as deterministic."""
    try:
        return inspect.getsource(fn)
    except (OSError, TypeError):
        code = getattr(fn, "__code__", None)
        return _bytecode(code) if code is not None else f"{type(fn).__module__}.{type(fn).__qualname__}"


def _bytecode(code) -> str:
    consts = [(_bytecode(c) if inspect.iscode(c) else repr(c)) for c in code.co_consts]
    return f"{code.co_name}:{code.co_code.hex()}:{consts}:{code.co_names}"


def _class_text(cls, seen: set) -> str:
    """A class read through its own and its user base classes' methods and class-level data (each
    method's source and what it reaches), so a helper method or a class-level table counts."""
    parts = [f"class {cls.__module__}.{cls.__qualname__}"]
    for klass in cls.__mro__:
        if klass is object or not _user(klass):
            continue
        for name, value in sorted(vars(klass).items()):
            if name.startswith("__") and name not in ("__call__", "__init__"):
                continue
            target = value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
            if inspect.isfunction(target):
                parts.append(f"{klass.__qualname__}.{name}: " + _code_text(target, seen=seen))
            elif isinstance(target, property):
                parts += [f"{klass.__qualname__}.{name}: " + _code_text(f, seen=seen)
                          for f in (target.fget, target.fset) if f is not None]  # fmt: skip
            elif (text := _data_text(target)) is not None:
                parts.append(f"{klass.__qualname__}.{name} = {text}")
    return "\n".join(parts)


def _value_text(name: str, value, seen: set, names: set[str]) -> str | None:
    """What a global, closure cell or attribute a scorer reads contributes: user functions and
    classes read whole, a user module through the attributes the code uses, plain data as data."""
    if inspect.isfunction(value) or isinstance(value, functools.partial):
        return f"def {name}: " + _code_text(value, seen=seen) if _user(value) or isinstance(
            value, functools.partial) else f"{name} = {value.__module__}.{value.__qualname__}"  # fmt: skip
    if inspect.isclass(value):
        return f"{name} = " + (
            _class_text(value, seen) if _user(value) else f"{value.__module__}.{value.__qualname__}"
        )
    if inspect.ismodule(value):
        if not _user(value) or id(value) in seen:
            return f"import {value.__name__}"
        attrs = [a for a in sorted(names) if a in vars(value)]
        return "\n".join([f"import {value.__name__}"] + [
            t for a in attrs if (t := _value_text(f"{value.__name__}.{a}", vars(value)[a], seen, names)) is not None
        ])  # fmt: skip
    if (text := _data_text(value)) is not None:
        return f"{name} = {text}"
    if _user(type(value)):  # an object of the user's: its class and its data
        return f"{name} = " + _code_text(value, seen=seen)
    return None


def _code_text(fn, depth: int = 0, seen: set | None = None) -> str:
    """A scorer's source plus everything of the user's it reaches (see `fiden.provenance`): helper
    functions, methods and classes in any module, through globals, closures and imported modules,
    the plain data they read, a class scorer's instance data and a partial's arguments, so changing
    a module-level GOLD table, a helper in another file or a threshold changes the fingerprint."""
    seen = set() if seen is None else seen
    if id(fn) in seen or len(seen) > _MAX_OBJECTS:
        return ""
    seen.add(id(fn))
    if isinstance(fn, functools.partial):
        return "\n".join([f"partial {_code_text(fn.func, seen=seen)}", f"args = {_data_text(list(fn.args))}",
                          f"keywords = {_data_text(dict(fn.keywords))}"])  # fmt: skip
    inner = getattr(fn, "__wrapped__", None)
    if inner is not None and inspect.isfunction(fn):
        # A wrapper (cache_verdicts, with_checks): what it wraps, read whole, plus the wrapper's own
        # settings. Its mutable state (hit counters, stores) is not part of what a verdict means and
        # would make the fingerprint drift while a search runs.
        cells = dict(zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=False))
        own = [
            f"{n} = {c.cell_contents!r}"
            for n, c in sorted(cells.items())
            if _has_contents(c) and isinstance(c.cell_contents, (str, int, float, bool, tuple, type(None)))
        ]
        return "\n".join([f"wrapper {fn.__module__}.{fn.__qualname__}", *own, _code_text(inner, depth, seen)])
    if inspect.isclass(fn):
        return _class_text(fn, seen)
    if not (inspect.isfunction(fn) or inspect.ismethod(fn)):  # an object with __call__
        parts = [_class_text(type(fn), seen)]
        if not _user(type(fn)):  # fiden's or a library's scorer: what it declares (scorer_version) says
            return parts[0]  # what it measures; its attributes are its running state (counters, stores)
        try:
            state = sorted(vars(fn).items())
        except TypeError:  # __slots__
            state = [
                (n, getattr(fn, n)) for n in sorted(getattr(type(fn), "__slots__", ())) if hasattr(fn, n)
            ]
        for name, value in state:
            if (text := _value_text(f"self.{name}", value, seen, set())) is not None:
                parts.append(text)
        return "\n".join(parts)
    func = getattr(fn, "__func__", fn)
    bound = _code_text(fn.__self__, seen=seen) if inspect.ismethod(fn) and _user(type(fn.__self__)) else ""
    user = _user(func)
    parts = [_source(func) if user else f"{func.__module__}.{func.__qualname__}"]
    if bound:
        parts.append(bound)
    code, glb = func.__code__, func.__globals__
    names, stack = set(), [code]
    while stack:  # names used by the function and by any lambdas/comprehensions inside it
        co = stack.pop()
        names.update(co.co_names)
        stack.extend(c for c in co.co_consts if inspect.iscode(c))
    cells = dict(zip(code.co_freevars, func.__closure__ or (), strict=False))
    # globals only for the user's code (fiden's and installed code are covered by their version);
    # closure cells always: they are this scorer's own settings (a judge's rubric and model)
    values = [(n, glb[n]) for n in sorted(names) if n in glb] if user else []
    values += [(n, c.cell_contents) for n, c in sorted(cells.items()) if _has_contents(c)]
    for name, value in values:
        if (text := _value_text(name, value, seen, names)) is not None:
            parts.append(text)
    return "\n".join(parts)


def _has_contents(cell) -> bool:
    try:
        cell.cell_contents  # noqa: B018 - an empty cell raises
        return True
    except ValueError:
        return False


def scorer_text(scorer: Scorer) -> str:
    """Everything the fingerprint reads about a scorer: its closure (`_code_text`), the version of
    its deterministic checks, and what it declares (`version`, `scale`, a judge's `scorer_version`)."""
    parts = [_code_text(scorer)]
    checks = getattr(scorer, "checks", None)  # deterministic checks are part of the scorer
    if checks is not None and getattr(checks, "version", None) is not None:
        parts.append(f"checks {checks.version}")
    for attr in ("scorer_version", "version", "scale"):  # what source cannot show: a judge's model, rubric
        value = getattr(scorer, attr, None)
        if value is not None and not callable(value):
            parts.append(f"{attr} {value!r}")
    return "\n".join(parts)


def config_json(value) -> str:
    from fiden.provenance import config_json as canonical  # (provenance imports this module's users)

    return canonical(value)


def _cases_hash(cases: list[Case]) -> str:
    h = hashlib.sha256()
    for c in sorted(cases, key=lambda c: c.id):
        h.update(config_json(c.to_dict()).encode())
    return h.hexdigest()[:16]


def _scorer_hash(scorer: Scorer) -> str:
    return hashlib.sha256(scorer_text(scorer).encode()).hexdigest()[:16]


def fingerprint(cases: list[Case], scorer: Scorer) -> str:
    """Hash of the cases and the scorer (`scorer_text`). Data behind a connection (a database the
    scorer queries) or a file it reads when called is not covered: pin it with a case field or a
    version the scorer declares. (Certify scores both sides with the base side's scorer, so a head
    cannot change what scores it even there.)"""
    h = hashlib.sha256()
    for c in sorted(cases, key=lambda c: c.id):
        h.update(config_json(c.to_dict()).encode())
    h.update(scorer_text(scorer).encode())
    return h.hexdigest()[:16]


@dataclass
class GatePolicy:
    min_delta: float = 0.0  # test improvement the CI's lower bound must exceed
    confidence: float = 0.95
    # the "case regressions" check: Benjamini-Hochberg false discovery rate over every test case's
    # one-sided exact test, and the flagged cases allowed (two or more reject, as in paired-v2)
    regression_q: float = 0.10
    max_regressions: int = 1
    guard_margin: float = 0.02  # guards may drop by at most this much (CI lower bound)
    # share of replayable calls that may fall back to live execution (replay fidelity >= 90%); above
    # it, on either side, the verdict is INCONCLUSIVE
    max_replay_miss_rate: float = 0.1
    # share of runs, per side (test and guards), that may hit an infra error; above it the verdict is
    # INCONCLUSIVE. Below it their cases are left out of the comparison on both sides
    max_infra_rate: float = 0.1
    max_test_uses: int | None = (
        10  # looks one test set may have before it must be refreshed (fiden.evals.evidence)
    )
    # runs made in a sandbox (fiden.sandbox): the measured fidelity's lower bound must reach this, and at
    # most this share of the gate's tool calls may come from a model simulating the tool; else INCONCLUSIVE
    min_fidelity: float = 0.8
    max_simulated_rate: float = 0.05
    # and the pass-rate shift's interval (sandbox minus production) must lie within ±max_shift: a
    # sandbox biased one way moves every comparison made in it, whatever its per-case error
    max_shift: float = 0.25

    @classmethod
    def from_settings(cls, settings=None, **kw) -> GatePolicy:
        """The default policy with fiden.toml's `[sandbox]` limits (min_fidelity, max_shift,
        max_simulated_rate; `fiden.settings`) and then `kw`."""
        return cls(**{**(getattr(settings, "sandbox", None) or {}), **kw})

    @property
    def alpha(self) -> float:
        """The one-sided sign test's level: 0.05 at 95% confidence."""
        return sign_alpha(self.confidence)


class GateLedger(EvidenceStore):
    """The test-set ledger and the base config's saved test results: the evidence store of the work
    dir (`fiden.evals.evidence`), under the name earlier versions gave it."""


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    # "" for a check that was decided; "unverified": it could not be checked (never passed: the gate
    # can't be ACCEPTED, and with nothing else failing it is INCONCLUSIVE); "trusted": unverified, and
    # passed because the user said to trust it (`--trust-unverified-model`); "undecided": a guard neither
    # shown non-inferior nor shown worse (never passed; it never rejects: INCONCLUSIVE, see
    # `fiden.evals.guards`)
    status: str = ""

    @property
    def label(self) -> str:
        """PASS, FAIL, UNVERIFIED, TRUSTED (passed without being verified), or UNDECIDED (a guard too
        small to rule out harm or show it, `fiden.evals.guards`)."""
        if self.status == "unverified":
            return "UNVERIFIED"
        if self.status == "undecided":
            return "UNDECIDED"
        if self.status == "trusted":
            return "TRUSTED"
        return "PASS" if self.passed else "FAIL"

    def to_dict(self) -> dict:
        return {"name": self.name, "passed": self.passed, "detail": self.detail,
                **({"status": self.status} if self.status else {})}  # fmt: skip


def unverified(checks: list[Check]) -> list[Check]:
    return [c for c in checks if c.status == "unverified"]


def finding_of(verdict: str) -> str:
    """What a verdict says about the change: "better" (ACCEPTED), "worse" (REJECTED: shown worse, or
    not safe), else "inconclusive" (INCONCLUSIVE, INSUFFICIENT_EVIDENCE: can't tell)."""
    return {"ACCEPTED": "better", "REJECTED": "worse"}.get(verdict, "inconclusive")


@dataclass
class GateResult:
    accepted: bool
    primary: PairedResult
    guards: dict[str, PairedResult] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    inconclusive: bool = False  # test cases unscored, or too many calls ran live: no verdict either way
    power: Power | None = None  # what the test split could certify at all, from the base config's runs
    cases: list[dict] = field(default_factory=list)  # per test case: base and candidate score, trace ids
    costs: dict[str, PairedResult] = field(default_factory=dict)  # latency, model calls, tokens per run
    early: EarlyStop | None = None  # the candidate's test groups were run in batches (fiden.evals.sequential)
    timing: dict = field(
        default_factory=dict
    )  # per phase: wall time, runs made/reused, judge calls, concurrency
    errors: dict = field(default_factory=dict)  # error classes per side (fiden.attribution.breakdown)
    # the stratified bootstrap on a test-set version: plain and stratified CI (fiden.evals.testsets)
    variance: dict = field(default_factory=dict)
    # a continuation look (fiden gate --continue): the e-process decision and every look so far
    evidence: dict = field(default_factory=dict)
    # the gate's design when it is not the default (fiden.evals.design): its plan and its statistics
    design: dict = field(default_factory=dict)
    harm: list[str] = field(default_factory=list)  # what shows the candidate worse or rules it out
    # neither better nor shown worse: what the test split could certify and what would settle it
    # (`undecided_evidence`); set by `gate` as `settle_from`, worked out only when the verdict needs it
    # (a power search: about a second, which a simulation of many gates should not pay for each)
    settle: dict = field(default_factory=dict)
    settle_from: Callable[[], dict] | None = field(default=None, repr=False, compare=False)
    # runs made in a sandbox: its measured fidelity and what served this gate's tool calls (fiden.sandbox)
    fidelity: dict = field(default_factory=dict)
    # guards neither shown non-inferior nor shown worse (`fiden.evals.guards`): name -> what would decide it
    guard_undecided: dict = field(default_factory=dict)

    @property
    def rejected(self) -> bool:
        """Shown worse or not safe: harm on the test split, or a check that decides against the
        candidate whatever more evidence would say (see the module doc)."""
        if self.accepted or self.inconclusive:
            return False
        return bool(self.harm) or any(_decides_against(c) for c in self.checks)

    @property
    def undecided(self) -> dict | None:
        """Not shown better, not shown worse: the evidence settles nothing (`settle`), or None. When the
        test split showed the change better and only a guard is undecided (too few guard groups to rule
        out harm, `fiden.evals.guards`), what would decide the guard; when neither is settled, both."""
        if self.accepted or self.inconclusive or self.rejected or self.insufficient:
            return None
        from fiden.evals.guards import undecided_evidence as guard_evidence

        guards = guard_evidence(self.guard_undecided) if self.guard_undecided else None
        if guards is not None and primary_check_passed(self.checks):
            return {"kind": "guard", **guards}
        if not self.settle and self.settle_from is not None:
            self.settle, self.settle_from = self.settle_from(), None
        settle = self.settle or {"why": "not shown better or worse"}
        if guards is None:
            return settle
        return {**settle, "guards": guards["guards"],
                "lines": [*settle.get("lines", []), f"and for the guards: {guards['next_step']}"],
                "why": "; ".join([settle["why"], guards["why"]])}  # fmt: skip

    @property
    def finding(self) -> str:
        """The gate's answer in three words: better, worse (or not safe), inconclusive."""
        return finding_of(self.verdict)

    @property
    def insufficient(self) -> bool:
        """No candidate could have been accepted on this test split, or a continuation has not yet
        gathered enough evidence either way, and nothing else failed: the evidence was missing, not
        the improvement."""
        if self.accepted or self.inconclusive or self.harm:
            return False
        undecided = self.evidence.get("decision") == "continue"
        if not undecided and (self.power is None or self.power.possible is not False):
            return False
        return all(c.passed or c.name == "test improvement" or c.status in ("unverified", "undecided")
                   for c in self.checks)  # fmt: skip

    @property
    def reason(self) -> str | None:
        """Why there is no verdict (the failed checks that make it INCONCLUSIVE), or None."""
        if not self.inconclusive:
            settle = self.undecided
            return settle["why"] if settle is not None else None
        why = [f"{c.name}: {c.detail}" for c in self.checks
               if not c.passed and (_no_verdict(c) or c.status == "unverified")]  # fmt: skip
        return "; ".join(why) or None

    @property
    def verdict(self) -> str:
        """The one place the verdict is decided (the module doc says what each means)."""
        if self.accepted:
            return "ACCEPTED"
        if self.inconclusive:
            return "INCONCLUSIVE"  # runs unscored, live or spoiled: re-running them finishes the gate
        if self.insufficient:
            return "INSUFFICIENT_EVIDENCE"
        return "REJECTED" if self.rejected else "INCONCLUSIVE"

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "verdict": self.verdict,
            "primary": self.primary.to_dict(),
            "guards": {k: v.to_dict() for k, v in self.guards.items()},
            "finding": self.finding,
            "checks": [c.to_dict() for c in self.checks],
            **({"reason": self.reason} if self.reason else {}),
            **({"harm": self.harm} if self.harm and self.verdict == "REJECTED" else {}),
            **({"inconclusive": self.inconclusive_detail} if self.finding == "inconclusive" else {}),
            **({"power": self.power.to_dict()} if self.power is not None else {}),
            **({"costs": {k: v.to_dict() for k, v in self.costs.items()}} if self.costs else {}),
            **({"early_stop": self.early.to_dict()} if self.early is not None else {}),
            **({"timing": self.timing} if self.timing else {}),
            **({"errors": self.errors} if self.errors else {}),
            **({"variance_reduction": self.variance} if self.variance else {}),
            **({"continuation": self.evidence} if self.evidence else {}),
            **({"design": self.design} if self.design else {}),
            **({"fidelity": self.fidelity} if self.fidelity else {}),
            "cases": self.cases,
        }

    @property
    def inconclusive_detail(self) -> dict:
        """gate.json's `inconclusive`: why there is no verdict, and (for evidence that settles nothing)
        what the test split could certify and what would settle it."""
        if self.inconclusive:
            return {"kind": "runs", "why": self.reason or "", "next_step": "re-run what was left unscored, "
                    "ran live or hit an infra error, once that is fixed"}  # fmt: skip
        if self.verdict == "INSUFFICIENT_EVIDENCE":
            return {"kind": "power", "why": self.power.summary() if self.power is not None else "",
                    "next_step": "add test cases the base config fails"}  # fmt: skip
        return {"kind": "evidence", **(self.undecided or {})}  # kind "guard": only a guard is undecided


# the checks a failure of which says nothing against the candidate by itself: the evidence was too
# weak to show it better (`harm` says when it shows it worse). "few regressions" is the share-based
# limit fiden 0.1 had: kept here so a GateResult rebuilt from an old record reads as it did
_STATISTICAL = ("test improvement", "few regressions")


def _decides_against(c: Check) -> bool:
    """A failed check that rejects the candidate whatever more groups would show: a guard shown worse
    beyond its tolerance (an undecided one does not), a significance test that flags cases (must-pass,
    per-case regressions), an integrity check."""
    return (not c.passed and c.status not in ("unverified", "undecided") and c.name not in _STATISTICAL
            and not _no_verdict(c))  # fmt: skip


# failing any leaves no verdict
_NO_VERDICT = ("all test cases scored", "replay fidelity", "infra noise", "sandbox fidelity")
_EMPTY_GUARD = "the guard suite has no cases"  # nor does a guard suite with nothing in it


def _no_verdict(c: Check) -> bool:
    return c.name in _NO_VERDICT or c.detail.startswith(_EMPTY_GUARD)


def _unscored_reason(missing: dict[str, list[str]], *runs: RunResult) -> str:
    want = {c for v in missing.values() for c in v}
    for run in runs:
        for t in run.traces:
            if t.case_id in want and not exclusion.has_score(t):
                detail = t.outcome.get("detail") or attribution.of(t).line()
                return f"; first reason: {detail[:200]}"
    return ""


def _infra_check(suites: dict[str, exclusion.Applied], limit: float) -> Check:
    """At most `limit` of each suite's cases excluded on either side, suite by suite (the test split
    and every guard: a large guard suite must not dilute the test split's rate)."""
    parts, worst = [], 0.0
    for suite, applied in suites.items():
        for side, (k, causes) in applied.rates().items():
            rate = k / max(applied.n, 1)
            worst = max(worst, rate)
            where = "" if suite == "test" else f"{suite}: "
            parts.append(f"{where}{side} {rate:.0%} ({k} of {applied.n}: {exclusion.kinds(causes)})")
    if not parts:
        return Check("infra noise", True, "no run hit an infra error")
    losses = sum(len(a.as_losses) for a in suites.values())
    detail = (f"cases kept out by a typed infra error (a provider's, a replay miss, the scorer unavailable): "
              f"{', '.join(parts)} (limit {limit:.0%} of a suite's cases, a side)")  # fmt: skip
    if losses:
        detail += f"; {losses} of them on the candidate's side only, each counted as a loss for it"
    if worst > limit:
        detail += ("; too many to compare the two sides: no verdict. Fix what failed (a provider's limits, "
                   "the recordings, the scorer) and re-run")  # fmt: skip
    return Check("infra noise", worst <= limit, detail)


def _groups(cases: list[Case]) -> dict[str, str]:
    return {c.id: c.group for c in cases}


def per_case(baseline: RunResult, candidate: RunResult, cases: list[Case],
             scores: tuple[dict, dict] | None = None) -> list[dict]:  # fmt: skip
    """Each test case's score on both sides (mean over trials) and the traces behind it, changed
    cases first: which case got better or worse, without digging through the result cache.
    `scores`: (base, candidate) case scores as the gate compared them (`fiden.evals.exclusion`)."""
    b, c = scores if scores is not None else (baseline.scores(), candidate.scores())
    ids: dict[str, dict[str, list[str]]] = {}
    for side, run in (("base", baseline), ("candidate", candidate)):
        for t in run.traces:
            ids.setdefault(t.case_id or "", {}).setdefault(side, []).append(t.trace_id)
    rows = []
    for case in cases:
        bs, cs = b.get(case.id), c.get(case.id)
        rows.append({
            "case": case.id,
            "group": case.group,
            "base": bs,
            "candidate": cs,
            "change": None if bs is None or cs is None else round(cs - bs, 6),
            "base_traces": ids.get(case.id, {}).get("base", []),
            "candidate_traces": ids.get(case.id, {}).get("candidate", []),
        })  # fmt: skip
    return sorted(rows, key=lambda r: (-(abs(r["change"]) if r["change"] is not None else 2), r["case"]))


def _replay_counts(run: RunResult) -> tuple[int, int]:
    """(replayable calls answered from a recording, replayable calls that ran live instead)."""
    hits = sum(t.meta.get("replay", {}).get("hits", 0) for t in run.traces)
    return hits, run.replay_misses


def _replay_check(baseline: RunResult, candidate: RunResult, limit: float) -> Check:
    """Replay fidelity on both sides: a baseline that ran live is as untrustworthy as a candidate."""
    parts, worst = [], 0.0
    for side, run in (("base", baseline), ("candidate", candidate)):
        hits, misses = _replay_counts(run)
        if hits + misses:
            rate = misses / (hits + misses)
            worst = max(worst, rate)
            parts.append(f"{side} {rate:.0%} ({misses} of {hits + misses})")
    if not parts:
        return Check("replay fidelity", True, "no replayable calls")
    detail = (
        f"{', '.join(parts)} of replayable calls ran live "
        f"(limit {limit:.0%}: replay fidelity must be at least {1 - limit:.0%})"
    )
    if worst > limit:
        detail += (
            f"; a {worst:.0%} replay miss rate means the runs measured live tools, not the recorded "
            "cases: no verdict. Record the missing calls (or fix what changed their inputs) and re-run"
        )
    return Check("replay fidelity", worst <= limit, detail)


def _sandbox_check(baseline: RunResult, candidate: RunResult, guards: dict | None, state: dict | None,
                   policy: GatePolicy) -> tuple[Check, dict] | None:  # fmt: skip
    """The "sandbox fidelity" check over every run of the gate (`fiden.sandbox.fidelity.check`)."""
    from fiden.sandbox.fidelity import check

    traces = [*baseline.traces, *candidate.traces]
    for b, c, _ in (guards or {}).values():
        traces += [*b.traces, *c.traces]
    out = check(traces, state, policy.min_fidelity, policy.max_simulated_rate, policy.max_shift)
    if out is None:
        return None
    passed, detail, summary = out
    return Check("sandbox fidelity", passed, detail), summary


def fingerprint_parts(project, test: list[Case] | None = None) -> dict[str, str]:
    """The test-set fingerprint by part: the test cases, the scorer, and each guard suite."""
    test = project.splits().test if test is None else test
    parts = {"test cases": _cases_hash(test), "scorer": _scorer_hash(project.scorer)}
    parts.update({f"guard suite {g.name}": fingerprint(g.cases, g.scorer) for g in project.guards})
    if rules := error_rules_version(project):
        parts["error rules"] = rules
    return parts


def changed_parts(a: dict[str, str], b: dict[str, str]) -> list[str]:
    """Which parts of two `fingerprint_parts` differ (a guard suite added or removed counts)."""
    return [k for k in dict.fromkeys([*a, *b]) if a.get(k) != b.get(k)]


def project_fingerprint(project, test: list[Case] | None = None) -> str:
    """What a verdict depends on besides the agent: the test cases, the scorer, and every guard suite
    with its own cases and scorer (the `tests` part of `fiden.provenance`). A change to any of them
    means the verdict is about different tests."""
    test = project.splits().test if test is None else test
    parts = [fingerprint(test, project.scorer)]
    parts += [f"{g.name}:{fingerprint(g.cases, g.scorer)}" for g in project.guards]
    if rules := error_rules_version(project):  # failing ungrounded passes is part of how cases are scored
        parts.append(rules)
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def gate(
    baseline: RunResult,
    candidate: RunResult,
    cases: list[Case],
    policy: GatePolicy | None = None,
    guards: dict[str, tuple[RunResult, RunResult, list[Case]]] | None = None,
    expected_fingerprint: str | None = None,
    scorer: Scorer | None = None,
    test_uses: int | None = None,
    actual_fingerprint: str | None = None,
    early: EarlyStop | None = None,
    trials: int | None = None,
    scale: tuple[float, float] | None = None,
    errors: ErrorRules | None = None,
    continuation: dict | None = None,
    extra_checks: list[Check] | None = None,
    guard_scales: dict[str, tuple[float, float]] | None = None,
    level: float | None = None,
    paired: dict | None = None,
    effect: float | None = None,
    fidelity: dict | None = None,
) -> GateResult:
    """`trials` is the runs each case should have: a case with fewer scored runs is unscored. `scale`
    is the scorer's declared (lowest, highest) score (default [0, 1]); a score outside it raises
    ScaleError.

    `expected_fingerprint` is the fingerprint taken before optimizing (or on the base branch); it is
    compared with `actual_fingerprint`, or with fingerprint(cases, scorer) when that is not given.
    `extra_checks` are decided by the caller (a trained model's data held out) and must pass too.

    Runs made in a sandbox (`fiden.sandbox`: their traces carry `meta["fidelity"]`) add the "sandbox
    fidelity" check, shown with every verdict: the sandbox's measured fidelity (`fidelity`, the
    sandbox's `fidelity_state()`; default: what the runs recorded) and what served the gate's tool
    calls. A fidelity never measured, stale, under `policy.min_fidelity`, a pass-rate shift not shown
    within ±`policy.max_shift`, or a gate that leaned on simulated tools past
    `policy.max_simulated_rate`, leaves no verdict (INCONCLUSIVE).

    `early`: the candidate ran a batch of test groups at a time (`fiden.evals.sequential`). When it
    stopped before the last group, the candidate is expected to have scores only for the groups it
    ran, and the test checks take its decision; in sequential mode run to the end, its final decision
    (the group-sequential boundary at the last look) replaces the fixed sign test.

    `continuation`: this is a later look of a gate (`fiden gate --continue`), {"looks": GateLooks,
    "target_effect": float | None}; the e-process over every group judged so far replaces the sign
    test (`fiden.evals.continuation.decide`).

    On a test-set version (`fiden.evals.testsets`), the CI comes from a bootstrap stratified by
    design (each aim's quota, and the parent's cases), and both intervals are reported.

    `errors` says what counts as a tool error in the error-class breakdown (`fiden.attribution`);
    which runs are excluded does not depend on it: only typed causes are (`fiden.evals.exclusion`),
    and a case excluded on the candidate's side only counts as its loss. `guard_scales`: each guard
    suite's (lowest, highest) score, default [0, 1].

    `level`: the one-sided alpha this look is decided at (default the policy's, 1 - confidence): what
    the candidate's alpha budget has left after its earlier looks (`fiden.evals.continuation`). The
    improvement check, its interval and the power check use it; guards keep the policy's.

    `paired`: the paired-v2 design (`fiden.evals.design`): {"design": PairedV2, "plan": dict (what
    was planned, recorded as is), "tags": case -> tags, "sequential": PermSequential or None,
    "decision": its decision, "ran": the case ids the candidate ran (an early stop) or None}. Each
    case's trials are compared as runs (the base's as the drift check pooled them): the stratified
    permutation test replaces the sign test and the CI as the improvement check (the bootstrap CI is
    still reported), per-case exact tests with Benjamini-Hochberg's correction replace "few
    regressions", and each must-pass stratum (Holm) is a check of its own.

    `effect`: a gain (0..1 points) measured elsewhere (the validation split's), for an undecided
    gate to say how many groups would settle a gain that size (`undecided_evidence`)."""
    from fiden.evals.testsets import design_strata

    policy = policy or GatePolicy()
    guard_policy = policy
    if level is not None and abs(level - policy.alpha) > 1e-12:
        policy = dataclasses.replace(policy, confidence=1 - max(0.0, level))
    scale = scale or (0.0, 1.0)
    for side, run in (("base", baseline), ("candidate", candidate)):
        check_scale(run.traces, scale, f"the {side} config's test runs")
    ran = None
    if paired is not None and paired.get("ran") is not None:
        ran = set(paired["ran"])
    if early is not None and early.stopped:
        ran_groups = set(early.order[: early.groups_run])
        ran = {c.id for c in cases if c.group in ran_groups}
    test = exclusion.apply(baseline.traces, candidate.traces, [c.id for c in cases], bottom=scale[0],
                           trials=trials, ran=ran)  # fmt: skip
    guard_scales = guard_scales or {}
    applied = {
        name: exclusion.apply(g_base.traces, g_cand.traces, [c.id for c in g_cases],
                              bottom=guard_scales.get(name, (0.0, 1.0))[0])
        for name, (g_base, g_cand, g_cases) in (guards or {}).items()
    }  # fmt: skip
    infra = _infra_check(
        {"test": test, **{f"guard {k}": v for k, v in applied.items()}}, policy.max_infra_rate
    )
    missing = test.missing
    if not missing and not test.dropped and not test.as_losses:
        detail = "every test case ran and was scored on both sides"
    elif not missing:
        detail = "every test case ran and was scored on both sides"
        if test.dropped:
            detail += (f", except {len(test.dropped)} left out of both because the base's runs of it hit a typed infra "
                       f"error (e.g. {test.dropped[0]})")  # fmt: skip
        if test.as_losses:
            detail += (f"{';' if test.dropped else ','} {len(test.as_losses)} the candidate's runs of which hit one "
                       f"are counted as losses for it (e.g. {test.as_losses[0]})")  # fmt: skip
    else:
        detail = "; ".join(f"{side}: {len(v)} unscored (e.g. {v[0]})" for side, v in missing.items()) + (
            _unscored_reason(missing, baseline, candidate)
        )
    complete = Check("all test cases scored", not missing, detail)
    b_scores, c_scores = test.base, test.candidate
    strata = design_strata(cases)
    primary = paired_compare(b_scores, c_scores, _groups(cases), confidence=policy.confidence, strata=strata)
    variance = _variance(b_scores, c_scores, cases, policy, strata, primary) if strata else {}
    improved = shows_improvement(primary, policy.min_delta, policy.confidence)
    regressions = (
        _regression_check(baseline, candidate, test, policy, primary, scale) if paired is None else None
    )
    evidence: dict = {}
    detail = (
        f"Δ {primary.delta:+.3f}, {policy.confidence:.0%} CI [{primary.ci_low:+.3f}, {primary.ci_high:+.3f}], "
        f"n={primary.n}; {primary.wins} better / {primary.losses} worse, one-sided sign-test "
        f"p={primary.p_better:.3g} (must be <= {policy.alpha:.3g})"
    )
    if early is not None and early.stopped:  # its decision is the improvement test's (see the docstring)
        improved = early.decision == "accept"
        detail = f"{detail}; {early.summary()}"
    elif early is not None and early.mode == "sequential" and early.final_decision is not None:
        # (with no final decision, the boundaries never applied: the fixed rule above decides)
        look = early.looks[-1] if early.looks else None
        improved = early.final_decision == "accept"
        if look is not None and look.boundary is not None:
            detail += (
                f"; group-sequential sign test: {look.wins} better needed {look.boundary} at the last stage "
                f"(alpha {policy.alpha:.3g} over {len(early.looks)} stages)"
            )
    if continuation is not None:
        from fiden.evals.continuation import decide

        looks = continuation["looks"]
        d = decide(primary.wins, primary.losses, looks, (primary.ci_low, primary.ci_high), regressions.passed,
                   policy.min_delta, continuation.get("target_effect"))  # fmt: skip
        improved = d.decision == "accept"
        detail = (f"Δ {primary.delta:+.3f}, {policy.confidence:.0%} CI [{primary.ci_low:+.3f}, "
                  f"{primary.ci_high:+.3f}], n={primary.n}; {primary.wins} better / {primary.losses} worse; "
                  f"continuation look {len(looks.looks) + 1}: {d.reason}")  # fmt: skip
        evidence = {**d.to_dict(), "looks": looks.to_dict()}
    checks = [Check("test improvement", improved, detail), regressions] if regressions is not None else []
    design: dict = {}
    perm: PermTest | None = (
        None  # paired-v2's permutation test: what its improvement and harm rules decide on
    )
    if paired is not None:
        checks, design, perm = _paired_checks(
            paired, baseline, candidate, test, cases, policy, primary, scale
        )
    guard_results = {}
    guard_status: dict[str, dict] = {}  # undecided guards: what would decide each
    empty = []
    for name, (_, _, g_cases) in (guards or {}).items():
        if not g_cases:  # a guard with no cases protects nothing: it must not pass for want of evidence
            empty.append(name)
            checks.append(Check(f"guard: {name}", False, f"{_EMPTY_GUARD}: no verdict; add cases to it or "
                                "remove it"))  # fmt: skip
            continue
        ga = applied[name]
        lo, hi = guard_scales.get(name, (0.0, 1.0))
        _, g_diffs, _, _ = paired_diffs(ga.base, ga.candidate, _groups(g_cases))
        g_diffs = [d / ((hi - lo) or 1.0) for d in g_diffs]
        r = paired_compare(ga.base, ga.candidate, _groups(g_cases), confidence=guard_policy.confidence)
        r = floored(r, g_diffs, guard_policy, (hi - lo) or 1.0)  # a lower bound that can't collapse
        guard_results[name] = r
        g_missing = {side: len(v) for side, v in ga.missing.items()}  # unscored (not excluded) cases
        extra = (f"; {len(ga.as_losses)} the candidate's runs of which hit an infra error counted as losses"
                 if ga.as_losses else "")  # fmt: skip
        chk = guard_check(name, r, g_diffs, guard_policy, g_missing, len(g_cases), extra, (hi - lo) or 1.0)
        checks.append(chk)
        if chk.status == "undecided":
            need = groups_needed(g_diffs, guard_policy)
            guard_status[name] = {"groups": r.n, "delta": r.delta, "ci": [r.ci_low, r.ci_high],
                                  "groups_needed": need["groups"] if need else None,
                                  "more": need["more"] if need else None,
                                  "to_show": need["to_show"] if need else None,
                                  "why": undecided_line(name, r, g_diffs, guard_policy)}  # fmt: skip
    if expected_fingerprint is not None and (actual_fingerprint is not None or scorer is not None):
        actual = actual_fingerprint if actual_fingerprint is not None else fingerprint(cases, scorer)
        checks.append(
            Check(
                "tests untouched",
                actual == expected_fingerprint,
                f"fingerprint {actual}"
                + ("" if actual == expected_fingerprint else f" != {expected_fingerprint}"),
            )
        )
    replay = _replay_check(baseline, candidate, policy.max_replay_miss_rate)
    checks.append(replay)
    sandbox = _sandbox_check(baseline, candidate, guards, fidelity, policy)
    if sandbox is not None:
        checks.append(sandbox[0])
    checks.append(infra)
    if test_uses is not None and policy.max_test_uses is not None:
        checks.append(
            Check(
                "test set fresh",
                test_uses <= policy.max_test_uses,
                f"this test set has had {test_uses} look{'' if test_uses == 1 else 's'} (limit "
                f"{policy.max_test_uses})"
                + (
                    ""
                    if test_uses <= policy.max_test_uses
                    else "; judge on a test set mostly of new cases (more new cases than it has) before trusting it"
                ),
            )
        )
    checks.extend(extra_checks or [])
    checks.insert(0, complete)
    power = best_case(b_scores, _groups(cases), policy, top=scale[1])
    if power.possible is False and not primary_check_passed(checks):
        for c in checks:
            if c.name == "test improvement":
                c.detail += f"; {power.summary()}"
    harm = _harm(primary, policy, early, perm)
    if continuation is not None and evidence.get("decision") == "reject":
        harm.append(f"continuation: {evidence.get('reason', '')}")  # the e-process rules it out
    notes: list[str] = []
    exhausted = continuation is not None and evidence.get("decision") == "exhausted"
    if exhausted:
        notes.append(evidence.get("reason", ""))
    # paired-v2 decides a fresh look at the gate's whole alpha: no continuation of it could accept
    spent = exhausted or (paired is not None and continuation is None)
    planned = effect if effect is not None and effect > 1e-9 else (continuation or {}).get("target_effect")
    # the interval the design decides on: paired-v2's one-sided bounds, paired-v1's bootstrap CI
    lo, hi, what = ((perm.low, perm.high, f"one-sided {1 - policy.alpha:.0%} bounds") if perm is not None
                    else (primary.ci_low, primary.ci_high, f"{policy.confidence:.0%} CI"))  # fmt: skip
    if harm and planned is not None and planned > 1e-9 and lo <= planned <= hi:
        # an early look or the e-process read the groups so far as worse, but the interval still holds the
        # gain the change was planned for: an underpowered look, not evidence against it
        notes.append(f"{harm[0]}; but [{lo:+.3f}, {hi:+.3f}] ({what}) still contains the {planned:+.3f} the "
                     "change was planned for, so it is not shown worse than that")  # fmt: skip
        harm = []
    # the project's trials per case, what `fiden power --plan` plans a fresh gate with
    plan_trials = trials or ((paired or {}).get("plan") or {}).get("allocation", {}).get("trials") or 1
    settle = functools.partial(undecided_evidence, primary, power, b_scores, c_scores, _groups(cases), policy,
                               scale, effect, early, "paired-v1" if paired is None else "paired-v2", notes, spent,
                               perm, _trial_scores(baseline.traces, set(b_scores)), plan_trials)  # fmt: skip
    from fiden.evals.costs import cost_compare

    # an unverified check (a model whose training data can't be checked) never lets the candidate be
    # ACCEPTED: when everything else passes there is no verdict; when something else fails, that decides
    blocked = bool(unverified(checks)) and all(c.passed for c in checks if c.status != "unverified")
    return GateResult(
        all(c.passed for c in checks),
        primary,
        guard_results,
        checks,
        inconclusive=not complete.passed
        or not replay.passed
        or not infra.passed
        or bool(empty)
        or blocked
        or (sandbox is not None and not sandbox[0].passed),
        power=power,
        cases=per_case(baseline, candidate, cases, (b_scores, c_scores)),
        costs=cost_compare(baseline, candidate, _groups(cases), guard_policy.confidence),
        early=early,
        errors=_paired_errors(baseline, candidate, errors),
        variance=variance,
        evidence=evidence,
        design=design,
        harm=harm,
        settle_from=settle,
        fidelity=sandbox[1] if sandbox is not None else {},
        guard_undecided=guard_status,
    )


def _paired_errors(baseline: RunResult, candidate: RunResult, rules: ErrorRules | None) -> dict:
    """The test runs' error classes per side, over the cases both sides ran (a gate that stopped early
    ran the base on every case and the candidate on some: counting all of each would compare 162 runs
    with 84). Each side's breakdown says how many cases it covers (`cases`)."""
    both = {t.case_id for t in baseline.traces} & {t.case_id for t in candidate.traces}
    out = {}
    for side, run in (("base", baseline), ("candidate", candidate)):
        out[side] = {**attribution.breakdown([t for t in run.traces if t.case_id in both], rules),
                     "cases": len(both)}  # fmt: skip
    return out


def _harm(
    primary: PairedResult, policy: GatePolicy, early: EarlyStop | None, perm: PermTest | None = None
) -> list[str]:
    """What shows the candidate worse on the test split: the design's improvement test mirrored.
    paired-v2 (`perm`, its `fiden.evals.paired.PermTest`): the stratified permutation test's p-value
    for "worse" at most its harm level (`PairedV2.harm_alpha`, half of alpha by default). paired-v1, at
    the same level as acceptance: the CI's upper bound below 0 and the
    one-sided sign test on worse vs better groups significant (or the group-sequential e-process's loss
    side, when it stopped the gate)."""
    from fiden.evals.stats import sign_test_greater

    if perm is not None:
        if not perm.shows_worse:
            return []
        from fiden.compare.fmt import pvalue  # the card's format: one p, written one way

        return [f"worse on the test split: Δ {perm.mean:+.3f} over {perm.n} groups; stratified permutation "
                f"{pvalue(perm.p_worse)} that it is worse (<= {perm.harm_level:.3g}, the harm level); "
                f"{primary.losses} worse / {primary.wins} better"]  # fmt: skip
    out = []
    p_worse = sign_test_greater(primary.losses, primary.wins)
    if primary.n and primary.ci_high < 0 and p_worse <= policy.alpha + 1e-12:
        out.append(f"worse on the test split: Δ {primary.delta:+.3f}, CI upper bound {primary.ci_high:+.3f} < 0, "
                   f"{primary.losses} worse / {primary.wins} better, one-sided sign-test p={p_worse:.3g} "
                   f"(<= {policy.alpha:.3g})")  # fmt: skip
    if early is not None and early.stopped and early.shown_worse:
        out.append(early.reason)
    return out


def undecided_evidence(primary: PairedResult, power: Power | None, b_scores: dict, c_scores: dict,
                       groups: dict, policy: GatePolicy, scale: tuple[float, float],
                       effect: float | None = None, early: EarlyStop | None = None,
                       design: str = "paired-v1", notes: list[str] | None = None,
                       spent: bool = False, perm: PermTest | None = None, runs: dict[str, list[float]] | None = None,
                       trials: int = 1) -> dict:  # fmt: skip
    """For a candidate shown neither better nor worse, under the gate's `design`: the smallest gain a
    gate on this test split detects 80% of the time (`detectable_gain`: the plan `fiden power --plan`
    makes, from the base config's runs here, `runs`: case -> per-run scores),
    about how many groups would settle the observed change (show a gain better, or a loss worse, 80% of
    the time, with groups that come out as the observed ones did) and a gain of `effect` (measured
    elsewhere: the validation split's, with the observed share of groups worse), and the next step."""
    from fiden.evals.power import cases_needed, outcome, outcome_of
    from fiden.evals.stats import paired_diffs

    width = (scale[1] - scale[0]) or 1.0
    _, diffs, _, _ = paired_diffs(b_scores, c_scores, groups)
    observed = outcome_of([d / width for d in diffs])
    n, gain = primary.n, primary.delta / width
    kw = dict(confidence=policy.confidence, min_delta=policy.min_delta, design=design)
    if power is not None:
        power.design = design
    mde = detectable_gain(b_scores, runs or {}, groups, policy, scale, design, trials) if b_scores else None
    smallest = mde["steady"] if mde is not None else (power.detectable if power is not None else None)
    if perm is not None:  # paired-v2: the interval its permutation test decides on
        head = (f"not shown better or worse: Δ {perm.mean:+.3f}, one-sided {1 - perm.alpha:.0%} bounds "
                f"[{perm.low:+.3f}, {perm.high:+.3f}] over {perm.n} groups")  # fmt: skip
        if (
            perm.n and perm.p_worse <= perm.alpha + 1e-12
        ):  # below 0 at alpha, short of the stricter harm level
            from fiden.compare.fmt import pvalue

            head += (f"; its {pvalue(perm.p_worse)} that it is worse is above the harm level "
                     f"{perm.harm_level:.3g} that REJECTED needs")  # fmt: skip
    else:
        head = (f"not shown better or worse: Δ {primary.delta:+.3f}, {policy.confidence:.0%} CI "
                f"[{primary.ci_low:+.3f}, {primary.ci_high:+.3f}] over {n} groups")  # fmt: skip
    if early is not None and early.stopped:
        head += f" of {early.total_groups} (the improvement test could not pass on this test set)"
    lines: list[str] = list(notes or [])  # what would settle it; `head` says what was found
    if mde is not None:
        lines.append(mde["line"])
    elif smallest is not None:
        lines.append(f"even if no case were flaky, these {power.groups} test groups certify a gain 80% of the time "
                     f"only from about +{smallest * 100:.0f} points (none broken); flaky cases raise that, often "
                     "to about twice: fiden power --plan reads it from the base config's runs")  # fmt: skip
    needs: dict = {}
    if gain > 1e-9:  # to show it better: the gate's own improvement rule
        k = cases_needed(observed.win, observed.loss, group=observed, **kw)
        needs["observed"] = {"gain": gain, "groups": k, "to_show": "better"}
        lines.append(_settle_line(f"the observed {gain * 100:+.1f} points", k, n, "better"))
    elif gain < -1e-9:  # to show it worse: the harm rule, the design's improvement rule mirrored
        flipped = outcome_of([-d / width for d in diffs])
        harm_kw = (
            {**kw, "confidence": 1 - perm.harm_level} if perm is not None else kw
        )  # paired-v2's harm level
        k = cases_needed(flipped.win, flipped.loss, group=flipped, **harm_kw)
        needs["observed"] = {"gain": gain, "groups": k, "to_show": "worse"}
        lines.append(_settle_line(f"the observed {gain * 100:+.1f} points", k, n, "worse"))
    if effect is not None and effect > 1e-9:
        g = outcome(min(1.0, effect + observed.loss), observed.loss)
        k = cases_needed(g.win, g.loss, **kw)
        needs["effect"] = {"gain": effect, "groups": k, "to_show": "better"}
        lines.append(
            _settle_line(f"the {effect * 100:+.1f}-point gain measured before the gate", k, n, "better")
        )
    better = [v["groups"] for v in needs.values() if v["to_show"] == "better" and v["groups"] is not None]
    if spent and gain > 1e-9:  # more evidence on this test set cannot help: no alpha is left to accept with
        size = f"of about {min(better)} groups, " if better else ""
        step = ("this gate decided at its whole significance level in one look, so adding cases to this test "
                "set and looking again cannot accept it (that would be peeking): judge it on a new test set "
                f"{size}of cases not grown from this one")  # fmt: skip
    elif spent:  # no gain to judge again elsewhere either
        step = "don't ship it as it is: it shows no gain on these test cases"
    elif better:
        step = (f"add test cases (about {max(0, min(better) - n)} more groups: fiden tests generate --to-power "
                "--gate DIR), then fiden gate --continue DIR")  # fmt: skip
    elif gain <= 1e-9 and "effect" in needs:
        step = ("it shows no gain on these test cases, and no test set would settle the gain measured before "
                "the gate: drop it, or check it in a staged rollout (a share of live traffic, watched with "
                "fiden monitor)")  # fmt: skip
    elif gain <= 1e-9:
        step = "don't ship it as it is: it shows no gain on these test cases"
    else:
        step = ("no test set of an affordable size would settle it: ship it behind a staged rollout (a share "
                "of live traffic, watched with fiden monitor), or drop it")  # fmt: skip
    lines.append(f"next: {step}")
    return {"delta": primary.delta, "ci": [primary.ci_low, primary.ci_high], "groups": n,
            "smallest_gain": smallest, **({"smallest_gain_if_flaky": mde["flaky"]} if mde and mde["flaky"] else {}),
            "groups_needed": needs, "next_step": step, "lines": lines,
            "why": "; ".join([head, *lines])}  # fmt: skip


def detectable_gain(b_scores: dict[str, float], runs: dict[str, list[float]], groups: dict[str, str], policy,
                    scale: tuple[float, float], design: str, trials: int = 1) -> dict | None:  # fmt: skip
    """The minimum detectable effect `fiden power --plan` reports for a fresh gate of `design` on these
    test groups, from the base config's per-run scores (`runs`, else its case means): {"steady",
    "flaky" (None when how flaky the cases are was measured), "measured", "line"}. One engine for both
    (`fiden.evals.plan`), so the gate's "what would settle it" and `fiden power` quote one number."""
    from fiden.evals.plan import FLAKY_PRIOR, TARGET_POWER, Rule, _mde_fix, profile

    lo, width = scale[0], (scale[1] - scale[0]) or 1.0
    norm = {c: (float(v) - lo) / width for c, v in b_scores.items()}
    per = {c: [(float(x) - lo) / width for x in v] for c, v in runs.items() if c in norm and v}
    prof = profile(norm, groups, trials, per, source="this gate's base runs")
    r = Rule.of(policy, Rule.for_design(policy, design).kind)
    n = len(prof.groups)
    if not n:
        return None
    fix = _mde_fix(r, prof, n, TARGET_POWER)
    steady = fix * prof.headroom() if fix is not None else None
    flaky = None
    measured = prof.measured or prof.repeated >= 3
    if not measured:
        other = prof.with_prior(FLAKY_PRIOR)
        f = _mde_fix(r, other, n, TARGET_POWER)
        flaky = f * other.headroom() if f is not None else None

    def pts(x: float | None) -> str:
        return "no gain" if x is None else f"+{x * 100:.1f} points"

    if measured:
        line = (f"a gate on these {n} test groups detects a gain of about {pts(steady)} 80% of the time, with the "
                "cases as flaky as the base config's runs show (fiden power --plan: the same plan)")  # fmt: skip
    elif steady is not None and flaky is not None and round(steady * 1000) == round(flaky * 1000):
        line = (f"a gate on these {n} test groups detects a gain of about {pts(steady)} 80% of the time, steady "
                "cases or flaky (fiden power --plan: the same plan)")  # fmt: skip
    else:
        line = (f"a gate on these {n} test groups detects a gain of about {pts(steady)} 80% of the time if the "
                f"cases are steady, {pts(flaky)} if they are as flaky as a real agent's (each ran once here: "
                "fiden power --plan says how to measure it)")  # fmt: skip
    if steady is None:
        line = f"no gain is detected 80% of the time on these {n} test groups, even fixing every failing run"
    return {"steady": steady, "flaky": flaky, "measured": measured, "line": line}


def _settle_line(what: str, k: int | None, n: int, show: str) -> str:
    if k is not None:
        return (f"about {k} groups ({max(0, k - n)} more than these) would show {what} to be {show}, 80% of "
                "the time")  # fmt: skip
    return f"no test set of up to 4096 groups would show {what} to be {show}"


def _trial_scores(traces, ids) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for t in traces:
        if t.case_id in ids and exclusion.has_score(t):
            out.setdefault(t.case_id, []).append(float(t.outcome["score"]))
    return out


def _compared_trials(baseline, candidate, test, scale) -> tuple[dict, dict]:
    """Each compared case's trial scores on both sides, as the gate compared them: a case kept out on
    the candidate's side only (`fiden.evals.exclusion`) has each of its planned runs at the bottom."""
    base = _trial_scores(baseline.traces, set(test.base))
    cand = _trial_scores(candidate.traces, set(test.candidate))
    for cid in test.as_losses:
        n = sum(1 for t in candidate.traces if t.case_id == cid)
        cand[cid] = [scale[0]] * max(1, n)
    return base, cand


def _regression_check(baseline, candidate, test, policy: GatePolicy, primary: PairedResult, scale) -> Check:
    """paired-v1's "case regressions": the per-case tests paired-v2 uses, on each case's trials."""
    from fiden.evals.design import regression_limit, regression_pvalues
    from fiden.evals.paired import DRAWS, benjamini_hochberg

    base, cand = _compared_trials(baseline, candidate, test, scale)
    pvalues = regression_pvalues(base, cand, DRAWS, 0)
    limit = regression_limit(policy.max_regressions, None, len(pvalues))
    trials = {c: [len(base[c]), len(cand[c])] for c in pvalues}
    return _regression_result(benjamini_hochberg(pvalues, policy.regression_q), pvalues, limit, policy.regression_q,
                              trials, primary)  # fmt: skip


def _regression_result(regs: list[str], pvalues: dict, limit: int, q: float, trials: dict,
                       primary: PairedResult) -> Check:  # fmt: skip
    """The "case regressions" check of either design: at most `limit` cases flagged."""
    detail = (f"{len(regs)} of {len(pvalues)} cases flagged worse (per-case exact permutation test, Fisher's on "
              f"pass/fail; Benjamini-Hochberg at q={q:g}; at most {limit} allowed)")  # fmt: skip
    if regs:
        detail += ": " + ", ".join(regs[:5]) + (" ..." if len(regs) > 5 else "")
    if pvalues and all(1 / math.comb(sum(t), t[1]) > q for t in trials.values()):
        # the smallest p a case can have (every base trial passed, every candidate trial failed)
        detail += ("; with this few runs of a case per side no single case can be shown worse (more trials let "
                   "this check flag one)")  # fmt: skip
    detail += f"; on the means {primary.losses} of {primary.n} groups got worse, {primary.wins} better"
    return Check("case regressions", len(regs) <= limit, detail)


def _paired_checks(
    paired: dict, baseline, candidate, test, cases, policy, primary, scale
) -> tuple[list, dict, PermTest]:
    """paired-v2's test checks (see `gate`'s `paired`), what gate.json records of them, and the
    permutation test they decided on (`fiden.evals.paired.PermTest`)."""
    from fiden.evals.design import compare

    design = paired["design"]
    base, cand = _compared_trials(baseline, candidate, test, scale)
    tags = paired.get("tags") or {c.id: list(c.tags) for c in cases}
    out = compare(base, cand, _groups(cases), tags, design, policy.alpha, policy.min_delta, scale)
    ft = out.test
    how = f"{ft.draws} relabellings, seed {ft.seed}"
    detail = (f"Δ {ft.mean:+.3f} over {ft.n} groups, one-sided {1 - policy.alpha:.0%} bounds [{ft.low:+.3f}, "
              f"{ft.high:+.3f}]; stratified permutation p={ft.p:.3g} (must be <= {policy.alpha:.3g}; {how}); "
              f"bootstrap {policy.confidence:.0%} CI [{primary.ci_low:+.3f}, {primary.ci_high:+.3f}] "
              f"(reported, not decided on)")  # fmt: skip
    improved = out.improved
    seq = paired.get("sequential")
    if seq is not None and seq.history:
        last = seq.history[-1]
        improved = paired.get("decision") == "accept"
        bound = "unreachable" if last.boundary is None else f"{last.boundary:+.3f}"
        detail += (f"; group-sequential: stage {last.look} of {seq.looks} ({last.groups} groups), sum of "
                   f"differences {last.stat:+.3f} against boundary {bound} (z {last.z:+.2f}): "
                   f"{paired.get('decision') or 'no decision'}")  # fmt: skip
    checks = [Check("test improvement", improved, detail),
              _regression_result(out.regressions, out.pvalues, out.limit, design.regression_q, out.trials,
                                 primary)]  # fmt: skip
    for tag, st in out.strata.items():
        bad = st["regressions"]
        if not st["cases"]:
            d = "no test case has this tag: nothing to protect (check the tag)"
        else:
            d = (f"{len(bad)} of {st['cases']} cases significantly worse (Holm at {policy.alpha:.3g} within the "
                 f"stratum; any rejects)")  # fmt: skip
            if bad:
                d += ": " + ", ".join(bad[:5])
        checks.append(Check(f"must-pass: {tag}", not bad, d))
    record = {**(paired.get("plan") or {}), "statistics": out.to_dict()}
    if seq is not None:
        record["sequential"] = seq.to_dict()
        record["decision"] = paired.get("decision")
    return checks, record, ft


def _variance(b_scores: dict, c_scores: dict, cases, policy, strata, primary: PairedResult) -> dict:
    """What the stratified bootstrap did: both intervals, and why it is valid here. `b_scores` and
    `c_scores`: the case scores as compared (`fiden.evals.exclusion`)."""
    plain = paired_compare(b_scores, c_scores, _groups(cases), confidence=policy.confidence)
    wide, narrow = plain.ci_high - plain.ci_low, primary.ci_high - primary.ci_low
    scored = set(b_scores) & set(c_scores)
    counts: dict[str, int] = {}
    for g in {c.group for c in cases if c.id in scored}:
        counts[strata.get(g, "")] = counts.get(strata.get(g, ""), 0) + 1
    return {
        "method": "stratified bootstrap",
        "strata": dict(sorted(counts.items())),
        "ci_plain": [plain.ci_low, plain.ci_high],
        "ci_stratified": [primary.ci_low, primary.ci_high],
        "width_ratio": narrow / wide if wide > 0 else 1.0,
        "used": True,
        "why": "each stratum's size (the parent test set, and each aim's quota of new cases) was fixed before "
        "any of its cases ran, so the test set is a stratified sample by design and the spread between "
        "strata is not sampling noise; the point estimate is the plain mean either way",
    }


def primary_check_passed(checks: list[Check]) -> bool:
    return any(c.name == "test improvement" and c.passed for c in checks)
