"""Test-set versions: new held-out cases added to a test set without ever mixing them in silently.

`fiden tests generate --to-power` writes new cases into a new version under the work dir
(`testsets/<id>/`), never into an existing test set:

- `manifest.json`: the parent test set's fingerprint (and the parent version, if any), what the
  cases were aimed at, the plan that sized them, and the cases dropped as duplicates;
- `cases.jsonl`: the cases, each marked `meta["fiden_testset"]` (version, aim, stratum);
- `expectations.jsonl`: an `ExpectationStore`, so they are reviewed with the existing flow
  (`fiden review --tests <that file>`). Only confirmed cases count; `--accept` confirms them all.

A version's test set is its parent's cases plus its confirmed cases, so it has its own fingerprint,
and the gate ledger starts fresh on it. A gate judged on the parent is continued on it with
`fiden gate --continue` (`fiden.evals.continuation`), which counts the looks; judging the same
candidate on it as if for the first time is refused.

Duplicates: a new case is dropped when its normalized text (lower case, punctuation and runs of
space removed) equals, or its word 4-gram Jaccard similarity is at least the project's
`max_similarity` to, any train, validation or test case, any case of an earlier version, or a
case kept earlier in the same run. No embedding is needed.

Aim: the cases are written for the base config's failure types (its failing runs on train,
validation and test, clustered) with failing cases as examples. They are aimed by their content
only: no case is kept or dropped because of how the base config scored on it. (Keeping only the new
cases the base fails, judged by the same runs the gate then uses, would pick cases whose base runs
were unlucky: regression to the mean would make an unchanged config look better on them.)

Strata: the quota of cases per aim is fixed before any of them runs, and the parent's cases are one
more stratum of fixed size, so a version is a stratified sample by design. The gate's bootstrap
resamples within these strata (`design_strata`, `fiden.evals.stats.bootstrap_interval`): the
spread between strata is fixed by the design, not sampling noise."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from fiden.evals.cases import Case, case_text, load_cases, save_cases, similarity

PROVENANCE = "fiden_testset"
ORIGINAL = "original"


@dataclass
class CaseSpec:
    """How a project's cases are written: a brief for the model, the JSON shape of one case, and how
    that JSON becomes a Case (raise ValueError with a reason for a malformed one). Set it as
    `Project.testgen`; without it, the shape is taken from an existing case."""

    brief: str = ""
    schema: str = ""
    to_case: Callable[[dict, dict, int], Case] | None = None


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def design_strata(cases: list[Case]) -> dict[str, str] | None:
    """group -> stratum for a test-set version: each generated case's aim, ORIGINAL for the parent's
    cases. None for a test set with no generated cases (nothing to stratify by design)."""
    if not any(PROVENANCE in c.meta for c in cases):
        return None
    out: dict[str, str] = {}
    for c in sorted(cases, key=lambda c: c.id):
        prov = c.meta.get(PROVENANCE) or {}
        out.setdefault(c.group, str(prov.get("stratum") or ORIGINAL))
    return out


# -- dedupe ---------------------------------------------------------------------------------------
@dataclass
class Dedupe:
    """Drop new cases that copy, or nearly copy, a known one."""

    known: dict[str, str]  # case id -> text
    max_similarity: float = 0.6
    text: Callable[[Case], str] = case_text
    _norm: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        self._norm = {normalized(t): cid for cid, t in self.known.items() if t.strip()}

    def check(self, case: Case) -> str | None:
        """Why `case` is a duplicate, or None; a kept case becomes known."""
        t = self.text(case)
        if not t.strip():
            return "empty: the case has no text to compare"
        n = normalized(t)
        if n in self._norm:
            return f"duplicate: same text as {self._norm[n]}"
        best, who = 0.0, None
        for cid, k in self.known.items():
            s = similarity(t, k)
            if s > best:
                best, who = s, cid
        if best >= self.max_similarity:
            return f"duplicate: {best:.2f} similar to {who}"
        self.known[case.id] = t
        self._norm[n] = case.id
        return None


# -- versions -------------------------------------------------------------------------------------
@dataclass
class Version:
    """One test-set version under `<workdir>/testsets/<id>`."""

    root: Path
    manifest: dict

    @property
    def id(self) -> str:
        return self.manifest["id"]

    @property
    def tests_file(self) -> Path:
        return self.root / "expectations.jsonl"

    def cases(self) -> list[Case]:
        path = self.root / "cases.jsonl"
        return load_cases(path) if path.exists() else []

    def store(self):
        from fiden.groundtruth import ExpectationStore

        return ExpectationStore(self.tests_file)

    def confirmed(self) -> list[Case]:
        """The cases a reviewer confirmed (with the expected outcome as confirmed: a reviewer may
        have edited it); drafts and rejected cases do not count."""
        by_case = {e.case_id: e for e in self.store().load().values() if e.case_id}
        out = []
        for c in self.cases():
            e = by_case.get(c.id)
            if e is None or e.status != "confirmed":
                continue
            if e.edited:
                wrapped = (c.meta.get(PROVENANCE) or {}).get("wrapped")
                expected = (
                    e.expected.get("answer") if wrapped and isinstance(e.expected, dict) else e.expected
                )
                c = Case(c.id, c.inputs, expected, c.tags, c.meta)
            out.append(c)
        return out

    def status(self) -> dict[str, int]:
        counts = {"draft": 0, "confirmed": 0, "rejected": 0}
        ids = {c.id for c in self.cases()}
        for e in self.store().load().values():
            if e.case_id in ids:
                counts[e.status] = counts.get(e.status, 0) + 1
        return counts

    def summary(self) -> str:
        s = self.status()
        return (f"test set {self.id}: {len(self.cases())} new cases on {self.manifest['parent_fingerprint']} "
                f"({s['confirmed']} confirmed, {s['draft']} waiting for review, {s['rejected']} rejected)")  # fmt: skip


def versions_dir(workdir: str | Path) -> Path:
    return Path(workdir) / "testsets"


def list_versions(workdir: str | Path) -> list[Version]:
    root = versions_dir(workdir)
    out = []
    for d in sorted(root.glob("*/manifest.json")) if root.exists() else []:
        try:
            out.append(Version(d.parent, json.loads(d.read_text())))
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(out, key=lambda v: v.manifest.get("created", 0))


def get_version(workdir: str | Path, vid: str) -> Version:
    path = versions_dir(workdir) / vid / "manifest.json"
    if not path.exists():
        raise ValueError(f"no test-set version {vid!r} in {versions_dir(workdir)}")
    return Version(path.parent, json.loads(path.read_text()))


def latest_child(workdir: str | Path, parent_fingerprint: str) -> Version | None:
    kids = [v for v in list_versions(workdir) if v.manifest.get("parent_fingerprint") == parent_fingerprint]
    return kids[-1] if kids else None


def test_cases(project, version: str | None) -> list[Case]:
    """The test set of `version` (None: the project's own test split): its parent's cases, checked
    against the parent's fingerprint, plus its confirmed cases."""
    from fiden.evals.gate import project_fingerprint

    if version is None:
        return list(project.splits().test)
    v = get_version(project.workdir, version)
    parent = test_cases(project, v.manifest.get("parent_version"))
    fp = project_fingerprint(project, parent)
    if fp != v.manifest["parent_fingerprint"]:
        raise ValueError(f"test set {v.id} was made on test set {v.manifest['parent_fingerprint']}, but "
                         f"its parent is now {fp}: the parent's cases or scorer changed")  # fmt: skip
    have = {c.id for c in parent}
    return parent + [c for c in v.confirmed() if c.id not in have]


def on_version(project, version: str | None):
    """The project as a gate on test-set `version` sees it: train and validation as they are, the test
    split replaced by the version's test set (its parent's cases plus its confirmed ones). Its test
    fingerprint is the version's, so the ledger counts its looks there; the version's cases are never
    moved into train or validation. Lets a search (`Optimizer`, `fiden improve`) gate on a version."""
    import dataclasses

    from fiden.evals.cases import Splits
    from fiden.evals.gate import fingerprint

    if version is None:
        return project
    s = project.splits()
    test = test_cases(project, version)
    have = {c.id for c in project.cases}
    view = dataclasses.replace(project, cases=[*project.cases, *(c for c in test if c.id not in have)])
    view._splits = (fingerprint(view.cases, view.scorer),
                    Splits(list(s.train), list(s.val), test, list(s.excluded), s.merged, s.fractions, s.pinned))  # fmt: skip
    return view


def new_version(workdir: str | Path, parent_fingerprint: str, parent_version: str | None, **info) -> Version:
    root = versions_dir(workdir)
    root.mkdir(parents=True, exist_ok=True)
    k = len(list(root.glob("*/manifest.json"))) + 1
    vid = f"ts{k}-{parent_fingerprint[:8]}"
    while (root / vid).exists():
        k += 1
        vid = f"ts{k}-{parent_fingerprint[:8]}"
    (root / vid).mkdir()
    manifest = {"id": vid, "parent_fingerprint": parent_fingerprint, "parent_version": parent_version,
                "created": time.time(), **info}  # fmt: skip
    (root / vid / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return Version(root / vid, manifest)


# -- aiming ---------------------------------------------------------------------------------------
@dataclass
class Aim:
    label: str
    size: int  # failing runs of this type
    examples: list[str]  # texts of failing cases of this type
    cases: list[str] = field(default_factory=list)


def aims_from_traces(traces, cases: dict[str, Case], text: Callable[[Case], str] = case_text,
                     llm=None, examples: int = 3) -> list[Aim]:  # fmt: skip
    """The base config's failure types in these runs (`fiden.cluster.cluster_failures`), each with
    the texts of a few failing cases, largest first."""
    from fiden.cluster import cluster_failures

    clusters = cluster_failures([t for t in traces if t.case_id in cases], llm)
    out = []
    for c in clusters:
        ids = [cid for cid in c.case_ids if cid in cases]
        if ids:
            out.append(Aim(c.label, c.size, [text(cases[i])[:600] for i in ids[:examples]], ids))
    return sorted(out, key=lambda a: (-a.size, a.label))


def quotas(aims: list[Aim], total: int) -> dict[str, int]:
    """`total` cases shared out over the aims in proportion to their size (largest remainder)."""
    if not aims or total <= 0:
        return {}
    weight = sum(a.size for a in aims) or len(aims)
    raw = {a.label: total * (a.size or 1) / weight for a in aims}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: -(raw[k] - out[k]))[: total - sum(out.values())]:
        out[k] += 1
    return {k: v for k, v in out.items() if v}


# -- generation -----------------------------------------------------------------------------------
def _default_spec(example: Case) -> CaseSpec:
    keys = sorted(example.inputs)
    shown = json.dumps({"inputs": example.inputs, "expected": example.expected, "tags": example.tags},
                       default=str)[:2000]  # fmt: skip
    schema = (f'One JSON object per case: {{"inputs": {{...}}, "expected": ..., "tags": [...]}}, with the '
              f"same input keys ({', '.join(keys)}) and an expected value of the same shape as this "
              f"existing case:\n{shown}")  # fmt: skip

    def to_case(raw: dict, spec: dict, index: int) -> Case:
        if not isinstance(raw, dict) or not isinstance(raw.get("inputs"), dict):
            raise ValueError("a case needs an inputs object")
        if sorted(raw["inputs"]) != keys:
            raise ValueError(f"inputs must have the keys {keys}, not {sorted(raw['inputs'])}")
        tags = raw.get("tags") or []
        if not isinstance(tags, list):
            raise ValueError("tags must be a list")
        return Case(str(raw.get("id") or ""), raw["inputs"], raw.get("expected"), [str(t) for t in tags], {})

    return CaseSpec("", schema, to_case)


@dataclass
class Generated:
    version: Version
    kept: list[Case]
    dropped: list[tuple[str, str]]  # (what, why)
    asked: int  # cases asked for


def generate_to_power(
    project,
    llm,
    want: int,
    parent_fingerprint: str,
    parent_version: str | None,
    aims: list[Aim],
    *,
    accept: bool = False,
    plan: dict | None = None,
    gate: str | None = None,
    llm_name: str = "",
    max_rounds: int = 4,
    log: Callable[[str], None] = lambda s: None,
) -> Generated:
    """Write `want` new held-out cases aimed at `aims` into a new test-set version (see the module
    docstring), asking the model again for what dedupe or the structure check dropped, up to
    `max_rounds` rounds. `accept` confirms them all; otherwise they wait for review."""
    from fiden.evals.generate import CaseGenerator
    from fiden.groundtruth import Expectation, ExpectationStore, expectation_id

    parent = test_cases(project, parent_version)
    every = list(project.cases) + parent
    for v in list_versions(project.workdir):
        every += v.cases()
    spec = getattr(project, "testgen", None) or CaseSpec()
    if not spec.schema or spec.to_case is None:
        example = next(iter(parent or project.cases), None)
        if example is None:
            raise ValueError("no case to take the shape of new cases from: set Project.testgen")
        default = _default_spec(example)
        spec = CaseSpec(spec.brief, spec.schema or default.schema, spec.to_case or default.to_case)
    text = project.case_text or case_text
    dedupe = Dedupe({c.id: text(c) for c in every}, project.max_similarity, text)
    brief = spec.brief or (project.behavior or "").strip() or f"Test cases for the {project.name} agent."
    brief += ("\n\nThese cases will be held out to test a change to the agent. Write cases of the kinds "
              "it currently gets wrong, like the examples given, but new: different specifics, not "
              "rewordings.")  # fmt: skip
    version = new_version(project.workdir, parent_fingerprint, parent_version, gate=gate, plan=plan,
                          llm=llm_name, aims=[{"label": a.label, "size": a.size} for a in aims],
                          wanted=want)  # fmt: skip
    taken = {c.id for c in every}
    kept: list[Case] = []
    dropped: list[tuple[str, str]] = []
    asked = 0
    share = quotas(aims, want) if aims else {"": want}
    by_label = {a.label: a for a in aims}
    got = dict.fromkeys(share, 0)

    def mark(case: Case, spec_row: dict, index: int) -> Case:
        cid = case.id if case.id and case.id not in taken else ""
        k = len(taken)
        while not cid or cid in taken:
            cid, k = f"{version.id}-{k:03d}", k + 1
        taken.add(cid)
        wrapped = not isinstance(case.expected, dict)
        prov = {"version": version.id, "aim": spec_row.get("aim") or None,
                "stratum": f"aim:{spec_row['aim']}" if spec_row.get("aim") else "generated",
                "generated_by": llm_name, **({"wrapped": True} if wrapped else {})}  # fmt: skip
        return Case(cid, case.inputs, case.expected, list(case.tags), {**case.meta, PROVENANCE: prov})

    gen = CaseGenerator(llm, brief, spec.schema, spec.to_case, max_similarity=1.01, describe=text,
                        mark=mark)  # fmt: skip
    for _ in range(max_rounds):
        specs = []
        for label, n in share.items():
            a = by_label.get(label)
            for i in range(n - got[label]):
                row = {"aim": label} if label else {}
                if a is not None and a.examples:
                    row["like this failing case"] = a.examples[i % len(a.examples)]
                specs.append(row)
        if not specs:
            break
        asked += len(specs)
        out = gen.generate(specs, existing=every + kept, log=log)
        dropped += [(json.dumps(raw, default=str)[:200], why) for raw, why in out.rejected]
        for case in out.accepted:
            why = dedupe.check(case)
            label = (case.meta[PROVENANCE].get("aim") or "") if PROVENANCE in case.meta else ""
            if why is not None:
                dropped.append((case.id, why))
            elif got.get(label, 0) < share.get(label, 0):
                kept.append(case)
                got[label] = got.get(label, 0) + 1
    save_cases(kept, version.root / "cases.jsonl")
    store = ExpectationStore(version.tests_file)
    for c in kept:
        expected = c.expected if isinstance(c.expected, dict) else {"answer": c.expected}
        prov = c.meta[PROVENANCE]
        store.add(Expectation(
            expectation_id({"case": c.id, "inputs": c.inputs}), dict(c.inputs), expected,
            status="confirmed" if accept else "draft", case_id=c.id, group=c.group, tags=list(c.tags),
            drafted_by=llm_name or "generate --to-power",
            rationale=f"aimed at: {prov.get('aim') or 'the current test mix'} (test set {version.id})",
            reviewed_by="--accept" if accept else None,
        ))  # fmt: skip
    version.manifest.update({"cases": [c.id for c in kept], "dropped": dropped, "asked": asked,
                             "accepted_without_review": accept})  # fmt: skip
    (version.root / "manifest.json").write_text(json.dumps(version.manifest, indent=1, default=str))
    return Generated(version, kept, dropped, asked)
