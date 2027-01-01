"""The issue store: one versioned JSON file in the work dir (`<workdir>/issues/issues.json`).

An issue keeps its id for good. It follows one or more *keys*: failure-type keys from the monitor's
catalog (`fiden.loop.FailureTypes`: a mechanical signature, or `type:<slug>` for a type a model named),
or a drift metric (`pass_rate`, `component:<name>`, `session_pass_rate`). A failure type whose wording
drifts, so that a second key is made for what is the same failure, is folded into the issue already
following the first (`fiden.cluster`'s near-duplicate test, within one error class): the issue keeps its
id, its status and its history, and gains the key as an alias.

What is computed on every refresh (`stats`, `detection`, `confidence`, `caused_by`, `blame`, `severity`)
is stored too, so `fiden issues`, MCP and `fiden ui` read it without recomputing; what people decide
(status, history, tags, notes) is only ever changed by them or by evidence the monitor records
(`history` says which).

The file is written whole, atomically (a temporary file, then a rename), under a lock shared by the
monitor and every command that changes an issue, so a status change made while a monitor run is
writing is never lost. Its `format` and `version` say how to read it: a fiden that finds a newer
version refuses to write it rather than drop what it does not know."""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from fiden import jsonl

FORMAT = "fiden.issues"
VERSION = 1
STATUSES = ("open", "acknowledged", "resolved", "regressed", "ignored")
SEVERITIES = ("low", "medium", "high", "critical")
# what a person may do to an issue, and from which statuses (resolve and ignore from any)
ACTIONS = {
    "ack": ("acknowledged", ("open", "regressed")),
    "resolve": ("resolved", ("open", "acknowledged", "regressed", "ignored")),
    "ignore": ("ignored", ("open", "acknowledged", "regressed", "resolved")),
    "reopen": ("open", ("acknowledged", "resolved", "ignored", "regressed")),
}


class IssueStoreError(RuntimeError):
    pass


@dataclass
class Issue:
    id: str
    kind: str  # failure_type | metric
    keys: list[str]  # what it follows: failure-type keys (the first named it) or one drift metric key
    title: str
    description: str = ""
    error_class: str | None = None  # fiden.attribution's class of its failures (tool, model, quality, ...)
    status: str = "open"
    history: list[dict] = field(default_factory=list)  # {"at", "status", "by", "note"}, oldest first
    created_at: float = 0.0
    first_seen: float | None = None  # traffic time of its first failing run
    last_seen: float | None = None
    tags: list[str] = field(default_factory=list)  # set by people
    auto_tags: list[str] = field(default_factory=list)  # set by fiden: error class, [issues] tags
    severity: str = "low"
    severity_reasons: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    detection: dict = field(default_factory=dict)
    confidence: dict = field(default_factory=dict)
    caused_by: dict = field(default_factory=dict)
    blame: dict = field(default_factory=dict)
    examples: list[dict] = field(default_factory=list)
    # caused-by: each deploy boundary's final test, frozen once its window closed (fiden.issues.caused)
    boundaries: dict[str, dict] = field(default_factory=dict)
    alerted: dict[str, Any] = field(default_factory=dict)  # event kind -> the marker last alerted
    resolved_at: float | None = None
    verified: bool | None = None  # resolved: did the monitor see the rate back (True) or not yet
    updated_at: float = 0.0

    @property
    def all_tags(self) -> list[str]:
        return sorted(set(self.tags) | set(self.auto_tags))

    @property
    def active(self) -> bool:
        return self.status in ("open", "acknowledged", "regressed")

    def set_status(self, status: str, by: str, note: str = "", at: float | None = None) -> bool:
        """Change the status (False when it already is), keeping the history."""
        if status not in STATUSES:
            raise ValueError(f"status {status!r}: one of {', '.join(STATUSES)}")
        if status == self.status:
            return False
        at = time.time() if at is None else at
        self.history.append({"at": round(at, 3), "status": status, "from": self.status, "by": by,
                             **({"note": note[:500]} if note else {})})  # fmt: skip
        self.status = status
        if status == "resolved":
            self.resolved_at = round(at, 3)
            self.verified = by == "monitor"
        elif status in ("open", "regressed"):
            self.verified = None
        return True

    def to_dict(self) -> dict:
        return asdict(self) | {"tags_all": self.all_tags}

    @classmethod
    def from_dict(cls, d: dict) -> Issue:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class IssueSet:
    issues: dict[str, Issue] = field(default_factory=dict)
    next: int = 1
    updated_at: float | None = None
    source: dict = field(default_factory=dict)  # what the last refresh read: store, epoch, runs
    # every release seen, with its first scored run and its caused-by slot in that week (fiden.issues.caused)
    releases: dict[str, dict] = field(default_factory=dict)

    def new_id(self) -> str:
        i = f"ISS-{self.next}"
        self.next += 1
        return i

    def by_key(self) -> dict[str, Issue]:
        return {k: iss for iss in self.issues.values() for k in iss.keys}

    def find(self, ref: str) -> Issue:
        """An issue by id (`ISS-3`, `iss-3`, `3`) or by one of its keys."""
        ref = ref.strip()
        cand = ref.upper() if ref.upper().startswith("ISS-") else f"ISS-{ref}" if ref.isdigit() else ref
        if cand in self.issues:
            return self.issues[cand]
        hit = self.by_key().get(ref)
        if hit is not None:
            return hit
        raise KeyError(f"no issue {ref!r} (fiden issues lists them)")

    def ordered(self) -> list[Issue]:
        """Inbox order: active first, then by severity, users affected and share of runs."""
        rank = {s: i for i, s in enumerate(SEVERITIES)}

        def key(iss: Issue):
            st = iss.stats or {}
            return (not iss.active, -rank.get(iss.severity, 0), -(st.get("users") or 0), -(st.get("rate") or 0.0),
                    -(iss.last_seen or 0.0))  # fmt: skip

        return sorted(self.issues.values(), key=key)


class IssueStore:
    def __init__(self, workdir: str | Path):
        self.dir = Path(workdir) / "issues"
        self.path = self.dir / "issues.json"

    def exists(self) -> bool:
        return self.path.is_file()

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        self.dir.mkdir(parents=True, exist_ok=True)
        with jsonl.locked(self.dir / "issues.lock"):
            yield

    def load(self) -> IssueSet:
        if not self.path.is_file():
            return IssueSet()
        try:
            d = json.loads(self.path.read_text())
        except (OSError, ValueError) as exc:
            raise IssueStoreError(
                f"{self.path} cannot be read ({type(exc).__name__}); it is left as it is"
            ) from None
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise IssueStoreError(f"{self.path} is not a fiden issues file")
        v = d.get("version")
        if not isinstance(v, int) or v > VERSION:
            raise IssueStoreError(
                f"{self.path} was written by a newer fiden (format version {v}); upgrade fiden"
            )
        issues = {}
        for item in d.get("issues") or []:
            if isinstance(item, dict) and item.get("id"):
                iss = Issue.from_dict(item)
                issues[iss.id] = iss
        return IssueSet(
            issues,
            int(d.get("next") or len(issues) + 1),
            d.get("updated_at"),
            d.get("source") or {},
            d.get("releases") or {},
        )

    def save(self, s: IssueSet) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        body = {"format": FORMAT, "version": VERSION, "next": s.next, "updated_at": s.updated_at,
                "source": s.source, "releases": s.releases, "issues": [asdict(i) for i in s.ordered()]}  # fmt: skip
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=1, default=str))
        tmp.replace(self.path)

    def act(self, ref: str, action: str | None, by: str = "human", note: str = "", tags: list[str] | None = None,
            untag: list[str] | None = None) -> Issue:  # fmt: skip
        """A person's change to one issue: `action` (ack, resolve, ignore, reopen) or None, and tags."""
        with self.locked():
            s = self.load()
            iss = s.find(ref)
            if action:
                if action not in ACTIONS:
                    raise ValueError(f"action {action!r}: one of {', '.join(ACTIONS)}")
                status, allowed = ACTIONS[action]
                if iss.status == status:
                    pass
                elif iss.status not in allowed:
                    raise ValueError(f"{iss.id} is {iss.status}: {action} does not apply (reopen it first)")
                else:
                    iss.set_status(status, by, note)
            elif note:
                iss.history.append(
                    {"at": round(time.time(), 3), "status": iss.status, "by": by, "note": note[:500]}
                )
            for t in tags or []:
                t = _tag(t)
                if t and t not in iss.tags:
                    iss.tags.append(t)
            for t in untag or []:
                t = _tag(t)
                if t in iss.tags:
                    iss.tags.remove(t)
            iss.updated_at = round(time.time(), 3)
            self.save(s)
            return iss


def _tag(text: str) -> str:
    return "".join(c for c in str(text).strip().lower().replace(" ", "-") if c.isalnum() or c in "-_:.")[:40]
