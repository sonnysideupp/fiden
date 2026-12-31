"""What a sink is given, independent of the tool it writes to.

A sink takes three kinds of record:

- `Score`: one fiden result about one subject (a trace, an observation in it, or an experiment). Its
  `id` is derived from what it is about and its name, never from its value, so writing it again
  updates it in place instead of adding a second one.
- a gate record (`fiden.sinks.records.gate_record`): one gate run, both sides' runs and the verdict.
  A sink turns it into its tool's experiments with `post_experiment`.
- `PromptVersion`: the prompt text of an accepted candidate, with the evidence behind it.

Every text that leaves the machine goes through `Scrub` first: the `[privacy]` filter, then a length
cap. By default a sink writes ids, numbers and fiden's own reasons, never a test run's input, output,
scorer detail or error text (`--include-content` sends them)."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from fiden.redact import Redactor
from fiden.text import clip

# uuid5 namespace for fiden's score ids: the same subject and name give the same id on every machine
_NS = uuid.UUID("6b1d0c3e-8f2a-5c47-9e1b-f1de0a7c2b10")

# Labels fiden never sets on a prompt version: promotion stays a human step.
PROTECTED_LABELS = frozenset({"production", "latest"})
CERTIFIED_LABEL = "fiden-certified"

KINDS = ("boolean", "numeric", "categorical")


@dataclass
class Score:
    name: str  # fiden.verdict, fiden.audit_flag, ...
    value: bool | float | str
    kind: str  # boolean | numeric | categorical
    trace_id: str | None = None
    observation_id: str | None = None
    experiment_id: str | None = None  # a score on a whole experiment (Langfuse: a dataset run)
    comment: str | None = None  # a short reason, already scrubbed
    metadata: dict = field(default_factory=dict)  # ids and numbers only
    at: float | None = None  # a fixed time, so a re-write updates rather than adds
    key: str = ""  # tells apart several scores of one name on one subject (two audit flags)
    environment: str | None = None
    # where the subject lives in the tool, for a tool that needs it to address a score (LangSmith: the
    # tracing project's id; Braintrust: `project_logs:<project id>` or `experiment:<experiment id>`).
    # Not part of the id: the subject is the same wherever it is filed.
    container: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"score kind {self.kind!r}: one of {KINDS}")
        if not (self.trace_id or self.experiment_id):
            raise ValueError(f"score {self.name}: needs a trace or an experiment")

    @property
    def id(self) -> str:
        subject = [self.trace_id or "", self.observation_id or "", self.experiment_id or ""]
        return stable_uuid(self.name, *subject, self.key)

    @property
    def short_name(self) -> str:
        """The name without fiden's prefix: `verdict` for `fiden.verdict`."""
        return self.name.removeprefix("fiden.")


@dataclass
class PromptVersion:
    name: str  # the prompt's name in the tool (a folder path is part of it)
    prompt: str | list[dict]  # text, or chat messages [{role, content}]
    run_id: str  # the gate run that accepted it
    commit_message: str
    evidence: dict  # verdict, the statistic it was decided on, CI, fingerprint, experiment ids, report link
    config_key: str = ""  # which config value it came from
    labels: list[str] = field(default_factory=lambda: [CERTIFIED_LABEL])

    def __post_init__(self) -> None:
        bad = PROTECTED_LABELS & set(self.labels)
        if bad:
            raise ValueError(f"fiden never sets {sorted(bad)} on a prompt version: promotion is a human step")

    @property
    def kind(self) -> str:
        if isinstance(self.prompt, str):
            return "text"
        if isinstance(self.prompt, list) and all(
            isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
            for m in self.prompt
        ):
            return "chat"
        raise ValueError(
            f"{self.config_key or self.name}: a prompt is a string or a list of {{role, content}}"
        )

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.prompt, sort_keys=True).encode()).hexdigest()[:12]


@dataclass
class PushResult:
    """What one call wrote. `requests` lists each request as (method, path, summary): the summary
    names ids and counts, never content or credentials."""

    written: int = 0
    skipped: int = 0  # already there (an experiment that exists, a version already certified)
    rejected: int = 0
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    requests: list[tuple[str, str, str]] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)

    def add(self, other: PushResult) -> PushResult:
        self.written += other.written
        self.skipped += other.skipped
        self.rejected += other.rejected
        self.errors += other.errors
        self.notes += other.notes
        self.requests += other.requests
        self.ids += other.ids
        return self


class Sink(Protocol):
    """Where results are written. Each method returns what it wrote; with `dry_run` a sink sends
    nothing and needs no credentials, and its result lists the requests it would make."""

    name: str
    dry_run: bool
    scrub: Scrub  # the [privacy] filter every text it sends goes through

    def post_scores(self, scores: list[Score]) -> PushResult: ...

    def post_experiment(self, record: dict, *, include_content: bool = False) -> PushResult: ...

    def post_prompt_version(self, version: PromptVersion) -> PushResult: ...


class Scrub:
    """The `[privacy]` filter for text a sink sends: redacted (emails, keys, card numbers, ... become
    placeholders, which are never put back) and cut to `limit` characters."""

    def __init__(self, kinds: tuple[str, ...] | list[str] = (), patterns: dict[str, str] | None = None):
        self._kinds, self._patterns = list(kinds), dict(patterns or {})
        self._redactor = Redactor(self._kinds, self._patterns) if (kinds or patterns) else None

    @classmethod
    def from_settings(cls, settings: Any) -> Scrub:
        return cls(tuple(settings.pii), dict(settings.pii_patterns))

    def text(self, value: Any, limit: int = 200) -> str:
        text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
        text = " ".join(text.split())
        if self._redactor is not None:
            text = self._redactor.redact(text)
        return clip(text, limit, one_line=False)

    def value(self, value: Any, limit: int = 2000) -> str:
        """A whole value (an input, an output) as scrubbed JSON text, for `--include-content`."""
        text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
        if self._redactor is not None:
            text = self._redactor.redact(text)
        return clip(text, limit, one_line=False)

    @property
    def found(self) -> dict[str, int]:
        return self._redactor.found if self._redactor is not None else {}

    def sensitive(self, value: Any) -> list[str]:
        """The kinds of sensitive value in `value`, without changing it: for text that must be sent
        exactly as it is or not at all, such as a prompt to certify."""
        if self._redactor is None:
            return []
        text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
        probe = Redactor(self._kinds, self._patterns)
        probe.redact(text)
        return sorted(probe.found)


# -- certifying a prompt: one rule for every sink ----------------------------------------------------------
@dataclass(frozen=True)
class Certified:
    """The prompt version that holds the certified label in a tool now, as read back from it.

    `run` and `at` are fiden's evidence on it (the gate run that certified it, and when that gate ran);
    a version fiden did not make has neither. `made` is when the tool made it, or moved the label to
    it: never earlier than the run behind it, so it stands in for `at` when there is no evidence.
    `raw` is the tool's own object, for the sink that read it."""

    ref: str  # how the tool names it in a note: a version number, a commit hash
    run: str | None = None
    at: float | None = None
    made: float | None = None
    raw: Any = field(default=None, compare=False, repr=False)

    @classmethod
    def of(cls, ref: Any, evidence: Any = None, made: Any = None, raw: Any = None) -> Certified:
        """From the evidence fiden stored on a version (`PromptVersion.evidence`, as the tool gives it
        back) and the tool's own creation time (epoch seconds or ISO 8601)."""
        ev = evidence if isinstance(evidence, Mapping) else {}
        return cls(str(ref), str(ev["run"]) if ev.get("run") else None, _seconds(ev.get("at")),
                   _seconds(made), raw)  # fmt: skip


def _seconds(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    try:
        return float(value)
    except (TypeError, ValueError):
        from fiden.tracing.sources._common import parse_time

        return parse_time(value) or None


def certify_refusal(held: Certified | None, version: PromptVersion) -> str | None:
    """Why `version` must not take the certified label from `held`, or None to go ahead.

    The rule, the same for every tool: the label never moves backwards. Pushing a gate run again
    changes nothing (`held` is already its version), and an older accepted run pushed after a newer
    one leaves the newer run's prompt certified: a version certified by a gate run that is not older
    than this one (a tie included) keeps the label. A version without fiden's evidence is judged by
    when the tool made it. Unknown either way: go ahead."""
    if held is None:
        return None
    if held.run is not None and held.run == version.run_id:
        return f"prompt {version.name}: {held.ref} is already certified by run {version.run_id}"
    ours = _seconds(version.evidence.get("at"))
    theirs = held.at if held.at is not None else held.made
    if ours is None or theirs is None or theirs < ours:
        return None
    why = (f"{held.ref} is certified by gate run {held.run}, which is not older than run {version.run_id}"
           if held.run else f"{held.ref} was made after run {version.run_id}, and not by fiden")  # fmt: skip
    return f"prompt {version.name}: not certified, {why}; the certified prompt never moves back to an older run's"


class CertifiesPrompts:
    """`post_prompt_version` for every sink, so the rule above is applied in one place. A sink
    implements three methods:

    - `version_request(version) -> (method, path, summary)`: the request a dry run lists;
    - `certified(version) -> Certified | None`: the version holding the certified label now;
    - `put_version(version, held, res)`: write the new version and move the label to it, recording
      what it did in `res` (errors it can name itself, `written`, ids, notes). An `APIError` it raises
      is recorded here."""

    dry_run: bool

    def version_request(self, version: PromptVersion) -> tuple[str, str, str]:
        raise NotImplementedError

    def certified(self, version: PromptVersion) -> Certified | None:
        raise NotImplementedError

    def put_version(self, version: PromptVersion, held: Certified | None, res: PushResult) -> None:
        raise NotImplementedError

    def post_prompt_version(self, version: PromptVersion) -> PushResult:
        from fiden.tracing.http_api import APIError

        res = PushResult()
        res.requests.append(self.version_request(version))
        if self.dry_run:
            return res
        try:
            held = self.certified(version)
            refusal = certify_refusal(held, version)
            if refusal:
                res.skipped += 1
                res.notes.append(refusal)
                return res
            self.put_version(version, held, res)
        except APIError as exc:
            res.errors.append(str(exc))
        return res


def stable_uuid(*parts: str) -> str:
    """A UUID from `parts` alone: the same on every machine and every run, so writing a record again
    addresses the same one instead of adding another."""
    return str(uuid.uuid5(_NS, "\x1f".join(parts)))


def batches(rows: list, size: int, max_bytes: int = 4_000_000) -> list[list]:
    """`rows` in requests of at most `size` rows and about `max_bytes` of JSON."""
    out, cur, nbytes = [], [], 0
    for r in rows:
        n = len(json.dumps(r, default=str))
        if cur and (len(cur) >= size or nbytes + n > max_bytes):
            out.append(cur)
            cur, nbytes = [], 0
        cur.append(r)
        nbytes += n
    return out + ([cur] if cur else [])


def item_ids(run_id: str, side: str, item: str) -> tuple[str, str]:
    """Deterministic (trace id, span id) for one experiment item's run, as OpenTelemetry hex: 32 and 16
    characters. The same gate run written twice gets the same ids."""
    h = hashlib.sha256(f"fiden\x1f{run_id}\x1f{side}\x1f{item}".encode()).hexdigest()
    return h[:32], h[32:48]
