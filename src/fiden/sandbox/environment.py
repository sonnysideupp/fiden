"""The sandbox: an environment compiled per case from production traces.

`Sandbox` holds what the recordings say (fixtures, the tools seen, their response shapes, the releases
they came from) and how each tool is served (`ToolPolicy`: its backends in order, whether it writes,
how its arguments are normalized). Called with a case it returns that case's `Environment`: a cassette
whose tool calls are answered by the tool's backends, matched against the case's own recorded runs
first, with session state tracked per run. Give it to a project as its recordings:

    sandbox = fd.sandbox.Sandbox(".fiden/sandbox", tools={
        "db.execute": fd.sandbox.ToolPolicy(["fake", fd.sandbox.Real(Transaction(connect), run_sql)],
                                            normalize="sql", shared=True),
        "email.send": fd.sandbox.ToolPolicy(["fake"], effects="write"),
    })
    project = fd.Project(..., cassettes=sandbox)

Every run made in it carries a fidelity record in `trace.meta["fidelity"]`: how many calls each
backend served, which calls were unmatched and why, tools the sandbox had never seen, and the
sandbox's measured fidelity and staleness at the time (`fiden.sandbox.fidelity`).

On disk (`path`): `fixtures.jsonl`, `runs.jsonl` (the production runs they came from: the cases'
environments and what the fidelity score replays) and `manifest.json` (tools, shapes, releases, the
latest fidelity score, what is stale)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import tempfile
import threading
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.sandbox.backends import Backend, Call, Fake, Live, Real, RunState, backend
from fiden.sandbox.fixtures import (
    Fixture,
    FixtureIndex,
    caps_of,
    compile_traces,
    complete,
    state_key,
    write_key,
)
from fiden.sandbox.normalize import Normalizer, by_name, digest, name_of
from fiden.text import clip
from fiden.tracing.capture import ToolRecording
from fiden.tracing.codec import plain
from fiden.tracing.production import production
from fiden.tracing.recorder import Cassette, Served
from fiden.tracing.span import Trace
from fiden.tracing.store import TraceStore

EFFECTS = ("read", "write")
MISS = ("error", "live")
MANIFEST_VERSION = 1


@dataclass
class ToolPolicy:
    """How one tool is served. `backends`: tried in order ("fake", "live", `Real(...)`,
    `Simulated(...)`). `effects`: "read", or "write" (its calls change the session state later reads
    are matched in). `domain`: the system it reads or writes (default one for all): a write changes the
    state only of reads in its own domain, so sending an email does not unmatch a database read. `normalize`: which calls are the same call ("exact", "sql", "drop:KEY,KEY" or a
    function). `shared`: recordings from other runs may answer this run (the tool's answers depend only
    on its arguments and this run's writes: a reference database, a pinned search index), else only the
    case's own runs do. `miss`: an unmatched call fails ("error") or, for a read, runs live ("live")."""

    backends: list = field(default_factory=lambda: ["fake"])
    effects: str = "read"
    normalize: str | Normalizer = "exact"
    shared: bool = False
    miss: str = "error"
    domain: str = "default"

    def __post_init__(self):
        if self.effects not in EFFECTS:
            raise ValueError(f"effects is one of {EFFECTS}, not {self.effects!r}")
        if self.miss not in MISS:
            raise ValueError(f"miss is one of {MISS}, not {self.miss!r}")
        self.backends = [backend(b) for b in self.backends]
        if not self.backends:
            raise ValueError("a tool needs at least one backend")
        if self.effects == "write" and (
            self.miss == "live" or any(isinstance(b, Live) for b in self.backends)
        ):
            raise ValueError("a tool that writes never runs live in the sandbox: give it Real(...) or 'fake'")
        self.normalizer: Normalizer = by_name(self.normalize)

    def describe(self) -> dict:
        return {"backends": [b.describe() for b in self.backends], "effects": self.effects, "domain": self.domain,
                "normalize": name_of(self.normalizer), "shared": self.shared, "miss": self.miss}  # fmt: skip

    @classmethod
    def from_config(cls, d: dict) -> ToolPolicy:
        """From fiden.toml's `[sandbox.tools."name"]`: backends "fake" and "live" only (real state and
        simulation need code: give the project a Sandbox)."""
        return cls(list(d.get("backends") or ["fake"]), d.get("effects", "read"), d.get("normalize", "exact"),
                   bool(d.get("shared", False)), d.get("miss", "error"), d.get("domain", "default"))  # fmt: skip


def _now() -> float:
    return dt.datetime.now(dt.UTC).timestamp()


def _iso(ts: float | None) -> str | None:
    return dt.datetime.fromtimestamp(ts, dt.UTC).isoformat(timespec="seconds") if ts else None


class Sandbox:
    """Fixtures, tools and fidelity of one agent's sandbox, on disk at `path` (see the module doc)."""

    def __init__(self, path: str | Path = ".fiden/sandbox", tools: dict[str, ToolPolicy] | None = None,
                 default: ToolPolicy | None = None, recording: ToolRecording | None = None):  # fmt: skip
        self.path = Path(path)
        self.tools: dict[str, ToolPolicy] = dict(tools or {})
        self.default = default or ToolPolicy()
        self.recording = recording  # the redaction production recorded with: applied to new calls' arguments
        self._lock = threading.Lock()
        self._index: FixtureIndex | None = None
        self._digest: str | None = None
        self._runs: dict[str, Trace] | None = None
        self.fixtures: list[Fixture] = []
        self.manifest: dict = self._empty_manifest()
        self.load()

    # -- persistence -----------------------------------------------------------------------------------
    @staticmethod
    def _empty_manifest() -> dict:
        return {"version": MANIFEST_VERSION, "built_at": None, "updated_at": None, "traces": {}, "releases": {},
                "tools": {}, "skipped": {}, "fidelity": None, "stale": []}  # fmt: skip

    @property
    def exists(self) -> bool:
        return (self.path / "manifest.json").exists()

    def load(self) -> None:
        mf = self.path / "manifest.json"
        if mf.exists():
            self.manifest = {**self._empty_manifest(), **json.loads(mf.read_text())}
        fx = self.path / "fixtures.jsonl"
        if fx.exists():
            self.fixtures = [
                Fixture.from_dict(json.loads(line)) for line in fx.read_text().splitlines() if line.strip()
            ]
        self._changed()

    def save(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        self.manifest["updated_at"] = _iso(_now())
        self._write(self.path / "fixtures.jsonl",
                    "".join(json.dumps(f.to_dict(), default=str) + "\n" for f in self.fixtures))  # fmt: skip
        self._write(
            self.path / "manifest.json", json.dumps(self.manifest, indent=2, sort_keys=True, default=str)
        )

    @staticmethod
    def _write(path: Path, text: str) -> None:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)

    def _changed(self) -> None:
        self._index, self._digest = None, None

    @property
    def index(self) -> FixtureIndex:
        with self._lock:
            if self._index is None:
                self._index = FixtureIndex(self.fixtures)
            return self._index

    def runs(self) -> dict[str, Trace]:
        """The production runs the fixtures came from, by trace id."""
        if self._runs is None:
            f = self.path / "runs.jsonl"
            self._runs = {t.trace_id: t for t in TraceStore(f).load()} if f.exists() else {}
        return self._runs

    # -- building --------------------------------------------------------------------------------------
    def policy(self, tool: str) -> ToolPolicy:
        return self.tools.get(tool, self.default)

    def add(self, traces: Iterable[Trace], *, source: str | None = None) -> dict:
        """Compile fixtures from runs not in the sandbox yet and record what they show (tools,
        releases, response shapes). Returns what was added. Does not judge staleness: that is
        `fiden.sandbox.sync`, which calls this."""
        known = self.manifest["traces"]
        new = [t for t in traces if t.trace_id not in known]
        # a size cap shows only across many results: judge it over every run the sandbox holds
        caps = caps_of([*self.runs().values(), *new]) if new else list(self.manifest.get("caps") or [])
        compiled = compile_traces(new, self.policy, caps=caps)
        tools = self.manifest["tools"]
        withdrawn = self._withdraw_cut(caps) if new else 0
        self.manifest["caps"] = caps
        self.fixtures.extend(compiled.fixtures)
        for name, info in compiled.tools.items():
            row = tools.setdefault(name, {"kind": info["kind"], "calls": 0, "fixtures": 0, "shapes": {},
                                          "first_seen": None})  # fmt: skip
            row["calls"] += info["calls"]
            for shape, n in info["shapes"].items():
                row["shapes"][shape] = row["shapes"].get(shape, 0) + n
        for f in compiled.fixtures:
            tools[f.tool]["fixtures"] += 1
        for why, n in compiled.skipped.items():
            self.manifest["skipped"][why] = self.manifest["skipped"].get(why, 0) + n
        releases = self.manifest["releases"]
        for t in new:
            rel = production(t).release
            at = float(t.start or 0.0)
            known[t.trace_id] = {"release": rel, "case": t.case_id, "at": round(at, 3),
                                 "passed": t.outcome.get("passed") if t.outcome else None}  # fmt: skip
            if rel:
                r = releases.setdefault(rel, {"first_seen": at, "last_seen": at, "runs": 0})
                r["first_seen"], r["last_seen"] = min(r["first_seen"], at), max(r["last_seen"], at)
                r["runs"] += 1
            for name in {s.name for s in t.spans if s.name in compiled.tools}:
                tools[name]["first_seen"] = tools[name]["first_seen"] or rel or _iso(at)
        if new:
            runs = self.runs()
            store = TraceStore(self.path / "runs.jsonl")
            self.path.mkdir(parents=True, exist_ok=True)
            store.save_all(new)
            runs.update({t.trace_id: t for t in new})
        if source:
            srcs = self.manifest.setdefault("sources", [])
            if source not in srcs:
                srcs.append(source)
        self.manifest["built_at"] = self.manifest["built_at"] or _iso(_now())
        self._changed()
        return {"runs": len(new), "fixtures": len(compiled.fixtures), "skipped": dict(compiled.skipped),
                "tools": sorted(compiled.tools), "withdrawn": withdrawn}  # fmt: skip

    def _withdraw_cut(self, caps: list[int]) -> int:
        """Remove the fixtures a size cap that new traffic revealed had cut (they were never whole);
        they are counted under `skipped`, as if never compiled. Returns how many."""
        fresh = set(caps) - set(self.manifest.get("caps") or [])
        if not fresh:
            return 0
        runs = self.runs()
        keep, gone = [], 0
        for f in self.fixtures:
            span = (
                next((s for s in runs[f.trace_id].spans if s.span_id == f.span_id), None)
                if f.trace_id in runs
                else None
            )
            ok, why = complete(span, fresh) if span is not None else (True, "")
            if ok:
                keep.append(f)
                continue
            gone += 1
            self.manifest["skipped"][why] = self.manifest["skipped"].get(why, 0) + 1
            row = self.manifest["tools"].get(f.tool)
            if row is not None:
                row["fixtures"] = max(0, row.get("fixtures", 0) - 1)
        self.fixtures = keep
        return gone

    # -- serving ---------------------------------------------------------------------------------------
    def own_runs(self, case: Any) -> tuple[str, ...]:
        """The recorded runs a case's environment comes from: its source trace, else the runs recorded
        for its id, the latest release's first (newest first within it)."""
        meta = getattr(case, "meta", None) or {}
        src = meta.get("source_trace") or meta.get("trace_id")
        if src:
            return (str(src),)
        cid = getattr(case, "id", case)
        rows = [(tid, r) for tid, r in self.manifest["traces"].items() if r.get("case") == cid]
        order = {rel: info.get("last_seen", 0) for rel, info in self.manifest["releases"].items()}
        rows.sort(key=lambda x: (-order.get(x[1].get("release"), 0), -(x[1].get("at") or 0)))
        return tuple(tid for tid, _ in rows)

    def cases(self, release: str | None = None) -> list:
        """A case per production run (of `release`, default all), carrying its environment: its inputs,
        `meta["source_trace"]` (the run its environment comes from) and its group (the recorded case
        id, so repeated runs of one case are one statistical unit). No expected answer: score them with
        a judge, or compare outputs (`fiden.sandbox.fidelity`)."""
        from fiden.evals.cases import Case
        from fiden.tracing.codec import OpaqueValue, decode

        out = []
        for tid, t in sorted(self.runs().items(), key=lambda kv: kv[1].start):
            if release is not None and production(t).release != release:
                continue
            try:
                inputs = decode(t.inputs)
            except OpaqueValue:
                continue
            out.append(Case(f"{t.case_id or 'run'}@{tid}", inputs if isinstance(inputs, dict) else {"input": inputs},
                            None, [], {"source_trace": tid, "group": t.case_id or tid}))  # fmt: skip
        return out

    def __call__(self, case: Any) -> Environment:
        return Environment(self, self.own_runs(case), getattr(case, "id", None))

    def environment(self, own: Iterable[str] = (), case_id: str | None = None) -> Environment:
        return Environment(self, tuple(own), case_id)

    def digest(self) -> str:
        """What the sandbox serves: its fixtures and its tool policies. Runs are cached on it."""
        with self._lock:
            if self._digest is None:
                h = hashlib.sha256()
                for f in sorted(self.fixtures, key=lambda f: (f.trace_id, f.span_id)):
                    h.update(f"{f.trace_id}/{f.span_id}/{f.superseded or ''}\n".encode())
                pols = {k: v.describe() for k, v in sorted(self.tools.items())}
                h.update(json.dumps([pols, self.default.describe()], sort_keys=True).encode())
                self._digest = h.hexdigest()[:16]
            return self._digest

    # -- fidelity state --------------------------------------------------------------------------------
    def fidelity_state(self) -> dict:
        """The latest fidelity score and what makes it stale, as the gate shows it with a verdict
        (`fiden.sandbox.fidelity.check`)."""
        score = dict(self.manifest.get("fidelity") or {})
        stale = list(self.manifest.get("stale") or [])
        if score and score.get("environment") and score["environment"] != self.digest():
            stale.append(
                "the sandbox changed since fidelity was measured (recordings refreshed or policies edited)"
            )
        return {"score": score or None, "stale": stale, "environment": self.digest(), "path": str(self.path)}


class Environment(Cassette):
    """One case's environment for one run (the runner copies it per run). See the module doc."""

    def __init__(self, sandbox: Sandbox, own: tuple[str, ...] = (), case_id: str | None = None):
        super().__init__()
        self.sandbox, self.own, self.case_id = sandbox, tuple(own), case_id
        self.run = RunState()

    @property
    def index(self) -> FixtureIndex:
        return self.sandbox.index

    def policy(self, tool: str) -> ToolPolicy:
        return self.sandbox.policy(tool)

    def copy(self) -> Environment:
        return Environment(self.sandbox, self.own, self.case_id)

    def digest(self) -> str:
        return hashlib.sha256(f"{self.sandbox.digest()}|{','.join(self.own)}".encode()).hexdigest()[:16]

    def serve(self, name: str, kind: str, encoded_args: Any, replayable: bool) -> Served | None:
        """Answer one call (the recorder asks, `fiden.tracing.recorder.Served`). Model calls and
        components are not the environment's: None lets the recorder handle them as usual."""
        if kind not in ("tool", "retriever") and name not in self.sandbox.tools:
            return None
        pol = self.policy(name)
        if name not in self.sandbox.tools and name not in self.sandbox.manifest["tools"]:
            self.run.unknown_tools.add(name)
        args = encoded_args
        if self.sandbox.recording is not None:
            args = self.sandbox.recording.redact_args(name, encoded_args)
        flat = plain(args)
        normalized = pol.normalizer(flat)
        key, state = digest(normalized), state_key(self.run.writes, pol.domain)
        k = self.run.counts.get((name, key, state), 0)
        self.run.counts[(name, key, state)] = k + 1
        call = Call(name, kind, encoded_args, flat, normalized, key, state, k)
        served, reasons = None, []
        for b in pol.backends:
            served, why = b.serve(call, self.run, self)
            if served is not None:
                break
            reasons.append(why)
        if served is None:
            why = "; ".join(r for r in reasons if r) or "no backend answered"
            self.run.unmatched.append({"tool": name, "args": _short(normalized), "state": state or "initial",
                                       "why": why[:400]})  # fmt: skip
            if pol.miss == "live":
                served = Served("live", "unmatched", run=True, detail={"unmatched": why[:300]})
            else:
                served = Served("miss", "unmatched", error=f"the sandbox has no answer for this call ({why})"[:500],
                                detail={"unmatched": why[:300]})  # fmt: skip
        if pol.effects == "write" and served.error is None:
            self.run.writes.add(write_key(pol.domain, name, key))
        self.run.served.append({"tool": name, "backend": served.backend})
        return served

    def record(self, errors: list[str] | None = None) -> dict:
        by = Counter(s["backend"] for s in self.run.served)
        state = self.sandbox.fidelity_state()
        score = state["score"] or {}
        out: dict[str, Any] = {
            "environment": self.digest(),
            "sandbox": state["environment"],
            "calls": sum(by.values()),
            "backends": dict(sorted(by.items())),
            "own_runs": list(self.own[:3]),
        }
        if self.run.unmatched:
            out["unmatched"] = self.run.unmatched[:10]
            out["n_unmatched"] = len(self.run.unmatched)
        if self.run.unknown_tools:
            out["unknown_tools"] = sorted(self.run.unknown_tools)
        if score:
            out["score"] = {
                k: score.get(k)
                for k in ("share", "low", "high", "runs", "cases", "measured_at", "release", "method")
            }
        if state["stale"]:
            out["stale"] = state["stale"]
        if errors:
            out["state_errors"] = errors
        return out

    def finish(self, trace: Trace) -> None:
        errors = self.run.close()
        trace.meta["fidelity"] = self.record(errors)


def _short(value: Any, limit: int = 300) -> str:
    text = json.dumps(value, default=str, ensure_ascii=False, sort_keys=True)
    return clip(text, limit, one_line=False)


__all__ = ["Backend", "Environment", "Fake", "Live", "Real", "Sandbox", "ToolPolicy"]
