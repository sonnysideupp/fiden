"""`fiden doctor`: is this environment ready for fiden, and if not, what to do about it.

Each check prints one line, PASS, WARN or FAIL, and every WARN and FAIL comes with the fix. Nothing is
sent anywhere and no model is called: keys are checked for presence only, and their values are never
read into a message. The checks:

- **python**: the interpreter, fiden's version and where it is installed;
- **fiden.toml**: found and valid (paths, sections);
- **extras**: which optional extras are installed (mcp, deepeval, langchain, langgraph, otlp, seal, yaml);
- **platforms**: which trace platforms the environment configures (Langfuse, LangSmith, Phoenix, Braintrust, and
  any registered one), and whether one is half set up;
- **models**: the model providers fiden can use (keys present, the `claude` CLI on PATH), and
  whether the model fiden.toml names has what it needs;
- **project**: whether the project loads, with its cases and splits;
- **val check**: whether the gate's val check applies (it needs a validation split): without one a
  candidate config is gated with nothing checked first (`fiden.evals.valcheck`);
- **guard suites**: each guard suite's size against its non-inferiority margin: a guard that one worse
  group fails can't rule out harm for a candidate that changes its cases (`fiden.evals.guards`);
- **replay coverage**: how many recorded tool calls a gate could replay (`fiden.tracing.coverage`);
- **test-set ledger**: how many looks the test set has left before the gate stops trusting it;
- **held-out cases**: an unsealed project's test cases and expected outcomes are in the repository,
  where a coding agent can read them (`fiden seal migrate` moves them out); a sealed project's store
  opens and passes its signature check, no held-out expected outcome is readable in the repository,
  the query budget left, and the audit set's overfitting alarm (`fiden.sealed`);
- **cache**: the result and verdict caches open and pass SQLite's integrity check; the work dir is
  writable."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


MODEL_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "fiden": "FIDEN_API_KEY"}


@dataclass
class Check:
    name: str
    status: str
    detail: str
    fix: str = ""

    def line(self) -> str:
        text = f"{self.status}  {self.name}: {self.detail}"
        return text + (f"\n      fix: {self.fix}" if self.fix and self.status != PASS else "")

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "detail": self.detail, "fix": self.fix or None}


@dataclass
class Doctor:
    settings_path: str | None = None
    project: str | None = None
    traces: str | None = None
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)
    which: Callable[[str], str | None] = shutil.which
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str, fix: str = "") -> Check:
        c = Check(name, status, detail, fix)
        self.checks.append(c)
        return c

    @property
    def code(self) -> int:
        return 1 if any(c.status == FAIL for c in self.checks) else 0

    def run(self) -> Doctor:
        self.python()
        st = self.settings()
        self.extras()
        self.platforms()
        self.models(st)
        project = self.load_project(st)
        self.val_check(project)
        self.guards(project)
        self.replay(st)
        if project is not None and getattr(project, "sealed", None) is not None:
            self.sealed(st, project)
        else:
            self.ledger(project)
            self.held_out(st, project)
        self.cache(st, project)
        return self

    def render(self) -> str:
        counts = {s: sum(c.status == s for c in self.checks) for s in (PASS, WARN, FAIL)}
        tail = f"\n{counts[PASS]} passed, {counts[WARN]} warnings, {counts[FAIL]} failed"
        return "\n".join(c.line() for c in self.checks) + tail

    # -- checks --------------------------------------------------------------------------------------

    def python(self) -> None:
        from fiden import __version__

        v = sys.version_info
        where = Path(__file__).resolve().parents[1]
        detail = f"Python {v.major}.{v.minor}.{v.micro}, fiden {__version__} at {where}"
        if v < (3, 12):
            self.add("python", FAIL, detail, "fiden needs Python 3.12 or later")
        else:
            self.add("python", PASS, detail)

    def settings(self):
        from fiden import settings as settings_mod

        try:
            st = settings_mod.load(path=self.settings_path)
        except (ValueError, OSError) as exc:
            self.add("fiden.toml", FAIL, str(exc), "correct the file (fiden init writes a commented one)")
            return None
        except Exception as exc:  # a TOML syntax error
            self.add("fiden.toml", FAIL, f"cannot be read: {exc}", "correct the TOML syntax")
            return None
        if st.path is None:
            self.add("fiden.toml", WARN, "none in this directory or its parents (defaults apply)",
                     "fiden init (writes fiden.toml); fiden start --traces FILE works without one")  # fmt: skip
        else:
            self.add("fiden.toml", PASS, f"{st.path}")
        return st

    def extras(self) -> None:
        from fiden.onboard.install import EXTRAS, install_command, installed_extras

        have = installed_extras()
        missing = [e for e in EXTRAS if e not in have]
        detail = f"installed: {', '.join(have) or 'none'}" + (
            f"; not installed: {', '.join(missing)}" if missing else ""
        )
        hint = f"; e.g. {install_command('mcp')}" if "mcp" in missing else ""
        self.add("extras", PASS, detail + f" (all optional{hint})")

    def platforms(self) -> None:
        from fiden.onboard import platforms as registry

        env, configured = self.environ, []
        for p in registry.platforms():
            if p.configured(env):
                configured.append(p)
                keys = ", ".join(k for k in p.secrets if (env.get(k) or "").strip())
                where = p.where(env) if p.where else ""
                self.add(f"platform {p.name}", PASS, f"configured ({keys + ' set' if keys else 'no key needed'}"
                         f"{'; ' + where if where else ''})")  # fmt: skip
            elif p.partly_configured(env):
                self.add(
                    f"platform {p.name}",
                    FAIL,
                    f"partly configured: {', '.join(p.missing(env))} not set",
                    p.setup,
                )
        if not configured and not any(
            c.status == FAIL and c.name.startswith("platform") for c in self.checks
        ):
            names = ", ".join(p.title for p in registry.platforms())
            self.add("platforms", WARN, f"no trace platform configured ({names})",
                     "set one platform's keys (see fiden start), or use a local file: fiden start --traces FILE")  # fmt: skip

    def models(self, st) -> None:
        env = self.environ
        ready = [p for p, k in MODEL_KEYS.items() if (env.get(k) or "").strip()]
        if self.which("claude"):
            ready.append("claude-code")
        detail = f"usable: {', '.join(ready) or 'none'} (keys checked for presence only)"
        named = getattr(st, "draft_llm", None) if st is not None else None
        if named:
            provider = named.partition(":")[0]
            need = MODEL_KEYS.get(provider)
            spec_base = named.partition("@")[2]
            local = spec_base.startswith(("http://localhost", "http://127.0.0.1"))
            if provider == "claude-code" and "claude-code" not in ready:
                self.add("models", FAIL, f"{detail}; fiden.toml's [draft] llm is {named}",
                         "install Claude Code (the `claude` CLI) and sign in, or name another model")  # fmt: skip
                return
            if need and provider not in ready and not local:
                self.add(
                    "models", FAIL, f"{detail}; fiden.toml's [draft] llm is {named}", f"export {need}=..."
                )
                return
            detail += f"; [draft] llm {named}"
        status = PASS if ready or named else WARN
        self.add("models", status, detail,
                 "only drafting, proposing and judging need a model; scoring, gating, start and verify don't")  # fmt: skip

    def load_project(self, st):
        spec = self.project or (st.project if st is not None else None)
        if not spec:
            self.add("project", WARN, "none configured",
                     "set `project` in fiden.toml (fiden init --auto writes one), or pass --project")  # fmt: skip
            return None
        from fiden.actions import WorkdirConflict, configured_project
        from fiden.project import ImportFailed, NotLoadable, load_project

        try:
            project = configured_project(st, self.project) if st is not None else load_project(spec)
            splits = project.splits()
        except WorkdirConflict as exc:  # no check reads a ledger until fiden knows which one is the project's
            self.add("work dir", FAIL, str(exc).removeprefix("fiden: "),
                     "make fiden.toml's workdir and the project's agree (or drop one of them)")  # fmt: skip
            return None
        except SystemExit as exc:
            self.add("project", FAIL, f"{spec} exited while loading: {exc}", "run it with python to see why")
            return None
        except NotLoadable as exc:  # the name is wrong
            self.add("project", FAIL, str(exc).removeprefix("fiden: "),
                     "fix `project` in fiden.toml (or --project); fiden init --auto can write one that loads")  # fmt: skip
            return None
        except Exception as exc:  # whatever the user's code raises
            if isinstance(exc, ImportFailed) and exc.__cause__ is not None:
                exc = exc.__cause__  # what their module raised
            self.add("project", FAIL, f"{spec} does not load: {type(exc).__name__}: {str(exc)[:300]}",
                     "fix the error above; fiden init --auto can rewrite a project that loads")  # fmt: skip
            return None
        from fiden.judge.audit import find_judge

        judge = find_judge(project.scorer)
        sizes = "/".join(str(len(getattr(splits, k))) for k in ("train", "val", "test"))
        detail = f"{project.name}: {len(project.cases)} cases, train/val/test {sizes}" + (
            f"; judge {type(judge).__name__}" if judge is not None else ""
        )
        if len({c.group for c in splits.test}) < 5:
            self.add("project", WARN, detail + "; under 5 test groups: no change can be accepted",
                     "add cases (fiden tests generate, fiden tests draft) or raise the test fraction")  # fmt: skip
        else:
            self.add("project", PASS, detail)
        return project

    def val_check(self, project) -> None:
        """Whether the gate's val check (`fiden.evals.valcheck`) applies: it needs a validation split."""
        if project is None:
            return
        if project.splits().val:
            self.add("val check", PASS, "a candidate config reaches the gate only after `fiden eval --split val` "
                     "shows it no worse than the base config (--skip-val-check overrides)")  # fmt: skip
        else:
            self.add("val check", WARN, "the project has no validation split, so the gate's val check does not "
                     "apply: a candidate goes to the gate, and spends a look, with nothing checked first",
                     "add cases, so the split has validation cases (fiden tests generate, fiden tests draft)")  # fmt: skip

    def guards(self, project) -> None:
        """Each guard suite's size against its non-inferiority margin (`fiden.evals.guards.tolerance`):
        one too small to pass unchanged, or that a single worse group fails, can't rule out harm."""
        if project is None or not project.guards:
            return
        from fiden.evals.gate import GatePolicy
        from fiden.evals.guards import tolerance

        policy = GatePolicy()
        tol = [tolerance(g.name, len({c.group for c in g.cases}), policy) for g in project.guards]
        detail = "; ".join(t.line() for t in tol)
        tight = [t for t in tol if t.tight or not t.groups]
        if not tight:
            self.add("guard suites", PASS, detail)
            return
        t = tight[0]
        sizes = [f"about {t.to_pass_unchanged} groups pass unchanged" if t.to_pass_unchanged else "",
                 f"about {t.to_absorb_one} survive one worse group" if t.to_absorb_one else ""]  # fmt: skip
        size = f" ({', '.join(s for s in sizes if s)})" if any(sizes) else ""
        self.add("guard suites", WARN, detail,
                 f"add cases to {', '.join(repr(t.name) for t in tight)}{size}; until then a candidate that "
                 "does not improve some of their cases gets INCONCLUSIVE, with the guard cases that would "
                 "decide it")  # fmt: skip

    def replay(self, st) -> None:
        path = self.traces or (
            str(st.traces) if st is not None and st.path is not None and st.traces else None
        )
        if not path:
            from fiden.onboard.start import local_traces

            found = local_traces()
            path = str(found) if found is not None else None
        if not path:
            self.add("replay coverage", WARN, "no traces file to check",
                     "set `traces` in fiden.toml, or pass --traces FILE")  # fmt: skip
            return
        if not Path(path).exists():
            self.add("replay coverage", WARN, f"{path} does not exist yet",
                     "fiden import ... --out it, or fiden start writes .fiden/start/traces.jsonl")  # fmt: skip
            return
        from fiden.errors import TracesUnreadable
        from fiden.tracing.coverage import coverage
        from fiden.tracing.store import TraceStore

        try:
            traces = TraceStore(path).load()
        except TracesUnreadable as exc:  # says which file and line
            self.add("replay coverage", FAIL, str(exc).removeprefix("fiden: "), "re-import it")
            return
        except (OSError, ValueError) as exc:
            self.add("replay coverage", FAIL, f"{path} cannot be read: {exc}", "re-import it")
            return
        cov = coverage(traces)
        detail = f"{path}: {cov.summary()}"
        if cov.miss_rate is not None:
            detail += f"; on replay {cov.miss_rate:.0%} of calls ran live"
        if cov.calls and cov.share is not None and cov.share < 0.9:
            worst = ", ".join(f"{n} {ok}/{t}" for n, t, ok in cov.worst_tools())
            cap = f"; results stop at exactly {cov.caps[0]:,} characters (a size cap)" if cov.caps else ""
            self.add("replay coverage", WARN, f"{detail} (worst: {worst}){cap}",
                     "record tool results whole: wrap tools with fd.tool, or raise the exporter's or "
                     "platform's size limit for span attributes")  # fmt: skip
        elif not cov.calls:
            self.add("replay coverage", WARN, detail,
                     "a gate replays tool calls: record them (fd.tool, an OpenInference/GenAI instrumentor)")  # fmt: skip
        else:
            self.add("replay coverage", PASS, detail)

    def ledger(self, project) -> None:
        if project is None:
            return
        from fiden.evals.gate import GateLedger, GatePolicy, project_fingerprint

        limit = GatePolicy().max_test_uses
        try:
            fp = project_fingerprint(project, project.splits().test)
            uses = GateLedger(project.workdir).uses(fp)
        except (OSError, ValueError, sqlite3.Error) as exc:
            store = Path(project.workdir) / "cache" / "runs.sqlite"
            self.add("test-set ledger", FAIL, f"cannot be read: {exc}",
                     f"move {store} aside (the looks and cached runs start again)")  # fmt: skip
            return
        if limit is None:
            self.add("test-set ledger", PASS, f"{uses} looks at this test set (no limit set)")
            return
        left = limit - uses
        detail = f"{uses} of {limit} looks used on this test set ({max(left, 0)} left)"
        if left < 0:
            self.add("test-set ledger", FAIL, detail + ": the gate's 'test set fresh' check fails",
                     "add new test cases (a new fingerprint starts a new count): fiden tests generate / draft")  # fmt: skip
        elif left <= 2:
            self.add("test-set ledger", WARN, detail, "plan new test cases before the next few gates")
        else:
            self.add("test-set ledger", PASS, detail)

    def held_out(self, st, project) -> None:
        """An unsealed project: its held-out cases are wherever its cases are, inside the repository."""
        if project is None:
            return
        test = project.splits().test
        if not test:
            return
        where = str(st.tests) if st is not None and Path(st.tests).exists() else "the project's code"
        self.add("held-out cases", WARN,
                 f"the test split's {len(test)} cases and their expected outcomes are in the repository ({where}), "
                 f"and the gate's runs of them in {project.workdir}: a coding agent working here can read them",
                 "fiden seal migrate (moves them to a sealed store outside the repository; the gate then answers "
                 "agents with a verdict only)")  # fmt: skip

    def sealed(self, st, project) -> None:
        from fiden.sealed import gate as sealed_gate
        from fiden.sealed import integrity, manage
        from fiden.sealed.store import SealedError, Store, StoreTampered

        view = project.sealed
        store = Store(view.store_id)
        try:
            body = store.manifest()
        except StoreTampered as exc:
            self.add("sealed store", FAIL, str(exc).removeprefix("fiden: "),
                     "restore the store from a backup; the gate REJECTS every change until then")  # fmt: skip
            return
        except SealedError as exc:
            self.add("sealed store", FAIL, str(exc).removeprefix("fiden: "),
                     "set $FIDEN_SEALED_HOME (and $FIDEN_SEALED_KEY) to the store's, or seal again: fiden seal migrate")  # fmt: skip
            return
        root = Path(st.root).resolve()
        if store.dir.resolve().is_relative_to(root):
            self.add(
                "sealed store",
                FAIL,
                f"{store.dir} is inside the repository",
                "set $FIDEN_SEALED_HOME outside it",
            )
            return
        gate = Store.active(body, "gate")
        enc = "encrypted" if body.get("encrypted") else "not encrypted"
        if gate is None:
            self.add(
                "sealed store", WARN, f"{store.id} ({enc}) has no gate set", "fiden seal add CASES.jsonl"
            )
            return
        detail = f"{store.id} ({enc}): gate set {gate.name}, {gate.cases} cases in {gate.groups} groups"
        left = gate.left
        if left is not None:
            detail += f", {gate.looks} of {gate.budget} queries used"
        policy = {**sealed_gate.DEFAULT_POLICY, **(body.get("policy") or {})}
        moved = integrity.changed(body.get("approved") or {}, integrity.parts(project, st, policy))
        if left == 0:
            self.add("sealed store", FAIL, detail + ": spent, every gate is REJECTED (budget_spent)",
                     "fiden seal refresh NEW_CASES.jsonl (retires the spent set to the dev pool)")  # fmt: skip
        elif moved:
            self.add("sealed store", WARN, detail + f"; changed since approved: {', '.join(moved)} (every gate is "
                     "REJECTED as tampered until a person approves)", "fiden seal approve, in a terminal")  # fmt: skip
        elif left is not None and left <= 2:
            self.add(
                "sealed store", WARN, detail, "seal new cases before the next few gates: fiden seal refresh"
            )
        else:
            self.add("sealed store", PASS, detail)
        gap = manage.audit_gap(body.get("audits") or [])
        if gap is not None and gap["alarm"]:
            self.add("audit gap", WARN, f"over {gap['accepted']} accepted changes, the gate set's gains are larger "
                     "than the audit set's: the gate set is being overfit", "fiden seal refresh NEW_CASES.jsonl")  # fmt: skip
        # every held-out set an agent must not read: the gate set decides, and the audit set checks it
        audit = Store.active(body, "audit")
        try:
            cases = [
                c for s in (gate, audit) if s is not None and s.cases for c in store.read_set(s.name, body)[0]
            ]
        except SealedError as exc:
            self.add(
                "held-out cases", FAIL, str(exc).removeprefix("fiden: "), "restore the store from a backup"
            )
            return
        _, dropped = sealed_gate.leaked(project, cases)
        from fiden.sealed import leaks

        found = leaks.needles(cases)
        seen = leaks.scan([root], found, skip=[store.home], relative_to=root)
        outside = [d for d in (Path(project.workdir).resolve(), *manage.scan_dirs(st))
                   if not d.is_relative_to(root) and not d.is_relative_to(store.home)]  # fmt: skip
        seen.add(leaks.scan(outside, found, skip=[store.home]))
        self._agent_transcripts(root, found, store, manage)
        self._agent_access(st, store, manage)
        if not dropped and not seen.hits:
            where = "the repository" + (f" or {', '.join(str(d) for d in outside)}" if outside else "")
            self.add("held-out cases", PASS if not seen.unreadable else WARN,
                     f"none of the {len(cases)} sealed cases is readable in {where} ({seen.summary()})",
                     "make the files listed readable (or remove them), so doctor can check them" if seen.unreadable else "")  # fmt: skip
            return
        what = []
        if dropped:
            what.append(
                f"{len(dropped)} sealed cases are also project cases (the gate and the audit leave them out)"
            )
        if seen.hits:
            shown = (
                ", ".join(seen.hits[:5])
                if manage.human()
                else f"{len(seen.hits)} files (run fiden doctor in a separate terminal window to list them)"
            )
            what.append(f"expected outcomes of sealed cases are in {shown}")
        self.add("held-out cases", WARN, "; ".join(what) + f" ({seen.summary()})",
                 "delete them from the repository (the sealed store keeps them), or fiden seal refresh to retire them")  # fmt: skip

    def _agent_transcripts(self, root: Path, found, store, manage) -> None:
        """Coding agents' transcripts of sessions in this repository that hold a sealed case."""
        from fiden.sealed import leaks

        places = leaks.agent_places(root)
        if not places:
            return
        hits, read = [], []
        for place in places:
            sc = leaks.scan(place.scan, found, skip=[store.home])
            read.append(f"{place.agent} {sc.files:,} files ({sc.bytes / 1e6:,.1f} MB)")
            if sc.hits:
                hits.append((place.agent, sc.hits))
        if not hits:
            self.add("agent transcripts", PASS, "no coding-agent transcript of this repository holds a sealed case "
                     f"(read {'; '.join(read)})")  # fmt: skip
            return
        if manage.human():
            detail = "; ".join(f"{agent}: {', '.join(files[:3])}" for agent, files in hits)
        else:
            detail = (
                "; ".join(f"{agent}: {len(files)} files" for agent, files in hits)
                + " (run fiden doctor in a separate terminal window to list them)"
            )
        self.add("agent transcripts", WARN,
                 f"expected outcomes of sealed cases are in coding agents' transcripts, which the agents can read: {detail}",
                 "delete those sessions' transcripts (they read the held-out cases); fiden seal refresh if an agent "
                 "may have used them; and deny agents read access: fiden setup")  # fmt: skip

    def _agent_access(self, st, store, manage) -> None:
        """Whether Claude Code is told not to read what holds held-out answers."""
        root = Path(st.root)
        if not (root / ".claude").exists() and not self.which("claude"):
            return
        have: set[str] = set()
        for name in ("settings.json", "settings.local.json"):
            f = root / ".claude" / name
            try:
                doc = json.loads(f.read_text()) if f.exists() else {}
            except ValueError:
                continue
            have.update(((doc.get("permissions") or {}).get("deny") or []) if isinstance(doc, dict) else [])
        missing = [r for r in manage.deny_rules(st, store) if r not in have]
        if missing:
            self.add("agent access", WARN, f"Claude Code may read what holds held-out answers: {len(missing)} deny "
                     f"rules missing ({', '.join(missing[:3])})", "fiden setup (writes them to .claude/settings.local.json)")  # fmt: skip
        else:
            self.add(
                "agent access", PASS, "Claude Code is denied reading the sealed store and agent transcripts"
            )

    def cache(self, st, project) -> None:
        workdir = (
            Path(project.workdir)
            if project is not None
            else (st.workdir if st is not None else Path(".fiden"))
        )
        if not workdir.exists():
            self.add("cache", PASS, f"{workdir} not created yet (made on first use)")
            return
        if not os.access(workdir, os.W_OK):
            self.add(
                "cache", FAIL, f"{workdir} is not writable", f"chmod u+w {workdir} (or run as its owner)"
            )
            return
        problems, notes = [], []
        for name in ("cache/runs.sqlite", "verdicts.sqlite"):
            db = workdir / name
            if not db.exists():
                continue
            try:
                con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
                try:
                    ok = con.execute("PRAGMA quick_check").fetchone()[0]
                    table = "runs" if name.startswith("cache") else None
                    has = (
                        table
                        and con.execute(
                            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
                        ).fetchone()
                    )  # (the evidence store alone, before any run was cached)
                    rows = (
                        (con.execute("SELECT COUNT(*) FROM runs").fetchone()[0] if has else 0)
                        if table
                        else None
                    )
                finally:
                    con.close()
            except sqlite3.Error as exc:
                problems.append(f"{db}: {exc}")
                continue
            if ok != "ok":
                problems.append(f"{db}: integrity check says {ok}")
            else:
                size = db.stat().st_size / 1e6
                notes.append(f"{name} ok ({f'{rows:,} runs, ' if rows is not None else ''}{size:.1f} MB)")
        legacy = list((workdir / "cache").glob("*.jsonl")) if (workdir / "cache").exists() else []
        if legacy:
            notes.append(f"{len(legacy)} cache files from earlier fiden versions (read and copied in on use)")
        for name in ("test_ledger.json", "gate_base.json", "gate_looks.json"):  # earlier versions' (migrated)
            f = workdir / name
            if f.exists():
                try:
                    json.loads(f.read_text())
                except ValueError as exc:
                    problems.append(f"{f}: not valid JSON ({exc})")
        if problems:
            self.add("cache", FAIL, "; ".join(problems),
                     "move the damaged file aside (mv FILE FILE.bad): fiden rebuilds caches, at the cost of re-running")  # fmt: skip
        else:
            self.add("cache", PASS, f"{workdir}: " + ("; ".join(notes) or "empty"))
