"""The code proposer: a coding agent changes the agent's source, and the candidate is the commit.

Some failures no prompt can fix: a gate function that asks a needless clarifying question, a parser
that drops a field, a retry loop that gives up too early. A person fixes those by reading the failing
runs and the agent's source and writing a patch; this proposer has a coding agent do the same, and
the optimizer judges the patch like any other candidate.

Each proposal:

1. A fresh `git worktree` of the project's repository at the current best's commit (the base commit,
   HEAD when the search started, until a code candidate wins), with the git-ignored files
   `copy_ignored` names copied in (`fiden.certify.Checkouts`).
2. A brief: the failure context of the current best's TRAINING runs (`fiden.optimize.context`: each
   failure type through a few runs, the spans its evidence implicates in full, the scorer's reasons),
   the intended behavior (`fiden.behavior`), the current config, the paths it may edit and read, the
   earlier code proposals of this search and how they did, and the rules below.
3. The coding agent works in the worktree: by default the Claude Code CLI, non-interactive, with the
   file tools only (Read, Grep, Glob, Edit, Write: no shell, no network), edits auto-accepted, the
   read-only roots added as directories it may read but not edit, and ANTHROPIC_API_KEY removed from
   its environment so it runs on the signed-in plan, under `caffeinate -i` on macOS so the Mac does
   not sleep mid-session (`ClaudeCodeAgent`). A session that fails transiently (the Mac slept, a rate
   or usage limit, an overloaded API, a network error: `transient`) runs again in a fresh worktree
   after a short wait, at most twice (`RETRY_WAITS`); a timeout or any other error is not retried.
   Any object with
   `run(brief, cwd=, read=, timeout=) -> AgentReply` can take its place (`CodingAgent`; the tests use
   a scripted one that edits files).
4. The rules it is given: change only the editable paths; keep the change small and general (no case
   ids, no copied test inputs or expected outputs, no special cases); fail open (new code that
   cannot decide keeps the old behavior); explain the change in `.fiden-proposal/rationale.md` (else
   its final message is the rationale).
5. The change is policed before it becomes a candidate, and a proposal that breaks a rule is dropped
   with the reason in the log:
   - any file outside the editable paths added, changed or deleted, git-ignored ones included;
   - an added line naming a case id or holding a case's input or expected output (any split's); an
     expected value the repository already held at the base commit outside its case and test data
     (a tool name in a case's expected actions that the tool schemas also name) is the agent's own
     vocabulary, not a leak (`Vocabulary`);
   - a commit whose test set differs from the base's (the check `fiden gate --base/--head` refuses
     to run past: cases, scorer with the code it imports, guard suites, error rules), or whose cases
     differ at all (train and validation included);
   - a commit whose project no longer loads.
6. What passes is committed in the worktree (no hooks run) and given a ref, `refs/fiden/code/<sha>`,
   so it outlives the run. The candidate is that commit with a config: the head's own config plus
   the changes the search had made to the base config so far, plus an optional config delta the
   agent may write to `.fiden-proposal/config.json` (`{"<param>": <value>}`, declared parameters
   only, checked against the head's search space). `.fiden-proposal/` is read and removed before the
   diff is checked: it is never committed.

The optimizer (`fiden.optimize.engine`) runs a code candidate from its own checkout: a fresh worktree
of the commit, the project loaded there, every run made in a subprocess inside it, and every output
scored by the base project's scorer, as `fiden gate --base/--head` does (`fiden.certify`). It goes
through the same race on train, validation and held-out gate as a config, and the winner can be gated
again with `fiden gate --base <base commit> --head refs/fiden/code/<sha> [--candidate config.json]`.

Settings live in fiden.toml (`[optimize.code]`, `CodeSettings`): `editable` (required: files,
directories ending in "/", or globs, relative to fiden.toml), `read` (read-only roots, often outside
the repository), `model` (`claude-code:sonnet` by default, `claude-code:opus`, or `module:attr` naming
a CodingAgent), `max_proposals` (per round), `timeout` (seconds per proposal) and `copy_ignored`."""

from __future__ import annotations

import fnmatch
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from fiden.behavior import section
from fiden.optimize.context import failure_context
from fiden.optimize.proposers import Candidate
from fiden.text import clip

if TYPE_CHECKING:
    from fiden.certify import Checkouts
    from fiden.optimize.engine import OptState
    from fiden.project import Project

_RETRY = object()  # a session that failed transiently: run it again
PROPOSAL_DIR = ".fiden-proposal"  # the agent's rationale and config delta: read, then removed
TOOLS = ("Read", "Grep", "Glob", "Edit", "Write")


# -- settings ---------------------------------------------------------------------------------------
@dataclass
class CodeSettings:
    """`[optimize.code]` in fiden.toml. Paths are relative to fiden.toml (`root`)."""

    editable: list[str]
    read: list[str] = field(default_factory=list)
    model: str = "claude-code:sonnet"
    max_proposals: int = 1  # coding-agent sessions per round
    timeout: float = 1800.0  # seconds per session
    copy_ignored: list[str] = field(default_factory=list)
    mode: str = (
        "fix"  # "fix": a small change at the cause; "architect": may add one new structure (see MODES)
    )
    hidden: list[str] = field(default_factory=list)  # paths or globs the coding agent may not read

    KEYS = ("editable", "read", "model", "max_proposals", "timeout", "copy_ignored", "mode", "hidden")

    @classmethod
    def from_table(cls, table: dict, where: str = "[optimize.code]") -> CodeSettings:
        unknown = sorted(set(table) - set(cls.KEYS))
        if unknown:
            raise ValueError(f"{where}: unknown keys {unknown} (it has {', '.join(cls.KEYS)})")
        for key in ("editable", "read", "copy_ignored", "hidden"):
            value = table.get(key, [])
            if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
                raise ValueError(f"{where}: {key} is a list of paths")
        if not table.get("editable"):
            raise ValueError(f"{where}: editable names the files the coding agent may change, e.g. "
                             'editable = ["agent/gates.py"]')  # fmt: skip
        model = table.get("model", cls.model)
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f'{where}: model is a string, e.g. "claude-code:sonnet"')
        n = table.get("max_proposals", 1)
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"{where}: max_proposals is a whole number of at least 1")
        t = table.get("timeout", cls.timeout)
        if isinstance(t, bool) or not isinstance(t, int | float) or t <= 0:
            raise ValueError(f"{where}: timeout is a number of seconds")
        mode = table.get("mode", cls.mode)
        if mode not in MODES:
            raise ValueError(f"{where}: mode is one of {', '.join(MODES)}")
        return cls(list(table["editable"]), list(table.get("read", [])), model.strip(), n, float(t),
                   list(table.get("copy_ignored", [])), mode, list(table.get("hidden", [])))  # fmt: skip


# -- the coding agent -------------------------------------------------------------------------------
@dataclass
class AgentReply:
    message: str = ""  # its final message
    error: str | None = None  # why the session failed (timed out, the CLI's error); None: it finished
    cost_usd: float = 0.0  # list-price equivalent the CLI reports (not billed on a plan)
    turns: int | None = None
    seconds: float = 0.0
    transient: bool | None = None  # whether `error` may pass on a retry; None: judged from its text


#: Waits before each retry of a session that failed transiently (`transient`): two retries at most.
RETRY_WAITS = (15.0, 60.0)

_TRANSIENT = re.compile(
    "|".join((
        r"went to sleep", r"rate[ _-]?limit", r"usage limit", r"too many requests", r"overloaded",
        r"\b(?:429|529|50[0234])\b", r"internal server error", r"service unavailable", r"bad gateway",
        r"gateway time-?out", r"connection (?:error|refused|reset|closed|aborted)", r"network",
        r"fetch failed", r"socket hang up", r"\bE(?:CONNRESET|CONNREFUSED|CONNABORTED|TIMEDOUT|PIPE|AI_AGAIN"
        r"|NOTFOUND|NETUNREACH|HOSTUNREACH)\b", r"request timed out", r"stream (?:ended|closed|error)",
        r"temporarily unavailable",
    )),
    re.IGNORECASE,
)  # fmt: skip


def transient(reply: AgentReply) -> bool:
    """Whether a failed session may pass when run again: what the agent says (`reply.transient`), else
    its error's text: the Mac slept mid-response, a rate or usage limit of the signed-in plan, an
    overloaded or failing API, a network error. A session that ran out of its own time ("timed out
    after ...") is not: it would only run out again."""
    if reply.transient is not None:
        return reply.transient
    error = reply.error or ""
    return bool(error) and not error.startswith("timed out after") and bool(_TRANSIENT.search(error))


class CodingAgent(Protocol):
    """Edits files in `cwd` following `brief`; may read `read` (directories outside it), never edit
    them; may not read `hidden` (absolute paths and globs: held-out cases, recorded runs). Returns
    when done. An agent whose `run` takes no `hidden` argument is run without it, with a warning."""

    def run(
        self, brief: str, *, cwd: Path, read: list[Path], timeout: float, hidden: Sequence[str] = ()
    ) -> AgentReply: ...


SYSTEM_RULES = """You are working for fiden's code proposer, non-interactively: no one will answer \
questions. Edit only the files the brief says you may edit. Keep the change small and general: never \
name a test case id or copy a case's input or expected output into the code. Held-out cases and \
recorded runs are hidden from you: do not look for them. Fail open: when new \
code cannot decide, keep the old behavior. You cannot run code. When done, write \
.fiden-proposal/rationale.md with a short explanation of the change."""

ARCHITECT_RULES = SYSTEM_RULES.replace(
    "Keep the change small and general:",
    "Add at most one new structure (a module, tool, check, view, retrieval step or sub-agent), wired into the "
    "agent and general for the whole class of inputs it serves:",
)


class ClaudeCodeAgent:
    """The Claude Code CLI as the coding agent: `claude -p` in the worktree with the file tools only
    (Read, Grep, Glob, Edit, Write; no Bash, no web tools, no MCP servers, no user or project
    settings), edits auto-accepted (`--permission-mode acceptEdits`), each read-only root added with
    `--add-dir` and its edits denied, each hidden path denied to Read (which covers Grep and Glob),
    and ANTHROPIC_API_KEY removed from the environment so the session runs on the signed-in
    claude.ai plan (as `fiden.llm.ClaudeCodeChat` does)."""

    def __init__(self, model: str = "sonnet", binary: str = "claude", rules: str = SYSTEM_RULES):
        self.model, self.binary, self.rules = model, binary, rules

    @property
    def name(self) -> str:
        return f"claude-code:{self.model}"

    def command(self, read: list[Path], hidden: Sequence[str] = ()) -> list[str]:
        tools = ",".join(TOOLS)
        cmd = [self.binary, "-p", "--model", self.model, "--tools", tools, "--allowedTools", tools,
               "--permission-mode", "acceptEdits", "--strict-mcp-config", "--setting-sources", "",
               "--no-session-persistence", "--output-format", "json", "--append-system-prompt", self.rules]  # fmt: skip
        for root in read:
            cmd += ["--add-dir", str(root)]
        # "//" starts an absolute path in a permission rule; a Read rule also covers Grep and Glob
        deny = [f"{t}(/{root}/**)" for root in read for t in ("Edit", "Write")]
        deny += [f"Read(/{p})" for p in hidden]
        if deny:
            cmd += ["--disallowedTools", *deny]
        return cmd

    def run(
        self, brief: str, *, cwd: Path, read: list[Path], timeout: float, hidden: Sequence[str] = ()
    ) -> AgentReply:
        if shutil.which(self.binary) is None:
            return AgentReply(
                error=f"{self.binary!r} not found: install Claude Code and sign in (`claude auth login`)",
                transient=False,
            )
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}  # the plan, not a key
        started = time.monotonic()
        proc = subprocess.Popen(self.command(read, hidden), stdin=subprocess.PIPE, stdout=subprocess.PIPE,  # noqa: S603 - argument list, no shell; the program is fiden's own choice
                                stderr=subprocess.PIPE, text=True, cwd=cwd, env=env)  # fmt: skip
        awake = _caffeinate(proc.pid)
        try:
            stdout, stderr = proc.communicate(brief, timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return AgentReply(
                error=f"timed out after {timeout:g}s", seconds=time.monotonic() - started, transient=False
            )
        except BaseException:  # Ctrl-C: the session goes with fiden
            proc.kill()
            proc.wait()
            raise
        finally:
            if awake is not None:
                awake.terminate()
                awake.wait()
        seconds = time.monotonic() - started
        try:
            out = json.loads(stdout)
        except json.JSONDecodeError:
            why = (stderr or stdout or f"exit code {proc.returncode}").strip()
            return AgentReply(error=f"claude -p failed: {why[:500]}", seconds=seconds)
        message = str(out.get("result") or "")
        error = f"claude -p failed: {message[:500]}" if out.get("is_error") else None
        return AgentReply(
            message, error, float(out.get("total_cost_usd") or 0), out.get("num_turns"), seconds
        )


def _caffeinate(pid: int) -> subprocess.Popen | None:
    """On macOS, `caffeinate -i -w PID` beside process `pid`, so the Mac does not idle-sleep while it
    runs (a sleep mid-response fails the session); it exits with the process. None elsewhere, or when
    there is no `caffeinate` on PATH."""
    if sys.platform != "darwin":
        return None
    exe = shutil.which("caffeinate")
    if exe is None:
        return None
    try:
        return subprocess.Popen([exe, "-i", "-w", str(pid)], stdin=subprocess.DEVNULL,  # noqa: S603 - argument list, no shell
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
    except OSError:
        return None


def make_agent(spec: str | CodingAgent) -> CodingAgent:
    """`claude-code:<model>` (the Claude Code CLI on the signed-in plan), `module:attr` or
    `path/file.py:attr` naming a CodingAgent (or a zero-argument factory of one), or an agent."""
    if not isinstance(spec, str):
        return spec
    provider, _, rest = spec.partition(":")
    if provider == "claude-code":
        return ClaudeCodeAgent(rest or "sonnet")
    if not rest:
        raise ValueError(f"code proposer model {spec!r}: use claude-code:<model> or module:attr")
    from fiden.project import load_attr

    obj = load_attr(spec, rest)
    agent = obj() if isinstance(obj, type) or (callable(obj) and not hasattr(obj, "run")) else obj
    if not callable(getattr(agent, "run", None)):
        raise TypeError(f"{spec} is not a coding agent (an object with run(brief, cwd=, read=, timeout=))")
    return agent


# -- what may change --------------------------------------------------------------------------------
class Paths:
    """The editable paths, as repository-relative patterns: a file, a directory (everything under it)
    or a glob (`fnmatch`, where `*` also matches "/")."""

    def __init__(self, entries: Iterable[str], start: Path, repo: Path):
        self.entries: list[tuple[str, str]] = []  # (kind, repository-relative posix path or pattern)
        for e in entries:
            full = (start / e).resolve() if not Path(e).is_absolute() else Path(e).resolve()
            try:
                rel = full.relative_to(repo).as_posix()
            except ValueError:
                raise ValueError(f"editable path {e!r} is outside the repository {repo}") from None
            if any(ch in e for ch in "*?["):
                self.entries.append(("glob", rel))
            elif e.endswith(("/", os.sep)) or full.is_dir():
                self.entries.append(("dir", rel.rstrip("/") + "/"))
            else:
                self.entries.append(("file", rel))

    def allows(self, path: str) -> bool:
        for kind, value in self.entries:
            if (kind == "file" and path == value) or (kind == "dir" and path.startswith(value)):
                return True
            if kind == "glob" and fnmatch.fnmatchcase(path, value):
                return True
        return False

    def describe(self) -> list[str]:
        return [v + (" (and everything under it)" if k == "dir" else "") for k, v in self.entries]


def _git(cwd: Path, *args: str, check: bool = True, input: str | None = None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, input=input)  # noqa: S603, S607 - argument list, no shell; the program is fiden's own choice; git/claude from PATH, as the user's shell finds them
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:2])}: {(out.stderr or out.stdout).strip()[:500]}")
    return out.stdout


def _ignored(top: Path) -> dict[str, str]:
    """Every git-ignored file in the checkout (path -> content hash): what `git status` cannot see."""
    out = _git(top, "ls-files", "-z", "--others", "--ignored", "--exclude-standard")
    files = {}
    for p in filter(None, out.split("\0")):
        if p.startswith(PROPOSAL_DIR + "/"):
            continue
        with open(top / p, "rb") as f:
            files[p] = hashlib.sha256(f.read()).hexdigest()
    return files


def changed_paths(top: Path, ignored_before: dict[str, str]) -> list[str]:
    """Every file added, changed or deleted in the checkout since its commit: what git tracks or
    would track (`git status`), and git-ignored files against `ignored_before` (`_ignored`)."""
    out = _git(top, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    paths, entries = set(), out.split("\0")
    i = 0
    while i < len(entries):
        e = entries[i]
        i += 1
        if not e:
            continue
        status, path = e[:2], e[3:]
        paths.add(path)
        if "R" in status or "C" in status:  # a rename's source follows it
            paths.add(entries[i])
            i += 1
    now = _ignored(top)
    paths |= {p for p in set(now) | set(ignored_before) if now.get(p) != ignored_before.get(p)}
    return sorted(p for p in paths if not p.startswith(PROPOSAL_DIR + "/") and p != PROPOSAL_DIR)


# -- leaks ------------------------------------------------------------------------------------------
def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _strings(v)


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def _id_like(case_id: str) -> bool:
    """A case id specific enough to look for: four characters or more, with a digit or a separator
    (an id that is a plain word, such as "refund", would also match ordinary code)."""
    return len(case_id) >= 4 and bool(re.search(r"[\d_:/.-]", case_id))


def leaks(
    patch: str, cases: list, min_chars: int = 16, known: Callable[[str], bool] | None = None
) -> list[str]:
    """What the lines `patch` adds take from the cases: a case id (`_id_like` ones, as a whole token),
    or a case's input or expected value (every string in it of at least `min_chars` characters,
    compared lowercased with whitespace collapsed, within one added line or across the added text).

    `known(text)` says whether a (lowercased, whitespace-collapsed) string was already in the code
    before the change (`Vocabulary`): an expected value that is, such as a tool name a case's expected
    actions list, is the agent's own vocabulary, not a leak. Case ids and inputs are always leaks."""
    added = [line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]
    raw = "\n".join(added)
    lines = [_squash(x) for x in added]
    joined = _squash(" ".join(added))

    def copied(s: str, what: str) -> bool:
        if len(s.strip()) < min_chars:
            return False
        q = _squash(s)
        if q not in joined and not any(q in x for x in lines):
            return False
        return what == "input" or known is None or not known(q)

    found: list[str] = []
    for c in cases:
        if _id_like(c.id) and re.search(rf"(?<![\w-]){re.escape(c.id)}(?![\w-])", raw):
            found.append(f"case id {c.id!r}")
            continue
        for what, value in (("input", c.inputs), ("expected output", c.expected)):
            hit = next((s for s in _strings(value) if copied(s, what)), None)
            if hit is not None:
                found.append(f"the {what} of case {c.id!r} ({clip(hit, 60)!r})")
                break
    return found


TEST_FILES = ("test_*", "*_test.*", "conftest.py")  # file names that hold tests, not the agent
TEST_DIRS = frozenset({"test", "tests", "testing", "eval", "evals", "fixtures"})


class Vocabulary:
    """The text of the repository at `commit` outside its case and test data: what `leaks` treats as
    the agent's own vocabulary (its source, tool schemas, prompts, docs). Tracked text files only
    (none over `max_bytes`), lowercased with whitespace collapsed. Left out as case or test data: the
    files `exclude` names (the project file, the hidden paths), files under a test or eval directory
    or named like a test, and every file that holds a case's id (an `_id_like` one) or a case's input
    (a string of at least `min_chars` characters). Read once, on first use."""

    def __init__(self, repo: Path, commit: str, cases: list, exclude: Callable[[str], bool] = lambda _: False,
                 min_chars: int = 16, max_bytes: int = 2_000_000):  # fmt: skip
        self.repo, self.commit, self.cases, self.exclude = repo, commit, cases, exclude
        self.min_chars, self.max_bytes = min_chars, max_bytes
        self._texts: list[str] | None = None
        self.files: list[str] = []  # the repository-relative paths read, once read

    def __call__(self, text: str) -> bool:
        return any(text in t for t in self.texts())

    def texts(self) -> list[str]:
        if self._texts is None:
            self._texts = self._read()
        return self._texts

    def _test_path(self, path: str) -> bool:
        *dirs, name = path.split("/")
        return any(d.lower() in TEST_DIRS for d in dirs) or any(fnmatch.fnmatch(name, p) for p in TEST_FILES)

    def _read(self) -> list[str]:
        listing = _git(self.repo, "ls-tree", "-r", "-z", "--long", self.commit)
        blobs: list[tuple[str, str]] = []  # (object id, path)
        for entry in filter(None, listing.split("\0")):
            meta, _, path = entry.partition("\t")
            mode, kind, oid, size = meta.split()
            if kind != "blob" or mode == "120000" or not size.isdigit() or int(size) > self.max_bytes:
                continue
            if self.exclude(path) or self._test_path(path):
                continue
            blobs.append((oid, path))
        if not blobs:
            return []
        out = subprocess.run(["git", "cat-file", "--batch"], cwd=self.repo, capture_output=True, check=True,  # noqa: S603, S607 - argument list, no shell; git from PATH
                             input="".join(f"{oid}\n" for oid, _ in blobs).encode())  # fmt: skip
        data, at, texts = out.stdout, 0, []
        ids = sorted({c.id for c in self.cases if _id_like(c.id)}, key=len, reverse=True)
        named = re.compile(rf"(?<![\w-])(?:{'|'.join(map(re.escape, ids))})(?![\w-])") if ids else None
        inputs = {
            _squash(s) for c in self.cases for s in _strings(c.inputs) if len(s.strip()) >= self.min_chars
        }
        for _, path in blobs:
            header_end = data.index(b"\n", at)
            size = int(data[at:header_end].split()[2])
            body = data[header_end + 1 : header_end + 1 + size]
            at = header_end + 1 + size + 1  # the body, then a newline
            if b"\0" in body[:8000]:  # binary
                continue
            raw = body.decode("utf-8", errors="replace")
            text = _squash(raw)
            if any(s in text for s in inputs) or (named is not None and named.search(raw)):
                continue  # it holds case data
            texts.append(text)
            self.files.append(path)
        return texts


# -- the proposer -----------------------------------------------------------------------------------
BRIEF = """You are improving an AI agent by changing its source code. Its runs on training cases are \
scored, and some fail; below are the failures, grouped by type, each shown through a few runs with \
the spans that the evidence points at in full. Find the cause in the agent's code and fix it.

The fix you write will be tested on cases you have not seen, against the current version: a change \
that only fits the cases below loses there. Some failures cannot be fixed in code (a model that is \
simply wrong); leave those alone. If you find no code-level cause, change nothing and say so.

## Where you are
- This directory is a git checkout of the agent's repository at the version under test{rel}.
- The project (how fiden builds and scores the agent): {spec}
- You may edit ONLY these paths (repository-relative):
{editable}
- You may read everything in this directory{read}

## How to work
1. Trace each failure type to the code that makes the wrong decision: follow the spans below into \
the source, and read the docs, product notes and comments near that code in this checkout and in \
the read-only roots.
2. State the rule the product intends (in its own words where it writes it down), then implement \
that rule. Not a pattern in the wording of the failing inputs: a fix keyed on phrases from the runs \
below is the narrow kind that loses on unseen cases.
3. Before you finish, walk your change through at least three inputs unlike the ones below (other \
phrasings, other entities, the edge cases the rule names) and through one input where the old \
behavior was right and must stay. Fix the change if any of them goes wrong, and list them in the \
rationale.

## Rules (a proposal that breaks one is rejected automatically)
1. Change only the editable paths above. Any other file you add, change or delete rejects the whole \
proposal.
2. Keep the change small and general: fix the cause for the whole class of inputs it affects. Never \
write a case id, never copy a case's input or expected output into code or prompts, never \
special-case a question you saw below.
3. Fail open: where your new code cannot decide (an exception, a missing field, an unknown kind of \
input), it keeps the behavior that was there before instead of crashing or refusing.
4. Do not touch the test cases, the scorer or the fiden project file: the change is judged by them.
5. Optional: if a configuration parameter (listed below) should change along with the code, write \
`.fiden-proposal/config.json` as {{"<parameter>": <new value>}}.
6. When done, write `.fiden-proposal/rationale.md`: what was wrong, where, the rule you implemented \
and where the product states it, why your change fixes it, and the inputs you checked it against, \
in at most twelve sentences. (It is read and removed before your change is checked; it is not part of \
the change.) You cannot run code or tests: reason from the source and the runs.

{behavior}## Configuration parameters (the optimizer may also change these)
{space}

## Current configuration
{config}

## Score on training cases: {score} ({failed} of {runs} runs fail)
{earlier}
## Failures (training cases only)
{context}
"""


FIX_INTRO = """Find the cause in the agent's code and fix it.

The fix you write will be tested on cases you have not seen, against the current version: a change \
that only fits the cases below loses there. Some failures cannot be fixed in code (a model that is \
simply wrong); leave those alone. If you find no code-level cause, change nothing and say so."""

ARCHITECT_INTRO = """Find what the agent's structure lacks that lets these failures through, and build \
it.

Many failures come from the model itself being wrong: a name it invents, a filter it forgets, a \
computation it keeps getting wrong, an argument it misspells. Rewording a prompt rarely fixes those; \
structure around the model can. For example: a check that catches the error before it reaches the \
user and feeds back exactly what is wrong and what is valid; a tool that does the tricky computation \
the model keeps getting wrong; a view or helper that makes the right query or call the easy one; \
retrieval that finds the examples or documentation this kind of input needs; a verifier step. Build \
the one structure that removes the largest class of these failures, wired into the agent, and keep \
everything else as it is. Every structure costs latency or tokens and the gate reports both: prefer \
the cheapest one that removes the cause (a code check costs less than another model call).

The change will be tested on cases you have not seen, against the current version: a structure that \
only fits the cases below loses there. If no structure would help, change nothing and say so."""

FIX_SCOPE = """2. Keep the change small and general: fix the cause for the whole class of inputs it affects. Never \
write a case id, never copy a case's input or expected output into code or prompts, never \
special-case a question you saw below."""

ARCHITECT_SCOPE = """2. Add at most ONE new structure (a module, tool, check, view, retrieval step or sub-agent), general for \
the whole class of inputs it serves, plus the wiring it needs. Never write a case id, never copy a \
case's input or expected output into code, prompts or data, never special-case a question you saw \
below."""

#: The code proposer's modes: (the brief's task paragraphs, its scope rule, the coding agent's system rules).
MODES = {"fix": (FIX_INTRO, FIX_SCOPE), "architect": (ARCHITECT_INTRO, ARCHITECT_SCOPE)}


def brief_template(mode: str = "fix") -> str:
    intro, scope = MODES[mode]
    return BRIEF.replace(FIX_INTRO, intro, 1).replace(FIX_SCOPE, scope, 1)


class CodeProposer:
    """Proposes code changes, written by a coding agent in a fresh worktree (see the module doc).

    `project` is the project the optimizer runs (its cases are policed for leaks, its test set is the
    one a commit must not change), `checkouts` the repository's checkouts (`fiden.certify.Checkouts`,
    also the optimizer's: pass the same one, or let the optimizer take it from here). `editable` and
    `read` are relative to `root` (default: `checkouts.start`; the CLI's is fiden.toml's directory).
    `span_chars` and `total_chars` are the failure
    context's budgets; `blame` a `fiden.blame.Blame`. `keep` is where each session's brief, reply
    and patch are written (default: `<workdir>/code/`)."""

    name = "code"
    learns = True  # each brief shows its earlier proposals and how they did: another round is a new try
    # each candidate is a new commit, never run on train before its race: it needs a candidate's full
    # runs, so the optimizer skips a session (minutes of a coding agent) the budget could not evaluate
    fresh_candidates = True

    def __init__(
        self,
        project: Project,
        checkouts: Checkouts,
        editable: list[str],
        read: list[str] | tuple[str, ...] = (),
        agent: str | CodingAgent = "claude-code:sonnet",
        max_proposals: int = 1,
        timeout: float = 1800.0,
        span_chars: int = 8000,
        total_chars: int = 60_000,
        blame=None,
        min_literal: int = 16,
        keep: str | Path | None = None,
        root: str | Path | None = None,
        mode: str = "fix",
        hidden: list[str] | tuple[str, ...] = (),
    ):
        if mode not in MODES:
            raise ValueError(f"the code proposer's mode is one of {', '.join(MODES)}, not {mode!r}")
        if not editable:
            raise ValueError("the code proposer needs editable paths: the files the coding agent may change")
        self.project, self.checkouts = project, checkouts
        root = Path(root).resolve() if root is not None else checkouts.start
        self.editable = Paths(editable, root, checkouts.repo)
        self.read = [(root / r).resolve() if not Path(r).is_absolute() else Path(r).resolve() for r in read]
        missing = [str(r) for r in self.read if not r.exists()]
        if missing:
            raise ValueError(f"read-only paths that do not exist: {', '.join(missing)}")
        self.hidden = [(root / h) if not Path(h).is_absolute() else Path(h) for h in hidden]
        self.hidden = [Path(os.path.abspath(h)) for h in self.hidden]  # globs stay globs
        shown = [str(h) for h in self.hidden for r in self.read if _within(r, h) or r == h]
        if shown:
            raise ValueError(f"hidden paths cover read-only paths: {', '.join(sorted(set(shown)))}")
        self.agent = make_agent(agent)
        self.mode = mode
        if mode == "architect" and isinstance(self.agent, ClaudeCodeAgent):
            self.agent.rules = ARCHITECT_RULES
        self.max_proposals, self.timeout = max_proposals, timeout
        self.span_chars, self.total_chars, self.blame, self.min_literal = (
            span_chars,
            total_chars,
            blame,
            min_literal,
        )
        self.keep = Path(keep) if keep is not None else Path(project.workdir) / "code"
        self.sessions: list[dict] = []  # one per coding-agent session: what it did and what became of it
        self._n = 0
        self._vocabulary: Vocabulary | None = None

    @property
    def per_round(self) -> int:
        """The most candidates one round proposes: one per coding-agent session (`Optimizer.estimate`)."""
        return self.max_proposals

    def summary(self) -> dict:
        return {"agent": getattr(self.agent, "name", type(self.agent).__name__), "mode": self.mode,
                "sessions": self.sessions}  # fmt: skip

    # -- one round ---------------------------------------------------------------------------------
    def propose(self, state: OptState) -> list[Candidate]:
        from fiden.certify import ChangeError

        failures = state.best.result.failures()
        if not failures:
            return []
        try:
            base = self.checkouts.base()
        except ChangeError as exc:
            state.log(f"code: no proposal: {exc}")
            return []
        parent = state.best.candidate
        start = parent.code or base
        brief = self.brief(state)
        out = []
        for _ in range(self.max_proposals):
            self._n += 1
            cand = self._attempts(state, start, base, brief, self._n)
            if cand is not None:
                out.append(cand)
        return out

    def _attempts(self, state: OptState, start: str, base: str, brief: str, n: int) -> Candidate | None:
        """Proposal `n`: a session in a fresh worktree, run again in another fresh worktree (after a
        short wait, `RETRY_WAITS`) when it failed transiently (`transient`), at most twice."""
        for attempt in range(len(RETRY_WAITS) + 1):
            top = self.checkouts.checkout(start, f"propose-{n}" + (f"-retry{attempt}" if attempt else ""))
            try:
                cand = self._session(state, top, start, base, brief, n, attempt)
            finally:
                self.checkouts.remove(top)
            if cand is not _RETRY:
                return cand  # type: ignore[return-value]
            time.sleep(RETRY_WAITS[attempt])
        return None

    def brief(self, state: OptState) -> str:
        """The coding agent's brief for the current best (training runs only)."""
        best = state.best
        traces = best.result.traces
        context = failure_context(traces, blame=self.blame, span_chars=self.span_chars,
                                  total_chars=self.total_chars, errors=self.project.errors)  # fmt: skip
        space = state.space
        visible = {k: v for k, v in best.config.items() if k in space.names}
        runs = [t for t in traces if t.outcome]
        rel = self.checkouts.rel.as_posix()
        outside = [r for r in self.read if not _within(r, self.checkouts.repo)]
        inside = [
            r.relative_to(self.checkouts.repo).as_posix()
            for r in self.read
            if _within(r, self.checkouts.repo)
        ]
        read = ""
        if inside:
            read += "; the agent's owners point you at " + ", ".join(inside)
        if outside:
            read += (", and these directories, read-only (the agent's owners point you at them: read them "
                     "before you decide on a fix): " + ", ".join(str(r) for r in outside))  # fmt: skip
        return brief_template(self.mode).format(
            rel=f" (the project is in {rel}/)" if rel not in ("", ".") else "",
            spec=self._spec(),
            editable="\n".join(f"  - {e}" for e in self.editable.describe()),
            read=read,
            behavior=section(state.behavior),
            space=space.describe() or "(none)",
            config=json.dumps(visible, indent=2, default=str),
            score=f"{best.result.mean:.1%}",
            failed=len(best.result.failures()),
            runs=len(runs),
            earlier=self._earlier(state),
            context=context,
        )

    def _spec(self) -> str:
        """The project's spec as it reads in the worktree: a file in the repository, relative to it."""
        target, sep, attr = self.checkouts.spec.partition(":")
        path = Path(target)
        if target.endswith(".py") and path.is_absolute() and _within(path.resolve(), self.checkouts.repo):
            return path.resolve().relative_to(self.checkouts.repo).as_posix() + sep + attr
        return self.checkouts.spec

    def _earlier(self, state: OptState) -> str:
        tried = [e for e in state.history if e.candidate.origin == self.name]
        dropped = [r for r in self.sessions if str(r.get("result", "")).startswith("dropped")]
        if not tried and not dropped:
            return ""
        lines = ["", "## Earlier code proposals in this search (do not repeat one that did not help)"]
        lines += [f"- proposal {r['n']} was {r['result']}" for r in dropped]
        for e in tried:
            if e.pruned:
                how = "pruned: clearly worse on training cases"
            elif e.vs_parent is not None:
                how = f"training score {e.result.mean:.1%} (change {e.vs_parent.get('delta', 0):+.3f})"
            else:
                how = "not evaluated"
            files = ", ".join((e.candidate.meta.get("code") or {}).get("files", []))
            lines.append(f"- {clip(e.candidate.rationale, 400)} [{files}] -> {how}")
        return "\n".join(lines) + "\n"

    def _session(
        self, state: OptState, top: Path, start: str, base: str, brief: str, n: int, attempt: int = 0
    ) -> Candidate | None | object:
        """One coding-agent session in `top`, policed; the candidate, or None (logged why), or `_RETRY`
        when it failed transiently and attempt `attempt` (0: the first) may be followed by another."""
        log_dir = self.keep / (
            f"{time.strftime('%Y%m%d-%H%M%S')}-{n}" + (f"-retry{attempt}" if attempt else "")
        )
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "brief.md").write_text(brief)
        record: dict = {
            "n": n,
            "dir": str(log_dir),
            "start": start,
            **({"attempt": attempt} if attempt else {}),
        }
        self.sessions.append(record)

        def drop(why: str) -> None:
            record["result"] = f"dropped: {why}"
            state.log(f"code: dropped proposal {n}: {why}")

        before = _ignored(top)
        read = [self._mirror(r, top) for r in self.read]
        state.log(f"code: proposal {n}: {getattr(self.agent, 'name', 'coding agent')} at {start[:12]} ...")
        kw = dict(cwd=top, read=[r for r in read if not _within(r, top)], timeout=self.timeout)
        if _takes(self.agent.run, "hidden"):
            kw["hidden"] = self.hidden_paths(top)
        elif n == 1 and attempt == 0:
            state.log("code: warning: this coding agent's run() takes no hidden= argument, so it may read "
                      "the held-out cases and recorded runs (fiden's own agents keep them hidden)")  # fmt: skip
        reply = self.agent.run(brief, **kw)
        record.update(seconds=round(reply.seconds, 1), cost_usd=reply.cost_usd, turns=reply.turns)
        (log_dir / "reply.md").write_text(
            reply.message + (f"\n\n[error] {reply.error}\n" if reply.error else "")
        )
        rationale, delta, bad = self._notes(top, reply)
        if reply.error and attempt < len(RETRY_WAITS) and transient(reply):
            record["result"] = f"retried: {reply.error}"
            state.log(f"code: proposal {n}: the coding agent failed (transient): {clip(reply.error, 300)}; "
                      f"retrying in a fresh worktree (retry {attempt + 1} of {len(RETRY_WAITS)}) "
                      f"in {RETRY_WAITS[attempt]:g}s")  # fmt: skip
            return _RETRY
        if reply.error:
            drop(f"the coding agent failed: {reply.error}")
            return None
        if bad:
            drop(bad)
            return None
        changed = changed_paths(top, before)
        record["files"] = changed
        if not changed:
            drop("no file changed" + (f" ({clip(rationale, 200)})" if rationale else ""))
            return None
        outside = [p for p in changed if not self.editable.allows(p)]
        if outside:
            drop(f"changes files outside the editable paths: {', '.join(outside[:5])}")
            return None
        _git(top, "add", "-A", "--", *changed)
        patch = _git(top, "diff", "--cached", "--no-color", "--no-ext-diff", "HEAD")
        (log_dir / "patch.diff").write_text(patch)
        leaked = leaks(patch, self.project.cases, self.min_literal, known=self.vocabulary(base))
        if leaked:
            drop(f"the change hard-codes {'; '.join(leaked[:3])}")
            return None
        commit = self._commit(top, f"fiden: code proposal {n}\n\n{rationale or 'no rationale given'}\n")
        ref = self.checkouts.keep(commit)
        cand = self._candidate(state, commit, ref, base, start, changed, rationale, delta, record)
        if cand is None:
            self.checkouts.drop(ref)
        else:
            record["result"] = "proposed"
            state.log(f"code: proposal {n}: {ref} changes {', '.join(changed)}: {clip(rationale, 160)}")
        return cand

    def vocabulary(self, base: str) -> Vocabulary:
        """The repository's text at the base commit outside the case and test data (`Vocabulary`): an
        expected value already in it is not a leak. Left out besides: the project file and the hidden
        paths."""
        if self._vocabulary is None or self._vocabulary.commit != base:
            repo = self.checkouts.repo
            target = Path(self.checkouts.spec.partition(":")[0])
            target = (target if target.is_absolute() else self.checkouts.start / target).resolve()
            spec = target.relative_to(repo).as_posix() if _within(target, repo) else None
            hidden = [h.relative_to(repo).as_posix() for h in self.hidden if _within(h, repo)]

            def exclude(path: str) -> bool:
                return path == spec or any(
                    path == h or path.startswith(h.rstrip("/") + "/") or fnmatch.fnmatchcase(path, h)
                    for h in hidden
                )

            self._vocabulary = Vocabulary(repo, base, self.project.cases, exclude, self.min_literal)
        return self._vocabulary

    def hidden_paths(self, top: Path) -> list[str]:
        """What the coding agent in worktree `top` may not read, as absolute paths and globs: the main
        checkout (the agent works in its worktree; read-only roots inside the repository are read
        there), the project's work dir (its result cache holds every validation and test run),
        fiden's scratch directories (run, serve and judge sessions), and `hidden` (the held-out
        cases' sources), both as given and as they are in the worktree."""
        out: list[Path] = []
        repo = self.checkouts.repo
        if not _within(top, repo):
            out.append(repo)
        out.append(Path(os.path.abspath(self.project.workdir)))
        for h in self.hidden:
            out.append(h)
            if _within(h, repo):
                out.append(top / h.relative_to(repo))
        rules = []
        for p in out:
            for form in dict.fromkeys((str(p), str(_real(p)))):  # macOS: /var is /private/var
                rules += [form] if any(c in form for c in "*?[") else [form, f"{form}/**"]
        tmp = Path(tempfile.gettempdir())
        for form in dict.fromkeys((str(tmp), str(tmp.resolve()))):
            rules += [f"{form}/{prefix}*/**" for prefix in ("fiden-run-", "fiden-serve-", "fiden-cc-")]
        inside = {str(top), str(_real(top))}  # never hide the worktree the agent works in
        rules = [r for r in rules
                 if not any(_within(Path(t), Path(r.removesuffix("/**"))) for t in inside)]  # fmt: skip
        return list(dict.fromkeys(rules))

    def _mirror(self, root: Path, top: Path) -> Path:
        """A read-only root inside the caller's repository is read in the worktree (its version there)."""
        repo = self.checkouts.repo
        return top / root.relative_to(repo) if _within(root, repo) else root

    def _notes(self, top: Path, reply: AgentReply) -> tuple[str, dict, str | None]:
        """(rationale, config delta, problem) from `.fiden-proposal/`, which is then removed."""
        d = top / PROPOSAL_DIR
        rationale, delta, bad = "", {}, None
        if (d / "rationale.md").is_file():
            rationale = (d / "rationale.md").read_text().strip()
        if (d / "config.json").is_file():
            try:
                delta = json.loads((d / "config.json").read_text())
            except json.JSONDecodeError as exc:
                bad = f"{PROPOSAL_DIR}/config.json is not JSON ({exc})"
            if not isinstance(delta, dict):
                bad, delta = f"{PROPOSAL_DIR}/config.json is not an object of parameter values", {}
        if d.exists():
            shutil.rmtree(d)
        return rationale or reply.message.strip()[:4000], delta, bad

    @staticmethod
    def _commit(top: Path, message: str) -> str:
        """Commit what is staged, with the repository's identity (fiden's when it has none); no hooks."""
        ident = []
        if not _git(top, "config", "user.email", check=False).strip():
            ident = ["-c", "user.name=fiden", "-c", "user.email=fiden@localhost"]
        _git(top, *ident, "commit", "--quiet", "--no-verify", "-F", "-", input=message)
        return _git(top, "rev-parse", "HEAD").strip()

    def _candidate(self, state: OptState, commit: str, ref: str, base: str, start: str, changed: list[str],
                   rationale: str, delta: dict, record: dict) -> Candidate | None:  # fmt: skip
        from fiden.actions import test_set_change
        from fiden.certify import ChangeError
        from fiden.evals.gate import fingerprint

        def drop(why: str) -> None:
            record["result"] = f"dropped: {why}"
            state.log(f"code: dropped proposal {record['n']}: {why}")

        try:
            head = self.checkouts.project(commit, self.project)
        except ChangeError as exc:
            drop(f"the project does not load at the new commit: {exc}")
            return None
        _, edited = test_set_change(self.project, head)
        if edited is not None:
            drop(f"the change edits its own test set: {edited}")
            return None
        if fingerprint(head.cases, head.scorer) != fingerprint(self.project.cases, self.project.scorer):
            drop("the change edits the cases (training or validation ones)")
            return None
        unknown = sorted(set(delta) - set(head.space.names))
        if unknown:
            drop(f"{PROPOSAL_DIR}/config.json changes non-parameters {unknown}")
            return None
        # The config changes the best carries: its parameters that differ from its own commit's base
        # config. A key the code computes (a lever list) is not a change; it is the next commit's to set.
        best = state.best.candidate
        own = (
            self.checkouts.project(best.code, self.project).base_config
            if best.code
            else self.project.base_config
        )
        made = {k: v for k, v in best.config.items() if k in head.space.names and own.get(k) != v}
        config = {**head.base_config, **made, **delta}
        try:
            head.space.validate(config, head.base_config)
        except ValueError as exc:
            drop(f"the config is not legal at the new commit ({exc})")
            return None
        meta = {"code": {"commit": commit, "ref": ref, "base": base, "parent": start, "files": changed,
                         **({"config": delta} if delta else {}), "dir": record["dir"]}}  # fmt: skip
        record.update(commit=commit, ref=ref)
        return Candidate(config, self.name, rationale, state.best.key, meta, code=commit)


def _takes(fn, name: str) -> bool:
    """Whether callable `fn` accepts keyword argument `name`."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def _real(path: Path) -> Path:
    """`path` with symlinks resolved as far as it exists (a glob's literal prefix, at least)."""
    parts = path.parts
    for i in range(len(parts), 0, -1):
        head = Path(*parts[:i])
        if not any(c in str(head) for c in "*?[") and head.exists():
            return head.resolve().joinpath(*parts[i:])
    return path


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False
