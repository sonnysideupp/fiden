"""Which of the project's files a command's runs could have depended on: what the process opened.

A gate's verdict is about the agent as its code ran. The code version (`fiden.provenance`) is the
whole repository, so a commit anywhere (a README typo, a CI file) is new code, and under paired-v2 an
ACCEPTED candidate has no alpha left for a fresh look (`fiden.evals.carry`). To carry that verdict
across a commit fiden must know the commit cannot have changed what the agent did, and the only
sound way to know is to have watched: with `start()` (the command line calls it before it loads the
project) an audit hook (PEP 578) records every file the process opens, every directory it lists, and
every subprocess it starts, from before the project's modules were imported until the gate's runs
end. `observed()` is that record, or None when the hook was not there from the start.

The record is conservative where it cannot see. Anything the process does through Python's own I/O
is seen: `open`, `io.open_code`, `os.open`, `pathlib`, the import system, `os.listdir` /
`os.scandir` / `glob`, `sqlite3.connect`, `ctypes` loading a library. A subprocess (a tool calling
git, the `claude` CLI behind a claude-code model, a worker in another language) or a fork reads what
it likes, unseen: the record is then `opaque`, and no verdict is carried. Not seen: a compiled
library that opens files itself (a Rust tokenizer, a memory-mapped weights file) and a bare
`os.path.exists` check; pin those in the config or a declared `code_version`. What fiden does for
itself under `fiden.provenance.internal` (hashing the code's files, git for the code version) does
not count."""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass, field

from fiden.provenance import in_internal

_lock = threading.Lock()  # the hook runs on every thread; `observed()` copies under it too
_started = False
_opened: set[str] = set()
_listed: set[str] = set()  # directories the agent (or anything but the import system) listed
_import_listed: set[str] = set()  # directories the import system listed, looking for a module
_imported: set[str] = set()  # every name a module was looked up by (each part of a dotted name)
_opaque: list[str] = []  # what the process did that fiden cannot see into, first few

_SPAWN = {"subprocess.Popen": "a subprocess", "os.system": "a shell command", "os.posix_spawn": "a process",
          "os.spawn": "a process", "os.exec": "a program in place of this one", "os.fork": "a forked process",
          "os.forkpty": "a forked process", "os.startfile": "a program", "pty.spawn": "a process"}  # fmt: skip
_MAX_OPAQUE = 5


def _path(value) -> str | None:
    if isinstance(value, bytes):
        value = os.fsdecode(value)
    elif hasattr(value, "__fspath__"):
        value = os.fsdecode(os.fspath(value))
    if not isinstance(value, str) or not value or value == ":memory:":
        return None
    try:
        return os.path.realpath(value)
    except (OSError, ValueError):
        return None


def _by_importer() -> bool:
    frame = sys._getframe(3)  # _record, the hook, then the caller of the audited function
    return frame is not None and "importlib" in frame.f_code.co_filename


_local = (
    threading.local()
)  # set while this thread is inside the hook: what the hook itself does is not recorded


def _hook(event: str, args: tuple) -> None:
    # An audit hook runs inside every audited call of the user's process (an exception raised here
    # would be raised by their `open`), on every thread. So: never raise, and fail safe; a hook
    # that failed leaves a record that carries nothing (`opaque`), it never breaks the call.
    if getattr(_local, "busy", False) or in_internal():  # fiden hashing the code, or running git for itself
        return
    _local.busy = True
    try:
        _record(event, args)
    except Exception as exc:  # noqa: BLE001 - the user's call must go on; the record says it is incomplete
        with _lock:  # a full list already carries nothing
            if len(_opaque) < _MAX_OPAQUE:
                _opaque.append(f"the file watcher failed on {event} ({type(exc).__name__})")
    finally:
        _local.busy = False


def _record(event: str, args: tuple) -> None:
    if event in ("open", "sqlite3.connect", "ctypes.dlopen"):
        p = _path(args[0]) if args else None
        if p is not None:
            with _lock:
                _opened.add(p)
    elif event == "import":
        if args and isinstance(args[0], str):
            with _lock:
                _imported.update(args[0].split("."))
    elif event in ("os.listdir", "os.scandir"):
        p = _path(args[0] if args and args[0] is not None else ".")
        if p is not None:
            where = _import_listed if _by_importer() else _listed
            with _lock:
                where.add(p)
    elif event in _SPAWN or event.startswith(("os.exec", "os.spawn")):
        what = _SPAWN.get(event) or _SPAWN["os.spawn"]
        detail = ""
        if event == "subprocess.Popen" and len(args) > 1:
            cmd = args[1]
            first = cmd if isinstance(cmd, (str, bytes)) else (cmd[0] if cmd else "")
            detail = f" ({os.path.basename(os.fsdecode(first)) if first else '?'})"
        with _lock:
            if len(_opaque) < _MAX_OPAQUE:
                _opaque.append(f"{what}{detail}")


def start() -> None:
    """Watch the process from now on (once; an audit hook cannot be removed). Call it before the
    project is loaded: `observed()` is only complete from then."""
    global _started
    with _lock:
        if _started:
            return
        sys.addaudithook(_hook)
        _started = True


@dataclass(frozen=True)
class Observed:
    """What the process did so far: files opened, directories listed (by anything but the import
        system, and by it), what it could not see into (`opaque`), and every name a module was looked up by
    (a new file or directory of that name where the import system looked would change what it finds)."""

    opened: frozenset[str]
    listed: frozenset[str]
    import_listed: frozenset[str]
    opaque: tuple[str, ...] = field(default=())
    imported: frozenset[str] = field(default=frozenset())


def observed() -> Observed | None:
    """The record since `start()`, or None when nothing has been watching."""
    if not _started:
        return None
    with _lock:
        return Observed(
            frozenset(_opened),
            frozenset(_listed),
            frozenset(_import_listed),
            tuple(_opaque),
            frozenset(_imported),
        )


def _reset_for_tests() -> None:
    with _lock:
        _opened.clear()
        _listed.clear()
        _import_listed.clear()
        _imported.clear()
        _opaque.clear()
