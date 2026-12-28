"""Background runs for the MCP server: a gate or an evaluation takes minutes to hours, longer than a
tool call should block, so the tool starts it in a thread and returns its id at once.

Each run is a JSON file in `<workdir>/mcp/runs/<id>.json` (status, parameters, result or error), so
`list_runs` and `show_report` find it after the server restarts. A run whose server process is gone
before it finished reads as "interrupted". One run at a time per server: two gates on one work dir
would race on the result cache and the test-set ledger, and a coding agent gains nothing from it."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from fiden import history

RUNNING, DONE, FAILED, INTERRUPTED = "running", "done", "failed", "interrupted"
# a run id names a file in this server's runs dir and nothing else: no separators, no dots, no paths
RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def valid_id(run_id: object) -> bool:
    """Whether `run_id` can be a run's id (`history.new_id`, or a history record's `kind-millis`)."""
    return isinstance(run_id, str) and RUN_ID.fullmatch(run_id) is not None


class Busy(RuntimeError):
    """Another run is still going in this server."""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # someone else's process: alive
        return True
    return True


class Jobs:
    def __init__(self) -> None:
        self._threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()

    @staticmethod
    def root(workdir: str | Path) -> Path:
        return Path(workdir) / "mcp" / "runs"

    def _file(self, workdir: str | Path, run_id: str, suffix: str) -> Path | None:
        """`<runs dir>/<run_id><suffix>`, or None when `run_id` is not an id or the file would resolve
        outside the runs dir (a link)."""
        if not valid_id(run_id):
            return None
        root = self.root(workdir)
        path = root / f"{run_id}{suffix}"
        try:
            if path.exists() and path.resolve().parent != root.resolve():
                return None
        except OSError:
            return None
        return path

    def traces_path(self, workdir: str | Path, run_id: str) -> Path | None:
        """The traces file of run `run_id`, or None when that is not a run id of this work dir."""
        return self._file(workdir, run_id, ".traces.jsonl")

    def _write(self, workdir: str | Path, rec: dict) -> None:
        root = self.root(workdir)
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / f"{rec['id']}.json.tmp"
        tmp.write_text(json.dumps(rec, indent=1, default=str))
        tmp.replace(root / f"{rec['id']}.json")

    def running(self) -> str | None:
        with self._lock:
            return next((k for k, t in self._threads.items() if t.is_alive()), None)

    def start(self, workdir: str | Path, kind: str, params: dict, fn: Callable[[str], dict]) -> dict:
        """Start `fn(run_id)` in a thread; its return value (JSON-able) becomes the run's result."""
        with self._lock:
            busy = next((k for k, t in self._threads.items() if t.is_alive()), None)
            if busy is not None:
                raise Busy(busy)
            run_id = history.new_id()
            rec = {"id": run_id, "kind": kind, "status": RUNNING, "started": time.time(), "finished": None,
                   "pid": os.getpid(), "params": params, "result": None, "error": None}  # fmt: skip
            self._write(workdir, rec)

            def work() -> None:
                try:
                    rec.update(result=fn(run_id), status=DONE)
                except BaseException as exc:  # noqa: BLE001 - recorded, never lost with the thread
                    rec.update(status=FAILED, error=f"{type(exc).__name__}: {exc}",
                               traceback=traceback.format_exc(limit=8))  # fmt: skip
                rec["finished"] = time.time()
                self._write(workdir, rec)

            thread = threading.Thread(target=work, name=f"fiden-mcp-{kind}-{run_id}", daemon=True)
            self._threads[run_id] = thread
            thread.start()
        return dict(rec)

    def wait(self, run_id: str, seconds: float) -> None:
        thread = self._threads.get(run_id)
        if thread is not None and seconds > 0:
            thread.join(seconds)

    def get(self, workdir: str | Path, run_id: str) -> dict | None:
        path = self._file(workdir, run_id, ".json")
        if path is None or not path.is_file():
            return None
        try:
            rec = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return None
        if rec.get("status") == RUNNING:
            mine = rec.get("pid") == os.getpid()
            gone = run_id not in self._threads if mine else not _alive(int(rec.get("pid") or 0))
            if gone:
                rec["status"] = INTERRUPTED
        return rec

    def list(self, workdir: str | Path) -> list[dict]:
        root = self.root(workdir)
        if not root.is_dir():
            return []
        ids = [p.name.removesuffix(".json") for p in root.glob("*.json")]
        return [rec for run_id in ids if (rec := self.get(workdir, run_id)) is not None]
