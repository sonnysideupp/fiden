"""fiden leaves no temporary directories behind: a claude-code judge per project load used to leave
an empty fiden-cc-* directory each time, and a Worktrees never closed its fiden-change-* parent."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path

from fiden.certify import Worktrees


def _left(tmp: Path, prefix: str) -> list[Path]:
    return sorted(tmp.glob(prefix + "*"))


def test_claude_code_models_share_one_working_dir_removed_at_exit(tmp_path):
    script = (
        "from fiden.llm import ClaudeCodeChat, _empty_dir\n"
        "models = [ClaudeCodeChat('haiku', binary='no-such-claude') for _ in range(50)]\n"
        "import os, tempfile\n"
        "assert not [p for p in os.listdir(tempfile.gettempdir()) if p.startswith('fiden-cc-')]\n"
        "a, b = _empty_dir(), _empty_dir()\n"
        "assert a == b and os.path.isdir(a)\n"
        "print(a)\n"
    )
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    out = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert Path(out.stdout.strip()).parent.resolve() == tmp_path.resolve()
    assert _left(tmp_path, "fiden-cc-") == []  # removed when the process exited


def test_a_forked_child_does_not_remove_its_parents_dir(tmp_path):
    script = (
        "import os\n"
        "from fiden.llm import _empty_dir\n"
        "parent = _empty_dir()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    child = _empty_dir()\n"
        "    assert child != parent\n"
        "    raise SystemExit(0)  # a normal exit: atexit runs in the child too\n"
        "os.waitpid(pid, 0)\n"
        "assert os.path.isdir(parent), 'the child removed the parent dir'\n"
    )
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    out = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert _left(tmp_path, "fiden-cc-") == []


def test_worktrees_make_their_directory_only_when_used_and_clean_up_when_dropped(tmp_path, monkeypatch):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    trees = Worktrees(prefix="fiden-code-")
    assert _left(tmp_path, "fiden-code-") == []  # nothing until a worktree is added
    trees.close()
    used = Worktrees(prefix="fiden-change-")
    parent = used.parent
    assert parent.is_dir()
    del used  # never closed: collected
    gc.collect()
    assert not parent.exists()
