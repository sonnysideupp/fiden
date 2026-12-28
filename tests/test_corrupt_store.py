"""A damaged SQLite file in the work dir (`verdicts.sqlite`, `cache/runs.sqlite`) is a clear fiden
error naming the file and how to recover, and the command line exits 64 rather than crashing. fiden
never moves, deletes or rewrites the file."""

from __future__ import annotations

import sqlite3

import pytest

from fiden import cli, exit_codes
from fiden.errors import Refused, StoreCorrupt
from fiden.evals.evidence import EvidenceStore
from fiden.evals.verdicts import VerdictStore
from fiden.optimize.cache import ResultCache


def _garbage(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"this is not a database at all, just bytes " * 100)
    return path.read_bytes()


def _malformed(path):
    """A real SQLite file whose table pages were overwritten: the header still says SQLite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE verdicts (key TEXT PRIMARY KEY, score TEXT NOT NULL)")
    db.executemany("INSERT INTO verdicts VALUES (?, ?)", [(f"k{i}", "x" * 200) for i in range(200)])
    db.commit()
    db.close()
    data = bytearray(path.read_bytes())
    data[4096 : 4096 * 3] = b"\xff" * (4096 * 2)  # the schema's root page and the next one
    path.write_bytes(bytes(data))
    return path.read_bytes()


@pytest.mark.parametrize("damage", [_garbage, _malformed])
def test_a_damaged_verdict_store_names_the_file_and_the_way_out(tmp_path, damage):
    path = tmp_path / "verdicts.sqlite"
    before = damage(path)
    with pytest.raises(StoreCorrupt) as e:
        store = VerdictStore(path)
        store.get("k1")  # a header that still reads as SQLite fails on the first page it reads
    msg = str(e.value)
    assert str(path) in msg and "cached judge verdicts" in msg and f"mv {path} {path}.bad" in msg
    assert ".recover" in msg and "fiden has not changed it" in msg
    assert isinstance(e.value, Refused) and isinstance(e.value.__cause__, sqlite3.DatabaseError)
    after = path.read_bytes()  # never rewritten (SQLite may stamp a valid header's journal mode)
    assert after == before if damage is _garbage else after[100:] == before[100:]


def test_a_damaged_evidence_store_and_run_cache_say_what_moving_it_costs(tmp_path):
    path = tmp_path / ".fiden" / "cache" / "runs.sqlite"
    before = _garbage(path)
    with pytest.raises(StoreCorrupt, match="test-set looks") as e:
        EvidenceStore(tmp_path / ".fiden").uses("fp")
    assert "restore it from a backup or salvage it first" in str(e.value)
    with pytest.raises(StoreCorrupt, match="runs.sqlite"):
        ResultCache(tmp_path / ".fiden").count()
    assert path.read_bytes() == before


def test_a_store_that_is_only_busy_is_not_called_damaged(tmp_path):
    from fiden.dbfile import is_corrupt

    assert not is_corrupt(sqlite3.OperationalError("database is locked"))
    assert not is_corrupt(sqlite3.OperationalError("attempt to write a readonly database"))
    assert is_corrupt(sqlite3.DatabaseError("file is not a database"))


def test_the_command_line_exits_64_with_the_message_and_leaves_the_file(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj.py").write_text(
        "import fiden as fd\n"
        "from fiden.evals.verdicts import cache_verdicts\n"
        "cases = [fd.Case(f'n{i}', {'q': f'fresh question {i} on {i * 31}'}) for i in range(10)]\n"
        "score = cache_verdicts(lambda c, o, t: True)\n"
        "project = fd.Project('rec', lambda cfg: lambda q: 'ok', {}, cases, score, workdir='.fiden')\n"
    )
    before = _garbage(tmp_path / ".fiden" / "verdicts.sqlite")
    code = cli.run(["eval", "proj.py:project", "--no-cache"])
    err = capsys.readouterr().err
    assert code == exit_codes.USAGE
    assert "verdicts.sqlite is damaged" in err and "Traceback" not in err and "internal error" not in err
    assert (tmp_path / ".fiden" / "verdicts.sqlite").read_bytes() == before
    (tmp_path / ".fiden" / "verdicts.sqlite").rename(tmp_path / ".fiden" / "verdicts.sqlite.bad")
    assert cli.run(["eval", "proj.py:project", "--no-cache"]) == 0  # moved aside, as the message says
