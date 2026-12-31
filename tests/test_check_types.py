"""scripts/check_types.py: mypy against a baseline that may only shrink."""

from collections import Counter

import pytest
from scripts_support import script

check = script("check_types")

OUT = """src/fiden/a.py:10: error: Item "None" of "X | None" has no attribute "y"  [union-attr]
src/fiden/a.py:99: error: Item "None" of "X | None" has no attribute "y"  [union-attr]
src/fiden/b.py:5:3: error: Name "d" already defined on line 4  [no-redef]
src/fiden/b.py:7: note: a note is not an error
Found 3 errors in 2 files (checked 2 source files)
"""


def test_errors_are_keyed_without_line_numbers():
    assert check.errors(OUT) == Counter({
        'src/fiden/a.py: [union-attr] Item "None" of "X | None" has no attribute "y"': 2,
        'src/fiden/b.py: [no-redef] Name "d" already defined on line N': 1,
    })  # fmt: skip


@pytest.fixture
def baseline(tmp_path, monkeypatch):
    path = tmp_path / "baseline.txt"
    monkeypatch.setattr(check, "BASELINE", path)
    return path


def test_a_new_error_fails_and_update_will_not_add_it(baseline, monkeypatch, capsys):
    monkeypatch.setattr(check, "run_mypy", lambda: OUT)
    assert check.main(["--update"]) == 0  # the first baseline is what there is
    worse = (
        OUT
        + 'src/fiden/c.py:1: error: Incompatible return value type (got "int", expected "str")  [return-value]\n'
    )
    monkeypatch.setattr(check, "run_mypy", lambda: worse)
    assert check.main([]) == 1 and "1 mypy errors not in the baseline" in capsys.readouterr().err
    assert check.main(["--update"]) == 1 and "refusing to add 1 errors" in capsys.readouterr().err


def test_a_fixed_error_fails_until_the_baseline_shrinks(baseline, monkeypatch, capsys):
    monkeypatch.setattr(check, "run_mypy", lambda: OUT)
    check.main(["--update"])
    better = "\n".join(OUT.splitlines()[1:])  # one union-attr fixed
    monkeypatch.setattr(check, "run_mypy", lambda: better)
    assert check.main([]) == 1 and "1 errors in the baseline are fixed" in capsys.readouterr().err
    assert check.main(["--update"]) == 0
    assert check.main([]) == 0 and sum(check.read_baseline().values()) == 2
