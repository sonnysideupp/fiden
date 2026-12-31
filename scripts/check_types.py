"""Type-check src/fiden with mypy against a committed baseline that may only shrink.

    uv run python scripts/check_types.py            # CI: fail on any error not in the baseline
    uv run python scripts/check_types.py --update   # after fixing errors: write the smaller baseline

fiden ships `py.typed`, so its annotations are part of what it offers; the baseline
(scripts/mypy-baseline.txt) lists the errors there were when type checking started. An error is
keyed by its file, code and message, not its line, so editing a file does not churn the baseline.

- An error that is not in the baseline fails the check: fix it (or, rarely, `# type: ignore[code]`
  it with a reason).
- An error in the baseline that is gone also fails it, until `--update` writes the smaller baseline,
  so a fix is kept: the error cannot come back unnoticed.
- `--update` refuses to add an error to the baseline (once there is one)."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "scripts" / "mypy-baseline.txt"
_LINE = re.compile(r"^(?P<path>[^:\s]+\.py):\d+(?::\d+)?: error: (?P<msg>.*?)\s+\[(?P<code>[a-z-]+)\]$")


def errors(output: str) -> Counter[str]:
    """mypy's errors as `path: [code] message`, line numbers dropped (also inside the message)."""
    found: Counter[str] = Counter()
    for line in output.splitlines():
        m = _LINE.match(line.strip())
        if m:
            msg = re.sub(r"\bline \d+\b", "line N", m["msg"])
            found[f"{m['path']}: [{m['code']}] {msg}"] += 1
    return found


def read_baseline() -> Counter[str]:
    if not BASELINE.exists():
        return Counter()
    return Counter(x for x in BASELINE.read_text().splitlines() if x and not x.startswith("#"))


def write_baseline(found: Counter[str]) -> None:
    header = "# mypy errors fiden still has: may only shrink (scripts/check_types.py)\n"
    BASELINE.write_text(header + "".join(f"{e}\n" for e in sorted(found.elements())))


def run_mypy() -> str:
    out = subprocess.run([sys.executable, "-m", "mypy"], cwd=ROOT, capture_output=True, text=True)  # noqa: S603 - this interpreter's mypy
    if out.returncode not in (0, 1):  # 2: mypy itself failed (a config or syntax error)
        sys.exit(f"mypy failed:\n{out.stdout}{out.stderr}")
    return out.stdout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", action="store_true", help="write the (smaller) baseline")
    a = ap.parse_args(argv)
    found, baseline = errors(run_mypy()), read_baseline()
    new, fixed = found - baseline, baseline - found
    if a.update:
        if new and BASELINE.exists():  # the first baseline is what there is; after that, never more
            print(
                f"refusing to add {sum(new.values())} errors to the baseline: fix them first", file=sys.stderr
            )
            print("\n".join(f"  {e}" for e in sorted(new)), file=sys.stderr)
            return 1
        write_baseline(found)
        print(f"baseline: {sum(found.values())} errors ({sum(fixed.values())} fewer)")
        return 0
    if new:
        print(f"{sum(new.values())} mypy errors not in the baseline:", file=sys.stderr)
        print("\n".join(f"  {e}" for e in sorted(new.elements())), file=sys.stderr)
    if fixed:
        print(f"{sum(fixed.values())} errors in the baseline are fixed: run `uv run python "
              "scripts/check_types.py --update` to shrink it", file=sys.stderr)  # fmt: skip
    if new or fixed:
        return 1
    print(f"mypy: {sum(found.values())} errors, all in the baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
