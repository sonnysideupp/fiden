"""The example project (examples/tiny_sql_agent) for tests, one fresh copy per test.

A test never imports the example by its module name (`project`) and never puts its folder on
`sys.path`: a module of that name is one object for the whole process, so a test that changed it
(its workdir, say) changed it for every test after. Instead `fresh_copy` (the `example` fixture in
conftest.py) copies the folder into a temporary directory and loads that copy under a module name of
its own, and `importer` writes the same few lines into a generated app.py. Whatever the example puts
on `sys.path` or in `sys.modules` while a test runs (its `agent` module, fiden's loader's `project`)
is put back when the test ends."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import shutil
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

SOURCE = Path(__file__).resolve().parents[1] / "examples" / "tiny_sql_agent"
# what loading the example adds to sys.modules under a shared name: its own `agent`, and `project`
# when fiden's loader loads it by path (`.../project.py:project`)
SHARED_NAMES = ("agent", "project")


@dataclass
class Example:
    dir: Path  # the copy
    module: ModuleType  # its project.py, loaded under a name of its own

    @property
    def project(self):
        return self.module.project

    @property
    def file(self) -> Path:
        return self.dir / "project.py"

    @property
    def spec(self) -> str:
        """The copy as `fiden` takes a project: `path/to/project.py:project`."""
        return f"{self.file}:project"


def module_name(path: Path) -> str:
    return "fiden_example_" + hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]


def load(path: Path) -> ModuleType:
    """The example's project.py at `path`, executed afresh under a module name derived from its path."""
    spec = importlib.util.spec_from_file_location(module_name(path), path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses and pickling look a class's module up here
    spec.loader.exec_module(module)
    return module


def importer(example: Example, var: str = "example") -> str:
    """Python for a generated app.py: `var` is the copy's project, loaded as `load` does."""
    return (
        "import importlib.util as _iu, sys as _sys\n"
        f"_spec = _iu.spec_from_file_location({module_name(example.file)!r}, {str(example.file)!r})\n"
        "_module = _iu.module_from_spec(_spec)\n"
        "_sys.modules[_spec.name] = _module\n"
        "_spec.loader.exec_module(_module)\n"
        f"{var} = _module.project\n"
    )


@contextlib.contextmanager
def fresh_copy(root: Path) -> Iterator[Example]:
    """A copy of the example in `root`, loaded; `sys.path` and the shared module names are put back
    afterwards."""
    dest = root / SOURCE.name
    shutil.copytree(SOURCE, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    path_before = list(sys.path)
    before = {n: sys.modules.pop(n) for n in SHARED_NAMES if n in sys.modules}
    name = module_name(dest / "project.py")
    try:
        yield Example(dest, load(dest / "project.py"))
    finally:
        sys.path[:] = path_before
        for n in SHARED_NAMES:
            sys.modules.pop(n, None)
        sys.modules.update(before)
        sys.modules.pop(name, None)
