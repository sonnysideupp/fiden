"""The simulation scripts in scripts/ for tests, loaded by path: the folder is never put on
`sys.path` for the whole run. A test that runs a script's process pool (whose workers import it by
name) puts the folder on `sys.path` for itself, with `monkeypatch.syspath_prepend(SCRIPTS)`."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def script(name: str) -> ModuleType:
    """scripts/<name>.py as the module `name` (a pool's workers find it under that name)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
