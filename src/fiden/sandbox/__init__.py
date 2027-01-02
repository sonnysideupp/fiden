"""A sandbox built from production traces: an environment per case, a fidelity score, kept in sync.

- `Sandbox` / `ToolPolicy` / `Environment` (`fiden.sandbox.environment`): fixtures compiled from
  production runs and how each tool is served; a case's environment answers its tool calls.
- Backends (`fiden.sandbox.backends`), most faithful first: `Real(adapter, handler)` (real state per
  run: `fiden.sandbox.state`), `"live"` (read-only tools), `"fake"` (stateful fakes matched by
  normalized arguments and session state, independent of order), `Simulated(model)` (last resort,
  marked). Unmatched calls are recorded, never invented.
- `fidelity.measure` replays the unchanged production config and reports how often it reproduces
  production's outcome, with an interval; `fidelity.check` is what the gate shows with its verdict.
- `sync.sync` refreshes recordings from new traffic and marks stale what a release, a new tool or a
  changed response shape made stale; `fiden monitor` calls `sync.monitor_hook`.

docs/concepts/sandbox.md explains the design; docs/guides/sandbox.md walks through it."""

from fiden.sandbox import fidelity, normalize, state, sync
from fiden.sandbox.backends import Backend, Fake, Live, Real, Simulated
from fiden.sandbox.environment import Environment, Sandbox, ToolPolicy
from fiden.sandbox.fidelity import FidelityReport, measure
from fiden.sandbox.state import NeonBranch, PostgresTemplate, SQLiteCopy, StateAdapter, Transaction, savepoint
from fiden.sandbox.sync import SyncReport

__all__ = [
    "Backend",
    "Environment",
    "Fake",
    "FidelityReport",
    "Live",
    "NeonBranch",
    "PostgresTemplate",
    "Real",
    "SQLiteCopy",
    "Sandbox",
    "Simulated",
    "StateAdapter",
    "SyncReport",
    "ToolPolicy",
    "Transaction",
    "fidelity",
    "measure",
    "normalize",
    "savepoint",
    "state",
    "sync",
]
