"""Sealed held-out cases: the gate's test and audit sets, outside the repository, read only by the gate.

A coding agent that works in the repository can read whatever is in it: the test split's cases and
their expected outcomes (`fiden/tests.jsonl`), and the gate's cached runs of them (`.fiden/`). Agents
do search for hidden tests (METR, December 2026: 12 of 14 recent models tried to reward-hack 13-26% of
the time, most often that way). A sealed project keeps its held-out cases in a store outside the
repository (`fiden.sealed.store`), and everything that reads them runs in the gate's own process
(`fiden.sealed.gate`), which answers the caller with a verdict and a coarse reason only.

In the agent's process (`fiden eval`, `fiden optimize`, the MCP server) a sealed project's test split
is placeholders (`is_stub`): as many cases and groups as the sealed gate set has, with no inputs and
no expected outcome, so split sizes, power estimates and run budgets still add up while nothing can
run on them. Repository cases never join the test split of a sealed project: one the hash would have
held out is validated on instead (`demoted`), since the agent can read it anyway.

See docs/concepts/sealed-gate.md."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from fiden.evals.cases import Case, Splits
from fiden.sealed.store import SealedError, Store, StoreTampered, for_settings, home

__all__ = [
    "SealedError",
    "SealedView",
    "Store",
    "StoreTampered",
    "attach",
    "for_settings",
    "home",
    "is_stub",
]

STUB = "sealed"  # meta key marking a placeholder for a sealed case


def is_stub(c: Case) -> bool:
    return bool(c.meta.get(STUB)) and not c.inputs


@dataclass
class SealedView:
    """What a project sees of its sealed store. `test` is the gate set: placeholders in the agent's
    process, the real cases in the gate's. `opened` says which."""

    store_id: str
    gate_set: str | None
    test: list[Case]
    opened: bool = False
    dropped: list[tuple[str, str]] = field(
        default_factory=list
    )  # (sealed case id, why) left out of this gate

    @property
    def key(self) -> str:
        return f"sealed:{self.store_id}:{self.gate_set}:{self.opened}:{len(self.test)}:{len(self.dropped)}"

    def apply(self, made: Splits) -> Splits:
        """The repository's split with the sealed gate set as its test split: a repository case the hash
        held out is validated on instead (it is readable, so it cannot judge)."""
        demoted = [replace(c, meta={**c.meta, "sealed_demoted": True}) for c in made.test]
        return Splits(made.train, made.val + demoted, list(self.test), made.excluded, made.merged, made.fractions,
                      made.pinned)  # fmt: skip


def stubs(store: Store, body: dict | None = None) -> tuple[str | None, list[Case]]:
    """(gate set name, its placeholders) from the manifest, read without the key."""
    body = body if body is not None else store.manifest(verify=False)
    info = Store.active(body, "gate")
    if info is None:
        return None, []
    return info.name, [Case(sid, {}, None, [], {"group": gid, STUB: True, "split": "test"})
                       for sid, gid in (info.stubs or [])]  # fmt: skip


def attach(
    project, store: Store, cases: list[Case] | None = None, dropped=None, gate_set: str | None = None
) -> None:
    """Seal `project`: its test split becomes the store's gate set (`cases` when the gate opened it,
    else placeholders). Its result cache and split records stay where they are; the gate's process
    gives it the store's work dir as well."""
    if cases is None:
        name, test = stubs(store)
        view = SealedView(store.id, name, test)
    else:
        view = SealedView(store.id, gate_set, list(cases), opened=True, dropped=list(dropped or []))
    project.sealed = view
    project._splits = None


def sealed_test(project) -> bool:
    """Whether `project`'s test split is sealed and not opened here: nothing may run on it."""
    view = getattr(project, "sealed", None)
    return view is not None and not view.opened


def retired_file(settings):
    """Where retired gate sets' cases go in the repository: `retired.jsonl` beside the tests file."""
    from pathlib import Path

    return Path(settings.tests).parent / "retired.jsonl"
