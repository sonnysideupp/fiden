"""proofloop: improve AI agents with fixes proven on unseen test and replayed cases before they merge."""

from proofloop.evals import Case, GatePolicy, Score, evaluate, gate, split
from proofloop.optimize import Optimizer, Param, ReflectiveProposer, SearchSpace, SweepProposer, optimize
from proofloop.project import Project, Suite
from proofloop.tracing import (
    Cassette,
    DictState,
    SnapshotStore,
    SQLiteState,
    TraceStore,
    agent,
    component,
    configure,
    instrument,
    llm,
    retriever,
    set_attrs,
    tool,
    trace,
    track_state,
)

__version__ = "0.1.0"

__all__ = [
    "Case",
    "Cassette",
    "DictState",
    "SQLiteState",
    "SnapshotStore",
    "GatePolicy",
    "Optimizer",
    "Param",
    "Project",
    "ReflectiveProposer",
    "Score",
    "SearchSpace",
    "Suite",
    "SweepProposer",
    "TraceStore",
    "agent",
    "component",
    "configure",
    "evaluate",
    "gate",
    "instrument",
    "llm",
    "optimize",
    "retriever",
    "set_attrs",
    "split",
    "tool",
    "trace",
    "track_state",
]
