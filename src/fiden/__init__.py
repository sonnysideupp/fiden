"""fiden: improve AI agents with fixes proven on unseen test and replayed cases before they merge."""

from fiden import sandbox
from fiden.attribution import ErrorRules
from fiden.evals import Case, GatePolicy, Score, evaluate, gate, split
from fiden.http_agent import HttpAgent, http_agent
from fiden.judge.scorer import JudgeError, llm_judge
from fiden.optimize import Optimizer, Param, ReflectiveProposer, SearchSpace, SweepProposer, optimize
from fiden.project import Project, Suite
from fiden.testing import assert_gate
from fiden.tracing import (
    Cassette,
    DictState,
    SnapshotStore,
    SQLiteState,
    Swap,
    TraceStore,
    agent,
    component,
    configure,
    feedback,
    instrument,
    llm,
    record,
    record_tools,
    retriever,
    set_attrs,
    set_context,
    set_tools,
    stream_text,
    tool,
    trace,
    track_state,
)

__version__ = "0.2.0"

__all__ = [
    "Case",
    "Cassette",
    "DictState",
    "ErrorRules",
    "SQLiteState",
    "SnapshotStore",
    "GatePolicy",
    "HttpAgent",
    "Optimizer",
    "JudgeError",
    "Param",
    "Project",
    "ReflectiveProposer",
    "Score",
    "SearchSpace",
    "Suite",
    "Swap",
    "SweepProposer",
    "TraceStore",
    "agent",
    "assert_gate",
    "component",
    "configure",
    "evaluate",
    "feedback",
    "gate",
    "http_agent",
    "instrument",
    "llm",
    "llm_judge",
    "optimize",
    "retriever",
    "record",
    "record_tools",
    "sandbox",
    "set_context",
    "set_tools",
    "set_attrs",
    "split",
    "stream_text",
    "tool",
    "trace",
    "track_state",
]
