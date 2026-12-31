"""The fiden project for the tiny SQL agent.

uv run fiden optimize examples/tiny_sql_agent/project.py:project --rounds 3
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agent import DEPTS, TinySQLAgent, make_db  # noqa: E402

import fiden as fd  # noqa: E402
from fiden.groundtruth import GroundTruthSpec  # noqa: E402
from fiden.groundtruth.spec import Architecture  # noqa: E402

GOLD = {
    "count": "SELECT COUNT(*) FROM employees WHERE dept = '{d}' AND status = 'active'",
    "avg": "SELECT AVG(salary) FROM employees WHERE dept = '{d}'",
    "recent": "SELECT name FROM employees WHERE dept = '{d}' ORDER BY hired DESC LIMIT 1",
    "top": "SELECT name FROM employees WHERE dept = '{d}' ORDER BY salary DESC LIMIT 1",
}
QUESTIONS = {
    "count": ["How many employees are in {d}?", "What is the number of staff in {d}?"],
    "avg": ["What is the average salary in {d}?", "Mean salary for {d}?"],
    "recent": ["Who was hired most recently in {d}?", "Who is the newest hire in {d}?"],
    "top": ["Who is the highest paid person in {d}?", "Top earner in {d}?"],
}

_DB = make_db()
_DB_LOCK = threading.Lock()  # one connection, used from the drafters' worker threads


def cases() -> list[fd.Case]:
    out = []
    for kind, templates in QUESTIONS.items():
        for t, template in enumerate(templates):
            for d in DEPTS:
                out.append(
                    fd.Case(
                        f"{kind}-{t}-{d}", {"question": template.format(d=d)}, GOLD[kind].format(d=d), [kind]
                    )
                )
    return out


def score(case: fd.Case, output, trace) -> fd.Score:
    gold = _DB.execute(case.expected).fetchall()
    if output is None:
        return fd.Score(0.0, False, "no query ran")
    ok = sorted(map(tuple, output)) == sorted(gold)
    return fd.Score(float(ok), ok, None if ok else f"result {output[:3]} != expected {gold[:3]}")


def build(config: dict):
    agent = TinySQLAgent(config, db=_DB)
    return agent.ask


BASE = {"instructions": "You write SQLite queries for an HR database.", "few_shot_k": 0, "max_attempts": 1}

SPACE = fd.SearchSpace(
    [
        fd.Param(
            "instructions", text=True, describe="system instructions for the SQL writer", component="writer"
        ),
        fd.Param(
            "few_shot_k",
            [0, 1, 2, 4],
            describe="retrieved example queries in the prompt",
            component="retriever",
        ),
        fd.Param(
            "max_attempts",
            [1, 2, 3],
            describe="generate/execute attempts with error feedback",
            component="agent",
        ),
    ]
)

POLICY = """An HR analytics assistant answers questions about the `employees` table
(name, dept, salary, hired, status) with one SQLite SELECT query.
- Headcounts count active employees only (status = 'active').
- Averages and rankings include everyone in the department.
- "Most recent" means the latest `hired` date."""


def run_sql(sql: str):
    """Run one read-only SQLite SELECT; returns up to 25 rows."""
    if not sql.lstrip().lower().startswith("select"):
        return "Error: only SELECT queries"
    try:
        with _DB_LOCK:
            return [list(r) for r in _DB.execute(sql).fetchmany(25)]
    except Exception as exc:  # noqa: BLE001 - a bad query is an error result, not a crash
        return f"Error: {exc}"


def _seed(rng, _world):
    dept = rng.choice(DEPTS)
    with _DB_LOCK:
        rows = _DB.execute(
            "SELECT name, salary, hired, status FROM employees WHERE dept = ?", (dept,)
        ).fetchall()
    return {"dept": dept, "employees": [list(r) for r in rows]}


# How ground truth is drafted (`fiden tests draft`) and derived without a trace (`tests spec`,
# `tests generate`): the policy, a read-only SQL tool, and real rows to anchor scenarios on.
GROUNDTRUTH = GroundTruthSpec(
    brief=POLICY,
    extra_keys={"sql": "the gold SQL query"},
    architecture=Architecture.from_tools(  # the schema comes from run_sql's signature and docstring
        POLICY,
        [run_sql],
        writes=[],  # nothing here changes state (unlisted names default to "writes", to be safe)
        seed=_seed,
        extra_keys={"sql": "the gold SQL query (you ran it and checked the result)"},
        name="tiny-sql",
    ),
    categories=["a headcount", "an average salary", "the most recent hire", "the top earner"],
)

# A quarter of the groups in test (10 of them): with the default (0.6, 0.2, 0.2) the test split has 7,
# and the gate needs at least 5 to improve with none worse (`fiden power` says so), more than the base
# config fails there.
project = fd.Project(
    "tiny-sql",
    build,
    BASE,
    cases(),
    score,
    SPACE,
    code_version="example",
    groundtruth=GROUNDTRUTH,
    fractions=(0.5, 0.25, 0.25),
)
