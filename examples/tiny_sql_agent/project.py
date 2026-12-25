"""The proofloop project for the tiny SQL agent.

uv run proofloop optimize examples/tiny_sql_agent/project.py:project --rounds 3
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agent import DEPTS, TinySQLAgent, make_db  # noqa: E402

import proofloop as pl  # noqa: E402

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


def cases() -> list[pl.Case]:
    out = []
    for kind, templates in QUESTIONS.items():
        for t, template in enumerate(templates):
            for d in DEPTS:
                out.append(
                    pl.Case(
                        f"{kind}-{t}-{d}", {"question": template.format(d=d)}, GOLD[kind].format(d=d), [kind]
                    )
                )
    return out


def score(case: pl.Case, output, trace) -> pl.Score:
    gold = _DB.execute(case.expected).fetchall()
    if output is None:
        return pl.Score(0.0, False, "no query ran")
    ok = sorted(map(tuple, output)) == sorted(gold)
    return pl.Score(float(ok), ok, None if ok else f"result {output[:3]} != expected {gold[:3]}")


def build(config: dict):
    agent = TinySQLAgent(config, db=_DB)
    return agent.ask


BASE = {"instructions": "You write SQLite queries for an HR database.", "few_shot_k": 0, "max_attempts": 1}

SPACE = pl.SearchSpace(
    [
        pl.Param(
            "instructions", text=True, describe="system instructions for the SQL writer", component="writer"
        ),
        pl.Param(
            "few_shot_k",
            [0, 1, 2, 4],
            describe="retrieved example queries in the prompt",
            component="retriever",
        ),
        pl.Param(
            "max_attempts",
            [1, 2, 3],
            describe="generate/execute attempts with error feedback",
            component="agent",
        ),
    ]
)

project = pl.Project("tiny-sql", build, BASE, cases(), score, SPACE, code_version="example")
