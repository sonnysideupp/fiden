"""A tiny text-to-SQL agent over an in-memory SQLite HR database, with a deterministic stand-in for the
LLM. The stand-in behaves like a small model: it follows rules it is given in its instructions, copies
patterns from retrieved examples, and fixes errors when shown them. That gives the optimizer real signal
(retrieval depth, retry budget and instructions all matter) without an API key or a GPU."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

import proofloop as pl

DEPTS = ["Engineering", "Sales", "Support", "Finance", "Legal", "Marketing"]

SCHEMA = """CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, dept TEXT, salary INTEGER,
  status TEXT, hired TEXT)"""


def make_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute(SCHEMA)
    rows = []
    for d, dept in enumerate(DEPTS):
        for i in range(8):
            n = d * 8 + i
            status = "active" if (n * 7) % 5 else "terminated"
            rows.append(
                (
                    n,
                    f"{dept[:3]}-{i}",
                    dept,
                    60_000 + ((n * 7919) % 90) * 1000,
                    status,
                    f"20{10 + (n * 3) % 15}-0{1 + i % 9}-15",
                )
            )
    conn.executemany("INSERT INTO employees VALUES (?,?,?,?,?,?)", rows)
    return conn


EXAMPLES = [
    (
        "How many people work in Legal?",
        "SELECT COUNT(*) FROM employees WHERE dept = 'Legal' AND status = 'active'",
    ),
    ("Who joined Sales last?", "SELECT name FROM employees WHERE dept = 'Sales' ORDER BY hired DESC LIMIT 1"),
    ("What is the mean pay in Support?", "SELECT AVG(salary) FROM employees WHERE dept = 'Support'"),
    (
        "Who earns the most in Finance?",
        "SELECT name FROM employees WHERE dept = 'Finance' ORDER BY salary DESC LIMIT 1",
    ),
]


@dataclass
class Reply:
    text: str


class RuleModel:
    """The stand-in LLM."""

    def generate(self, prompt: str) -> Reply:
        q = prompt.rsplit("Question:", 1)[-1].strip()
        dept = next((d for d in DEPTS if d.lower() in q.lower()), "Engineering")
        feedback = "Error:" in prompt
        instructions = prompt.split("Question:", 1)[0].lower()
        if re.search(r"how many|number of", q, re.I):
            active = (
                "status = 'active'" in instructions or "status = 'active'" in prompt.split("Examples:")[-1]
            )
            where = f"dept = '{dept}'" + (" AND status = 'active'" if active else "")
            return Reply(f"SELECT COUNT(*) FROM employees WHERE {where}")
        if re.search(r"average|mean", q, re.I):
            col = "salary" if feedback else "salery"  # a typo the model fixes once it sees the error
            return Reply(f"SELECT AVG({col}) FROM employees WHERE dept = '{dept}'")
        if re.search(r"recent|last|newest", q, re.I):
            order = "DESC" if "hired desc" in prompt.lower() else "ASC"
            return Reply(f"SELECT name FROM employees WHERE dept = '{dept}' ORDER BY hired {order} LIMIT 1")
        return Reply(f"SELECT name FROM employees WHERE dept = '{dept}' ORDER BY salary DESC LIMIT 1")


class TinySQLAgent:
    def __init__(self, config: dict, db: sqlite3.Connection | None = None, model: RuleModel | None = None):
        self.cfg = config
        self.db = db or make_db()
        self.model = model or RuleModel()

    @pl.retriever
    def search(self, question: str, k: int) -> list[tuple[str, str]]:
        words = set(question.lower().split())
        ranked = sorted(EXAMPLES, key=lambda e: -len(words & set(e[0].lower().split())))
        return ranked[:k]

    @pl.llm
    def generate(self, prompt: str) -> str:
        pl.set_attrs(model="rule-model")
        return self.model.generate(prompt).text

    @pl.tool
    def execute(self, sql: str) -> list[tuple]:
        return self.db.execute(sql).fetchall()

    @pl.agent
    def ask(self, question: str) -> list[tuple] | None:
        shots = self.search(question, self.cfg["few_shot_k"]) if self.cfg["few_shot_k"] else []
        prompt = self.cfg["instructions"] + "\n" + SCHEMA
        if shots:
            prompt += "\nExamples:\n" + "\n".join(f"Q: {q}\nSQL: {s}" for q, s in shots)
        prompt += f"\nQuestion: {question}"
        for _ in range(self.cfg["max_attempts"]):
            sql = self.generate(prompt)
            try:
                return self.execute(sql)
            except sqlite3.Error as exc:
                prompt += f"\nSQL: {sql}\nError: {exc}\nQuestion: {question}"
        return None
