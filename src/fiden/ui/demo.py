"""`fiden ui --demo`: a support agent that runs every few seconds, through fiden's own SDK and live
tracing, so the page has something happening in it. It calls no model and no network: its "model"
streams canned text, its tools read a dict, and now and then a tool times out."""

from __future__ import annotations

import random
import threading
import time

import fiden as fd
from fiden.tracing import live
from fiden.tracing.recorder import set_output

ACCOUNTS = {
    "acct_34805": {"plan": "Pro", "renews": "2027-01-15", "seats": 12},
    "acct_10442": {"plan": "Team", "renews": "2027-03-02", "seats": 40},
    "acct_77120": {"plan": "Starter", "renews": "2026-12-28", "seats": 3},
}
DOCS = {
    "sso": "SSO with Okta, Azure AD and Google Workspace is available on the Team and Enterprise plans.",
    "refund": "Refunds are available within 30 days of purchase; after that, credit is prorated.",
    "export": "Workspace owners can export all data as CSV or JSON from Settings > Data.",
}
QUESTIONS = [
    ("Which plan is account acct_34805 on, and when does it renew?", "account", "acct_34805"),
    ("Do you support SSO with Okta?", "docs", "sso"),
    ("Can I get a refund after 30 days?", "docs", "refund"),
    ("How many seats does acct_10442 have?", "account", "acct_10442"),
    ("How do I export my workspace data?", "docs", "export"),
    ("Is acct_77120 due to renew soon? Reply to jane.doe@example.com", "account", "acct_77120"),
]
SYSTEM = "You are a support agent for a SaaS product. Use tools for account facts; cite the docs."
PRICE = {"in": 0.25e-6, "out": 2.0e-6}  # USD per token, a small model's


def _stream(text: str, pace: float) -> str:
    """The canned reply, a few characters at a time, as a streaming model call would arrive."""
    words = text.split(" ")
    for i, w in enumerate(words):
        fd.stream_text(w + (" " if i < len(words) - 1 else ""))
        time.sleep(pace * random.uniform(0.5, 1.5))
    return text


def _usage(messages: list, reply: str) -> None:
    tin = sum(len(str(m.get("content", ""))) for m in messages) // 4 + 60
    tout = max(1, len(reply) // 4)
    fd.set_attrs(model="demo-mini-1", usage={"input_tokens": tin, "output_tokens": tout},
                 cost_usd=round(tin * PRICE["in"] + tout * PRICE["out"], 8), finish_reason="stop")  # fmt: skip


class SupportAgent:
    def __init__(self, pace: float = 0.05, fail_rate: float = 0.2):
        self.pace, self.fail_rate = pace, fail_rate

    @fd.llm
    def plan(self, messages: list) -> dict:
        q = messages[-1]["content"]
        kind = "get_account" if "acct_" in q else "search_docs"
        text = _stream("I'll look this up before answering.", self.pace)
        _usage(messages, text)
        return {"role": "assistant", "content": text,
                "tool_calls": [{"name": kind, "arguments": {"query": q}}]}  # fmt: skip

    @fd.tool
    def get_account(self, account_id: str) -> dict:
        time.sleep(self.pace * 4)
        if account_id not in ACCOUNTS:
            raise KeyError(f"no account {account_id}")
        return {"id": account_id, **ACCOUNTS[account_id]}

    @fd.tool
    def search_docs(self, query: str) -> list:
        time.sleep(self.pace * 6)
        if random.random() < self.fail_rate:
            raise TimeoutError("search_docs timed out after 30s")
        key = next((k for k in DOCS if k in query.lower()), "export")
        return [{"doc": f"help/{key}.md", "text": DOCS[key], "score": round(random.uniform(0.7, 0.95), 3)}]

    @fd.retriever
    def examples(self, question: str) -> list:
        time.sleep(self.pace * 2)
        return [{"q": "When does my plan renew?", "a": "Your plan renews on the date in the account record."}]

    @fd.agent
    def writer(self, question: str, facts: object) -> str:
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question},
                    {"role": "tool", "content": str(facts)}]  # fmt: skip
        return self.answer(messages)

    @fd.llm
    def answer(self, messages: list) -> str:
        facts = messages[-1]["content"]
        text = _stream(f"Here is what I found: {facts[:160]}", self.pace)
        _usage(messages, text)
        return text

    @fd.agent
    def ask(self, question: str, kind: str, key: str) -> str:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        self.plan(messages)
        self.examples(question)
        facts = self.get_account(key) if kind == "account" else self.search_docs(key)
        return self.writer(question, facts)


def play(url: str, stop: threading.Event, every: float = 6.0, pace: float = 0.05) -> None:
    """Run the demo agent every `every` seconds until `stop`, sending live events to `url`."""
    live.enable(url)
    agent = SupportAgent(pace)
    rng = random.Random()
    while not stop.is_set():
        q, kind, key = rng.choice(QUESTIONS)
        try:
            with fd.trace(
                "support-agent", {"question": q}, meta={"source": "demo", "environment": "local"}
            ) as t:
                out = agent.ask(q, kind, key)
                set_output(t, out)
                t.outcome = {"passed": True, "score": 1.0, "detail": "answered from a tool result"}
        except Exception:  # noqa: BLE001, S110 - the demo's tool timed out: the run is recorded as crashed
            pass
        stop.wait(every)
