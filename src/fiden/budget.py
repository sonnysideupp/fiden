"""Spending limits: model calls and dollars for fiden's own LLM work, agent runs for the optimizer.

    [budget]                                   # in fiden.toml; command-line flags override
    llm_calls = 2000                           # model calls per command
    llm_usd = 20.0                             # dollars per command
    price = { input = 3.0, output = 15.0 }     # USD per million tokens, for providers that report
                                               # tokens but not cost (the Claude CLI reports cost)
    agent_runs = 5000                          # runs of your agent per optimize, gate runs reserved

A limit that is reached raises `Unavailable`: work in flight finishes, nothing more is started,
cases that did not run are left unscored (never counted as failures), and what was spent is printed.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from fiden.errors import Unavailable
from fiden.llm import ChatModel


@dataclass
class Budget:
    llm_calls: int | None = None
    llm_usd: float | None = None
    price_input: float | None = None  # USD per million input tokens
    price_output: float | None = None
    agent_runs: int | None = None
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0  # what the calls billed per token cost (never a plan's)
    estimated: bool = False  # some tokens were estimated from text length (the adapter reported none)
    # calls made on a subscription plan (Claude Code on the signed-in claude.ai plan): not billed per
    # token, so not dollars spent and not against llm_usd; they count toward the plan's usage limits
    plan_calls: int = 0
    plan_list_usd: float = 0.0  # the list-price equivalent the CLI reports for them, for reference only
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check(self) -> None:
        if self.llm_calls is not None and self.calls >= self.llm_calls:
            raise Unavailable(f"budget: {self.llm_calls} model calls used (budget.llm_calls)")
        if self.llm_usd is not None and self.usd >= self.llm_usd:
            raise Unavailable(f"budget: ${self.usd:.2f} of ${self.llm_usd:.2f} spent (budget.llm_usd)")

    def add(
        self, input_tokens: int, output_tokens: int, cost_usd: float, estimated: bool, plan: bool = False
    ) -> None:
        """Count one call. `plan`: it ran on a subscription plan, whose `cost_usd` is a list-price
        equivalent, not a charge."""
        with self._lock:
            self.calls += 1
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.estimated |= estimated
            if plan:
                self.plan_calls += 1
                self.plan_list_usd += cost_usd or 0.0
                return
            if cost_usd:
                self.usd += cost_usd
            elif self.price_input is not None or self.price_output is not None:
                self.usd += (
                    input_tokens * (self.price_input or 0) + output_tokens * (self.price_output or 0)
                ) / 1e6

    def summary(self) -> str:
        tokens = f"{self.input_tokens + self.output_tokens:,} tokens" + (
            " (partly estimated)" if self.estimated else ""
        )
        billed = self.calls - self.plan_calls
        priced = billed and (self.usd or self.price_input is not None or self.price_output is not None)
        cost = f", ${self.usd:.2f}" if priced else ""
        if not self.plan_calls:
            return f"spent: {self.calls} model calls, {tokens}{cost}"
        on_plan = "on the Claude plan" if not billed else f"{self.plan_calls} of them on the Claude plan"
        return (f"spent: {self.calls} model calls ({on_plan}: not billed per token, they count toward the plan's "
                f"usage limits), {tokens}{cost + ' billed' if cost else ''}")  # fmt: skip


class BudgetChat:
    """Counts what a model adapter spends against a shared Budget and refuses calls past it."""

    def __init__(self, inner: ChatModel, budget: Budget):
        self.inner, self.budget = inner, budget

    def complete(
        self, messages: list[dict], *, stop: list[str] | None = None, max_tokens: int | None = None
    ) -> str:
        from fiden.llm import complete

        self.budget.check()
        last_usage = getattr(self.inner, "last_usage", None)
        if callable(last_usage):
            last_usage()  # clear anything left over on this thread
        reply = complete(self.inner, messages, stop=stop, max_tokens=max_tokens)
        d_in, d_out, d_usd = (last_usage() if callable(last_usage) else None) or (0, 0, 0.0)
        estimated = not (d_in or d_out)
        if estimated:  # ~4 characters a token: good enough for a budget, marked as estimated
            d_in = sum(len(str(m.get("content", ""))) for m in messages) // 4
            d_out = len(reply) // 4
        self.budget.add(
            d_in, d_out, d_usd, estimated, plan=getattr(self.inner, "billed_per_token", True) is False
        )
        return reply

    def __getattr__(self, name: str):
        return getattr(self.inner, name)
