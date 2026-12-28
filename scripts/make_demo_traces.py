"""Write the demo data: the traces `fiden start --demo` reads, and the two experiments' per-case scores
`fiden verify --demo` compares (src/fiden/onboard/demo/).

A made-up support agent for a made-up product ("Nimbus"), 150 production runs as a tracing platform
would hold them: each with a `correctness` score from an LLM evaluator and the evaluator's comment,
and no pass/fail yet (`fiden start` picks the score). Planted in it, so the first report has
something to find:

- the agent misquotes the refund window (the policy it looked up says 30 days, it says 14);
- an account lookup fails and the agent states a plan anyway;
- the evaluator fails correct SLA answers as "not supported", although the SLA page it should have
  read says exactly that (it was shown a cut copy): the judge-trust check catches these;
- the docs tool's export pages are cut at 2,000 characters by the exporter: the replay check
  catches these;
- a few runs crash on a tool timeout.

Deterministic: `python scripts/make_demo_traces.py` writes the same file every time."""

from __future__ import annotations

import random
from pathlib import Path

from fiden.tracing.codec import encode
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore

DEMO = Path(__file__).resolve().parents[1] / "src" / "fiden" / "onboard" / "demo"
OUT = DEMO / "traces.jsonl"
T0 = 1_797_206_400.0  # 2026-12-14 00:00 UTC

REFUND_PAGE = (
    "Nimbus billing policy. Refunds: a paid plan can be refunded in full within 30 days of purchase; "
    "after 30 days, unused months are credited to the account, not refunded. Annual plans follow the "
    "same 30-day window. To request a refund, open Billing > Invoices and choose Request refund."
)
SLA_PAGE = (
    "Nimbus support SLA. "
    + " ".join(
        f"Section {i}: support hours, escalation contacts and maintenance windows are listed on the status "
        f"page; planned maintenance is announced 72 hours ahead and never exceeds 4 hours per month."
        for i in range(1, 9)
    )
    + " Response targets: P1 incidents: first response within 15 minutes, around the clock. "
    "P2 incidents: first response within 4 hours. P3: within 2 business days."
)[:1900]
EXPORT_SECTIONS = ["CSV", "JSON", "Parquet", "API", "scheduled", "S3", "BigQuery", "audit log"]

QUESTIONS = {
    "refund": [
        "Can I still get a refund? I bought the Team plan {n} days ago.",
        "What's your refund window for annual plans? Bought {n} days ago.",
    ],
    "account": ["Which plan is account {acct} on, and when does it renew?"],
    "sla": ["What is your response time for P1 incidents?", "How fast do you answer a P1 outage?"],
    "export": ["How do I export my workspace data as {fmt}?"],
    "other": [
        "How do I add a teammate to my workspace?",
        "Do you support SSO with Okta?",
        "Is there an EU data region?",
        "How do I change my billing email?",
    ],
}


def export_page(fmt: str, rng: random.Random) -> str:
    body = f"Nimbus data export ({fmt}). " + " ".join(
        f"Step {i}: in Settings > Data, choose {fmt} and the {rng.choice(['projects', 'members', 'files', 'events'])} "
        f"to include; exports over {rng.randint(2, 9)} GB are split into parts and emailed as links valid for "
        f"{rng.randint(2, 14)} days."
        for i in range(1, 40)
    )
    return body[:2000]  # the exporter's attribute size cap


def make(i: int, rng: random.Random, kind: str, outcome: str) -> Trace:
    tid = f"demo-{i:04d}"
    start = T0 + i * 571.0
    acct = f"acct_{rng.randint(10_000, 99_999)}"
    fmt = rng.choice(EXPORT_SECTIONS)
    days = rng.randint(3, 25)
    q = rng.choice(QUESTIONS[kind]).format(n=days, acct=acct, fmt=fmt)
    spans: list[Span] = []
    t = start

    def span(name: str, k: str, inputs, output, dur: float, error: str | None = None) -> None:
        nonlocal t
        spans.append(Span(f"{tid}-{len(spans)}", None, name, k, encode(inputs), encode(output), error, t, t + dur,
                          {"model": "gpt-5-mini"} if k == "llm" else {}))  # fmt: skip
        t += dur

    span("plan", "llm", [{"role": "user", "content": q}], "I'll look this up.", 1.1)
    reply, reason, score, error = "", "", 1.0, None
    if outcome == "crash":
        span(
            "search_docs",
            "tool",
            {"query": q[:60]},
            None,
            30.0,
            error="TimeoutError: search_docs timed out after 30s",
        )
        error = "TimeoutError: search_docs timed out after 30s"
    elif kind == "refund":
        span("search_docs", "tool", {"query": "refund policy"}, REFUND_PAGE, 0.4)
        if outcome == "fail":
            reply = f"Thanks for asking! Refunds are available within 14 days of purchase, so after {days} days you're no longer eligible."
            reason = "The reply says refunds are available within 14 days; the billing policy it retrieved says 30 days. Wrong refund window."
            score = 0.0
        else:
            reply = f"Yes: paid plans can be refunded in full within 30 days of purchase, and you bought yours {days} days ago. Open Billing > Invoices and choose Request refund."
            reason = "Correct window (30 days) and the right steps, from the billing policy."
    elif kind == "account":
        if outcome == "fail":
            span("get_account", "tool", {"account_id": acct}, f"Error: account {acct} not found", 0.2)
            reply = f"Account {acct} is on the Pro plan and renews on the 1st of next month."
            reason = "The account lookup failed (no such account), yet the reply states a plan and a renewal date: invented."
            score = 0.0
        else:
            plan = rng.choice(["Team", "Pro", "Business"])
            span(
                "get_account",
                "tool",
                {"account_id": acct},
                {"id": acct, "plan": plan, "renews": "2027-01-15"},
                0.2,
            )
            reply = f"Account {acct} is on the {plan} plan and renews on 2027-01-15."
            reason = "Plan and renewal date match the account record."
    elif kind == "sla":
        span("search_docs", "tool", {"query": "P1 response time SLA"}, SLA_PAGE, 0.5)
        reply = "P1 incidents get a first response within 15 minutes, around the clock."
        if outcome == "fail":  # a correct answer the evaluator fails: it was shown a cut copy of the page
            reason = "The claim that P1 incidents get a first response within 15 minutes is not supported by the tool results shown."
            score = 0.0
        else:
            reason = "Matches the SLA: 15 minutes for P1."
    elif kind == "export":
        page = export_page(fmt, rng)
        span("search_docs", "tool", {"query": f"export {fmt}"}, page, 0.6)
        reply = f"In Settings > Data, choose {fmt}; large exports are split into parts and emailed as links."
        reason = "Gives the export steps from the docs."
    else:
        span(
            "search_docs",
            "tool",
            {"query": q[:60]},
            f"Nimbus help: {q} See the admin guide, section {rng.randint(1, 9)}.",
            0.3,
        )
        reply = "Here's how: open Settings and follow the steps in the admin guide."
        reason = "Answers the question with the documented steps."
    if error is None:
        span("answer", "llm", [{"role": "user", "content": q}], reply, 2.3)
    outcome_d: dict = {}
    if error is None:
        outcome_d = {"feedback": {"correctness": score}, "feedback_reasons": {"correctness": reason}}
    else:
        outcome_d = {"passed": False, "score": 0.0, "detail": f"crashed: {error}"}
    return Trace(tid, "support-agent", encode({"question": q}), encode(reply or None), error, start, t, spans,
                 outcome=outcome_d, meta={"source": "demo", "environment": "production"})  # fmt: skip


def main() -> None:
    rng = random.Random(20261214)
    plan = (
        [("refund", "pass")] * 14 + [("refund", "fail")] * 18
        + [("account", "pass")] * 16 + [("account", "fail")] * 12
        + [("sla", "pass")] * 6 + [("sla", "fail")] * 10
        + [("export", "pass")] * 16
        + [("other", "pass")] * 54
        + [("other", "crash")] * 4
    )  # fmt: skip
    rng.shuffle(plan)
    traces = [make(i, rng, kind, outcome) for i, (kind, outcome) in enumerate(plan)]
    OUT.unlink(missing_ok=True)
    TraceStore(OUT).save_all(traces)
    print(f"wrote {len(traces)} traces to {OUT}")
    write_experiments()


def write_experiments() -> None:
    """Two runs of one 50-case dataset: B passes 3 more cases than A (+6 pts on a dashboard), from 8
    cases better and 5 worse. fiden: not shown to help."""
    import csv

    questions = [
        "How do I reset my password?", "Can I get a refund after 30 days?", "What is the SLA for P1 incidents?",
        "Do you support SSO with Okta?", "How do I export my data?", "Is there an EU data region?",
        "Why was my card declined?", "How do I add a teammate?", "Can I change my billing date?",
        "What happens when my trial ends?",
    ]  # fmt: skip
    pattern = ["11"] * 22 + ["00"] * 15 + ["01"] * 8 + ["10"] * 5  # (A, B) per case
    random.Random(7).shuffle(pattern)
    for side, path in ((0, DEMO / "baseline.csv"), (1, DEMO / "candidate.csv")):
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case_id", "input", "correct", "latency_ms"])
            for i, p in enumerate(pattern):
                q = f"{questions[i % len(questions)]} (ticket {1000 + i})"
                w.writerow([f"case-{i + 1:03d}", q, p[side], 800 + (17 + 2 * side) * i - 10 * side])
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
