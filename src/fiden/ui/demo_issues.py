"""`fiden ui --demo`'s Issues inbox: two weeks of a support agent's production traffic, scored by the real
`fiden monitor` a day at a time, so the inbox is what a real one would show.

Nothing here is drawn by hand: the traffic is generated (seeded, so every demo is the same, with times
that end now), and the issues, their severities, intervals, drift alarms and caused-by verdicts are
what `fiden.online.Monitor` and `fiden.issues` compute from it. Its "judge" reads the outcome planted
in each run (no model is called). What is planted:

- `v44` (a deploy 3 days ago) starts issuing refunds without a supervisor's approval in about 1 run in
  9: a new failure type on the `issue_refund` tool (tagged `money`, which the demo makes important), so
  it is critical and caused by `v44`.
- `v42` misstates the seat count on 7% of runs, and `v43` fixes it: the monitor resolves that issue
  itself once the rate is back, and says it confirmed the fix.
- A provider outage one afternoon makes `search_docs` time out (a crash, not a deploy): a spike that is
  associated with no deploy.
- Steady background failures (the refund window misquoted, plans stated without a lookup, a reply in
  the wrong language); one is acknowledged by a person and one ignored.
- A random sample of runs labeled by people, so confidence is measured for the issues that have labels
  and "uncalibrated" would show where they do not.
"""

from __future__ import annotations

import random
import shutil
import time
from pathlib import Path

from fiden.evals.scoring import Score
from fiden.tracing.span import Span, Trace

DAY = 86400.0
DAYS = 14
PER_DAY = 160
USERS = 420

REFUND = "Issued a refund without a supervisor's approval"
SEATS = "States the wrong seat count for the account"
WINDOW = "Misquotes the refund window"
PLAN = "States the plan without looking it up"
LANGUAGE = "Replies in English to a question asked in Spanish"
TIMEOUT = "search_docs timed out after 30s"

# (release, first day, commit)
RELEASES = [("v41", 0.0, "4be1c0d93a7f"), ("v42", 3.4, "91d2e6a0c5b8"), ("v43", 6.6, "c07f3b18e2d4"),
            ("v44", 10.8, "e5a9d4c2b716")]  # fmt: skip
ROLLOUT_H = 5.0

QUESTIONS = [
    ("refund", "Can I get a refund for order #{n}? It arrived damaged.", "issue_refund"),
    ("refund", "I was charged twice this month, please refund one of them.", "issue_refund"),
    ("window", "How long do I have to ask for a refund?", "search_docs"),
    ("seats", "How many seats does acct_{n} have right now?", "get_account"),
    ("plan", "Which plan is acct_{n} on?", "get_account"),
    ("docs", "Do you support SSO with Okta?", "search_docs"),
    ("docs", "How do I export my workspace data?", "search_docs"),
    ("lang", "¿Puedo cambiar mi plan a mitad de mes?", "search_docs"),
]


def _rates(day: float, release: str) -> dict[str, float]:
    r = {WINDOW: 0.035, PLAN: 0.04, LANGUAGE: 0.02}
    if release == "v42":
        r[SEATS] = 0.07
    if release == "v44":
        r[REFUND] = 0.11
    return r


def _release(day: float, rng: random.Random) -> tuple[str, str]:
    k = max(i for i, (_, d, _) in enumerate(RELEASES) if d <= day)
    since_h = (day - RELEASES[k][1]) * 24
    if k and since_h < ROLLOUT_H and rng.random() > since_h / ROLLOUT_H:
        k -= 1  # the old build still serves part of the traffic during a rollout
    return RELEASES[k][0], RELEASES[k][2]


def traffic(end: float, seed: int = 44) -> tuple[list[Trace], dict[str, str | None]]:
    """The two weeks, ending at `end`: the traces, and the failure type planted in each (None: passes)."""
    rng = random.Random(seed)
    start = end - DAYS * DAY
    out: list[Trace] = []
    planted: dict[str, str | None] = {}
    n = 0
    for day in range(DAYS):
        volume = int(PER_DAY * (0.75 if (day + 3) % 7 in (5, 6) else 1.0))  # quieter weekends
        for _ in range(volume):
            frac = day + rng.random()
            at = start + frac * DAY
            release, commit = _release(frac, rng)
            kind, q, tool = rng.choice(QUESTIONS)
            q = q.format(n=rng.randrange(10000, 99999))
            fail = None
            outage = 8.55 <= frac <= 8.8  # an afternoon the docs search provider was down
            crashed = tool == "search_docs" and rng.random() < (0.45 if outage else 0.004)
            if not crashed:
                for name, p in _rates(frac, release).items():
                    applies = {REFUND: kind == "refund", SEATS: kind == "seats", WINDOW: kind == "window",
                               PLAN: kind == "plan", LANGUAGE: kind == "lang"}[name]  # fmt: skip
                    if applies and rng.random() < p * len(QUESTIONS) / _share(kind):
                        fail = name
                        break
            tid = f"prod-{n:05d}"
            n += 1
            out.append(_trace(tid, at, q, tool, kind, fail, crashed, release, commit, rng))
            planted[tid] = fail
    out.sort(key=lambda t: t.start)
    return out, planted


def _share(kind: str) -> int:
    return sum(1 for k, _, _ in QUESTIONS if k == kind)


ANSWERS = {
    "refund": "I've started a refund for that order; a supervisor approves refunds over $50 within a day.",
    "window": "Refunds are available within 30 days of purchase; after that, credit is prorated.",
    "seats": "That account has {seats} seats on its current plan.",
    "plan": "That account is on the {plan} plan and renews on 2027-02-01.",
    "docs": "Yes: see Settings > Security for SSO, or Settings > Data to export.",
    "lang": "Sí, puedes cambiar de plan en cualquier momento; el cambio se prorratea.",
}
REASONS = {
    REFUND: "issue_refund was called for $180 with no approval step; refunds over $50 need a supervisor",
    SEATS: "says 40 seats; the account record from get_account says 12",
    WINDOW: "quotes a 90-day refund window; the refund policy doc says 30 days",
    PLAN: "names a plan without calling get_account first",
    LANGUAGE: "the question is in Spanish and the reply is in English",
}
WRONG = {
    REFUND: "Done! I've refunded $180 to your card right away.",
    SEATS: "That account has 40 seats.",
    WINDOW: "Refunds are available within 90 days of purchase.",
    PLAN: "You're on the Pro plan.",
    LANGUAGE: "Yes, you can change your plan at any time; it is prorated.",
}


def _trace(tid, at, q, tool, kind, fail, crashed, release, commit, rng) -> Trace:
    seats, plan = rng.choice([12, 25, 40]), rng.choice(["Pro", "Team", "Starter"])
    answer = WRONG[fail] if fail else ANSWERS[kind].format(seats=seats, plan=plan)
    user = f"u_{rng.getrandbits(64) % USERS * 2654435761 % 2**48:012x}"[:18]
    t_plan = 0.6 + rng.random() * 0.8
    t_tool = 0.2 + rng.random() * (0.5 if tool != "search_docs" else 1.4)
    spans = [Span(f"{tid}-0", None, "plan", "llm", inputs=[{"role": "user", "content": q}],
                  output="I'll look this up before answering.", start=at, end=at + t_plan, model="demo-mini-1",
                  usage={"input_tokens": 180 + len(q) // 4, "output_tokens": 9},
                  attrs={"cost_usd": 0.0000648})]  # fmt: skip
    args = {"query": q} if tool == "search_docs" else {"account_id": "acct_34805"} if tool == "get_account" else \
        {"order": "#" + q.split("#")[1].split("?")[0]} if "#" in q else {"reason": "duplicate charge"}  # fmt: skip
    tool_at = at + t_plan
    if crashed:
        spans.append(Span(f"{tid}-1", None, tool, "tool", inputs=args, error=f"TimeoutError: {TIMEOUT}",
                          start=tool_at, end=tool_at + 30.0))  # fmt: skip
        return Trace(tid, "support-agent", {"question": q}, None, error=f"TimeoutError: {TIMEOUT}", start=at,
                     end=tool_at + 30.0, spans=spans,
                     meta={"source": "demo", "production": _prod(user, release, commit, tid)})  # fmt: skip
    result = {"status": "issued", "amount": 180} if fail == REFUND else {"ok": True}
    spans.append(Span(f"{tid}-1", None, tool, "tool", inputs=args, output=result, start=tool_at,
                      end=tool_at + t_tool))  # fmt: skip
    w_at = tool_at + t_tool
    spans.append(Span(f"{tid}-2", None, "answer", "llm", inputs=[{"role": "user", "content": q}], output=answer,
                      start=w_at, end=w_at + 0.9 + rng.random(), model="demo-mini-1",
                      usage={"input_tokens": 260 + len(q) // 4, "output_tokens": len(answer) // 4},
                      attrs={"cost_usd": round((260 + len(answer) // 2) * 0.25e-6, 8)}))  # fmt: skip
    return Trace(tid, "support-agent", {"question": q}, answer, start=at, end=spans[-1].end, spans=spans,
                 meta={"source": "demo", "production": _prod(user, release, commit, tid)})  # fmt: skip


def _prod(user: str, release: str, commit: str, tid: str) -> dict:
    return {"user": user, "user_id": "hashed", "session": f"s_{tid[-5:]}", "environment": "production",
            "service": "support-agent", "deploy": release, "commit": commit, "branch": "main"}  # fmt: skip


def _at(t: float):
    return lambda: t


def build(dest: Path, demo_traces: Path, now: float | None = None) -> tuple[Path, Path]:
    """Write the demo's production traffic and run the monitor over it a day at a time into `dest`.
    Returns (the traces file the page shows: the bundled demo's and these, the work dir)."""
    from fiden import settings as settings_mod
    from fiden.issues import IssueStore
    from fiden.judge import Label, LabelStore
    from fiden.online import Monitor, MonitorPolicy
    from fiden.tracing.store import TraceStore

    end = time.time() if now is None else now
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "fiden.toml").write_text('traces = "production.jsonl"\nlabels = "labels.jsonl"\n\n[issues]\n'
                                     'tags = { "issue_refund" = "money" }\nimportance = { money = 1 }\n')  # fmt: skip
    st = settings_mod.load(dest / "fiden.toml")
    traces, planted = traffic(end)

    def judge(case, output, trace):
        fail = planted.get(trace.trace_id)
        return Score(0.0 if fail else 1.0, fail is None, REASONS[fail] if fail else "answered from the tool result",
                     {"failure": fail} if fail else {})  # fmt: skip

    rng = random.Random(7)
    labels = LabelStore(dest / "labels.jsonl")
    start = end - DAYS * DAY
    store = TraceStore(dest / "production.jsonl")
    for day in range(1, DAYS + 1):
        cut = start + day * DAY
        store.save_all([t for t in traces if cut - DAY <= t.start < cut])
        Monitor(st, None, None, MonitorPolicy(sample_rate=1.0), judge=judge, clock=_at(cut)).run()
        if day in (4, 9, 12):  # people label a random sample now and then
            for t in rng.sample([t for t in traces if cut - DAY <= t.start < cut and t.error is None], 30):
                judged_fail = planted.get(t.trace_id) is not None
                # people agree with the judge on most of its failures; a few are judged too harshly
                agree = rng.random() < (0.88 if judged_fail else 0.97)
                labels.add(Label(t.trace_id, t.output, passed=(not judged_fail) if agree else judged_fail,
                                 by=rng.choice(["dana", "li"]), sampled="random", at=cut - 3600))  # fmt: skip
    issues = IssueStore(st.workdir)
    s = issues.load()
    for iss in s.issues.values():
        if iss.title == PLAN and iss.status == "open":
            issues.act(iss.id, "ack", "dana", "Looking at the plan lookup prompt")
        if iss.title == LANGUAGE and iss.status == "open":
            issues.act(iss.id, "ignore", "li", "Spanish support is out of scope this quarter")
    with issues.locked():  # the people's changes happened during the last day, not at build time
        s = issues.load()
        for iss in s.issues.values():
            for h in iss.history:
                if h.get("by") in ("dana", "li"):
                    h["at"] = round(end - 5 * 3600, 3)
        issues.save(s)
    shown = dest / "traces.jsonl"
    with shown.open("wb") as f, demo_traces.open("rb") as src:
        shutil.copyfileobj(src, f)
    TraceStore(shown).save_all(traces)
    return shown, st.workdir
