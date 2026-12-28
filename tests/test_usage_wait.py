"""Waiting out a usage limit that says when it resets, then rerunning only what it left unscored."""

import io
import json
import threading
import urllib.error
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

import fiden as fd
from fiden.errors import Unavailable
from fiden.evals.scoring import exact_match
from fiden.limits import UsageWait, duration_text, parse_duration, reset_time, retry_after
from fiden.tracing.store import TraceStore

NY = ZoneInfo("America/New_York")


def _at(*args, tz=NY) -> float:
    return datetime(*args, tzinfo=tz).timestamp()


# -- reading the reset time -------------------------------------------------------------------------


def test_claude_code_reset_time_in_its_own_time_zone():
    now = _at(2026, 12, 27, 6, 36)
    msg = "Claude plan usage limit reached: 5-hour limit reached ∙ resets 8:50am (America/New_York)"
    assert reset_time(msg, now) == _at(2026, 12, 27, 8, 50)
    # read on a machine in another zone, or with the zone named differently, it is the same instant
    assert reset_time("You've hit your limit · resets 1:50pm (Europe/London)", now) == _at(
        2026, 12, 27, 13, 50, tz=ZoneInfo("Europe/London")
    )
    assert reset_time("limit reached, resets at 20:50 UTC", now) == _at(2026, 12, 27, 20, 50, tz=UTC)


@pytest.mark.parametrize(
    "text",
    [
        "resets 8:50am (America/New_York)",
        "resets 8:50 AM (America/New_York)",
        "resets 8:50 a.m. (America/New_York)",
        "Resets at 8:50am America/New_York",
        "usage limit reached. resets 08:50 (America/New_York)",
    ],
)
def test_clock_time_variants(text):
    assert reset_time(text, _at(2026, 12, 27, 6, 0)) == _at(2026, 12, 27, 8, 50)


def test_a_clock_time_already_past_is_tomorrows_but_a_just_passed_one_is_today():
    msg = "usage limit reached, resets 8:50am (America/New_York)"
    assert reset_time(msg, _at(2026, 12, 27, 9, 30)) == _at(2026, 12, 28, 8, 50)
    assert reset_time(msg, _at(2026, 12, 27, 8, 55)) == _at(2026, 12, 27, 8, 50)  # resume right away
    # 11pm in New York is the next day in UTC: the rollover is in the limit's own zone
    assert reset_time("resets 11pm (America/New_York)", _at(2026, 12, 27, 22, 0)) == _at(2026, 12, 27, 23, 0)


def test_a_date_and_other_forms():
    now = _at(2026, 12, 27, 6, 0)
    weekly = "weekly limit reached · resets Jan 3, 9am (America/Los_Angeles)"
    assert reset_time(weekly, now) == _at(2027, 1, 3, 9, 0, tz=ZoneInfo("America/Los_Angeles"))
    assert reset_time("Claude AI usage limit reached|1767000000", now) == 1767000000.0
    assert reset_time("rate limited; try again in 2h 14m", now) == now + 2 * 3600 + 14 * 60
    assert reset_time("quota exceeded, retry after 30 seconds", now) == now + 30
    assert reset_time("HTTP 429 Retry-After: 120", now) == now + 120
    assert reset_time("limit resets at 2026-12-27T13:50:00Z", now) == _at(2026, 12, 27, 13, 50, tz=UTC)


def test_no_reset_time_when_none_is_given():
    for text in ["quota", "budget exhausted", "resets 5", "HTTP 500", "", "resets 13pm", "resets 9:75"]:
        assert reset_time(text, 0.0) is None, text


def test_an_unknown_zone_is_read_as_local_time():
    now = datetime(2026, 12, 27, 6, 0).timestamp()  # local
    assert reset_time("resets 8:50am (Mars/Olympus_Mons)", now) == datetime(2026, 12, 27, 8, 50).timestamp()


def test_unavailable_carries_the_reset_but_budgets_never_do():
    assert Unavailable("Claude plan usage limit reached: resets 8:50am").resets_at is not None
    assert Unavailable("quota", resets_at=5.0).resets_at == 5.0
    assert Unavailable("budget: 10 model calls used (budget.llm_calls) resets 8am").resets_at is None
    assert Unavailable("budget: x", resets_at=5.0).resets_at is None
    assert Unavailable("provider down").resets_at is None


def test_retry_after_header_and_durations():
    assert retry_after("120", now=1000.0) == 1120.0
    assert retry_after("Sun, 27 Dec 2026 13:50:00 GMT") == _at(2026, 12, 27, 13, 50, tz=UTC)
    assert retry_after(None) is None and retry_after("soon") is None
    assert parse_duration("6h") == 21600 and parse_duration("1h30m") == 5400 and parse_duration("90m") == 5400
    assert parse_duration("45s") == 45 and parse_duration("2") == 7200
    with pytest.raises(ValueError):
        parse_duration("forever")
    assert duration_text(2 * 3600 + 14 * 60) == "2h14m" and duration_text(840) == "14m"


def test_http_429_with_retry_after_is_unavailable_with_its_reset(monkeypatch):
    import sys

    llm = sys.modules["fiden.llm"]

    from email.message import Message

    headers = Message()
    headers["Retry-After"] = "90"

    def refuse(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", headers, io.BytesIO(b"slow"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(Unavailable) as info:
        llm._post("https://api.example/v1", {}, {}, timeout=1, retries=1)
    assert info.value.resets_at is not None and "429" in str(info.value)


# -- waiting in an evaluation -----------------------------------------------------------------------


class Clock:
    """A fake clock: sleeping moves it forward."""

    def __init__(self, t: float = 1_000_000.0):
        self.t, self.slept = t, []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


class Plan:
    """A model with a usage limit: `quota` calls, then Unavailable until the clock passes the reset."""

    def __init__(self, clock: Clock, quota: int, reset_in: float = 3600, swallow: bool = False):
        self.clock, self.quota, self.reset_in, self.swallow = clock, quota, reset_in, swallow
        self.resets = None
        self.calls = 0
        self.lock = threading.Lock()

    def call(self) -> bool:
        with self.lock:
            if self.resets is not None and self.clock() >= self.resets:
                self.resets, self.quota = None, 10**9
            if self.calls >= self.quota:
                if self.resets is None:
                    self.resets = self.clock() + self.reset_in
                exc = Unavailable("Claude plan usage limit reached", resets_at=self.resets)
            else:
                self.calls += 1
                return True
        if self.swallow:
            return False
        raise RuntimeError("agent step failed") from exc


def _cases(n=12):
    return [fd.Case(f"c{i}", {"i": i}, expected=i % 3 != 0) for i in range(n)]


def _build(plan):
    def build(cfg):
        def agent(i):
            ok = plan.call() if plan else True
            return (i % 3 != 0) if ok else None  # a swallowed error: the agent answers anyway

        return agent

    return build


def _wait(clock, out, **kw):
    return UsageWait(sleep=clock.sleep, clock=clock, stream=out, **kw)


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("swallow", [False, True])
def test_a_limit_mid_run_waits_then_reruns_only_the_unscored_runs(tmp_path, workers, swallow):
    clock, out = Clock(), io.StringIO()
    plan = Plan(clock, quota=5, swallow=swallow)
    store = TraceStore(tmp_path / "t.jsonl")
    seen = []
    result = fd.evaluate(_build(plan), {}, _cases(), exact_match, trials=2, workers=workers, store=store,
                         on_trace=seen.append, wait=_wait(clock, out))  # fmt: skip
    clean = fd.evaluate(_build(None), {}, _cases(), exact_match, trials=2)

    assert result.unscored == 0 and result.scores() == clean.scores()
    assert sorted((t.case_id, t.meta["trial"]) for t in result.traces) == sorted(
        (t.case_id, t.meta["trial"]) for t in clean.traces
    )  # same cases, same trials, nothing doubled
    assert len(clock.slept) == 1 and clock.slept[0] == pytest.approx(3600 + 120)
    # every run seen once by the store and the callback, in its final form
    assert len(seen) == 24 and all(not t.outcome.get("unavailable") for t in seen)
    assert len(store.load()) == 24
    lines = out.getvalue().splitlines()
    assert len(lines) == 2 and "usage limit: waiting until " in lines[0] and "(1h02m)" in lines[0]
    assert "then resuming 19 unscored runs" in lines[0] or workers > 1  # 5 ran before the limit
    assert lines[1].startswith("[fiden] usage limit reset: resuming ")
    if workers == 1:
        assert plan.calls == 5 + 19  # runs after the limit were held back, not started


def test_without_waiting_the_runs_stay_unscored_as_before():
    clock = Clock()
    result = fd.evaluate(_build(Plan(clock, quota=5)), {}, _cases(), exact_match)
    assert result.unavailable == 7 and len(result.traces) == 12
    assert all(t.outcome.get("resets_at") for t in result.traces if t.outcome.get("unavailable"))


def test_a_reset_past_max_wait_does_not_wait():
    clock, out = Clock(), io.StringIO()
    seen = []
    result = fd.evaluate(_build(Plan(clock, quota=5, reset_in=8 * 3600)), {}, _cases(), exact_match,
                         on_trace=seen.append, wait=_wait(clock, out))  # fmt: skip
    assert result.unavailable == 7 and clock.slept == [] and len(seen) == 12
    assert "past --max-wait 6h00m: 7 runs left unscored" in out.getvalue()


def test_budgets_and_unknown_resets_never_wait():
    clock, out = Clock(), io.StringIO()
    calls = {"n": 0}

    def build(cfg):
        def agent(i):
            calls["n"] += 1
            if calls["n"] > 3:
                raise Unavailable(
                    "budget: 3 model calls used (budget.llm_calls)" if i % 2 else "provider down"
                )
            return i % 3 != 0

        return agent

    result = fd.evaluate(build, {}, _cases(), exact_match, wait=_wait(clock, out))
    assert result.unavailable == 9 and clock.slept == [] and out.getvalue() == ""


def test_a_limit_that_never_lifts_stops_waiting():
    clock, out = Clock(), io.StringIO()

    def build(cfg):
        def agent(i):
            raise Unavailable("usage limit", resets_at=clock() + 60)

        return agent

    result = fd.evaluate(build, {}, _cases(4), exact_match, wait=_wait(clock, out))
    assert result.unavailable == 4 and len(clock.slept) == 2  # two waits that scored nothing
    assert "still reached after 2 waits in a row; 4 runs left unscored" in out.getvalue()


def test_a_judge_at_its_limit_is_waited_for_too():
    clock, out = Clock(), io.StringIO()
    plan = Plan(clock, quota=3)

    def judge(case, output, trace):
        plan.call()
        return output == case.expected

    result = fd.evaluate(_build(None), {}, _cases(6), judge, wait=_wait(clock, out))
    assert result.unscored == 0 and len(clock.slept) == 1 and result.pass_rate == 1.0


def test_optimizer_caches_the_completed_result(tmp_path):
    from fiden.optimize.engine import Optimizer

    clock, out = Clock(), io.StringIO()
    plan = Plan(clock, quota=4)
    p = fd.Project("w", _build(plan), {}, _cases(), exact_match, code_version="t", workdir=str(tmp_path))
    opt = Optimizer(p, [], verbose=False, usage_wait=_wait(clock, out))
    first = opt.run_suite(p.primary, {}, p.cases)
    assert first.unscored == 0 and len(first.traces) == 12 and len(clock.slept) == 1
    again = Optimizer(p, [], verbose=False).run_suite(p.primary, {}, p.cases)
    assert again.unscored == 0 and len(again.traces) == 12


PROJECT_PY = """
import time
import fiden as fd
from fiden.errors import Unavailable

STATE = {"calls": 0, "resets": None}

def build(cfg):
    def agent(i):
        STATE["calls"] += 1
        if STATE["calls"] > 3 and (STATE["resets"] is None or time.time() < STATE["resets"]):
            STATE["resets"] = STATE["resets"] or time.time() + 1800
            raise Unavailable("Claude plan usage limit reached", resets_at=STATE["resets"])
        return i
    return agent

def exact(case, out, trace):
    return out == case.expected

project = fd.Project("p", build, {}, [fd.Case(f"c{i}", {"i": i}, expected=i) for i in range(8)], exact)
"""


def test_cli_eval_waits_and_no_wait_opts_out(tmp_path, monkeypatch, capsys):
    import time

    from fiden import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "wait_proj.py").write_text(PROJECT_PY)
    offset = {"s": 0.0}
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + offset["s"])
    monkeypatch.setattr(time, "sleep", lambda s: offset.__setitem__("s", offset["s"] + s))

    assert (
        cli.main(
            [
                "eval",
                "wait_proj.py:project",
                "--split",
                "all",
                "--spend-test-look",
                "--no-cache",
                "--quiet",
                "--no-wait",
            ]
        )
        == 0
    )
    out = capsys.readouterr()
    assert "3/3 passed" in out.out and "5 not run" in out.out and "waiting" not in out.err
    assert "scorer error" not in out.out and "crash" not in out.out  # not run is neither

    import wait_proj

    wait_proj.STATE.update(calls=0, resets=None)
    assert (
        cli.main(
            [
                "eval",
                "wait_proj.py:project",
                "--split",
                "all",
                "--spend-test-look",
                "--no-cache",
                "--quiet",
                "--traces",
                "t.jsonl",
            ]
        )
        == 0
    )
    out = capsys.readouterr()
    assert "8/8 passed" in out.out and "not run" not in out.out
    assert "usage limit: waiting until" in out.err and "(32m), then resuming 5 unscored runs" in out.err
    assert len((tmp_path / "t.jsonl").read_text().splitlines()) == 8
    assert json.loads((tmp_path / "t.jsonl").read_text().splitlines()[-1])["outcome"]["passed"] is True

    wait_proj.STATE.update(calls=0, resets=None)
    assert (
        cli.main(
            [
                "eval",
                "wait_proj.py:project",
                "--split",
                "all",
                "--spend-test-look",
                "--no-cache",
                "--quiet",
                "--max-wait",
                "10m",
            ]
        )
        == 0
    )
    out = capsys.readouterr()
    assert "5 not run" in out.out and "past --max-wait 10m" in out.err
    with pytest.raises(SystemExit, match="--max-wait"):
        cli.main(["eval", "wait_proj.py:project", "--max-wait", "soon"])


def test_progress_leaves_the_wait_out_of_its_estimate():
    from fiden.evals.runner import Progress
    from fiden.tracing.span import Trace

    out, wait = io.StringIO(), UsageWait()
    prog = Progress("train", 4, every=0.0, stream=out, wait=wait)
    wait.waited.append(1800.0)  # half an hour waiting for a reset, during this evaluation
    prog.tick(Trace("a", "run", outcome={"passed": True}))
    assert "~0 s left" in out.getvalue()  # not "~90 min left"
    prog.done()
    assert out.getvalue().splitlines()[-1].endswith("(30 min of it waiting for a usage limit)")
