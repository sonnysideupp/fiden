"""Usage limits with a known reset time: read the time from the error, and wait it out.

A Claude plan's usage limit says when it resets ("Claude plan usage limit reached: ... resets 8:50am
(America/New_York)"), and an HTTP 429 often says how long to wait (Retry-After). `reset_time` reads
either into a point in time; `Unavailable` stores it as `resets_at`.

`UsageWait` is what an evaluation does with it: instead of leaving every remaining case unscored (and
letting a search carry on with half its runs missing), it pauses until the reset plus a small margin,
then reruns only the runs that limit left unscored. The same cases and trials run in the end, so the
result is the one a run that never hit the limit would have given. fiden's own budgets (`budget:`)
never wait: they are limits you set, not a quota that comes back."""

from __future__ import annotations

import math
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Any

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_UNIT = {"h": 3600, "m": 60, "s": 1, "d": 86400}

# Older Claude Code: "Claude AI usage limit reached|1767000000" (the reset as a Unix time).
_EPOCH = re.compile(r"limit reached\s*\|\s*(\d{10})\b", re.I)
_ISO = re.compile(
    r"(?:reset|retry|until|after|available)\D{0,24}?"
    r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(?:Z|UTC|[+-]\d{2}:?\d{2})?)",
    re.I,
)
_SPAN = r"\d+(?:\.\d+)?\s*(?:days?|d|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b"
_IN = re.compile(
    rf"(?:resets?|retry|try again|available)\s+(?:again\s+)?(?:in|after)\s+((?:{_SPAN}[\s,]*(?:and\s+)?)+)",
    re.I,
)
_RETRY_AFTER = re.compile(r"retry[- _]after\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:s|secs?|seconds?)?\b", re.I)
_CLOCK = re.compile(
    r"resets?\s+(?:at\s+|on\s+)?"
    r"(?:(?P<mon>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+(?:at\s+)?)?"
    r"(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ampm>[ap]\.?\s?m\.?)?"
    r"(?:\s*\(?\s*(?P<tz>[A-Za-z]+(?:/[A-Za-z0-9_+\-]+)+|UTC|GMT|Z)\b\s*\)?)?",
    re.I,
)


def _span_seconds(text: str) -> float:
    total = 0.0
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([a-z]+)", text.lower()):
        total += float(num) * _UNIT.get(unit[0], 0)
    return total


def _zone(name: str | None) -> tzinfo | None:
    """The named time zone, UTC, or None for the local one (also when the name is unknown here)."""
    if not name:
        return None
    if name.upper() in ("UTC", "GMT", "Z"):
        return UTC
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception:  # noqa: BLE001 - an unknown zone (or no tz database): fall back to local time
        return None


def reset_time(text: str, now: float | None = None) -> float | None:
    """When a usage limit described by `text` resets, as a Unix time, or None if it doesn't say.

    Reads, in order: an older Claude Code `limit reached|<unix time>`; an ISO time after "reset",
    "retry" or "until"; "resets in 2h 14m" / "try again in 30 seconds"; "Retry-After: 120"; and a clock
    time, "resets 8:50am (America/New_York)", "resets at 20:50 UTC", "resets Jan 3, 9am". A clock time
    without a date is the next one: today's, or tomorrow's once today's is more than ten minutes gone.
    No time zone means local time."""
    if not text:
        return None
    now = time.time() if now is None else now
    if m := _EPOCH.search(text):
        return float(m.group(1))
    if m := _ISO.search(text):
        raw = re.sub(r"\s*(UTC|Z)$", "+00:00", m.group(1).strip(), flags=re.I).replace(" ", "T", 1)
        try:
            when = datetime.fromisoformat(raw)
        except ValueError:
            when = None
        if when is not None:
            return when.timestamp() if when.tzinfo else time.mktime(when.timetuple())
    if m := _IN.search(text):
        return now + _span_seconds(m.group(1))
    if m := _RETRY_AFTER.search(text):
        return now + float(m.group(1))
    for m in _CLOCK.finditer(text):
        if m.group("m") is None and m.group("ampm") is None:
            continue  # "resets 5" alone is not a time
        when = _clock(m, now)
        if when is not None:
            return when
    return None


def _clock(m: re.Match, now: float) -> float | None:
    hour, minute = int(m.group("h")), int(m.group("m") or 0)
    ampm = (m.group("ampm") or "").replace(".", "").replace(" ", "").lower()
    if ampm:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if ampm == "pm" else 0)
    if hour > 23 or minute > 59:
        return None
    zone = _zone(m.group("tz"))
    today = datetime.fromtimestamp(now, zone) if zone else datetime.fromtimestamp(now)
    if m.group("mon"):
        month, day = _MONTHS.index(m.group("mon").lower()[:3]) + 1, int(m.group("day"))
        try:
            when = today.replace(month=month, day=day, hour=hour, minute=minute, second=0, microsecond=0)
        except ValueError:
            return None
        if _epoch(when) < now - 180 * 86400:  # "Jan 3" read in late December
            when = when.replace(year=when.year + 1)
        return _epoch(when)
    when = today.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if _epoch(when) < now - 600:
        when = when + timedelta(days=1)
    return _epoch(when)


def _epoch(when: datetime) -> float:
    return when.timestamp() if when.tzinfo else time.mktime(when.timetuple())


def retry_after(value: str | None, now: float | None = None) -> float | None:
    """An HTTP Retry-After header (seconds, or an HTTP date) as a Unix time."""
    if not value:
        return None
    now = time.time() if now is None else now
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        pass
    else:  # "inf" and "nan" parse as floats: not a time to wait for
        return now + seconds if math.isfinite(seconds) and seconds >= 0 else None
    from email.utils import parsedate_to_datetime

    try:
        return parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError, IndexError):
        return None


def parse_duration(text: str) -> float:
    """'6h', '90m', '1h30m', '45s' (or a bare number of hours) in seconds."""
    text = str(text).strip().lower()
    try:
        return float(text) * 3600
    except ValueError:
        pass
    if not re.fullmatch(r"(\d+(?:\.\d+)?\s*[dhms]\s*)+", text):
        raise ValueError(f"not a duration: {text!r} (e.g. 6h, 90m, 1h30m)")
    return _span_seconds(text)


def duration_text(seconds: float) -> str:
    """2h14m, 14m, 45s."""
    s = max(0, round(seconds))
    if s >= 3600:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m"
    return f"{s}s"


@dataclass
class UsageWait:
    """Wait out a usage limit whose reset time is known, then rerun what it left unscored.

    `max_wait` caps one wait (seconds): a reset further off leaves the runs unscored, as without
    waiting. `margin` is added after the reset. `sleep`, `clock` and `stream` are injectable for
    tests. After `max_idle` waits in a row that scored nothing, an evaluation stops waiting."""

    max_wait: float = 6 * 3600
    margin: float = 120.0
    sleep: Callable[[float], Any] | None = None  # default time.sleep
    clock: Callable[[], float] | None = None  # default time.time
    stream: Any = None
    max_idle: int = 2
    waited: list[float] = field(default_factory=list)  # seconds slept, one entry per pause, for reports

    def now(self) -> float:
        return (self.clock or time.time)()

    def until(self, outcome: dict) -> float | None:
        """When to resume for a run left unscored with this outcome, or None when it shouldn't wait:
        no known reset, one of fiden's budgets, or a reset beyond `max_wait`."""
        resets = outcome.get("resets_at") if outcome.get("unavailable") else None
        if resets is None:  # never set for fiden's budgets (see Unavailable)
            return None
        at = float(resets) + self.margin
        return at if at - self.now() <= self.max_wait else None

    def _say(self, line: str) -> None:
        print(f"[fiden] {line}", file=self.stream if self.stream is not None else sys.stderr, flush=True)

    def _when(self, at: float) -> str:
        t, today = time.localtime(at), time.localtime(self.now())
        same_day = (t.tm_year, t.tm_yday) == (today.tm_year, today.tm_yday)
        return time.strftime("%H:%M" if same_day else "%b %d %H:%M", t)

    def pause(self, at: float, runs: int) -> None:
        left = max(0.0, at - self.now())
        self._say(
            f"usage limit: waiting until {self._when(at)} ({duration_text(left)}), "
            f"then resuming {runs} unscored run{'s' * (runs != 1)}"
        )
        self.waited.append(left)
        (self.sleep or time.sleep)(left)

    def resumed(self, runs: int) -> None:
        self._say(f"usage limit reset: resuming {runs} unscored run{'s' * (runs != 1)}")

    def too_far(self, resets: float, runs: int) -> None:
        self._say(
            f"usage limit resets at {self._when(resets)} ({duration_text(resets - self.now())} from now), "
            f"past --max-wait {duration_text(self.max_wait)}: {runs} run{'s' * (runs != 1)} left unscored; "
            "run again after the reset to finish them (finished runs are cached)"
        )

    def stuck(self, waits: int, runs: int) -> None:
        self._say(
            f"usage limit: still reached after {waits} waits in a row; {runs} run{'s' * (runs != 1)} "
            "left unscored"
        )
