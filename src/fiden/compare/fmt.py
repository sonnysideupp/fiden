"""Number formatting shared by every comparison renderer, so the terminal, the markdown and the HTML
say the same thing the same way: "+31.1 pts [18.2, 44.0]", "p=0.0002", "1.24 s", "-12%".

Every function takes `minus`: the HTML passes the typographic minus sign (U+2212), the terminal and
markdown keep ASCII so the text can be copied into a shell or a search box."""

from __future__ import annotations

import math

MINUS = "−"


def _num(x: float, digits: int, minus: str, sign: bool) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    text = f"{x:+,.{digits}f}" if sign else f"{x:,.{digits}f}"
    if text.lstrip("+-").strip("0.,") == "":  # a value that rounds to zero has no sign: 0.0, never -0.0
        text = text.lstrip("+-")
    return text.replace("-", minus)


def score_scale(top: float) -> tuple[float, str]:
    """(multiplier, unit) for score differences: points for scores on [0, 1], the score's own scale
    otherwise."""
    return (100.0, " pts") if top <= 1.0 + 1e-9 else (1.0, "")


def score(x: float | None, top: float = 1.0, minus: str = "-") -> str:
    """A score or pass rate: 59.5% on [0, 1], 3.25 on a wider scale."""
    if x is None:
        return "–"
    return f"{x * 100:.1f}%" if top <= 1.0 + 1e-9 else _num(x, 2, minus, False)


def score_delta(x: float | None, top: float = 1.0, minus: str = "-", unit: bool = True) -> str:
    if x is None:
        return "–"
    k, u = score_scale(top)
    return _num(x * k, 1 if k == 100.0 else 2, minus, True) + (u if unit else "")


def interval(lo: float, hi: float, top: float = 1.0, minus: str = "-") -> str:
    """[18.2, 44.0]: the bounds in the same unit as the delta, unsigned unless negative."""
    k, _ = score_scale(top)
    d = 1 if k == 100.0 else 2
    return f"[{_num(lo * k, d, minus, False)}, {_num(hi * k, d, minus, False)}]"


def pvalue(p: float | None) -> str:
    """p=0.41, p=0.031, p=0.0002, p<0.0001."""
    if p is None:
        return "p=n/a"
    if p < 0.0001:
        return "p<0.0001"
    for digits, floor in ((2, 0.1), (3, 0.001), (4, 0.0)):
        if p >= floor:
            return f"p={p:.{digits}f}"
    return f"p={p:.4f}"  # pragma: no cover - the loop always returns


def seconds(x: float | None, minus: str = "-", sign: bool = False, digits: int | None = None) -> str:
    """1.24 s, or 230 ms below a second. `digits`: the ms digits a line or column shares
    (`seconds_digits`), so "0.046 ms → 0.094 ms  Δ +0.048 ms" reads as arithmetic and a column never
    mixes "0 ms" with "0.00 ms"."""
    if x is None:
        return "–"
    if abs(x) < 1.0:
        return _num(x * 1000, _ms_digits(abs(x)) if digits is None else digits, minus, sign) + " ms"
    return _num(x, 2, minus, sign) + " s"


def _ms_digits(s: float) -> int:
    """Digits after the point for a value in ms, from its size: 230 ms, 4.2 ms, 0.46 ms, 0.046 ms."""
    ms = s * 1000
    return 0 if ms >= 10 or ms == 0 else 1 if ms >= 1 else 2 if ms >= 0.1 else 3


def seconds_digits(*xs: float | None) -> int | None:
    """The ms digits values shown together share: the largest one's (`_ms_digits`), or None when one is
    a second or more (each is then shown in its own unit)."""
    vals = [abs(x) for x in xs if x is not None]
    if not vals or max(vals) >= 1.0:
        return None
    return _ms_digits(max(vals))


def metric(
    x: float | None, unit: str | None, minus: str = "-", sign: bool = False, digits: int | None = None
) -> str:
    """A cost or latency value in its unit: "1.24 s", "$0.0123", "1,204 tokens", "3.5 calls".
    `digits`: shared ms digits for latency (`seconds_digits`)."""
    if x is None:
        return "–"
    if unit == "s":
        return seconds(x, minus, sign, digits)
    if unit == "usd":
        text = _num(x, 4 if abs(x) < 1 else 2, minus, sign)
        return text[0] + "$" + text[1:] if text[:1] in ("+", minus) else "$" + text
    if unit == "tokens":
        return _num(x, 0, minus, sign) + " tok"
    if unit == "calls":
        return _num(x, 1, minus, sign) + " calls"
    return _num(x, 2, minus, sign)


def metric_interval(
    lo: float, hi: float, unit: str | None, minus: str = "-", digits: int | None = None
) -> str:
    """[-21.76, -12.06] s: both bounds in the unit of the larger one, the unit once."""
    if unit == "s":
        top = max(abs(lo), abs(hi))
        k, u, d = (
            (1000.0, " ms", _ms_digits(top) if digits is None else digits) if top < 1.0 else (1.0, " s", 2)
        )
    elif unit == "usd":
        k, u, d = 1.0, " USD", 4 if max(abs(lo), abs(hi)) < 1 else 2
    elif unit == "tokens":
        k, u, d = 1.0, " tok", 0
    elif unit == "calls":
        k, u, d = 1.0, " calls", 1
    else:
        k, u, d = 1.0, "", 2
    return f"[{_num(lo * k, d, minus, False)}, {_num(hi * k, d, minus, False)}]{u}"


def relative(new: float | None, old: float | None, minus: str = "-") -> str:
    """-12%, +40%: the change relative to the base value, or "" when the base is 0 or unknown."""
    if new is None or old is None or abs(old) < 1e-12:
        return ""
    return _num(100 * (new - old) / abs(old), 0, minus, True) + "%"


def plural(n: int, word: str, many: str | None = None) -> str:
    return f"{n} {word if n == 1 else (many or word + 's')}"
