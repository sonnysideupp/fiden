"""Keep personal data and secrets out of everything fiden sends to a model.

Traces hold customer data, and drafting, clustering, proposing and judging all send parts of traces
to an LLM. `RedactingChat` wraps any chat model adapter: before a prompt leaves the machine, emails,
phone numbers, card numbers (Luhn-checked), US social security numbers, IP addresses and secrets (API
keys, bearer and basic credentials, JWTs, private keys, the password in a URL, the value of a
`password=` / `api_key:` style field) are replaced with placeholders such as `<email_1>`. The same
value gets the same placeholder throughout a conversation, so the model can still tell that two
mentions are the same customer. Placeholders in the model's reply are mapped back locally, so a
drafted test keeps the real values while the model never saw them.

Pattern matching is a floor, not a guarantee: names and street addresses are not caught. Add your
own patterns (account ids, internal hostnames) with `extra={"account": r"ACC-\\d{8}"}`, and prefer
a model you can run inside your own infrastructure for data that must not leave it.

    [privacy]                                                    # in fiden.toml
    pii = ["secret", "email", "card", "ssn", "phone", "ip"]      # the default: all of them; [] turns it off
    patterns = { account = "ACC-\\d{8}" }                       # your own formats

A pattern with a group named `value` replaces only that group (`password=<secret_1>` keeps the name of
the field); any other replaces the whole match.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable

from fiden.llm import ChatModel

# Secret-shaped key names: the value after `name=` / `name:` is a secret, whatever it looks like.
_REDACTED_FIELDS = (
    r"pass(?:word|wd|phrase)?|pwd|secret|client[_-]?secret|api[_-]?key|apikey|access[_-]?key(?:[_-]?id)?"
    r"|secret[_-]?key|private[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token|session[_-]?token"
    r"|token|credentials?"
)
_PATTERNS: dict[str, list[str]] = {
    # secrets first (whatever order fiden.toml lists the kinds in): a key may contain digit runs that
    # look like other kinds, and a URL's password sits right before an `@`
    "secret": [
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----",
        r"\b(?:sk|pk|rk)-(?:[a-z]+-)?[A-Za-z0-9_\-]{16,}",
        r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}",  # Stripe API keys
        r"\bwhsec_[A-Za-z0-9+/=]{16,}",  # a Stripe webhook signing secret (no live/test part)
        r"\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}",
        r"\bglpat-[A-Za-z0-9_\-]{20,}",  # GitLab
        r"\bxox[abposr]-[A-Za-z0-9-]{10,}|\bhf_[A-Za-z0-9]{30,}\b|\bAIza[0-9A-Za-z_\-]{35}\b",
        r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
        # an Authorization header's credentials, whatever the scheme (Bearer, Basic, Token, ...)
        r"(?i:\bauthorization\b)[\"']?\s*[:=]\s*[\"']?(?P<value>(?:[A-Za-z]+\s+)?[A-Za-z0-9._~+/\-]{8,}=*)",
        r"(?i:\bbearer)\s+[A-Za-z0-9._~+/\-]{16,}=*",
        # the password in a URL: scheme://user:PASSWORD@host
        r"\b[A-Za-z][A-Za-z0-9+.\-]*://[^\s/:@]+:(?P<value>[^\s/@]+)@",
        # password=..., "api_key": "...", token: ... (a value of 6 characters or more)
        rf"(?i:\b(?:{_REDACTED_FIELDS})\b)[\"']?\s*[:=]\s*[\"']?(?P<value>[^\s\"',;&<>]{{6,}})",
    ],
    "email": [r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"],
    "card": [r"\b(?:\d[ \-]?){12,18}\d\b"],
    "ssn": [r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"],
    # not inside a longer run of digit groups (a card number that failed Luhn, an id)
    "phone": [
        r"(?<![\w.])(?<!\d[\s.\-])(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?|\d{2,4}[\s.\-])\d{3,4}[\s.\-]?\d{3,4}"
        r"(?![\w.]|[\s.\-]\d)"
    ],
    "ip": [r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"],
}
DEFAULT_KINDS = ("secret", "email", "card", "ssn", "phone", "ip")


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total, alt = total + d, not alt
    return total % 10 == 0


class Redactor:
    """Replaces sensitive values with stable placeholders and can put them back."""

    def __init__(self, kinds: Iterable[str] = DEFAULT_KINDS, extra: dict[str, str] | None = None):
        kinds = list(kinds)
        unknown = [k for k in kinds if k not in _PATTERNS]
        if unknown:
            raise ValueError(f"unknown redaction kinds {unknown}; known: {sorted(_PATTERNS)}")
        chosen = [k for k in _PATTERNS if k in kinds]  # in fiden's order: secrets first
        self.rules = [(k, re.compile(p)) for k in chosen for p in _PATTERNS[k]]
        self.rules += [(k, re.compile(p)) for k, p in (extra or {}).items()]
        self._to_placeholder: dict[str, str] = {}
        self._to_value: dict[str, str] = {}
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def _placeholder(self, kind: str, value: str) -> str:
        with self._lock:
            if value not in self._to_placeholder:
                self._counts[kind] = self._counts.get(kind, 0) + 1
                ph = f"<{kind}_{self._counts[kind]}>"
                self._to_placeholder[value], self._to_value[ph] = ph, value
            return self._to_placeholder[value]

    def redact(self, text: str) -> str:
        for kind, rx in self.rules:

            def sub(m: re.Match, kind: str = kind) -> str:
                value = m.group(0)
                if kind == "card" and not _luhn(re.sub(r"\D", "", value)):
                    return value  # an order number, a timestamp: not a card
                if kind == "phone" and len(re.sub(r"\D", "", value)) < 7:
                    return value
                if (
                    "value" in m.re.groupindex and m.group("value") is not None
                ):  # only the value: keep the name
                    start, end = m.span("value")
                    lo = m.start()
                    return value[: start - lo] + self._placeholder(kind, m.group("value")) + value[end - lo :]
                return self._placeholder(kind, value)

            text = rx.sub(sub, text)
        return text

    def restore(self, text: str) -> str:
        if not self._to_value:
            return text
        return re.sub(r"<[a-z_]+_\d+>", lambda m: self._to_value.get(m.group(0), m.group(0)), text)

    @property
    def found(self) -> dict[str, int]:
        """How many distinct values of each kind were redacted so far."""
        return dict(self._counts)


class RedactingChat:
    """A chat model adapter that never sends the redacted kinds to the model it wraps. One Redactor per
    conversation keeps placeholders consistent across its turns; replies are restored locally."""

    def __init__(
        self, inner: ChatModel, kinds: Iterable[str] = DEFAULT_KINDS, extra: dict[str, str] | None = None
    ):
        self.inner, self.kinds, self.extra = inner, list(kinds), extra
        Redactor(self.kinds, extra)  # validate now, not on the first call
        self.redacted: dict[str, int] = {}

    def complete(
        self, messages: list[dict], *, stop: list[str] | None = None, max_tokens: int | None = None
    ) -> str:
        from fiden.llm import complete

        r = Redactor(self.kinds, self.extra)
        safe = [
            {**m, "content": r.redact(m["content"])} if isinstance(m.get("content"), str) else m
            for m in messages
        ]
        reply = complete(self.inner, safe, stop=stop, max_tokens=max_tokens)
        for k, n in r.found.items():
            self.redacted[k] = self.redacted.get(k, 0) + n
        return r.restore(reply)

    def __getattr__(self, name: str):  # model name, call counters, ... of the wrapped adapter
        return getattr(self.inner, name)
