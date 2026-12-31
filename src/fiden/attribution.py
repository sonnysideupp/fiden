"""Where a run went wrong: an error taxonomy applied to every run, live, replayed or imported.

Each run gets at most one class, from the span the error started in, with that span as evidence
(span id, error type, a short message):

- **tool**: a tool or retriever raised (`raised`), timed out (`timeout`), or returned an error-shaped
  result: an HTTP 4xx/5xx body, `{"error": ...}`, MCP's `isError`, a short "not found"
  (`error_result`), or nothing where data was expected (`empty_result`, only for the tools a project
  names in `ErrorRules.expect_data`). Every tool error also says whether the agent recovered (a later
  call of that tool, or another call from the same place, worked, and the answer does not report the
  failure) or the error propagated.
- **tool_args**: the model called a tool with arguments that fail its schema, or a tool that does not
  exist, or gave a tool input it rejected (`rejected_input`: a SQL query naming a column that is not
  there, a syntax error). The model's fault, not the tool's: never counted as a tool outage.
- **model**: the model call itself went wrong for a reason that is not infrastructure: a refusal,
  a reply cut at max tokens, output the framework could not parse.
- **harness**: the agent's own orchestration failed, outside any tool or model call: a recursion or
  iteration limit, a context overflow, an exception in glue code (a KeyError in routing).
- **infra**: not the agent's fault: a provider's rate limit, overload, 5xx, auth or network error, a
  replay miss, a usage limit or budget, the scorer failing. These runs measure nothing about the
  agent, so they are left out of pass rates (counted as not run), retried when the cause is
  transient (`ErrorRules.retries`), and a gate with too many of them is INCONCLUSIVE
  (`GatePolicy.max_infra_rate`).
- **quality**: nothing went wrong, and the scorer failed the output (`failed`). Also `ungrounded_pass`:
  the scorer passed an answer that says the data could not be loaded (or asks the user to try
  again) in a run with tool errors or replay misses: an error the judge did not see.

A run that passed with nothing wrong, or was never judged and shows no error, has no class.

The rules read span kinds, errors, outputs and replay marks only, so they apply to fiden's own traces
and to imported ones (LangGraph, OpenInference/Phoenix, Langfuse, LangSmith, OTel GenAI) alike.
Provider and framework errors are recognized by exception class name and message (anthropic,
openai, httpx, litellm, langchain-core, LangGraph, CrewAI, smolagents, pydantic-ai, OpenAI Agents),
without importing any of them.

Whether a run is infra depends on the trace alone (never on `ErrorRules`, never on the score), so a
gate's two sides are always split the same way, whichever of them came from the result cache."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import threading
import weakref
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from fiden.text import clip
from fiden.tracing import tree
from fiden.tracing.codec import plain
from fiden.tracing.span import Span, Trace

CLASSES = ("quality", "tool", "tool_args", "model", "harness", "infra")
# infra kinds a rerun can fix: the provider or the machine, not the recording or the budget (a usage
# limit that says when it resets is waited out instead: fiden.limits)
TRANSIENT = frozenset({"rate_limit", "overloaded", "provider_error", "network", "worker"})


# -- rules ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ErrorRules:
    """What counts as an error for one project (`Project.errors`, or `[errors]` in fiden.toml).

    The defaults are conservative: a tool output is an error only in an unmistakable shape, and an
    empty result is an error only for the tools named in `expect_data`."""

    error_patterns: tuple[str, ...] = ()  # regexes: a tool output matching one is an error result
    expect_data: tuple[str, ...] = ()  # tool names (fnmatch; "*" for all) whose empty result is an error
    failure_claims: tuple[str, ...] = ()  # regexes: answers saying the data could not be loaded
    # A judged pass that masks a tool error (`quality: ungrounded_pass`) is reported; with this on it
    # is also scored as a failure. Off by default: the detection reads the answer's wording, so it can
    # misfire, and when a tool really failed, saying so may be exactly what the agent should do. The
    # case that is never the agent's doing, a replay miss, is infra and left out regardless.
    fail_ungrounded: bool = False
    retries: int = 2  # reruns of a run that hit a transient infra error (rate limit, overload, network)
    backoff: float = 2.0  # seconds before the first rerun; doubles with each

    def __post_init__(self):
        for p in (*self.error_patterns, *self.failure_claims):
            re.compile(p)
        if self.retries < 0 or self.backoff < 0:
            raise ValueError("errors: retries and backoff are at least 0")

    @classmethod
    def from_dict(cls, d: dict, where: str = "[errors]") -> ErrorRules:
        known = {"error_patterns", "expect_data", "failure_claims", "fail_ungrounded", "retries", "backoff"}
        if not isinstance(d, dict) or set(d) - known:
            raise ValueError(f"{where}: unknown keys {sorted(set(d) - known) if isinstance(d, dict) else d}")
        out: dict[str, Any] = {}
        for k in ("error_patterns", "expect_data", "failure_claims"):
            v = d.get(k, [])
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise ValueError(f"{where}: {k} is a list of strings")
            out[k] = tuple(v)
        if not isinstance(d.get("fail_ungrounded", False), bool):
            raise ValueError(f"{where}: fail_ungrounded is true or false")
        out["fail_ungrounded"] = d.get("fail_ungrounded", False)
        for k, typ in (("retries", int), ("backoff", (int, float))):
            if k in d:
                if isinstance(d[k], bool) or not isinstance(d[k], typ):
                    raise ValueError(f"{where}: {k} is a number")
                out[k] = d[k]
        try:
            return cls(**out)
        except re.error as exc:
            raise ValueError(f"{where}: bad pattern: {exc}") from None

    @property
    def version(self) -> str | None:
        """What changes scores: set only when ungrounded passes are failed (part of the cache key and
        the gate's fingerprint then); None when the rules only change reports."""
        if not self.fail_ungrounded:
            return None
        body = json.dumps([self.error_patterns, self.expect_data, self.failure_claims], sort_keys=True)
        return "fail_ungrounded:" + hashlib.sha256(body.encode()).hexdigest()[:12]


DEFAULT = ErrorRules()


# -- findings ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Finding:
    """One error in a run: what it is, where it started, and whether the run got past it."""

    cls: str
    kind: str
    span_id: str | None  # None: raised outside every span
    span: str  # "tool:get_weather", or "run" for the run itself
    error_type: str | None
    message: str
    recovered: bool = False
    component: str | None = None  # its node in the system graph (fiden.graph): "searcher/web_search"
    attempt: int = 0  # which try of its call this was (`Span.attempt`): 0 the first, n its n-th retry
    retried: bool = False  # the same call was tried again after it (`fiden.tracing.tree.retried`)

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["component"] is None:
            del d["component"]
        for k in ("attempt", "retried"):  # left out at their defaults: records stay as they were
            if not d[k]:
                del d[k]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Finding:
        return cls(**{k: d.get(k) for k in ("cls", "kind", "span_id", "span", "error_type", "message", "component")},
                   recovered=bool(d.get("recovered")), attempt=int(d.get("attempt") or 0),
                   retried=bool(d.get("retried")))  # fmt: skip

    @property
    def label(self) -> str:
        return f"{self.cls}/{self.kind}"

    def line(self) -> str:
        where = f"{self.span} [{self.span_id}]" if self.span_id else self.span
        if self.component and self.span.split(":", 1)[-1] != self.component:
            where += f" in {self.component}"
        if self.attempt:
            where += f" (retry {self.attempt})"
        what = f"{self.error_type}: {self.message}" if self.error_type else self.message
        return f"{self.label} at {where}: {clip(what, 120)}"


@dataclass
class Attribution:
    cls: str | None  # one of CLASSES, or None: nothing went wrong
    kind: str | None = None
    evidence: Finding | None = None
    findings: list[Finding] = field(default_factory=list)  # every error the run shows, recovered or not
    ungrounded: bool = False  # the scorer passed an answer that reports a tool failure

    @property
    def infra(self) -> bool:
        return self.cls == "infra"

    @property
    def transient(self) -> bool:
        return self.infra and self.kind in TRANSIENT

    @property
    def label(self) -> str:
        return f"{self.cls}/{self.kind}" if self.cls else "ok"

    @property
    def tool_errors(self) -> list[Finding]:
        return [f for f in self.findings if f.cls == "tool"]

    def to_dict(self) -> dict:
        return {
            "class": self.cls,
            "kind": self.kind,
            **({"evidence": self.evidence.to_dict()} if self.evidence else {}),
            **({"findings": [f.to_dict() for f in self.findings[:20]]} if self.findings else {}),
            **({"ungrounded": True} if self.ungrounded else {}),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Attribution:
        ev = d.get("evidence")
        return cls(d.get("class"), d.get("kind"), Finding.from_dict(ev) if ev else None,
                   [Finding.from_dict(f) for f in d.get("findings") or []], bool(d.get("ungrounded")))  # fmt: skip

    def line(self) -> str:
        """`tool/raised at tool:search [ab12]: ConnectError: refused (propagated)`, terse."""
        if self.cls is None:
            n = len(self.findings)
            return "ok" + (f" ({n} error{'s' * (n != 1)}, all recovered)" if n else "")
        if self.evidence is None:
            return self.label
        text = self.evidence.line()
        if (self.evidence.cls, self.evidence.kind) != (self.cls, self.kind):
            text = f"{self.label}: {text}"
        if self.evidence.cls in ("tool", "tool_args", "model") and self.cls != "quality":
            text += " (recovered)" if self.evidence.recovered else " (propagated)"
        return text + (", ungrounded pass" if self.ungrounded and self.cls != "quality" else "")


# -- reading error text -------------------------------------------------------------------------------------
_TYPE = re.compile(r"^\s*((?:[A-Za-z_]\w*\.)*[A-Z]\w*)(?:\s*:\s*|\(\s*['\"]?|\s*$)(.*)", re.DOTALL)
_TB_LINE = re.compile(
    r"^((?:[A-Za-z_]\w*\.)*[A-Z]\w*(?:Error|Exception|Exceeded|Interrupt|Timeout|Miss))\s*:\s*(.*)$"
)


def split_error(text: str) -> tuple[str | None, str]:
    """(exception type or None, message) from an error as traces record it: `Type: message`
    (fiden, OTel exception events), `module.Type: message`, `Type('message')` (LangSmith), or a
    traceback (its last exception line)."""
    text = str(text or "").strip()
    if "Traceback (most recent call last)" in text:
        lines = [ln.strip() for ln in text.splitlines()]
        for ln in reversed(lines):
            if m := _TB_LINE.match(ln):
                return m.group(1), m.group(2).strip()
        head = text.split("Traceback (most recent call last)")[0].strip()
        if head:
            text = head
    m = _TYPE.match(text)
    if m is None:
        return None, text
    etype, msg = m.group(1), m.group(2).strip()
    if "(" in text[m.end(1) : m.start(2)]:  # Type('message')
        msg = msg.removesuffix(")").strip().strip("'\"")
    return etype, msg or text


def _names(*groups: str) -> frozenset[str]:
    return frozenset(n for g in groups for n in g.split())


# Exception class names, checked against the last part of the recorded type (`anthropic.RateLimitError`
# -> RateLimitError). Verified in the installed sources of anthropic 2.25, openai, httpx 0.28,
# langchain-core, langgraph 1.3, CrewAI 1.15, smolagents 1.27, pydantic-ai and openai-agents; litellm's
# from its documented exception mapping (not installed here).
_RATE_LIMIT = _names(
    "RateLimitError ModelRateLimitError ModelQuotaExceededError RateLimitExceededError",  # sdk, lc, pai, crewai
    "TooManyRequests ResourceExhausted",  # google
)
_OVERLOADED = _names("OverloadedError ModelOverloadedError")
_PROVIDER_5XX = _names(
    "InternalServerError ServiceUnavailableError GatewayTimeoutError BadGatewayError ModelServerError",
    "ModelUnavailableError",
)
_AUTH = _names(
    "AuthenticationError PermissionDeniedError ModelAuthenticationError ModelPermissionDeniedError",
    "CredentialsError PaymentRequiredError",
)
_NETWORK_PROVIDER = _names(
    "APIConnectionError APITimeoutError ModelConnectionError ModelTimeoutError ModelRequestTimeout",
    "IncompleteStreamError",
)
_NETWORK = _names(  # httpx, requests, the standard library: anyone's network, not only a provider's
    "ConnectError ConnectTimeout ReadTimeout WriteTimeout PoolTimeout NetworkError ReadError WriteError",
    "RemoteProtocolError ProxyError TimeoutException ConnectionError ConnectionRefusedError",
    "ConnectionResetError ConnectionAbortedError gaierror",
)
_PROVIDER_MODULES = ("anthropic.", "openai.", "litellm.", "google.genai.", "mistralai.", "cohere.")
_CONTEXT = _names(
    "ContextOverflowError ContextWindowExceededError ModelContextWindowExceededError",
    "LLMContextLengthExceededError",
)
_RECURSION = _names("GraphRecursionError StackDepthExceededError RecursionError")
_MAX_STEPS = _names("AgentMaxStepsError MaxTurnsExceeded UsageLimitExceeded")
_HARNESS_TIMEOUT = _names("NodeTimeoutError RunTimedOut")
_REFUSAL = _names(
    "ModelRefusalError ContentFilterFinishReasonError ContentFilterError ContentPolicyViolationError"
)
_MAX_TOKENS = _names("LengthFinishReasonError OutputTokenLimitExceeded IncompleteToolCall")
_UNPARSEABLE = _names(
    "OutputParserException OutputParserError AgentParsingError UnexpectedModelBehavior",
    "OutputRetriesExceeded ModelEmptyResponseError ModelInvalidResponseError EmptyLLMResponseError",
    "ModelBehaviorError",
)
_TOOL_ARGS = _names("AgentToolCallError ToolRetriesExceeded")
_TIMEOUT = _names("TimeoutError ExecutionTimeoutError ToolTimeoutError") | _names(
    "ReadTimeout ConnectTimeout WriteTimeout PoolTimeout TimeoutException"
)
_WORKER = _names("BrokenProcessPool BrokenExecutor")
# a tool that rejected what the agent sent it: the agent's input was wrong, the tool worked (DB-API's
# ProgrammingError is "an error in the SQL statement"; an OperationalError counts by its message, since
# it is also raised for a database that is locked or cannot be opened)
_REJECTED = _names("ProgrammingError UndefinedColumn UndefinedTable UndefinedFunction")


def _rx(*parts: str) -> re.Pattern:
    return re.compile("|".join(parts), re.IGNORECASE)


_STATUS = r"(?:error|status|code|http)\W{0,3}(?:code\W{0,3})?"  # "Error code: 429", "HTTP 503"
_MSG_RATE = _rx(r"rate[ _-]?limit", r"too many requests", _STATUS + r"429\b", r"usage limit", r"insufficient_quota",
                r"quota (?:exceeded|reached)")  # fmt: skip
_MSG_OVERLOADED = _rx(r"overloaded", _STATUS + r"529\b")
_MSG_5XX = _rx(r"internal server error", r"service unavailable", r"bad gateway", r"gateway time-?out",
               _STATUS + r"50[0234]\b")  # fmt: skip
_MSG_AUTH = _rx(r"invalid[ _-]?(?:x-)?api[ _-]?key", r"incorrect api key", r"authentication[_ ]error",
                r"\b401\b", r"unauthorized", r"permission[_ ]denied")  # fmt: skip
_MSG_NETWORK = _rx(r"connection (?:error|refused|reset|aborted)", r"failed to establish", r"timed? ?out",
                   r"name or service not known", r"nodename nor servname", r"name resolution",
                   r"network is unreachable", r"server disconnected")  # fmt: skip
_MSG_REPLAY = _rx(r"no recording for these inputs", r"no recorded call with these inputs")
_MSG_CONTEXT = _rx(r"context[_ ]length[_ ]exceeded", r"maximum context length", r"prompt is too long",
                   r"context window", r"too many tokens", r"input is too long")  # fmt: skip
_MSG_RECURSION = _rx(r"recursion limit of \d+ reached", r"maximum recursion depth")
_MSG_MAX_STEPS = _rx(r"reached max(?:imum)? (?:steps|iterations|turns)", r"max(?:imum)? (?:turns|iterations|steps) "
                     r"(?:exceeded|reached)", r"agent stopped due to (?:iteration|time) limit")  # fmt: skip
_MSG_REFUSAL = _rx(r"(?<!connection )\brefus(?:ed|al)\b", r"can(?:no|')t help with", r"cannot assist", r"content[_ ]filter",
                   r"content[_ ]policy")  # fmt: skip
_MSG_MAX_TOKENS = _rx(r"max[_ ]tokens", r"maximum (?:output )?tokens", r"output token limit")
_MSG_UNPARSEABLE = _rx(r"could not parse (?:llm|model) output", r"invalid format", r"error while parsing",
                       r"error in code parsing", r"failed to parse", r"output parsing error")  # fmt: skip
_MSG_TOOL_ARGS = _rx(r"validation (?:error|failed)", r"unexpected keyword argument",
                     r"missing \d+ required (?:positional |keyword-only )?argument", r"is not a valid tool",
                     r"unknown tool", r"tool \S+ not found", r"but it doesn't exist", r"unknown (?:argument|parameter)",
                     r"not a valid key, value dictionary", r"invalid (?:tool )?arguments?",
                     r"code parsing failed", r"syntaxerror", r"is not a valid json")  # fmt: skip
_MSG_REJECTED = _rx(r"no such (?:column|table|function)", r"has no column named", r"ambiguous column name",
                    r"\bsyntax error\b", r"(?:column|relation|table|function) \S+ does not exist",
                    r"unknown column", r"invalid input syntax for", r"misuse of (?:aggregate|window function)",
                    r"wrong number of arguments to function")  # fmt: skip
_MSG_TOOL_ARGS_STRONG = _rx(r"is not a valid tool", r"unknown tool", r"tool \S+ not found in",
                            r"you tried to use the tool \S+, but it doesn't exist",
                            r"arguments validation failed", r"coworker mentioned not found",
                            r"action input is not a valid key, value dictionary")  # fmt: skip
_MSG_WORKER = _rx(r"worker (?:crashed|died|exited)", r"sandbox (?:crashed|died)", r"killed by signal",
                  r"process pool .* broken")  # fmt: skip


def classify(text: str, span_kind: str = "run") -> tuple[str, str, str | None, str]:
    """(class, kind, exception type, message) of an error recorded in a span of `span_kind` (tool,
    retriever, llm, agent, component; "run" for the run itself)."""
    etype, msg = split_error(text)
    name = (etype or "").rsplit(".", 1)[-1]
    low = str(text)
    in_tool = span_kind in ("tool", "retriever")
    # a provider's own exception type: in a tool only with the provider's module named (a tool that
    # calls a model), since a search API's RateLimitError is the tool's outage, not a model's
    provider_type = bool(etype) and (
        etype.startswith(_PROVIDER_MODULES)
        or (not in_tool and name in _RATE_LIMIT | _OVERLOADED | _AUTH | _NETWORK_PROVIDER | _PROVIDER_5XX)
    )

    def out(cls: str, kind: str) -> tuple[str, str, str | None, str]:
        return cls, kind, etype, msg

    # fiden's own: the recording, the budget, a usage limit
    if name == "ReplayMiss" or _MSG_REPLAY.search(low):
        return out("infra", "replay_miss")
    if name == "Unavailable":
        return out("infra", "budget" if msg.startswith("budget:") else "unavailable")
    if name in _WORKER or _MSG_WORKER.search(low):
        return out("infra", "worker")
    # the agent's own limits
    if name in _RECURSION or _MSG_RECURSION.search(low):
        return out("harness", "recursion_limit")
    if name in _MAX_STEPS or _MSG_MAX_STEPS.search(low):
        return out("harness", "max_iterations")
    if name in _CONTEXT or _MSG_CONTEXT.search(low):
        return out("harness", "context_overflow")
    if name in _HARNESS_TIMEOUT:
        return out("harness", "timeout")
    # the provider: in a model call, or by a provider's own exception type anywhere
    if span_kind == "llm" or provider_type or (not in_tool and (_infra_message(low) or name in _NETWORK)):
        kind = _infra_kind(name, low, model_call=span_kind == "llm" or provider_type)
        if kind is not None:
            return out("infra", kind)
    if in_tool:
        if name in _TOOL_ARGS or _MSG_TOOL_ARGS.search(low) or (name == "ValidationError"):
            return out("tool_args", "unknown_tool" if _unknown_tool(low) else "invalid_args")
        if name in _REJECTED or _MSG_REJECTED.search(low):  # a query the agent wrote, refused: not an outage
            return out("tool_args", "rejected_input")
        if name in _TIMEOUT or re.search(r"timed? ?out|exceeded the maximum execution time", low, re.I):
            return out("tool", "timeout")
        return out("tool", "raised")
    # the model's output
    if name in _REFUSAL or (span_kind == "llm" and _MSG_REFUSAL.search(low)):
        return out("model", "refusal")
    if name in _MAX_TOKENS or (span_kind == "llm" and _MSG_MAX_TOKENS.search(low)):
        return out("model", "max_tokens")
    if name in _TOOL_ARGS or _MSG_TOOL_ARGS_STRONG.search(low):
        return out("tool_args", "unknown_tool" if _unknown_tool(low) else "invalid_args")
    if (
        name in _UNPARSEABLE
        or _MSG_UNPARSEABLE.search(low)
        or (span_kind == "llm" and name == "JSONDecodeError")
    ):
        return out("model", "unparseable")
    if span_kind == "llm":
        return out("model", "error")
    return out("harness", "exception")


def _unknown_tool(text: str) -> bool:
    return bool(re.search(r"not a valid tool|unknown tool|tool \S+ not found|doesn't exist|coworker mentioned not found",
                          text, re.I))  # fmt: skip


def _infra_message(text: str) -> bool:
    """A message that names a provider failure unmistakably, wherever it was raised."""
    return bool(_MSG_RATE.search(text) or _MSG_OVERLOADED.search(text)) and not _MSG_TOOL_ARGS.search(text)


def _infra_kind(name: str, text: str, model_call: bool) -> str | None:
    if name in _RATE_LIMIT or _MSG_RATE.search(text):
        return "rate_limit"
    if name in _OVERLOADED or _MSG_OVERLOADED.search(text):
        return "overloaded"
    if name in _NETWORK_PROVIDER | _NETWORK:
        return "network"
    if not model_call:
        return None
    if name in _AUTH or _MSG_AUTH.search(text):
        return "auth"
    if name in _PROVIDER_5XX or _MSG_5XX.search(text):
        return "provider_error"
    if _MSG_NETWORK.search(text):
        return "network"
    return None


# -- error-shaped tool results ------------------------------------------------------------------------------
_ERROR_TEXT = re.compile(
    r"^\s*(?:\[?error\]?\s*[:!\-]|error (?:while|when|in|executing|fetching|calling|running|occurred|processing"
    r"|getting|loading)\b|exception\s*:|traceback \(most recent call last\))",
    re.IGNORECASE,
)
_HTTP_TEXT = re.compile(r"^\s*(?:http/\d(?:\.\d)?\s+)?[45]\d\d\s+[a-z]", re.IGNORECASE)
_NOT_FOUND = re.compile(r"\b(?:not found|no such \w+|does not exist|doesn't exist)\b", re.IGNORECASE)
_EMPTY_KEYS = ("results", "rows", "items", "data", "hits", "documents", "records", "matches")


def _texts(value: Any, limit: int = 4000) -> str:
    """The strings in a value, joined, up to `limit` characters."""
    out: list[str] = []
    size = 0

    def walk(v: Any) -> None:
        nonlocal size
        if size >= limit:
            return
        if isinstance(v, str):
            out.append(v)
            size += len(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(value)
    return "\n".join(out)[:limit]


def _status_code(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def output_error(s: Span, rules: ErrorRules = DEFAULT) -> tuple[str, str] | None:
    """(kind, message) when a tool or retriever span that did not raise returned an error-shaped result."""
    if s.kind not in ("tool", "retriever") or s.error:
        return None
    v = plain(s.output)
    if isinstance(v, dict) and len(v) == 1 and next(iter(v)) in ("output", "content", "result", "text"):
        v = next(iter(v.values()))  # LangSmith's {"output": ...}
    if isinstance(v, dict):
        if v.get("is_error") is True or v.get("isError") is True:
            return "error_result", clip(_texts(v.get("content", v)) or "isError", 160)
        if str(v.get("status") or "").lower() == "error":  # LangChain's ToolMessage(status="error")
            return "error_result", clip(_texts(v.get("content", v)) or "status error", 160)
        for key in ("status_code", "statusCode", "status", "http_status"):
            code = _status_code(v.get(key))
            if code is not None and 400 <= code <= 599:
                return "error_result", clip(
                    f"HTTP {code} " + _texts({k: x for k, x in v.items() if k != key}), 160
                )
        err = v.get("error", v.get("errors"))
        if err and not isinstance(err, bool):
            return "error_result", clip(_texts(err) if not isinstance(err, str) else err, 160)
    if isinstance(v, str):
        text = v.strip()
        if _ERROR_TEXT.match(text) or (len(text) < 300 and _HTTP_TEXT.match(text)):
            return "error_result", clip(text, 160)
        if len(text) <= 200 and _NOT_FOUND.search(text):
            return "error_result", clip(text, 160)
    if rules.error_patterns:
        body = v if isinstance(v, str) else json.dumps(v, default=str)[:4000]
        for p in rules.error_patterns:
            if re.search(p, body or "", re.IGNORECASE):
                return "error_result", clip(str(body), 160)
    if rules.expect_data and any(fnmatch.fnmatch(s.name, pat) for pat in rules.expect_data) and _empty(v):
        return "empty_result", "empty result"
    return None


def _empty(v: Any) -> bool:
    if v is None or v == "" or v == [] or v == {}:
        return True
    if isinstance(v, str):
        return not v.strip() or v.strip() in ("[]", "{}", "null", "None")
    if isinstance(v, dict):
        keyed = [k for k in _EMPTY_KEYS if k in v]
        return bool(keyed) and all(not v[k] for k in keyed)
    return False


# -- answers that report a failure ------------------------------------------------------------------------
_CLAIMS = re.compile(
    r"(?:could ?n[o']?t|can ?n[o']?t|cannot|was(?: not|n't) able to|were(?: not|n't) able to|unable to|failed to"
    r"|not able to)\s+(?:\w+\s+){0,3}?(?:load|fetch|retrieve|get|access|pull|reach|connect|obtain|look up)\b"
    r"|\b(?:please\s+)?try (?:again|back)\b|\b(?:temporarily|currently) unavailable\b|\bsomething went wrong\b"
    r"|\b(?:technical|data|loading) (?:issue|problem|difficult(?:y|ies)|error)s?\b"
    r"|\bno data (?:was |is )?(?:available|returned|recorded|loaded)\b",
    re.IGNORECASE,
)


_ANSWER_KEYS = (
    "answer",
    "final_answer",
    "output",
    "response",
    "reply",
    "content",
    "text",
    "message",
    "result",
)


def answer_text(output: Any) -> str:
    """The text of a run's answer: the whole output when it is text; for a record, its answer-like
    fields when it has any (`answer`, `output`, `content`, ...), so the tool results and notes an
    agent returns beside its answer are not read as the answer; the last message of a conversation."""
    v = plain(output)
    if isinstance(v, str):
        return v[:4000]
    if isinstance(v, dict):
        keys = [k for k in _ANSWER_KEYS if v.get(k)]
        if keys:
            return _texts([v[k] for k in keys])
        msgs = v.get("messages")
        if isinstance(msgs, list) and msgs:
            return _texts(msgs[-1])
    if isinstance(v, list) and v and all(isinstance(m, dict) and "role" in m for m in v):
        return _texts(v[-1])
    return _texts(v)


def claims_failure(answer: Any, rules: ErrorRules = DEFAULT) -> bool:
    """The answer says the data could not be loaded, or asks the user to try again."""
    text = answer_text(answer)
    if not text:
        return False
    return bool(_CLAIMS.search(text)) or any(re.search(p, text, re.IGNORECASE) for p in rules.failure_claims)


# -- model signals in successful calls ----------------------------------------------------------------------
def _llm_signal(s: Span) -> str | None:
    """`refusal` or `max_tokens` when a model call that did not raise says it stopped for that reason."""
    if s.kind != "llm" or s.error:
        return None
    reasons: list[Any] = [s.finish_reason, s.attrs.get("stop_reason")]
    fr = s.attrs.get("gen_ai.response.finish_reasons")
    reasons += fr if isinstance(fr, list) else [fr]
    v = plain(s.output)
    if isinstance(v, dict):
        reasons += [v.get("stop_reason"), v.get("finish_reason"), v.get("refusal") and "refusal"]
        meta = v.get("response_metadata")
        if isinstance(meta, dict):
            reasons += [meta.get("stop_reason"), meta.get("finish_reason")]
        choices = v.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            reasons.append(choices[0].get("finish_reason"))
    for r in reasons:
        r = str(r or "").lower()
        if r in ("max_tokens", "length", "max_output_tokens"):
            return "max_tokens"
        if r in ("refusal", "content_filter"):
            return "refusal"
    return None


# -- attribution ----------------------------------------------------------------------------------------------
def _span_label(s: Span) -> str:
    return f"{s.kind}:{s.name}"


def _masked(name: str) -> str:
    return re.sub(r"\b\d+\b", "<n>", name)


def findings(t: Trace, rules: ErrorRules = DEFAULT) -> list[Finding]:
    """Every error the run's spans show, where it started (an error a parent span re-raises is the
    child's), and whether the run got past it. A call that was tried again (`Span.attempt`, or the
    same call repeated after it failed: `fiden.tracing.tree`) got past it only if a later try of it
    succeeded: a retried-then-succeeded call is recovered, one whose every try failed is not, whatever
    else ran. Any other error was got past when a later span of the same kind, from the same parent
    or with the same name, ended well. Replay misses that ran live without error are not errors."""
    spans = t.spans
    errored = {s.span_id for s in spans if s.error or s.replay == "miss"}
    by_id = {s.span_id: s for s in spans}
    wraps: set[str] = set()  # spans whose error is a descendant's, passed up
    for s in spans:
        if s.span_id in errored:
            seen, p = set(), s.parent_id
            while p and p in by_id and p not in seen:
                seen.add(p)
                wraps.add(p)
                p = by_id[p].parent_id
    bad: dict[int, tuple[str, str, str | None, str]] = {}
    for i, s in enumerate(spans):
        if s.span_id in wraps:
            continue
        if s.replay == "miss":
            bad[i] = ("infra", "replay_miss", split_error(s.error or "")[0], s.error or "no recording")
        elif s.error:
            text, hint = s.error, s.error_type  # the type kept beside the message, module and all
            if hint and not text.startswith(hint):
                bare = hint.rsplit(".", 1)[-1]
                text = f"{hint}{text[len(bare) :]}" if text.startswith(f"{bare}:") else f"{hint}: {text}"
            bad[i] = classify(text, s.kind)
        elif (shaped := output_error(s, rules)) is not None:
            # an error result that names the model's mistake (an unknown tool or coworker, bad
            # arguments: frameworks answer those with a message rather than raising) is tool_args
            args = shaped[0] == "error_result" and _MSG_TOOL_ARGS_STRONG.search(shaped[1])
            bad[i] = ("tool_args", "unknown_tool" if _unknown_tool(shaped[1]) else "invalid_args", None,
                      shaped[1]) if args else ("tool", shaped[0], None, shaped[1])  # fmt: skip
        elif (sig := _llm_signal(s)) is not None:
            bad[i] = ("model", sig, None, f"stopped: {sig}")
    if not bad:
        return []
    nodes, comps = _graph_nodes(t), tree.components(t)
    tries, retries = tree.attempts(t), tree.retried(t)
    failed_ids = {spans[i].span_id for i in bad} | errored
    out = []
    for i, (cls, kind, etype, msg) in sorted(bad.items()):
        s = spans[i]
        if s.span_id in retries:  # tried again: the retries say whether the call got through
            recovered = tree.recovered(t, s, retries)
        else:
            later = (
                x
                for x in spans[i + 1 :]
                if x.kind == s.kind
                and x.span_id not in failed_ids
                and (x.parent_id == s.parent_id or _masked(x.name) == _masked(s.name))
            )
            recovered = next(later, None) is not None
        out.append(Finding(cls, kind, s.span_id, _span_label(s), etype, clip(msg, 300), recovered,
                           nodes.get(s.span_id) or comps.get(s.span_id), tries.get(s.span_id, 0),
                           s.span_id in retries))  # fmt: skip
    return out


def _graph_nodes(t: Trace) -> dict[str, str]:
    """span id -> its node in the system graph (`fiden.graph`): the stable component id `fiden graph`
    shows, so an error's origin is named the same way in every run."""
    from fiden.graph import resolve

    try:
        return {c.span.span_id: c.node for c in resolve(t)}
    except Exception:  # noqa: BLE001 - a trace the graph can't read still gets its error class
        return {}


def _crash_origin(t: Trace, found: list[Finding]) -> Finding:
    """Where the exception that ended the run started: the span it came out of when one recorded it
    (the same error, or one that wraps it), else the run itself."""
    cls, kind, etype, msg = classify(t.error or "", "run")
    open_ = [f for f in found if not f.recovered]
    for f in reversed(open_):
        same = f.error_type and etype and f.error_type.rsplit(".", 1)[-1] == etype.rsplit(".", 1)[-1]
        if same or (f.message and f.message[:60] in (t.error or "")):
            return f
    if (cls, kind) != ("harness", "exception") or not open_:
        return Finding(cls, kind, None, "run", etype, clip(msg, 300))
    return open_[0]  # wrapped beyond recognition: the first error the run did not get past


def _outcome_infra(o: dict) -> Finding | None:
    detail = str(o.get("detail") or "")
    if o.get("infra"):
        return Finding("infra", str(o["infra"]), None, "run", None, clip(detail, 300))
    if o.get("scorer_error"):
        return Finding("infra", "scorer", None, "scorer", None, clip(detail, 300))
    if o.get("unavailable"):
        kind = (
            "budget" if "budget:" in detail else "scorer" if "the scorer stopped" in detail else "unavailable"
        )
        if "did not finish" in detail or "still running" in detail:
            kind = "not_finished"
        return Finding("infra", kind, None, "run", None, clip(detail, 300))
    return None


def attribute(t: Trace, rules: ErrorRules = DEFAULT) -> Attribution:
    """The class of one run (see the module doc). Pure: the trace and the rules decide it."""
    o = t.outcome or {}
    found = findings(t, rules)
    tool_trouble = any(f.cls in ("tool", "tool_args") or f.kind == "replay_miss" for f in found)
    claims = tool_trouble and claims_failure(t.output, rules)
    if claims:  # the answer reports the failure: no tool error was got past
        found = [
            replace(f, recovered=False) if f.cls in ("tool", "tool_args") and f.recovered else f
            for f in found
        ]
    ungrounded = bool(claims and o.get("passed") is True)
    if (
        o.get("passed") is True and not claims
    ):  # worked around it and still passed (infra keeps its own reading)
        found = [replace(f, recovered=True) if f.cls != "infra" else f for f in found]
    # infra decides on structure alone (never the answer's wording or the score): both sides of a
    # gate must be split the same way
    open_infra = [f for f in found if f.cls == "infra" and not f.recovered]
    if (stopped := _outcome_infra(o)) is not None:
        if o.get("infra") and not o.get("scorer_error"):  # marked when it ran: the span says where
            ev = next((f for f in open_infra if f.kind == o["infra"]), None) or (
                _crash_origin(t, found) if t.error else None
            )
            if ev is not None and ev.cls == "infra":
                stopped = ev
        return Attribution("infra", stopped.kind, stopped, found, ungrounded)
    if t.error:
        origin = _crash_origin(t, found)
        if origin.cls != "infra" and open_infra:
            origin = open_infra[0]
        return Attribution(origin.cls, origin.kind, origin, found, ungrounded)
    if open_infra:
        return Attribution("infra", open_infra[0].kind, open_infra[0], found, ungrounded)
    passed = o.get("passed")
    open_ = [f for f in found if not f.recovered]
    if passed is True:
        if ungrounded:
            ev = next((f for f in found if f.cls in ("tool", "tool_args") or f.kind == "replay_miss"), None)
            return Attribution("quality", "ungrounded_pass", ev, found, True)
        return Attribution(None, None, None, found)
    if open_:
        return Attribution(open_[0].cls, open_[0].kind, open_[0], found, ungrounded)
    if passed is False:
        detail = str(o.get("detail") or "failed")
        return Attribution("quality", "failed", Finding("quality", "failed", None, "scorer", None, clip(detail, 300)),
                           found)  # fmt: skip
    return Attribution(None, None, None, found)


_memo: OrderedDict = OrderedDict()
_memo_lock = threading.Lock()


def of(t: Trace, rules: ErrorRules | None = None) -> Attribution:
    """`attribute(t, rules)`, remembered for this trace object so statistics that read it often stay
    cheap. A hit must be the same live object (an id() a freed trace left behind is reused by the next
    trace of its size) with the same errors, span count and outcome: an edit to any of them is seen."""
    rules = rules or DEFAULT
    o = t.outcome or {}
    key = (rules, t.trace_id, t.error, len(t.spans), tuple(s.error for s in t.spans if s.error), o.get("passed"),
           bool(o.get("unavailable") or o.get("scorer_error") or o.get("infra")))  # fmt: skip
    with _memo_lock:
        hit = _memo.get(id(t))
        if hit is not None and hit[0]() is t and hit[1] == key:
            _memo.move_to_end(id(t))
            return hit[2]
    a = attribute(t, rules)
    with _memo_lock:
        _memo[id(t)] = (weakref.ref(t), key, a)
        _memo.move_to_end(id(t))
        while len(_memo) > 50_000:
            _memo.popitem(last=False)
    return a


def is_infra(t: Trace) -> bool:
    """Left out of every statistic: the run measured nothing about the agent."""
    return of(t).infra


def rerun_worthy(t: Trace) -> bool:
    """Not worth keeping in the result cache: it could not be run or scored, or hit an infra error a
    rerun may not hit. A replay miss is kept: rerunning the same recording misses again."""
    o = t.outcome or {}
    if o.get("unavailable") or o.get("scorer_error"):
        return True
    a = of(t)
    return a.infra and a.kind in TRANSIENT


def not_scored(t: Trace) -> bool:
    """No score to count: not run, the scorer failed, or an infra error."""
    o = t.outcome or {}
    return bool(o.get("unavailable") or o.get("scorer_error") or o.get("infra")) or is_infra(t)


# -- breakdowns ------------------------------------------------------------------------------------------------
def breakdown(traces: Iterable[Trace], rules: ErrorRules | None = None) -> dict:
    """Runs per class, and per kind; every error the runs show (`seen`), per class, and how many of
    them the runs got past; how many failures were tool outages (a tool raised or timed out: failures
    users see, that the agent did not cause); judged passes that masked an error; runs retried for
    infra."""
    traces = list(traces)
    classes: dict[str, int] = {}
    kinds: dict[str, dict[str, int]] = {}
    seen: dict[str, dict] = {}
    failures = outages = ungrounded = retried = 0
    retried_kinds: dict[str, int] = {}
    for t in traces:
        a = of(t, rules)
        name = a.cls or "ok"
        classes[name] = classes.get(name, 0) + 1
        if a.cls:
            k = kinds.setdefault(a.cls, {})
            k[a.kind or "?"] = k.get(a.kind or "?", 0) + 1
        for f in a.findings:
            row = seen.setdefault(f.cls, {"errors": 0, "recovered": 0, "propagated": 0, "kinds": {}})
            row["errors"] += 1
            row["recovered" if f.recovered else "propagated"] += 1
            row["kinds"][f.kind] = row["kinds"].get(f.kind, 0) + 1
        if not a.infra and (t.passed is False or (t.error and t.passed is not True)):
            failures += 1
            if a.cls == "tool" and a.kind in ("raised", "timeout"):
                outages += 1
        ungrounded += a.ungrounded
        for r in t.meta.get("infra_retries") or []:
            retried += 1
            kind = str(r.get("kind") if isinstance(r, dict) else r)
            retried_kinds[kind] = retried_kinds.get(kind, 0) + 1
    return {
        "runs": len(traces),
        "classes": {c: classes[c] for c in ("ok", *CLASSES) if classes.get(c)},
        "kinds": {c: dict(sorted(kinds[c].items(), key=lambda kv: -kv[1])) for c in CLASSES if c in kinds},
        "failures": failures,
        "tool_outage_failures": outages,
        "seen": {c: seen[c] for c in CLASSES if c in seen},
        "ungrounded_passes": ungrounded,
        "infra": classes.get("infra", 0),
        "retried": retried,
        **({"retried_kinds": retried_kinds} if retried_kinds else {}),
    }


def history_errors(b: dict) -> dict:
    """A breakdown, short enough for every history record: runs per class, and the counts that matter."""
    return {
        "classes": b.get("classes", {}),
        **{k: b[k] for k in ("tool_outage_failures", "ungrounded_passes", "retried") if b.get(k)},
    }


def infra_kinds(traces: Iterable[Trace]) -> str:
    """`rate_limit 3, replay_miss 1`: the infra kinds among these runs, most common first."""
    kinds: dict[str, int] = {}
    for t in traces:
        if (a := of(t)).infra:
            kinds[a.kind or "?"] = kinds.get(a.kind or "?", 0) + 1
    return _kinds_text(dict(sorted(kinds.items(), key=lambda kv: -kv[1])), top=4)


def _kinds_text(kinds: dict[str, int], top: int = 3) -> str:
    items = list(kinds.items())
    text = ", ".join(f"{k} {n}" for k, n in items[:top])
    return text + (f", +{sum(n for _, n in items[top:])} more" if len(items) > top else "")


def lines(b: dict) -> list[str]:
    """A breakdown as aligned lines: `tool       3  25%  raised 2, timeout 1`."""
    if not b.get("runs"):
        return []
    out = []
    n = b["runs"]
    for cls in CLASSES:
        k = b["classes"].get(cls)
        if not k:
            continue
        note = _kinds_text(b["kinds"].get(cls, {}))
        if cls == "infra":
            note += "; not run" + (f", {b['retried']} retried" if b.get("retried") else "")
        out.append(f"{cls:<10} {k:4d} {k / n:4.0%}  {note}")
    seen = b.get("seen") or {}
    if seen:
        parts = [f"{c} {r['errors']} ({r['recovered']} recovered)" for c, r in seen.items()]
        out.append(f"{'seen':<10} {sum(r['errors'] for r in seen.values()):4d}       errors in the runs: "
                   + ", ".join(parts))  # fmt: skip
    if b["failures"] and b["tool_outage_failures"]:
        share = b["tool_outage_failures"] / b["failures"]
        out.append(
            f"{'outages':<10} {b['tool_outage_failures']:4d} {share:4.0%}  of failures: a tool raised or timed out"
        )
    if b["ungrounded_passes"]:
        out.append(
            f"{'ungrounded':<10} {b['ungrounded_passes']:4d}       judged passes whose answer reports a tool failure"
        )
    return out


def compare_rows(base: dict, cand: dict) -> list[tuple[str, int, int, str]]:
    """Two breakdowns side by side, one (class, base runs, candidate runs, note) per class either side
    saw, kinds as base → candidate (`raised 2 → 1, timeout 1 → 0`), then outages, ungrounded passes and
    retries. Runs without an error are left out: the score already counts them."""
    rows = []
    for cls in CLASSES:
        b, c = base["classes"].get(cls, 0), cand["classes"].get(cls, 0)
        if b or c:
            bk, ck = base["kinds"].get(cls, {}), cand["kinds"].get(cls, {})
            names = sorted({*bk, *ck}, key=lambda k: -(bk.get(k, 0) + ck.get(k, 0)))
            note = ", ".join(f"{k} {bk.get(k, 0)} → {ck.get(k, 0)}" for k in names[:3])
            note += f", +{len(names) - 3} more" if len(names) > 3 else ""
            rows.append((cls, b, c, note + ("; not run" if cls == "infra" else "")))
    for label, key in (
        ("outages", "tool_outage_failures"),
        ("ungrounded", "ungrounded_passes"),
        ("retried", "retried"),
    ):
        b, c = base.get(key, 0), cand.get(key, 0)
        if b or c:
            note = {"outages": "failures where a tool raised or timed out",
                    "ungrounded": "judged passes whose answer reports a tool failure",
                    "retried": "runs rerun after a transient infra error"}[label]  # fmt: skip
            rows.append((label, b, c, note))
    return rows


def compare_lines(base: dict, cand: dict) -> list[str]:
    """`compare_rows` as aligned text: `tool           3     1  raised 2/1, timeout 1/0`."""
    rows = compare_rows(base, cand)
    if not rows:
        return []
    return [f"{'class':<10} {'base':>5} {'cand':>5}  kinds"] + [
        f"{r[0]:<10} {r[1]:5d} {r[2]:5d}  {r[3]}" for r in rows
    ]
