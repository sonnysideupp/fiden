"""Tool calling in text, for any model fiden can call and any agent framework.

Models with no native tool-calling endpoint here (the Claude Code CLI on a signed-in plan, a local
model) can still drive a tool-using agent: the tool schemas go in the system prompt, the model ends
its reply with `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` blocks, and the blocks are
parsed back into calls. Every framework integration (LangChain, OpenAI Agents, pydantic-ai,
smolagents) uses this one module, so a fix to the protocol lands everywhere.

What real models do, and what the parser does about it (each seen in runs on real agents):

- **A closing brace or quote left off** a long nested call (Sonnet: 76 of 492 replies): repaired,
  string-aware, and counted.
- **Claude's native markup** instead of the prompt's (`<invoke name="t"><parameter name="k">v
  </parameter></invoke>`, `<invoke:t>`, a namespace prefix, a `<function_calls>` wrapper, or
  `<t><parameter ...></t>` for a known tool `t`): accepted.
- **A missing opening or closing tag** (`{"name": ...}</tool_call>`): accepted.
- **A tool result the model wrote itself**, then more calls acting on its invention (a booking of a
  flight that does not exist): everything from the invented result on is dropped. `STOP` passed as
  stop sequences keeps the model from writing it at all.
- **Markup that still can't be read**: never returned as the agent's answer. It becomes an invalid
  call (the framework answers it with an error, as a native model would get), and `complete_tools`
  first asks the model once more to restate it.
- **Text after the last call** (sometimes a retraction: "wait, that flight number is wrong"):
  dropped, as the protocol says, but flagged.

Each reply's protocol trouble is counted per model (`STATS`, and on the llm span as
`tool_protocol`), because a model comparison over text tool calling is only fair when harness
failures are visible and kept apart from the agent's own: `fiden eval` prints them per model."""

from __future__ import annotations

import contextlib
import json
import re
import threading
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

TOOLS_PROMPT = """# Tools
You can call the tools below. To call tools, end your message with one block per call, and write
nothing after the blocks:
<tool_call>{{"name": "tool_name", "arguments": {{...}}}}</tool_call>
Each result comes back in a <tool_result> message. Never write a <tool_result> yourself. To answer
the user instead, write the answer with no blocks.

{tools}"""

# Stop sequences for a tool-calling turn: the model's turn is over once it would write a result.
STOP = ["<tool_result", "<function_results"]

REPROMPT = (
    "Your last message contained tool-call markup that could not be read, so no tool was run and nothing "
    "was returned. To call a tool, end your message with blocks exactly like "
    '<tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>, one per call. Never write '
    "<tool_result> blocks yourself. To give your final answer instead, write it with no markup."
)


# -- the prompt side ------------------------------------------------------------------------------
def tool_spec(tool: Any) -> dict:
    """A tool as {"name", "description", "parameters"}, from that shape, OpenAI's
    {"type": "function", "function": {...}}, or Anthropic's {"name", "description", "input_schema"}."""
    if isinstance(tool, dict):
        fn = tool.get("function") if tool.get("type") == "function" else None
        t = fn if isinstance(fn, dict) else tool
        return {
            "name": t.get("name"),
            "description": t.get("description") or "",
            "parameters": t.get("parameters")
            or t.get("input_schema")
            or {"type": "object", "properties": {}},
        }
    return {
        "name": getattr(tool, "name", None),
        "description": getattr(tool, "description", "") or "",
        "parameters": getattr(tool, "parameters", None) or {"type": "object", "properties": {}},
    }


def system_prompt(system: str | None, tools: Iterable[Any], note: str = "") -> str:
    """The system prompt with the tool protocol and a JSON line per tool appended. `note` adds
    framework-specific rules (e.g. "your final answer must be a call to an output tool")."""
    specs = [tool_spec(t) for t in tools]
    if not specs:
        return system or ""
    listing = "\n".join(json.dumps(s, separators=(",", ":")) for s in specs)
    block = TOOLS_PROMPT.format(tools=(note.strip() + "\n\n" if note.strip() else "") + listing)
    return (system + "\n\n" if system else "") + block


def call_block(name: str, arguments: Any) -> str:
    """How an earlier call is written back into the conversation."""
    if isinstance(arguments, str):
        with contextlib.suppress(json.JSONDecodeError):
            arguments = json.loads(arguments)
    return f"<tool_call>{json.dumps({'name': name, 'arguments': arguments}, default=str)}</tool_call>"


def result_block(name: str | None, content: Any) -> str:
    text = content if isinstance(content, str) else json.dumps(content, default=str)
    attr = f' name="{name}"' if name else ""
    return f"<tool_result{attr}>\n{text}\n</tool_result>"


# -- the parse side -------------------------------------------------------------------------------
@dataclass
class ToolCall:
    name: str
    arguments: dict | str  # a str only when the arguments could not be parsed: the raw text
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    repaired: bool = False

    @property
    def valid(self) -> bool:
        return isinstance(self.arguments, dict)


@dataclass
class Reply:
    content: str  # text before the first call: the message, with no markup
    calls: list[ToolCall] = field(default_factory=list)  # every call that names a tool
    invalid: list[dict] = field(default_factory=list)  # {"name", "raw", "error"}: unreadable blocks
    fabricated: bool = False  # the model wrote a tool result itself; it and all after it were dropped
    trailing: str = ""  # text after the last call (dropped; may be a correction)
    unparsed_markup: bool = False  # tool-call markup with no readable call
    syntax: str | None = None  # "tool_call", "invoke", "json"

    @property
    def repaired(self) -> int:
        return sum(c.repaired for c in self.calls)

    @property
    def malformed(self) -> int:
        """Blocks a native tool-calling model could not have produced: unreadable or bad arguments."""
        return len(self.invalid) + sum(not c.valid for c in self.calls)

    def counts(self) -> dict[str, int]:
        return {
            "calls": len(self.calls),
            "repaired": self.repaired,
            "malformed": self.malformed,
            "fabricated": int(self.fabricated),
            "trailing": int(bool(self.trailing)),
            "unparsed_markup": int(self.unparsed_markup),
        }


_FABRICATED = re.compile(r"<(?:\w+:)?(?:tool_result|function_results)\b|/tool_result>", re.IGNORECASE)
_MARKUP = re.compile(r"</?(?:\w+:)?(?:tool_call|invoke|function_calls|parameter)\b", re.IGNORECASE)
_OPEN, _CLOSE = "<tool_call>", "</tool_call>"
_INVOKE = re.compile(
    r'<(?:\w+:)?invoke(?:\s+name\s*=\s*"([^"]+)"|:([\w.-]+))\s*>(.*?)(?:</(?:\w+:)?invoke(?::[\w.-]+)?\s*>|\Z)',
    re.DOTALL,
)
_PARAM = re.compile(r'<(?:\w+:)?parameter\s+name\s*=\s*"([^"]+)"\s*>(.*?)</(?:\w+:)?parameter\s*>', re.DOTALL)
_WRAPPER = re.compile(r"</?(?:\w+:)?(?:function_calls|invoke)\s*>\s*$", re.IGNORECASE)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def _repair(raw: str) -> str:
    """Close a string and brackets a model left open, and drop trailing commas, outside strings."""
    out, stack, in_str, esc = [], [], False, False
    for ch in raw:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            while out and out[-1].isspace():
                out.pop()
            if out and out[-1] == ",":
                out.pop()
            if stack and stack[-1] == ch:
                stack.pop()
            else:
                continue  # an extra closing bracket
        out.append(ch)
    text = "".join(out)
    if in_str:
        text += '"'
    text = text.rstrip()
    if text.endswith(","):
        text = text[:-1]
    return text + "".join(reversed(stack))


def loads_lenient(raw: str) -> tuple[Any, bool]:
    """(parsed JSON, repaired?). Raises json.JSONDecodeError when it can't be read even repaired."""
    try:
        return json.loads(raw), False
    except json.JSONDecodeError:
        pass
    text = _FENCE.sub("", raw.strip())
    try:
        return json.loads(_repair(text)), True
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            raise
        return json.JSONDecoder().raw_decode(text[start:])[0], True  # trailing text after the object


def _arguments(obj: dict) -> Any:
    for key in ("arguments", "args", "parameters", "input"):
        if key in obj:
            value = obj[key]
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    return value
            return value if value is not None else {}
    return {}


def _from_json(raw: str) -> tuple[ToolCall | None, dict | None]:
    try:
        obj, repaired = loads_lenient(raw)
    except json.JSONDecodeError as exc:
        name = re.search(r'"name"\s*:\s*"([^"]+)"', raw)
        if name:  # names a tool: pass it on with its raw arguments, so the framework says they are invalid
            args = re.search(r'"(?:arguments|args)"\s*:\s*(.*)$', raw.strip(), re.DOTALL)
            return ToolCall(name.group(1), (args.group(1) if args else raw).strip()), None
        return None, {"name": None, "raw": raw[:2000], "error": f"unreadable tool call: {exc}"}
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None, {
            "name": None,
            "raw": raw[:2000],
            "error": 'a tool call needs {"name": ..., "arguments": {...}}',
        }
    args = _arguments(obj)
    if not isinstance(args, (dict, str)):
        args = {"value": args}
    return ToolCall(obj["name"], args, repaired=repaired), None


def _json_object_end(chunk: str) -> int:
    """Where a JSON object that ends this chunk starts, or -1."""
    end = chunk.rstrip()
    for i, ch in enumerate(end):
        if ch == "{":
            try:
                json.loads(end[i:])
                return i
            except json.JSONDecodeError:
                continue
    return -1


def _tool_call_blocks(text: str) -> tuple[list[tuple[int, int, str]], bool]:
    """(start, end, raw) for each <tool_call> block, tolerating a missing opening tag (the object that
    ends at a </tool_call>) and a missing closing tag at the end of the reply."""
    blocks, pos = [], 0
    while True:
        close = text.find(_CLOSE, pos)
        open_ = text.find(_OPEN, pos)
        if open_ >= 0 and (close < 0 or open_ < close):
            body_start = open_ + len(_OPEN)
            if close < 0:  # unclosed: runs to the end
                blocks.append((open_, len(text), text[body_start:]))
                break
            nxt = text.find(_OPEN, body_start)
            if 0 <= nxt < close:  # unclosed, and another block follows
                blocks.append((open_, nxt, text[body_start:nxt]))
                pos = nxt
                continue
            blocks.append((open_, close + len(_CLOSE), text[body_start:close]))
            pos = close + len(_CLOSE)
        elif close >= 0:  # a closing tag with no opening one
            chunk = text[pos:close]
            i = _json_object_end(chunk)
            if i >= 0:
                blocks.append((pos + i, close + len(_CLOSE), chunk[i:]))
            pos = close + len(_CLOSE)
        else:
            break
    return blocks, bool(blocks)


def _param_value(v: str) -> Any:
    v = v.strip("\n")
    try:
        parsed = json.loads(v)
    except json.JSONDecodeError:
        return v
    return v if isinstance(parsed, str) else parsed


def _invoke_args(body: str) -> tuple[dict | str, bool]:
    params = list(_PARAM.finditer(body))
    if params:
        return {p.group(1): _param_value(p.group(2)) for p in params}, False
    stripped = body.strip()
    if not stripped:
        return {}, False
    try:
        obj, repaired = loads_lenient(stripped)
    except json.JSONDecodeError:
        return stripped, False
    if isinstance(obj, dict):
        args = _arguments(obj) if "name" in obj and ("arguments" in obj or "args" in obj) else obj
        return (args if isinstance(args, (dict, str)) else {"value": args}), repaired
    return {"value": obj}, repaired


def _invoke_blocks(text: str, tool_names: set[str]) -> list[tuple[int, int, ToolCall]]:
    found = []
    for m in _INVOKE.finditer(text):
        name = m.group(1) or m.group(2)
        if name:
            args, repaired = _invoke_args(m.group(3))
            found.append((m.start(), m.end(), ToolCall(name, args, repaired=repaired)))
    for name in tool_names:  # <search><parameter name="q">...</parameter></search>
        tag = re.escape(name)
        for m in re.finditer(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL):
            body = m.group(1)
            looks_like_call = _PARAM.search(body) or body.strip().startswith("{")
            if looks_like_call and not any(s <= m.start() < e for s, e, _ in found):
                args, repaired = _invoke_args(body)
                found.append((m.start(), m.end(), ToolCall(name, args, repaired=repaired)))
    return sorted(found, key=lambda f: f[0])


def _bare_json(text: str, tool_names: set[str]) -> list[tuple[int, int, ToolCall]]:
    """A reply that is only a {"name": <a known tool>, "arguments": ...} object."""
    stripped = _FENCE.sub("", text.strip())
    if not tool_names or not stripped.startswith("{"):
        return []
    try:
        obj, repaired = loads_lenient(stripped)
    except json.JSONDecodeError:
        return []
    if isinstance(obj, dict) and obj.get("name") in tool_names and ("arguments" in obj or "args" in obj):
        args = _arguments(obj)
        return [
            (
                text.find("{"),
                len(text),
                ToolCall(obj["name"], args if isinstance(args, (dict, str)) else {}, repaired=repaired),
            )
        ]
    return []


def parse(text: str, tool_names: Iterable[str] = ()) -> Reply:
    """Read the tool calls in a reply (see the module docstring for what is accepted). `tool_names`
    lets `<tool_name><parameter ...>` markup and a bare JSON call be recognized."""
    names = set(tool_names)
    text = text or ""
    m = _FABRICATED.search(text)
    fabricated = m is not None
    if m is not None:
        text = text[: m.start()]
    calls: list[ToolCall] = []
    invalid: list[dict] = []
    spans: list[tuple[int, int]] = []
    syntax = None
    blocks, _ = _tool_call_blocks(text)
    for start, end, raw in blocks:
        call, bad = _from_json(raw)
        if call is not None:
            calls.append(call)
        else:
            invalid.append(bad)
        spans.append((start, end))
    if blocks:
        syntax = "tool_call"
    else:
        for finder, kind in (
            (lambda: _invoke_blocks(text, names), "invoke"),
            (lambda: _bare_json(text, names), "json"),
        ):
            found = finder()
            if found:
                calls = [c for _, _, c in found]
                spans = [(s, e) for s, e, _ in found]
                syntax = kind
                break
    unparsed = not calls and not invalid and bool(_MARKUP.search(text))
    if unparsed:
        cut = _MARKUP.search(text)
        invalid.append(
            {
                "name": None,
                "raw": text[cut.start() :][:2000],
                "error": "tool-call markup that could not be read",
            }
        )
        spans = [(cut.start(), len(text))]
    if spans:
        head = text[: spans[0][0]]
        head = re.sub(r"<(?:\w+:)?function_calls\s*>\s*$", "", head.rstrip()).rstrip()
        tail = _WRAPPER.sub("", text[spans[-1][1] :].strip()).strip()
        tail = re.sub(r"^</(?:\w+:)?(?:function_calls|invoke)\s*>", "", tail).strip()
    else:
        head, tail = text, ""
    return Reply(head.strip(), calls, invalid, fabricated, tail, unparsed, syntax)


def degenerate(reply: str) -> bool:
    """An empty or garbage reply: no letters or digits, only placeholder lines, or one short line
    repeated many times (seen from the Claude Code CLI on long prompts: '_file_placeholder' x 30)."""
    lines = [ln.strip() for ln in (reply or "").splitlines() if ln.strip()]
    if not lines or not re.search(r"[A-Za-z0-9]", reply):
        return True
    if all(re.fullmatch(r"_?\w*placeholder\w*", ln) for ln in lines):
        return True
    return len(lines) >= 8 and len(set(lines)) <= 2


# -- one turn, with the retries a harness owes the model -----------------------------------------
@dataclass
class Turn:
    reply: Reply
    text: str  # the model's last raw reply
    usage: tuple[int, int, float] = (0, 0, 0.0)  # summed over every call made for this turn
    calls: int = 1  # model calls made (retries and re-prompts included)
    reprompted: int = 0
    retried: int = 0  # degenerate replies asked again

    def attrs(self) -> dict:
        """Span attributes: what the harness did and what the model got wrong in the protocol."""
        return {
            "tool_protocol": {**self.reply.counts(), "reprompted": self.reprompted, "retried": self.retried}
        }


def complete_tools(
    chat: Any,
    messages: list[dict],
    tool_names: Iterable[str] = (),
    *,
    model: str | None = None,
    reprompts: int = 1,
    retries: int = 2,
    max_tokens: int | None = None,
    stop: list[str] | None = None,
) -> Turn:
    """One tool-calling turn: call the model (ending its reply where it would write a tool result),
    parse the reply, retry a degenerate reply, and when tool-call markup is present but nothing could
    be read, ask the model to restate it. `messages` already carry the tool prompt (`system_prompt`).
    The outcome is counted in `STATS` under `model`."""
    from fiden.llm import complete

    names = list(tool_names)
    stop = list(STOP if stop is None else stop)
    used = [0, 0, 0.0]
    n = 0

    def call(msgs: list[dict]) -> str:
        nonlocal n
        last_usage = getattr(chat, "last_usage", None)
        if callable(last_usage):
            last_usage()
        text = complete(chat, msgs, stop=stop, max_tokens=max_tokens)
        n += 1
        last = last_usage() if callable(last_usage) else None
        if last:
            used[0], used[1], used[2] = used[0] + last[0], used[1] + last[1], used[2] + float(last[2] or 0)
        return text

    text = call(messages)
    retried = 0
    while degenerate(text) and retried < retries:
        retried += 1
        text = call(messages)
    reply = parse(text, names)
    reprompted = 0
    while _unreadable(reply) and reprompted < reprompts:
        reprompted += 1
        text = call(
            [*messages, {"role": "assistant", "content": text}, {"role": "user", "content": REPROMPT}]
        )
        reply = parse(text, names)
    turn = Turn(reply, text, (used[0], used[1], used[2]), n, reprompted, retried)
    STATS.record(model or model_label(chat), turn)
    return turn


def _unreadable(reply: Reply) -> bool:
    """Tool-call markup, but no call the framework could run."""
    return reply.unparsed_markup or (reply.malformed > 0 and not any(c.valid for c in reply.calls))


def model_label(chat: Any) -> str:
    from fiden.llm import label

    return label(chat)


# -- counting protocol trouble per model ------------------------------------------------------
class ProtocolStats:
    """Per model: replies, calls, and each kind of protocol trouble. Process-wide and thread-safe."""

    KEYS = (
        "replies",
        "calls",
        "repaired",
        "malformed",
        "fabricated",
        "trailing",
        "unparsed_markup",
        "reprompted",
        "retried",
    )

    def __init__(self):
        self._lock = threading.Lock()
        self._by: dict[str, dict[str, int]] = {}

    def record(self, model: str, turn: Turn) -> None:
        counts = {**turn.reply.counts(), "reprompted": turn.reprompted, "retried": turn.retried}
        with self._lock:
            row = self._by.setdefault(model, dict.fromkeys(self.KEYS, 0))
            row["replies"] += 1
            for k, v in counts.items():
                row[k] += v

    def snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {k: dict(v) for k, v in self._by.items()}

    def reset(self) -> None:
        with self._lock:
            self._by.clear()


STATS = ProtocolStats()


def describe(model: str, row: dict[str, int]) -> str | None:
    """'claude-code:sonnet: 76 of 492 replies had a repaired call, 2 invented a tool result' or None."""
    parts = []
    for key, what in (
        ("repaired", "repaired calls"),
        ("malformed", "unreadable calls"),
        ("fabricated", "replies that wrote their own tool result"),
        ("trailing", "replies with text after the calls"),
        ("reprompted", "re-prompts for unreadable markup"),
        ("retried", "retries of empty or garbage replies"),
    ):
        if row.get(key):
            parts.append(f"{row[key]} {what}")
    if not parts:
        return None
    return f"text tool calls, {model}: {', '.join(parts)} in {row.get('replies', 0)} replies"


def protocol_report(traces) -> list[str]:
    """One line per model whose text tool calls had trouble, from the `tool_protocol` attribute
    integrations put on llm spans."""
    from fiden.tracing.codec import plain

    rows: dict[str, dict[str, int]] = {}
    for t in traces:
        for s in t.spans:
            counts = plain((s.attrs or {}).get("tool_protocol"))
            if s.kind != "llm" or not isinstance(counts, dict):
                continue
            model = str(plain((s.attrs or {}).get("model")) or s.name)
            row = rows.setdefault(model, dict.fromkeys(ProtocolStats.KEYS, 0))
            row["replies"] += 1
            for k, v in counts.items():
                if k in row and isinstance(v, int):
                    row[k] += v
    return [line for m, r in sorted(rows.items()) if (line := describe(m, r))]
