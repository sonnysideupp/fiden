"""Framework message formats to and from fiden's role/content messages, written against plain data
(dicts, or objects read by attribute) so they need no framework installed. Each integration module
wraps these with its framework's classes."""

from __future__ import annotations

import json
from typing import Any

from fiden import toolcall


def get(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def text_of(content: Any) -> str:
    """The text of a message content: a string, or a list of parts with `text` (or `refusal`)."""
    if isinstance(content, str):
        return content
    parts = []
    for c in content or []:
        t = c if isinstance(c, str) else (get(c, "text") or get(c, "refusal"))
        if t:
            parts.append(str(t))
    return "\n".join(parts)


class _Builder:
    """Messages with consecutive same-role turns merged (some APIs require roles to alternate)."""

    def __init__(self):
        self.out: list[dict] = []

    def add(self, role: str, text: str) -> None:
        if self.out and self.out[-1]["role"] == role:
            self.out[-1]["content"] += "\n\n" + text
        else:
            self.out.append({"role": role, "content": text})


# -- OpenAI Agents SDK (Responses API input items) ------------------------------------------------
def responses_messages(system: str | None, items: str | list, tools: list[dict]) -> list[dict]:
    """SDK input items as role/content messages: function calls and their outputs written as text
    blocks, reasoning items dropped."""
    b = _Builder()
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    names: dict[str, str] = {}
    for it in items:
        kind, role = get(it, "type"), get(it, "role")
        if kind == "function_call":
            names[get(it, "call_id")] = get(it, "name")
            b.add("assistant", toolcall.call_block(get(it, "name"), get(it, "arguments") or "{}"))
        elif kind == "function_call_output":
            b.add(
                "user",
                toolcall.result_block(names.get(get(it, "call_id"), "tool"), text_of(get(it, "output"))),
            )
        elif role == "assistant":
            b.add("assistant", text_of(get(it, "content")) or "(no text)")
        elif role in ("user", "system", "developer"):
            b.add("user", text_of(get(it, "content")))
    sys_text = toolcall.system_prompt(system, tools)
    return ([{"role": "system", "content": sys_text}] if sys_text else []) + b.out


# -- pydantic-ai ----------------------------------------------------------------------------------
OUTPUT_ONLY = (
    "Your final answer must be a call to one of the output tools ({names}); a reply in plain text is "
    "not accepted. Call an output tool only once you have what it needs."
)
OUTPUT_OR_TEXT = "To give your final answer, call one of the output tools ({names}), or reply in plain text."


def _content(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, (list, tuple)):
        return "\n".join(x if isinstance(x, str) else f"[{type(x).__name__}]" for x in c)
    return str(c)


def _args_dict(part: Any) -> Any:
    fn = getattr(part, "args_as_dict", None)
    if callable(fn):
        try:
            return fn()
        except Exception:  # noqa: BLE001 - arguments a model got wrong: show them as written
            return get(part, "args")
    args = get(part, "args")
    if isinstance(args, str):
        try:
            return json.loads(args)
        except json.JSONDecodeError:
            return args
    return args


def pydantic_ai_messages(
    messages: list,
    instructions: str | None,
    function_tools: list,
    output_tools: list,
    allow_text_output: bool,
) -> list[dict]:
    """pydantic-ai ModelRequest/ModelResponse messages (read by `part_kind`) as role/content
    messages. Output tools (pydantic-ai's structured output, `final_result_*`) are listed with the
    function tools, with a note on how the final answer must be given."""
    b = _Builder()
    system: list[str] = []
    for m in messages:
        kind = get(m, "kind")
        for p in get(m, "parts", []) or []:
            pk = get(p, "part_kind", "")
            if kind == "request" or pk in ("system-prompt", "user-prompt", "tool-return", "retry-prompt"):
                if pk == "system-prompt":
                    system.append(get(p, "content"))
                elif pk == "user-prompt":
                    b.add("user", _content(get(p, "content")))
                elif pk == "tool-return":
                    resp = getattr(p, "model_response_str", None)
                    text = resp() if callable(resp) else _content(get(p, "content"))
                    b.add("user", toolcall.result_block(get(p, "tool_name"), text))
                elif pk in ("retry-prompt", "retry-feedback"):
                    resp = getattr(p, "model_response", None)
                    text = resp() if callable(resp) else _content(get(p, "content"))
                    name = get(p, "tool_name")
                    b.add("user", toolcall.result_block(name, text) if name else text)
        if kind == "response":
            chunks = []
            for p in get(m, "parts", []) or []:
                pk = get(p, "part_kind", "")
                if pk == "text":
                    chunks.append(get(p, "content"))
                elif pk == "tool-call":
                    chunks.append(toolcall.call_block(get(p, "tool_name"), _args_dict(p)))
            b.add("assistant", "\n".join(c for c in chunks if c).strip() or "(no text)")
    sys_text = "\n\n".join([s for s in [instructions, *system] if s])
    specs = [_pa_spec(t) for t in [*function_tools, *output_tools]]
    note = ""
    if output_tools:
        names = ", ".join(get(t, "name") for t in output_tools)
        note = (OUTPUT_OR_TEXT if allow_text_output else OUTPUT_ONLY).format(names=names)
    sys_text = toolcall.system_prompt(sys_text, specs, note=note)
    return ([{"role": "system", "content": sys_text}] if sys_text else []) + b.out


def _pa_spec(t: Any) -> dict:
    return {"name": get(t, "name"), "description": get(t, "description") or "",
            "parameters": get(t, "parameters_json_schema") or {"type": "object", "properties": {}}}  # fmt: skip
