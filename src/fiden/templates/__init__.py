"""project.py templates for `fiden init --template`: one per way an agent is commonly built."""

from __future__ import annotations

import json
from importlib.resources import files
from string import Template

TEMPLATES = {
    "function": "a Python function or class you call (any framework, or none)",
    "http": "an agent that runs as a service you call over HTTP",
    "openai-agents": "the OpenAI Agents SDK (Agent, Runner)",
    "langgraph": "LangChain / LangGraph (create_agent or your own graph)",
    "claude-agent-sdk": "the Claude Agent SDK (query, ClaudeAgentOptions)",
}

CONFIGS = {  # what agent_config.json starts as, when there is none
    "function": {"instructions": "TODO: your agent's system prompt, copied from its code", "model": "TODO"},
    "http": {"instructions": "TODO: your agent's system prompt, copied from its code", "model": "TODO"},
    "openai-agents": {
        "instructions": "TODO: your agent's instructions, copied from its code",
        "model": "TODO",
        "max_turns": 10,
    },  # fmt: skip
    "langgraph": {
        "instructions": "TODO: your agent's system prompt, copied from its code",
        "model": "anthropic:claude-sonnet-5-5",
    },  # fmt: skip
    "claude-agent-sdk": {
        "instructions": "TODO: your agent's system prompt, copied from its code",
        "model": "claude-sonnet-5-5",
        "max_turns": 10,
    },  # fmt: skip
}


def render(template: str, name: str) -> str:
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}: one of {', '.join(TEMPLATES)}")
    pkg = files(__package__)
    body = pkg.joinpath(template.replace("-", "_") + ".py.tmpl").read_text()
    parts = [
        pkg.joinpath("_common_head.py.tmpl").read_text(),
        body,
        pkg.joinpath("_common_tail.py.tmpl").read_text(),
    ]
    text = "\n\n\n".join(part.strip("\n") for part in parts) + "\n"  # two blank lines between them, as PEP 8
    return Template(text).safe_substitute(name=name, template=template)


def config(template: str) -> str:
    return json.dumps(CONFIGS[template], indent=2) + "\n"
