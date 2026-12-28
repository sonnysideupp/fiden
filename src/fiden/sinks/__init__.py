"""Write fiden's results back to the tools teams already use: `fiden push langfuse | langsmith |
phoenix | braintrust`.

A sink (`fiden.sinks.base.Sink`) has three methods: `post_scores` (fiden's verdicts on traces and
observations), `post_experiment` (a gate run as the tool's experiments) and `post_prompt_version` (an
accepted prompt, labeled as certified, never promoted). Each tool's sink maps the same records onto
its own API: Langfuse scores, experiments and prompt versions (`fiden.sinks.langfuse`); LangSmith
feedback, uploaded experiments and Prompt Hub commits (`fiden.sinks.langsmith`); Phoenix annotations,
dataset experiments and prompt versions (`fiden.sinks.phoenix`); Braintrust scores, experiments and
prompt versions (`fiden.sinks.braintrust`)."""

from __future__ import annotations

import importlib
from typing import Any

from fiden.sinks.base import PromptVersion, PushResult, Score, Scrub, Sink
from fiden.sinks.records import load_gate_record, prompt_versions, trace_scores

# name -> "module:class"; a class has from_env(dry_run=..., scrub=..., **kw)
SINKS = {
    "braintrust": "fiden.sinks.braintrust:BraintrustSink",
    "langfuse": "fiden.sinks.langfuse:LangfuseSink",
    "langsmith": "fiden.sinks.langsmith:LangSmithSink",
    "phoenix": "fiden.sinks.phoenix:PhoenixSink",
}

__all__ = ["SINKS", "PromptVersion", "PushResult", "Score", "Scrub", "Sink", "load_gate_record",
           "make_sink", "push_gate", "sink_class", "trace_scores"]  # fmt: skip


def sink_class(name: str) -> type:
    if name not in SINKS:
        raise ValueError(f"unknown sink {name!r}; one of {sorted(SINKS)}")
    module, cls = SINKS[name].split(":")
    return getattr(importlib.import_module(module), cls)


def make_sink(
    name: str,
    *,
    dry_run: bool = False,
    scrub: Scrub | None = None,
    per_minute: float | None = None,
    **kw: Any,
) -> Sink:
    """The sink `name`, credentials from the environment (none for a dry run). `per_minute` defaults to
    the sink's own rate (`default_rate`)."""
    cls = sink_class(name)
    rate = getattr(cls, "default_rate", 30) if per_minute is None else per_minute
    return cls.from_env(dry_run=dry_run, scrub=scrub, per_minute=rate, **kw)


def push_gate(
    sink: Sink,
    record: dict,
    *,
    prompts: dict[str, str] | None = None,
    report_url: str | None = None,
    include_content: bool = False,
) -> PushResult:
    """One gate run: its experiments and scores, then (ACCEPTED only) the certified prompt versions."""
    versions, notes = prompt_versions(record, prompts or {}, sink.scrub, report_url)
    res = sink.post_experiment(record, include_content=include_content)
    res.notes += notes
    for v in versions:
        res.add(sink.post_prompt_version(v))
    return res
