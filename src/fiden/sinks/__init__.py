"""Write fiden's results back to the tools teams already use: `fiden push langfuse`.

A sink (`fiden.sinks.base.Sink`) has three methods: `post_scores` (fiden's verdicts on traces and
observations), `post_experiment` (a gate run as the tool's experiments) and `post_prompt_version` (an
accepted prompt, labeled as certified, never promoted). Langfuse is the first; LangSmith, Phoenix and
Braintrust each map the same records onto their own APIs (feedback, experiments, prompt commits)."""

from __future__ import annotations

import importlib
from typing import Any

from fiden.sinks.base import PromptVersion, PushResult, Score, Scrub, Sink
from fiden.sinks.records import load_gate_record, prompt_versions, trace_scores

# name -> "module:class"; a class has from_env(dry_run=..., scrub=..., **kw)
SINKS = {"langfuse": "fiden.sinks.langfuse:LangfuseSink"}

__all__ = ["SINKS", "PromptVersion", "PushResult", "Score", "Scrub", "Sink", "load_gate_record",
           "make_sink", "push_gate", "trace_scores"]  # fmt: skip


def make_sink(name: str, *, dry_run: bool = False, scrub: Scrub | None = None, **kw: Any) -> Sink:
    if name not in SINKS:
        raise ValueError(f"unknown sink {name!r}; one of {sorted(SINKS)}")
    module, cls = SINKS[name].split(":")
    return getattr(importlib.import_module(module), cls).from_env(dry_run=dry_run, scrub=scrub, **kw)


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
