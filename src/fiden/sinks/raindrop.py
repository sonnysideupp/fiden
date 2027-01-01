"""Write fiden's results to Raindrop as signals, for `fiden push raindrop --scores TRACES`.

Every endpoint and field is from Raindrop's public docs (https://www.raindrop.ai/docs, the HTTP API):
`POST /v1/signals/track` takes an array of signals, each on an `event_id` Raindrop already has, with
a `signal_name`, optional `timestamp` and `properties`, a `signal_type` and a `sentiment`
(POSITIVE, NEGATIVE or OTHER) that "sets the signal's sentiment when Raindrop first sees its name".
Requests go through `RaindropIngestAPI` (`fiden.tracing.raindrop_api`): the write key from
RAINDROP_WRITE_KEY, pacing, a 429 retried after Retry-After. A dry run reads no key.

What fiden writes, on the traces `fiden import raindrop` (or a Raindrop ATIF download) brought in:

- the verdict as `fiden_pass` (POSITIVE) or `fiden_fail` (NEGATIVE): one name per sentiment, since a
  name's sentiment is fixed once Raindrop has seen it;
- every other result as a label signal (OTHER: "label signals stay out of positive and negative
  rates"): `fiden_failure_type`, `fiden_error_class`, `fiden_blame`, `fiden_audit_flag`, ... with the
  value in `properties.value`; a boolean result only when true (`fiden_judge_disagrees`);
- `properties.fiden_id`, the score's stable id, and `properties.comment`, fiden's short reason (after
  the `[privacy]` filter), so a dashboard can tell fiden's signals apart and dedupe them.

Raindrop documents no idempotency key for signals: pushing the same traces twice records each signal
twice (dedupe on `fiden_id`). Signals are never sent again after an error: the request may have been
applied. Experiments and prompt versions have no public write API in Raindrop; those calls note it
and send nothing. `fiden import raindrop` never reads `fiden_*` signals back as feedback.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from fiden.sinks.base import PromptVersion, PushResult, Score, Scrub, batches
from fiden.tracing.http_api import iso
from fiden.tracing.raindrop_api import FIDEN_SIGNAL_PREFIX, RaindropError, RaindropIngestAPI

TRACK = "/v1/signals/track"
BATCH = 100
_NOT_SUPPORTED = "Raindrop has no public API for {what}: nothing was sent (see docs/integrations/raindrop.md)"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def signals_of(s: Score) -> list[dict]:
    """The signals for one score, one per Raindrop event it is about (the trace's event ids)."""
    events = [e for e in (s.container or "").split(",") if e] or [s.trace_id or ""]
    short = _slug(s.short_name)
    props: dict[str, Any] = {"fiden_id": s.id, "source": "fiden"}
    if s.short_name == "verdict":
        name, sentiment = (
            (f"{FIDEN_SIGNAL_PREFIX}pass", "POSITIVE")
            if s.value
            else (f"{FIDEN_SIGNAL_PREFIX}fail", "NEGATIVE")
        )
    elif s.kind == "boolean":
        if not s.value:
            return []  # a flag that is not raised is no signal
        name, sentiment = f"{FIDEN_SIGNAL_PREFIX}{short}", "OTHER"
    else:
        name, sentiment = f"{FIDEN_SIGNAL_PREFIX}{short}", "OTHER"
        props["value"] = s.value
    if s.comment:
        props["comment"] = s.comment
    if s.observation_id:
        props["span_id"] = s.observation_id
    props.update({k: v for k, v in s.metadata.items() if isinstance(v, (str, int, float, bool))})
    out = []
    for event in events:
        sig: dict[str, Any] = {"event_id": event, "signal_name": name, "sentiment": sentiment,
                               "signal_type": "default", "properties": dict(props)}  # fmt: skip
        if s.at:
            sig["timestamp"] = iso(s.at)
        out.append(sig)
    return out


class RaindropSink:
    name = "raindrop"
    default_rate = 300  # requests a minute; Raindrop allows a key 400

    def __init__(self, api: RaindropIngestAPI | None, *, dry_run: bool = False, scrub: Scrub | None = None):
        if api is None and not dry_run:
            raise ValueError("a Raindrop sink needs an API client unless it is a dry run")
        self.api, self.dry_run, self.scrub = api, dry_run, scrub or Scrub()

    @classmethod
    def from_env(cls, *, dry_run: bool = False, scrub: Scrub | None = None,
                 environ: Mapping[str, str] | None = None, **kw: Any) -> RaindropSink:  # fmt: skip
        return cls(
            None if dry_run else RaindropIngestAPI.from_env(environ, **kw), dry_run=dry_run, scrub=scrub
        )

    def __repr__(self) -> str:
        return f"RaindropSink({self.api!r}, dry_run={self.dry_run})"

    def post_scores(self, scores: list[Score]) -> PushResult:
        res = PushResult()
        sigs = [sig for s in scores if s.trace_id for sig in signals_of(s)]
        for batch in batches(sigs, BATCH):
            lines = [f"  {b['properties']['fiden_id']}  {b['signal_name']} ({b['sentiment']})"
                     + (f" = {b['properties']['value']}" if "value" in b["properties"] else "")
                     + f"  event {b['event_id']}" for b in batch]  # fmt: skip
            res.requests.append(("POST", TRACK, "\n".join([f"{len(batch)} signals", *lines])))
            res.ids += [b["properties"]["fiden_id"] for b in batch]
            if self.dry_run or self.api is None:
                continue
            try:  # no idempotency key: a batch that may have been applied is never sent again
                self.api.send("POST", TRACK, body=batch, idempotent=False)
            except RaindropError as exc:
                res.errors.append(str(exc))
                res.rejected += len(batch)
                continue
            res.written += len(batch)
        return res

    def post_experiment(self, record: dict, *, include_content: bool = False) -> PushResult:
        return PushResult(notes=[_NOT_SUPPORTED.format(what="experiments")])

    def post_prompt_version(self, version: PromptVersion) -> PushResult:
        return PushResult(notes=[_NOT_SUPPORTED.format(what="prompt versions")])
