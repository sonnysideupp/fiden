"""ATIF 2.0 (the Agent Trajectory Interchange Format) in and out: `from_atif` reads a `trajectories`
document into fiden traces, `to_atif` writes fiden traces as one.

ATIF is the open format Harbor, the ATIF SDK's adapters (Claude Code, Codex, Cursor, Antigravity,
OpenTelemetry) and Raindrop's downloads write. The spec is https://atif.harborframework.com/spec/v2.0
(github.com/harbor-framework/atif, `spec/v2.0/SPEC.md`, Apache-2.0); this module follows that text
and its JSON Schemas (`spec/v2.0/schema/`), which the tests validate every export against.

**How the two map** (docs/integrations/atif.md has the full table):

- a trajectory is a trace (`trajectory_id` is the trace id, `agent.name` its name, the envelope's
  `session_id` its session); a subagent trajectory (`parent_reason: "subagent"`) is an `agent` span
  inside its parent's trace, under the action that started it, and its steps are spans under that;
  any other child (a fork, a retry, a rewind, a Best-of-N candidate, a continuation) is a trace of its
  own, in the same session, with its lineage kept;
- the first user step is the trace's input; each agent step is an `llm` span (its content the span's
  output, `metrics` its usage and cost, `stop_reason` its finish reason, `model` its model); each
  action is a span beside it (`tool`, or `component` for internal, system and policy actions), its
  arguments the inputs and its output the output, `parent_action_id` its parent; later user and
  system steps are `component` spans named `user` and `system`; steps copied from another trajectory
  (`original_trajectory_id`) are context, not work this run did, and are kept aside;
- the trajectory's `principal.identifier` is the user (hashed on import, as `[privacy] user_ids`
  says), its environments' `vcs` the commit, branch and dirty flag, `agent.tools` the tool catalog
  each model call is given (`tools_source: "atif.agent.tools"`), `status: "failed"` a crash.

**Lossless where the formats overlap.** Reading then writing a document gives it back record for
record (times compared as instants): what fiden has no field for (environments, canonical actions,
approvals, citations, compaction, extensions, copied steps, session records, ...) is kept with the
trace (`meta["atif"]`, a span's `attrs["atif"]`) as the difference from what fiden would write, and
put back on export. Writing then reading fiden traces gives them back field for field: what ATIF
has no field for (the case, the outcome, fiden's meta, replay state, components, encoded Python
values) travels in `extensions["ai.fiden"]` on the trajectory, step or action, again only as the
difference from what reading the standard fields gives. A user id is never kept in that difference:
it is what the trace stores (hashed by default).

**Not read**: `events` documents (`.atif-e.jsonl`: consolidate them first, `atif convert FILE -o
FILE.atif.jsonl` from the ATIF Python SDK), ATIF v1.x files (the same command upgrades them), and
`.atif.tar.zst` archives (unpack them; offloaded blobs stay references). See `UNMAPPED`.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from fiden.tracing.codec import encode, plain
from fiden.tracing.production import Production, production, span_tokens, tool_definitions
from fiden.tracing.span import Span, Trace
from fiden.tracing.tree import assign

SCHEMA_VERSION = "ATIF-v2.0"
NS = "ai.fiden"  # extensions namespace for what ATIF has no field for
RAINDROP_NS = "ai.raindrop"  # Raindrop's downloads keep their trace and event ids here
CATALOG_SOURCE = "atif.agent.tools"
OUTPUT_TYPES = ("text", "reasoning", "data", "image", "audio", "video", "document")
_HASHED = re.compile(r"^u_[0-9a-f]{16}$")
_ABSENT = "$absent"

# What fiden keeps but does not interpret, for the docs (docs/integrations/atif.md).
UNMAPPED = (
    "environments other than vcs (os, cwd, sandbox)",
    "agent metadata beyond name and model (version, role, system_instructions, skills, mcp_servers, subagents)",
    "canonical actions, approvals, citations, compaction, modified_fields and blob references",
    "steps copied from another trajectory (original_trajectory_id)",
    "session records, extension records, event_ids",
)


class ATIFError(ValueError):
    """Not an ATIF 2.0 trajectories document fiden reads; the message says what to do."""


# -- small helpers ---------------------------------------------------------------------------------


def _ts(t: float) -> str:
    """An RFC 3339 UTC timestamp, as short as the time allows (seconds, milliseconds or microseconds)."""
    when = dt.datetime.fromtimestamp(t, dt.UTC)
    if when.microsecond == 0:
        return when.strftime("%Y-%m-%dT%H:%M:%SZ")
    if when.microsecond % 1000 == 0:
        return when.strftime("%Y-%m-%dT%H:%M:%S.") + f"{when.microsecond // 1000:03d}Z"
    return when.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _time(value: Any) -> float:
    if not isinstance(value, str) or not value.strip():
        return 0.0
    text = value.strip().replace("Z", "+00:00").replace("z", "+00:00")
    m = re.match(r"^(.*T\d\d:\d\d:\d\d)\.(\d+)(.*)$", text)
    if m:  # Python reads at most 6 fractional digits
        text = f"{m.group(1)}.{(m.group(2) + '000000')[:6]}{m.group(3)}"
    try:
        when = dt.datetime.fromisoformat(text)
    except ValueError:
        return 0.0
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.UTC)
    return when.timestamp()


def _int(v: Any) -> int | None:
    """An integer field, read leniently: a number, or its decimal text (protojson quotes int64)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()):
        return int(v.strip())
    return None


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    if isinstance(v, str):
        try:
            x = float(v)
        except ValueError:
            return None
        return x if math.isfinite(x) else None
    return None


def _eq(a: Any, b: Any, key: str = "") -> bool:
    """Equal as ATIF means them: timestamps as instants, numbers as numbers, the rest exactly."""
    if key.endswith(("_time", "timestamp")) and isinstance(a, str) and isinstance(b, str):
        return abs(_time(a) - _time(b)) < 1e-6 and bool(_time(a)) == bool(_time(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k], k) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_eq(x, y, key) for x, y in zip(a, b, strict=True))
    if isinstance(a, str) != isinstance(b, str) and _int(a) is not None and _int(a) == _int(b):
        return True  # an integer and its decimal text (protojson writes int64 as a string)
    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)
    return type(a) is type(b) and a == b


def _diff(original: Mapping, base: Mapping, skip: Iterable[str] = ()) -> dict:
    """What `original` has that `base` (what fiden would write) does not: changed and extra keys, and
    under `$absent` the keys `base` has that `original` left out."""
    skip = set(skip)
    out = {k: copy.deepcopy(v) for k, v in original.items()
           if k not in skip and (k not in base or not _eq(base[k], v, k))}  # fmt: skip
    absent = [k for k in base if k not in original and k not in skip]
    if absent:
        out[_ABSENT] = absent
    return out


def _overlay(base: dict, left: Mapping | None) -> dict:
    if not left:
        return base
    for k, v in left.items():
        if k != _ABSENT:
            base[k] = copy.deepcopy(v)
    for k in left.get(_ABSENT) or []:
        base.pop(k, None)
    return base


def _strip_ext(obj: Mapping) -> tuple[dict, dict | None]:
    """(the object without fiden's extension, fiden's extension)."""
    obj = dict(obj)
    ext = obj.get("extensions")
    if not isinstance(ext, Mapping) or NS not in ext:
        return obj, None
    rest = {k: v for k, v in ext.items() if k != NS}
    if rest:
        obj["extensions"] = rest
    else:
        obj.pop("extensions")
    return obj, dict(ext[NS]) if isinstance(ext[NS], Mapping) else None


def _add_ext(obj: dict, data: Mapping) -> dict:
    if data:
        ext = obj.get("extensions") or {}
        obj["extensions"] = {**ext, NS: {**(ext.get(NS) or {}), **data}}
    return obj


# -- values: ATIF content parts <-> fiden values ----------------------------------------------------


def _obj(v: Any) -> dict:
    """`v` if it is an object, else an empty one (what a reader does with a malformed field)."""
    return v if isinstance(v, dict) else dict(v) if isinstance(v, Mapping) else {}


def _is_part(p: Any) -> bool:
    return isinstance(p, Mapping) and p.get("type") in OUTPUT_TYPES


def _parts_value(parts: Any) -> Any:
    """A span value from content parts (action markers left out): one text part is its text, one data
    part its object, anything else the list of parts."""
    if not isinstance(parts, list):
        return None
    parts = [
        dict(p)
        for p in parts
        if isinstance(p, Mapping) and p.get("type") != "action" and "action_id" not in p
    ]
    for p in parts:  # `type` is optional in events documents: inferred from the payload key
        if "type" not in p:
            p["type"] = next((k for k in ("text", "reasoning", "data") if k in p), "document")
    if not parts:
        return None
    if len(parts) == 1 and set(parts[0]) == {"type", "text"} and parts[0]["type"] == "text":
        return parts[0]["text"]
    if len(parts) == 1 and set(parts[0]) == {"type", "data"} and parts[0]["type"] == "data":
        return parts[0]["data"]
    return parts


def _value_parts(value: Any) -> list[dict]:
    """Content parts for a span value (the inverse of `_parts_value` where it has one)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [{"type": "text", "text": value}]
    if isinstance(value, Mapping):
        return [{"type": "data", "data": dict(value)}]
    if isinstance(value, list) and value and all(_is_part(p) for p in value):
        return [dict(p) for p in value]
    return [{"type": "data", "data": {"value": value}}]


def _error_text(err: Any, errored: Any = None) -> str | None:
    if isinstance(err, Mapping):
        text = err.get("message") or err.get("code")
        if text:
            return str(text)
        return "error"
    return "error" if errored is True else None


# -- metrics ---------------------------------------------------------------------------------------

_METRIC_USAGE = (("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"),
                 ("cache_read_tokens", "cache_read_input_tokens"), ("cache_write_tokens", "cache_write_input_tokens"),
                 ("reasoning_tokens", "reasoning_tokens"))  # fmt: skip


def _usage_from(metrics: Mapping | None) -> dict | None:
    if not isinstance(metrics, Mapping):
        return None
    out = {}
    for atif_key, fiden_key in _METRIC_USAGE:
        n = _int(metrics.get(atif_key))
        if n is not None:
            out[fiden_key] = n
    return out or None


def _metrics_of(s: Span) -> dict:
    m: dict[str, Any] = {}
    tokens = span_tokens(s.usage) if s.usage is not None else None
    if tokens:
        m.update(tokens)
    cost = s.attrs.get("cost_usd")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost >= 0:
        m["cost_usd"] = float(cost)
        if isinstance(s.attrs.get("cost_source"), str):
            m["cost_source"] = s.attrs["cost_source"]
    if isinstance(s.attrs.get("response_id"), str):
        m["response_id"] = s.attrs["response_id"]
    return m


# -- reading ---------------------------------------------------------------------------------------


@dataclass
class _Doc:
    sessions: dict[str, dict] = field(default_factory=dict)
    trajs: dict[str, dict] = field(default_factory=dict)
    steps: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    exts: dict[str | None, list[dict]] = field(default_factory=lambda: defaultdict(list))
    session_exts: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    pending: dict[str, dict] = field(default_factory=dict)  # span id -> fields ai.fiden restores


def is_atif(first: Any) -> bool:
    """Whether a file whose first JSON object is `first` is an ATIF document (any version)."""
    if not isinstance(first, Mapping):
        return False
    meta = first.get("meta")
    if first.get("type") == "meta" and isinstance(meta, Mapping):
        return str(meta.get("schema_version") or "").startswith("ATIF-")
    return str(first.get("schema_version") or "").startswith("ATIF-v1") and "steps" in first


def _document(records: list[Any]) -> _Doc:
    rows = [r for r in records if isinstance(r, Mapping)]
    if not rows:
        raise ATIFError("not an ATIF document: no records")
    first = rows[0]
    if str(first.get("schema_version") or "").startswith("ATIF-v1"):
        raise ATIFError(f"an {first['schema_version']} trajectory: upgrade it to ATIF 2.0 first with "
                        "`atif convert FILE -o FILE.atif.jsonl` (pip install atif)")  # fmt: skip
    meta = first.get("meta") if first.get("type") == "meta" else None
    if not isinstance(meta, Mapping):
        raise ATIFError("not an ATIF 2.0 document: line 1 must be a meta record")
    version = str(meta.get("schema_version") or "")
    if not version.startswith("ATIF-v2."):
        raise ATIFError(f"schema_version {version!r}: fiden reads ATIF 2.x (upgrade with `atif convert`)")
    if meta.get("document_type") == "events":
        raise ATIFError("an ATIF events stream (.atif-e.jsonl): consolidate it into a trajectories "
                        "document first, `atif convert FILE -o FILE.atif.jsonl` (pip install atif)")  # fmt: skip
    if meta.get("document_type") != "trajectories":
        raise ATIFError(f'document_type {meta.get("document_type")!r}: expected "trajectories"')
    doc = _Doc()
    for r in rows[1:]:
        kind = r.get("type")
        if kind == "session" and isinstance(r.get("session"), Mapping) and r.get("session_id"):
            doc.sessions[str(r["session_id"])] = dict(r)
        elif kind == "trajectory" and isinstance(r.get("trajectory"), Mapping) and r.get("trajectory_id"):
            doc.trajs[str(r["trajectory_id"])] = dict(r)
        elif kind == "step" and isinstance(r.get("step"), Mapping) and r.get("trajectory_id"):
            doc.steps[str(r["trajectory_id"])].append(dict(r))
        elif kind == "extension" and isinstance(r.get("extension"), Mapping):
            if r.get("trajectory_id"):
                doc.exts[str(r["trajectory_id"])].append(dict(r))
            elif r.get("session_id"):
                doc.session_exts[str(r["session_id"])].append(dict(r))
            else:
                doc.exts[None].append(dict(r))
        # unknown record types are skipped (Universal Reader Requirements, 4)
    for tid in doc.steps:
        if tid not in doc.trajs:  # steps of a trajectory with no trajectory record: one with no metadata
            doc.trajs[tid] = {"type": "trajectory", "trajectory_id": tid, "trajectory": {}}
            sid = next((s.get("session_id") for s in doc.steps[tid] if s.get("session_id")), None)
            if sid:
                doc.trajs[tid]["session_id"] = sid
    return doc


@dataclass
class _Ctx:
    """What span building needs about the trajectory it is in."""

    tid: str
    idp: str  # span id prefix: "" for a trace's own trajectory, "<trajectory_id>/" for a subagent's
    anchor: str | None  # the span the trajectory's top-level spans hang under
    model: str | None  # the agent's model, the default of every agent step
    catalog: list[dict] | None  # agent.tools


def _step_id(rec: Mapping) -> int:
    return _int((rec.get("step") or {}).get("step_id")) or 0


def _llm_span(st: Mapping, ctx: _Ctx, actions: list[Span]) -> Span:
    model = (st.get("model") or {}).get("name") or ctx.model
    start = _time(st.get("start_time"))
    end = _time(st.get("end_time")) or start
    metrics = _obj(st.get("metrics"))
    duration = _num(metrics.get("duration_ms"))
    if duration is not None and start:
        end = start + duration / 1000
    s = Span(
        span_id=f"{ctx.idp}step-{_step_id({'step': st})}",
        parent_id=ctx.anchor,
        name=str(model or st.get("agent_name") or "model"),
        kind="llm",
        output=encode(_parts_value(st.get("content")), max_str=None),
        error=_error_text(st.get("error")) if st.get("error") is not None else None,
        start=start,
        end=max(end, start),
    )
    attrs: dict[str, Any] = {}
    if model:
        attrs["model"] = str(model)
    if st.get("stop_reason"):
        attrs["finish_reason"] = str(st["stop_reason"])
    if usage := _usage_from(metrics):
        attrs["usage"] = encode(usage)
    if (cost := _num(metrics.get("cost_usd"))) is not None:
        attrs["cost_usd"] = cost
        if metrics.get("cost_source"):
            attrs["cost_source"] = str(metrics["cost_source"])
    if metrics.get("response_id"):
        attrs["response_id"] = str(metrics["response_id"])
    if st.get("agent_name"):
        attrs["component"] = str(st["agent_name"])
    if ctx.catalog is not None:
        attrs["tools"] = encode(ctx.catalog)
        attrs["tools_source"] = CATALOG_SOURCE
    if s.error:
        attrs["status"] = "error"
    s.set(attrs)
    return s


def _message_span(st: Mapping, ctx: _Ctx) -> Span:
    start = _time(st.get("start_time"))
    return Span(
        span_id=f"{ctx.idp}step-{_step_id({'step': st})}",
        parent_id=ctx.anchor,
        name=str(st.get("source") or "message"),
        kind="component",
        output=encode(_parts_value(st.get("content")), max_str=None),
        error=_error_text(st.get("error")) if st.get("error") is not None else None,
        start=start,
        end=max(_time(st.get("end_time")) or start, start),
        attrs={"atif.source": str(st.get("source") or "")},
    )


def _action_span(a: Mapping, ctx: _Ctx, step_start: float, step_end: float) -> Span:
    start = _time(a.get("start_time")) or step_start
    end = _time(a.get("end_time")) or step_end or start
    kind = "tool" if a.get("type") in (None, "tool") else "component"
    parent = f"{ctx.idp}{a['parent_action_id']}" if a.get("parent_action_id") else ctx.anchor
    s = Span(
        span_id=f"{ctx.idp}{a.get('action_id')}",
        parent_id=parent,
        name=str(a.get("name") or "action"),
        kind=kind,
        inputs=encode(a["arguments"], max_str=None) if "arguments" in a else None,
        output=encode(_parts_value(a.get("output")), max_str=None),
        error=_error_text(a.get("error"), a.get("errored"))
        if (a.get("error") is not None or a.get("errored"))
        else None,
        start=start,
        end=max(end, start),
    )
    attrs: dict[str, Any] = {}
    if s.error:
        attrs["status"] = "error"
        if isinstance(a.get("error"), Mapping) and a["error"].get("code") and a["error"].get("message"):
            attrs["error_type"] = str(a["error"]["code"])
    if isinstance(a.get("model"), Mapping) and a["model"].get("name"):
        attrs["model"] = str(a["model"]["name"])
    if usage := _usage_from(a.get("metrics")):
        attrs["usage"] = encode(usage)
    if isinstance(a.get("metrics"), Mapping) and (cost := _num(a["metrics"].get("cost_usd"))) is not None:
        attrs["cost_usd"] = cost
    s.set(attrs)
    return s


def _place(s: Span, **at: Any) -> None:
    s.attrs.setdefault("atif", {})["at"] = at


def _keep(s: Span, original: Mapping, base: Mapping, skip: Iterable[str] = ()) -> None:
    left = _diff(original, base, skip)
    if left:
        s.attrs.setdefault("atif", {})["keep"] = left


def _pend(doc: _Doc, s: Span, ext: Mapping | None) -> Span:
    """Note the fields fiden's extension restores on `s` (applied once the trace is whole)."""
    if ext and isinstance(ext.get("span"), Mapping):
        doc.pending[s.span_id] = dict(ext["span"])
    return s


def _trajectory_spans(doc: _Doc, tid: str, ctx: _Ctx, spans: list[Span], depth: int = 0) -> dict[str, Any]:
    """The spans of one trajectory (and its subagents'), appended to `spans`; returns its input,
    output, the steps kept aside and what its first user step kept."""
    rec = doc.trajs[tid]
    steps = sorted(doc.steps.get(tid, []), key=_step_id)
    copied = [r for r in steps if (r.get("step") or {}).get("original_trajectory_id")]
    native = [r for r in steps if r not in copied]
    out: dict[str, Any] = {"inputs": None, "output": None, "copied": copied, "input_step": None}
    action_spans: dict[str, Span] = {}
    for i, r in enumerate(native):
        raw, fext = _strip_ext(r["step"])
        source = raw.get("source")
        if i == 0 and source == "user" and not raw.get("actions"):
            out["inputs"] = _parts_value(raw.get("content"))
            base = _input_step(out["inputs"], _step_id(r))
            out["input_step"] = _diff(raw, base) or None
            continue
        if source != "agent":
            s = _message_span(raw, ctx)
            _place(s, step=_step_id(r))
            _keep(s, raw, _message_step(s, _step_id(r)))
            spans.append(_pend(doc, s, fext))
            continue
        acts: list[Span] = []
        step_start, step_end = _time(raw.get("start_time")), _time(raw.get("end_time"))
        for j, a in enumerate(raw.get("actions") or []):
            if not isinstance(a, Mapping) or not a.get("action_id"):
                continue
            a_raw, a_ext = _strip_ext(a)
            sa = _action_span(a_raw, ctx, step_start, step_end)
            _place(sa, step=_step_id(r), index=j)
            parent_local = _local_parent(sa, ctx)
            _keep(sa, a_raw, _base_action(sa, ctx.idp, parent_local))
            sa = _pend(doc, sa, a_ext)
            acts.append(sa)
            action_spans[str(a.get("action_id"))] = sa
        if fext and fext.get("bare"):
            spans.extend(acts)
            continue
        s = _llm_span(raw, ctx, acts)
        _place(s, step=_step_id(r))
        ids = {str(a.get("action_id")) for a in raw.get("actions") or [] if isinstance(a, Mapping)}
        direct = [a for a in acts if _local(a.parent_id or "") not in ids or a.parent_id == ctx.anchor]
        _keep(s, raw, _base_step(s, _step_id(r), direct, ctx.model, ctx.catalog), skip=("actions",))
        spans.append(_pend(doc, s, fext))
        spans.extend(acts)
        if (value := _parts_value(raw.get("content"))) is not None:
            out["output"] = value
    # subagents: an agent span under the action that started each
    for child, crec in doc.trajs.items():
        ctr = crec.get("trajectory") or {}
        if ctr.get("parent_trajectory_id") != tid or ctr.get("parent_reason") != "subagent" or depth > 20:
            continue
        spans.extend(_subagent(doc, child, ctx, action_spans, depth))
    out["record"] = rec
    return out


def _local_parent(s: Span, ctx: _Ctx) -> str | None:
    if s.parent_id and s.parent_id != ctx.anchor and s.parent_id.startswith(ctx.idp):
        return s.parent_id[len(ctx.idp) :]
    return None


def _spawner(doc: _Doc, child: str, ctx: _Ctx, action_spans: dict[str, Span]) -> str | None:
    ctr = doc.trajs[child].get("trajectory") or {}
    if ctr.get("parent_action_id") and str(ctr["parent_action_id"]) in action_spans:
        return action_spans[str(ctr["parent_action_id"])].span_id
    for aid, sp in action_spans.items():  # a canonical subagent action naming the child
        raw = next((a for r in doc.steps.get(ctx.tid, []) for a in (r.get("step") or {}).get("actions") or []
                    if isinstance(a, Mapping) and str(a.get("action_id")) == aid), {})  # fmt: skip
        if child in json.dumps(raw.get("canonical") or {}, default=str):
            return sp.span_id
    return ctx.anchor


def _subagent(doc: _Doc, child: str, parent: _Ctx, action_spans: dict[str, Span], depth: int) -> list[Span]:
    crec = doc.trajs[child]
    raw_tr, fext = _strip_ext(crec.get("trajectory") or {})
    agent = _obj(raw_tr.get("agent"))
    cctx = _Ctx(child, f"{child}/", child, (agent.get("model") or {}).get("name"),
                tool_definitions(agent["tools"]) if "tools" in agent else None)  # fmt: skip
    inner: list[Span] = []
    info = _trajectory_spans(doc, child, cctx, inner, depth + 1)
    start = _time(raw_tr.get("start_time")) or min((s.start for s in inner if s.start), default=0.0)
    end = _time(raw_tr.get("end_time")) or max((s.end for s in inner), default=start)
    name = str(agent.get("name") or child)
    s = Span(span_id=child, parent_id=_spawner(doc, child, parent, action_spans), name=name, kind="agent",
             inputs=encode(info["inputs"], max_str=None), output=encode(info["output"], max_str=None),
             error=_traj_error(raw_tr), start=start, end=max(end, start))  # fmt: skip
    s.set({"component": name, **({"status": "error"} if s.error else {})})
    info_keep = {"trajectory_id": child, "session_id": crec.get("session_id"), "copied": info["copied"],
                 "input_step": info["input_step"], "extensions": doc.exts.get(child, [])}  # fmt: skip
    base = _base_trajectory_body(_SubTrace(s, inner), production=Production(), meta={})
    base.update(_rollups([r["step"] for r in doc.steps.get(child, [])], s.start, s.end))
    keep = _diff(_no_identifier(raw_tr), base)
    s.attrs["atif"] = {
        "subagent": {k: v for k, v in info_keep.items() if v},
        **({"keep": keep} if keep else {}),
    }
    return [_pend(doc, s, fext), *inner]


def _traj_error(tr: Mapping) -> str | None:
    if tr.get("status") == "failed" or tr.get("error") is not None:
        return _error_text(tr.get("error")) if tr.get("error") is not None else "failed"
    return None


def _no_identifier(tr: Mapping) -> dict:
    """The trajectory without its principal's identifier: the user id is the trace's own (hashed by
    default) and is never kept a second time."""
    tr = copy.deepcopy(dict(tr))
    p = tr.get("principal")
    if isinstance(p, Mapping):
        p = {k: v for k, v in p.items() if k != "identifier"}
        if p:
            tr["principal"] = p
        else:
            tr.pop("principal")
    return tr


def _production_from(tr: Mapping, session: Mapping | None) -> Production:
    found: dict[str, Any] = {}
    for holder in (tr, (session or {}).get("session") or {}):
        p = holder.get("principal") if isinstance(holder, Mapping) else None
        if isinstance(p, Mapping) and p.get("identifier") and "user" not in found:
            found["user"] = str(p["identifier"])
            found["user_id"] = "hashed" if _HASHED.match(found["user"]) else "raw"
    for env in tr.get("environments") or []:
        vcs = env.get("vcs") if isinstance(env, Mapping) else None
        if isinstance(vcs, Mapping):
            for k, f in (("commit", "commit"), ("branch", "branch"), ("dirty", "dirty")):
                if vcs.get(k) is not None and f not in found:
                    found[f] = vcs[k]
    return Production.from_dict(found)


def from_atif(records: list[Any]) -> list[Trace]:
    """Traces from the records of an ATIF 2.0 `trajectories` document (`ATIFError` for anything
    else): one per trajectory that is not a subagent's."""
    doc = _document(records)
    traces = []
    for tid, rec in doc.trajs.items():
        raw_tr, fext = _strip_ext(rec.get("trajectory") or {})
        if raw_tr.get("parent_reason") == "subagent" and raw_tr.get("parent_trajectory_id") in doc.trajs:
            continue
        traces.append(_trace(doc, tid, rec, raw_tr, fext))
    return sorted(traces, key=lambda t: t.start)


def _trace(doc: _Doc, tid: str, rec: Mapping, raw_tr: Mapping, fext: Mapping | None) -> Trace:
    agent = _obj(raw_tr.get("agent"))
    ctx = _Ctx(tid, "", None, (agent.get("model") or {}).get("name"),
               tool_definitions(agent["tools"]) if "tools" in agent else None)  # fmt: skip
    spans: list[Span] = []
    info = _trajectory_spans(doc, tid, ctx, spans)
    sid = rec.get("session_id")
    session = doc.sessions.get(str(sid)) if sid else None
    ctx_prod = _production_from(raw_tr, session)
    meta: dict[str, Any] = {"source": "atif"}
    if sid:
        meta["session"] = str(sid)
        meta["group"] = f"atif-session:{sid}"
        ctx_prod.session = str(sid)
    rd = (
        (raw_tr.get("extensions") or {}).get(RAINDROP_NS)
        if isinstance(raw_tr.get("extensions"), Mapping)
        else None
    )
    if isinstance(rd, Mapping):  # a Raindrop download: `fiden push raindrop` writes back to its events
        meta["source"] = "raindrop"
        meta["raindrop"] = {k: rd[k] for k in ("trace_id", "event_ids") if rd.get(k)}
        if isinstance(rd.get("event_ids"), list) and rd["event_ids"]:  # where `fiden push raindrop` writes
            meta["container"] = ",".join(str(e) for e in rd["event_ids"])
    if ctx_prod.to_dict():
        meta["production"] = ctx_prod.to_dict()
    if raw_tr.get("status") == "cancelled":
        meta["cancelled"] = True
    start = _time(raw_tr.get("start_time")) or min((s.start for s in spans if s.start), default=0.0)
    end = _time(raw_tr.get("end_time")) or max((s.end for s in spans), default=start)
    t = Trace(trace_id=tid, name=str(agent.get("name") or "trajectory"), inputs=encode(info["inputs"], max_str=None),
              output=encode(info["output"], max_str=None), error=_traj_error(raw_tr), start=start,
              end=max(end, start), spans=spans, meta=meta)  # fmt: skip
    keep: dict[str, Any] = {}
    base = _base_trajectory_body(t, _anonymous(ctx_prod), meta)
    base.update(_rollups([r["step"] for r in doc.steps.get(tid, [])], t.start, t.end))
    left = _diff(_no_identifier(raw_tr), base)
    if left:
        keep["trajectory"] = left
    for key, value in (("input_step", info["input_step"]), ("copied", info["copied"]),
                       ("extensions", doc.exts.get(tid, []) + doc.exts.get(None, [])),
                       ("session_extensions", doc.session_exts.get(str(sid), []) if sid else [])):  # fmt: skip
        if value:
            keep[key] = value
    if session is not None:
        s_raw = copy.deepcopy(session)
        s_raw["session"] = _no_identifier(s_raw.get("session") or {})
        keep["session"] = s_raw
    if keep:
        t.meta["atif"] = keep
    assign(t)
    return _restore(t, doc.pending, fext.get("trace") if fext else None)


def _restore(t: Trace, pending: Mapping[str, Mapping], ext: Mapping | None) -> Trace:
    """Put back what fiden's extensions say a trace had: its root span (which the trajectory is),
    each span's fields, the spans' order and the trace's own fields."""
    ext = dict(ext) if isinstance(ext, Mapping) else {}
    root = ext.pop("root", None)
    order = ext.pop("order", None)
    spans = list(t.spans)
    if isinstance(root, Mapping):
        r = Span.from_dict(dict(root))
        for x in spans:
            if x.parent_id is None:
                x.parent_id = r.span_id
        spans.insert(0, r)
    spans = [
        Span.from_dict({**x.to_dict(), **pending[x.span_id]}) if x.span_id in pending else x for x in spans
    ]
    if isinstance(order, list):
        rank = {sid: i for i, sid in enumerate(order)}
        spans.sort(key=lambda x: rank.get(x.span_id, len(rank)))
    t.spans = spans
    if ext:
        t = Trace.from_dict({**t.to_dict(), **ext, "spans": [x.to_dict() for x in t.spans]})
    return t


# -- writing ---------------------------------------------------------------------------------------


def _anonymous(p: Production) -> Production:
    return Production.from_dict({k: v for k, v in p.to_dict().items() if k not in ("user", "user_id")})


def _input_step(value: Any, step_id: int) -> dict:
    return {"step_id": step_id, "source": "user", "content": _value_parts(value)}


def _times(obj: dict, start: float, end: float) -> None:
    if start:
        obj["start_time"] = _ts(start)
    if end:
        obj["end_time"] = _ts(end)


def _message_step(s: Span, step_id: int) -> dict:
    st: dict[str, Any] = {"step_id": step_id, "source": s.attrs.get("atif.source") or s.name}
    _times(st, s.start, s.end)
    if parts := _value_parts(plain(s.output)):
        st["content"] = parts
    if s.error:
        st["error"] = {"message": s.error}
    return st


def _base_step(s: Span, step_id: int, actions: list[Span], default_model: str | None,
               catalog: list[dict] | None) -> dict:  # fmt: skip
    """The agent step fiden writes for a model-call span and the actions it made (without `actions`,
    which `_base_action` writes one by one)."""
    st: dict[str, Any] = {"step_id": step_id, "source": "agent"}
    _times(st, s.start, s.end)
    if s.model and s.model != default_model:
        st["model"] = {"name": s.model}
    content = _value_parts(plain(s.output)) + [
        {"type": "action", "action_id": _local(a.span_id)} for a in actions
    ]
    if content:
        st["content"] = content
    if s.error:
        st["error"] = {"message": s.error}
    if s.finish_reason:
        st["stop_reason"] = s.finish_reason
    m = _metrics_of(s)
    if s.start and s.end > s.start:
        m["duration_ms"] = round((s.end - s.start) * 1000, 3)
    if m:
        st["metrics"] = m
    return st


def _local(span_id: str) -> str:
    """An action id from a span id (a subagent's spans are `<trajectory_id>/<action_id>`)."""
    return span_id.rsplit("/", 1)[-1]


def _base_action(s: Span, idp: str, parent_local: str | None) -> dict:
    aid = s.span_id[len(idp) :] if idp and s.span_id.startswith(idp) else s.span_id
    a: dict[str, Any] = {"action_id": aid, "type": "tool" if s.kind in ("tool", "retriever") else "internal",
                         "name": s.name}  # fmt: skip
    if parent_local:
        a["parent_action_id"] = parent_local
    if s.inputs is not None:
        args = plain(s.inputs)
        a["arguments"] = args if isinstance(args, dict) else {"input": args}
    if parts := _value_parts(plain(s.output)):
        a["output"] = parts
    if s.error:
        a["errored"] = True
        a["error"] = {"message": s.error, **({"code": s.error_type} if s.error_type else {})}
    elif s.status == "error":
        a["errored"] = True
    if s.model:
        a["model"] = {"name": s.model}
    if m := _metrics_of(s):
        a["metrics"] = m
    _times(a, s.start, s.end)
    return a


@dataclass
class _SubTrace:
    """A subagent's agent span and its spans, shaped like a trace for `_base_trajectory_body`."""

    span: Span
    spans: list[Span]

    @property
    def name(self) -> str:
        return self.span.name

    @property
    def error(self) -> str | None:
        return self.span.error

    @property
    def start(self) -> float:
        return self.span.start

    @property
    def end(self) -> float:
        return self.span.end

    @property
    def inputs(self) -> Any:
        return self.span.inputs


def _dominant_model(spans: list[Span]) -> str | None:
    counted = Counter(s.model for s in spans if s.kind == "llm" and s.model)
    return counted.most_common(1)[0][0] if counted else None


def _base_trajectory_body(t: Any, production: Production, meta: Mapping) -> dict:
    """The trajectory object fiden writes for a trace (or a subagent), without rollups."""
    model = _dominant_model(t.spans)
    tr: dict[str, Any] = {"agent": {"name": t.name, **({"model": {"name": model}} if model else {})}}
    if t.error:
        tr["status"] = "failed"
        tr["error"] = {"message": t.error}
    elif meta.get("cancelled"):
        tr["status"] = "cancelled"
    else:
        tr["status"] = "completed"
    _times(tr, t.start, t.end)
    if production.user:
        tr["principal"] = {"identifier": production.user}
    vcs = {k: v for k, v in (("commit", production.commit), ("branch", production.branch),
                             ("dirty", production.dirty)) if v is not None}  # fmt: skip
    if vcs:
        tr["environments"] = [{"vcs": {"system": "git", **vcs}}]
    return tr


def _rollups(steps: Sequence[Mapping], start: float, end: float) -> dict:
    """`step_count`, `first_step_id` and `final_metrics` over a trajectory's steps, as the spec's
    rollup rules say (a call is an agent step with metrics, content or a stop reason, or an action
    with metrics; the cost total only when every call is priced)."""
    ids = [n for st in steps if (n := _int(st.get("step_id"))) is not None]
    out: dict[str, Any] = {"step_count": len(steps)}
    if ids:
        out["first_step_id"] = min(ids)
    fm: dict[str, Any] = {"total_steps": len(steps)}
    sums: dict[str, int] = {}
    costs: list[float] = []
    calls, priced = 0, True
    for st in steps:
        m = st.get("metrics") if isinstance(st.get("metrics"), Mapping) else None
        has_text = any(isinstance(p, Mapping) and p.get("type") != "action" for p in st.get("content") or [])
        holders = []
        if m is not None or (st.get("source") == "agent" and (has_text or st.get("stop_reason"))):
            holders.append(m or {})
        holders += [a["metrics"] for a in st.get("actions") or []
                    if isinstance(a, Mapping) and isinstance(a.get("metrics"), Mapping)]  # fmt: skip
        for h in holders:
            calls += 1
            c = _num(h.get("cost_usd"))
            priced &= c is not None
            if c is not None:
                costs.append(c)
            for k in (
                "input_tokens",
                "output_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "reasoning_tokens",
            ):
                if (n := _int(h.get(k))) is not None:
                    sums[k] = sums.get(k, 0) + n
    fm.update({f"total_{k}": v for k, v in sums.items()})
    if calls:
        fm["total_llm_calls"] = calls
    if calls and priced:
        fm["total_cost_usd"] = round(sum(costs), 10)
    if start and end >= start:
        fm["total_duration_ms"] = round((end - start) * 1000, 3)
    out["final_metrics"] = fm
    return out


def _tree(spans: list[Span]) -> dict[str | None, list[Span]]:
    ids = {s.span_id for s in spans}
    children: dict[str | None, list[Span]] = defaultdict(list)
    for s in spans:
        children[s.parent_id if s.parent_id in ids else None].append(s)
    return children


def _at(s: Span) -> Mapping:
    at = (s.attrs.get("atif") or {}).get("at") if isinstance(s.attrs.get("atif"), Mapping) else None
    return at if isinstance(at, Mapping) else {}


def _is_subagent(s: Span) -> bool:
    a = s.attrs.get("atif")
    return isinstance(a, Mapping) and isinstance(a.get("subagent"), Mapping)


def _group(
    children: Mapping[str | None, list[Span]], anchor: str | None
) -> list[tuple[Span | None, list[Span]]]:
    """A trajectory's spans as steps, [(the step's span, or None for a bare agent step; its actions)].
    Spans read from ATIF say where they were; others are grouped by rule: a model call opens a step
    and the spans after it, with everything under them, are its actions. Subagents are left out (they
    are trajectories of their own)."""

    def below(s: Span) -> list[Span]:
        out = []
        for c in sorted(children.get(s.span_id, []), key=lambda x: (x.start, x.end)):
            if not _is_subagent(c):
                out += [c, *below(c)]
        return out

    top = [s for s in sorted(children.get(anchor, []), key=lambda x: (x.start, x.end)) if not _is_subagent(s)]
    if top and all(_at(s) for s in top):  # read from ATIF: as it was
        steps: dict[int, tuple[Span | None, list[Span]]] = {}
        for s in [x for t in top for x in (t, *below(t))]:
            n = _int(_at(s).get("step")) or 0
            head, acts = steps.get(n, (None, []))
            steps[n] = (s, acts) if "index" not in _at(s) else (head, [*acts, s])
        return [
            (h, sorted(a, key=lambda x: _int(_at(x).get("index")) or 0))
            for _, (h, a) in sorted(steps.items())
        ]
    out: list[tuple[Span | None, list[Span]]] = []
    for s in top:
        if s.kind == "llm":
            out.append((s, below(s)))
        elif "atif.source" in s.attrs:
            out.append((s, []))
        else:
            if not out or out[-1][0] is None or out[-1][0].kind != "llm":
                out.append((None, []))
            out[-1][1].extend([s, *below(s)])
    return out


@dataclass
class _Writer:
    where: dict[str, tuple[dict, str]] = field(
        default_factory=dict
    )  # span id -> (its record object, id read back)


def _trajectory(w: _Writer, t: Any, tid: str, idp: str, anchor: str | None, spans: list[Span], sid: str | None,
                prod: Production, meta: Mapping, keep: Mapping) -> list[dict]:  # fmt: skip
    """The trajectory and step records of one trajectory (a trace, or a subagent's), then its
    subagents'; `keep` is what reading it kept aside (`meta["atif"]`, or a subagent span's)."""
    tkeep = keep.get("trajectory") if isinstance(keep.get("trajectory"), Mapping) else None
    body = _base_trajectory_body(t, _anonymous(prod), meta)
    _overlay(body, tkeep)
    agent = _obj(body.get("agent"))
    default_model = (agent.get("model") or {}).get("name")
    catalog = tool_definitions(agent["tools"]) if "tools" in agent else None
    children = _tree(spans)
    steps: list[dict] = []
    inputs = plain(t.inputs)
    used: set[int] = set()
    if inputs is not None or keep.get("input_step"):
        steps.append(_overlay(_input_step(inputs, 1), keep.get("input_step")))
        used.add(_int(steps[0].get("step_id")) or 1)
    n = max(used, default=0) + 1
    for head, acts in _group(children, anchor):
        step_id = _int(_at(head).get("step")) if head is not None else None
        if step_id is None or step_id in used:
            while n in used:
                n += 1
            step_id = n
        used.add(step_id)
        n = max(n, step_id + 1)
        ids = {a.span_id for a in acts}
        actions = []
        for a in acts:
            parent_local = _local(a.parent_id) if a.parent_id in ids else None
            obj = _overlay(_base_action(a, idp, parent_local), _span_keep(a))
            w.where[a.span_id] = (obj, f"{idp}{obj.get('action_id')}")
            actions.append(obj)
        if head is None:
            st: dict[str, Any] = {"step_id": step_id, "source": "agent",
                                  "content": [{"type": "action", "action_id": x["action_id"]} for x in actions]}  # fmt: skip
            _times(st, min((a.start for a in acts), default=0.0), max((a.end for a in acts), default=0.0))
            _add_ext(st, {"bare": True})  # no model call of its own: read back as its actions only
        elif head.kind == "llm":
            direct = [a for a in acts if a.parent_id not in ids]
            st = _overlay(_base_step(head, step_id, direct, default_model, catalog), _span_keep(head))
        else:
            st = _overlay(_message_step(head, step_id), _span_keep(head))
        if actions:
            st["actions"] = actions
        if head is not None:
            w.where[head.span_id] = (st, f"{idp}step-{step_id}")
        steps.append(st)
    steps += [copy.deepcopy(dict(c.get("step") or {})) for c in keep.get("copied") or []]
    steps.sort(key=lambda x: _int(x.get("step_id")) or 0)
    body.update(_rollups(steps, t.start, t.end))
    _overlay(body, tkeep)  # again: what the original said of its rollups wins
    if prod.user:
        body["principal"] = {**(body.get("principal") or {}), "identifier": prod.user}
    env = {"session_id": sid} if sid else {}
    out = [{"type": "trajectory", **env, "trajectory_id": tid, "trajectory": body}]
    out += [{"type": "step", **env, "trajectory_id": tid, "step": st} for st in steps]
    out += [copy.deepcopy(dict(x)) for x in keep.get("extensions") or []]
    for s in spans:  # subagents: child trajectories after their parent, nearest first
        if not _is_subagent(s) or _owner(s, anchor, spans) != anchor:
            continue
        sub = s.attrs["atif"]["subagent"]
        ctid = str(sub.get("trajectory_id") or s.span_id)
        inner = [x for x in spans if _inside(x, s.span_id, spans)]
        w.where[s.span_id] = (None, ctid)  # type: ignore[assignment]  # the body, filled in below
        part = _trajectory(w, _SubTrace(s, inner), ctid, f"{ctid}/", s.span_id, [s, *inner], sub.get("session_id"),
                           Production(), {}, {**sub, "trajectory": _span_keep(s)})  # fmt: skip
        w.where[s.span_id] = (part[0]["trajectory"], ctid)
        out += part
    return out


def _span_keep(s: Span) -> Mapping | None:
    a = s.attrs.get("atif")
    return a.get("keep") if isinstance(a, Mapping) and isinstance(a.get("keep"), Mapping) else None


def _inside(s: Span, root: str, spans: list[Span]) -> bool:
    by = {x.span_id: x for x in spans}
    p, seen = s.parent_id, set()
    while p and p not in seen:
        if p == root:
            return True
        seen.add(p)
        p = by[p].parent_id if p in by else None
    return False


def _owner(s: Span, anchor: str | None, spans: list[Span]) -> str | None:
    """The trajectory (its anchor span, None for the trace's own) a span belongs to: its nearest
    subagent ancestor."""
    by = {x.span_id: x for x in spans}
    p, seen = s.parent_id, set()
    while p and p not in seen:
        if p == anchor or (p in by and _is_subagent(by[p])):
            return p
        seen.add(p)
        p = by[p].parent_id if p in by else None
    return None


def _root(t: Trace) -> Span | None:
    """The span the whole trace is, when it has one (the SDK's agent span around a run): the
    trajectory itself, not a step of it."""
    tops = [s for s in t.spans if s.parent_id is None or s.parent_id not in {x.span_id for x in t.spans}]
    if len(tops) != 1 or len(t.spans) < 2:
        return None
    r = tops[0]
    return r if r.kind not in ("llm", "tool", "retriever") and not _at(r) and not _is_subagent(r) else None


def _span_diff(mine: Mapping, theirs: Mapping) -> dict:
    out = {}
    for k in set(mine) | set(theirs):
        a, b = mine.get(k), theirs.get(k)
        near = isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) < 1e-6
        if k in ("start", "end") and near:
            continue
        if not _eq(a, b, k):
            out[k] = copy.deepcopy(a)
    return out


def _export(t: Trace) -> list[dict]:
    """The records of one trace, with fiden's extension carrying what the standard fields do not."""
    keep = _obj((t.meta or {}).get("atif"))
    prod = production(t)
    sid = (t.meta or {}).get("session") or prod.session
    root = _root(t)
    w = _Writer()
    records = _trajectory(w, t, t.trace_id, "", root.span_id if root else None, t.spans, sid, prod, t.meta or {},
                          keep)  # fmt: skip
    if isinstance(keep.get("session"), Mapping):
        records.insert(0, copy.deepcopy(dict(keep["session"])))
        s = records[0].get("session")
        if isinstance(s, dict) and isinstance(s.get("principal"), dict) and prod.user:
            s["principal"]["identifier"] = prod.user
    records += [copy.deepcopy(dict(x)) for x in keep.get("session_extensions") or []]
    # read the records back and say, in fiden's extension, what that misses
    doc = [{"type": "meta", "meta": {"schema_version": SCHEMA_VERSION, "document_type": "trajectories"}}]
    back = next((b for b in from_atif(doc + copy.deepcopy(records)) if b.trace_id == t.trace_id), None)
    text: dict[str, Any] = {}
    if back is None:
        return records
    if root is not None:
        text["root"] = root.to_dict()
        back = _restore(back, {}, {"root": text["root"]})
    by_back = {x.span_id: x for x in back.spans}
    fixed: dict[str, str] = {}  # id read back -> the span's own id
    for s in t.spans:
        if root is not None and s is root:
            continue
        obj, bid = w.where.get(s.span_id, (None, None))
        got = by_back.get(bid) if bid else None
        if obj is None or got is None:
            continue
        diff = _span_diff(s.to_dict(), got.to_dict())
        if diff:
            _add_ext(obj, {"span": diff})
        fixed[got.span_id] = s.span_id
    mine_order = [s.span_id for s in t.spans]
    back_order = [fixed.get(x.span_id, x.span_id) for x in back.spans]
    if mine_order != back_order:
        text["order"] = mine_order
    mine = {k: v for k, v in t.to_dict().items() if k not in ("spans", "blobs")}
    theirs = {k: v for k, v in back.to_dict().items() if k not in ("spans", "blobs")}
    fields = _span_diff(mine, theirs)
    if isinstance(fields.get("meta"), dict):
        p = fields["meta"].get("production")
        if isinstance(p, dict) and p.get("user_id") == "raw":  # a raw user id is not written a second time
            fields["meta"]["production"] = {k: v for k, v in p.items() if k not in ("user", "user_id")}
    text.update(fields)
    if text:
        _add_ext(records[1 if records[0].get("type") == "session" else 0]["trajectory"], {"trace": text})
    return records


def to_atif(traces: Iterable[Trace], *, create_time: float | None = None) -> list[dict]:
    """An ATIF 2.0 `trajectories` document (its records, the meta record first) for `traces`."""
    import time

    meta = {"schema_version": SCHEMA_VERSION, "document_type": "trajectories",
            "create_time": _ts(create_time if create_time is not None else time.time())}  # fmt: skip
    head: list[dict] = [{"type": "meta", "meta": meta}]
    sessions: dict[str, dict] = {}
    body: list[dict] = []
    seen: set[str] = set()
    for t in traces:
        for r in _export(t):
            if r.get("type") == "session":
                sessions.setdefault(str(r.get("session_id")), r)
                continue
            if r.get("type") == "extension":
                key = json.dumps(r, sort_keys=True, default=str)
                if key in seen:
                    continue
                seen.add(key)
            body.append(r)
    return head + list(sessions.values()) + body


def dumps(records: Iterable[Mapping]) -> str:
    """NDJSON text of a document's records."""
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)
