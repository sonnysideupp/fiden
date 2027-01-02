"""Production context on a trace: who the run was for, which conversation, which build, which flags, which
tools each model call was given, and what it used. The foundation for "users affected", "grouping by
deploy" and "caused by deploy" (docs/concepts/production-context.md).

**Where it lives.** A trace's context is one object in `trace.meta["production"]` (`Production`), with
every unknown field left out, so a trace that says nothing stores nothing. Traces stored before it
existed, and importers that wrote their own keys, are read the same way: `production(trace)` takes the
stored object first, then the older meta keys (`user`, `session`, `environment`, `release`, `service`),
so every consumer reads one answer.

**Fields** (`Production`):

- `user`: the end user, as stored: hashed by default (`UserIds`), never the raw id unless the project
  says `[privacy] user_ids = "keep"`; `user_id` says which (`"hashed"` or `"raw"`).
- `session`: the conversation (also `meta["session"]`, which decides splits and bootstrap groups).
- `environment`: `production`, `staging`, ... (OTel `deployment.environment.name`).
- `service`, `version`: the service and its release (OTel `service.name`, `service.version`).
- `commit`, `branch`, `dirty`: the application's git state (OTel `vcs.ref.head.revision`,
  `vcs.ref.head.name`; Raindrop `raindrop.app.commit_sha`, `raindrop.app.branch`,
  `raindrop.app.commit_dirty`).
- `deploy`: the deployment's id (OTel `deployment.id`, `VERCEL_DEPLOYMENT_ID`, ...).
- `flags`: feature flags as `{name: value}`, values as text; a flag given without a value is `"true"`
  (Raindrop's array form). OTel `feature_flag.evaluation` events are read too.

**Per model call** (on the span, not the trace): `span.attrs["tools"]`, the tools the model was given
(`tool_definitions`: each `{"name", "description"?, "input_schema"?, "type"?}`), with Raindrop's three
states: no key is unknown, `[]` is "given no tools", a list is what it was given;
`span.attrs["tools_source"]` names a catalog that may overstate the call's list. Token counts stay in
`span.usage` (`input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_write_input_tokens`,
`reasoning_tokens`) and cost in `span.attrs["cost_usd"]` with `cost_source` (`reported` or
`estimated`). `usage(trace)` sums them; `input_tokens` there is inclusive of cached tokens, as OTel and
ATIF define it.

**User ids** are personal data, so they are hashed before they are stored: `u_` and 16 hex characters of
HMAC-SHA256 over the id. The key is `FIDEN_USER_ID_SALT` when set (recommended: a secret per
deployment, so the hash cannot be reversed by hashing guessed ids), else a fixed fiden key, which
still keeps raw ids out of files and reports but can be reversed by someone who guesses the id.
`[privacy] user_ids` in fiden.toml: `"hash"` (the default), `"keep"` (store raw ids) or `"drop"` (store
none). The same id always hashes the same way with the same salt, so distinct users can still be
counted and followed across traces.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fiden.tracing.codec import encode, plain
from fiden.tracing.span import Span, Trace

KEY = "production"  # trace.meta[KEY]
USER_ID_MODES = ("hash", "keep", "drop")
SALT_ENV = "FIDEN_USER_ID_SALT"
_DEFAULT_SALT = b"fiden-user-id-v1"
_HASH_PREFIX = "u_"

# -- the trace-level context ------------------------------------------------------------------------


@dataclass
class Production:
    user: str | None = None
    user_id: str | None = None  # "hashed" | "raw": how `user` is stored
    session: str | None = None
    environment: str | None = None
    service: str | None = None
    version: str | None = None
    commit: str | None = None
    branch: str | None = None
    dirty: bool | None = None
    deploy: str | None = None
    flags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        return {k: v for k, v in d.items() if v not in (None, {}, "")}

    @classmethod
    def from_dict(cls, d: Mapping | None) -> Production:
        d = d if isinstance(d, Mapping) else {}
        out = cls()
        for f in dataclasses.fields(cls):
            v = d.get(f.name)
            if v is None:
                continue
            if f.name == "flags":
                out.flags = normalize_flags(v)
            elif f.name == "dirty":
                out.dirty = _bool(v)
            elif isinstance(v, (str, int, float)) and not isinstance(v, bool) and str(v).strip():
                setattr(out, f.name, str(v).strip())
        return out

    def merged(self, other: Production) -> Production:
        """This context with `other`'s known fields filled in where this one has none; flags are
        merged, this one's value winning."""
        out = Production.from_dict(self.to_dict())
        for f in dataclasses.fields(Production):
            if f.name == "flags":
                out.flags = {**other.flags, **self.flags}
            elif getattr(out, f.name) is None:
                setattr(out, f.name, getattr(other, f.name))
        return out

    @property
    def release(self) -> str | None:
        """What identifies the build traffic ran on, for grouping by deploy: the deployment id, else
        the commit (12 characters), else the service version."""
        if self.deploy:
            return self.deploy
        if self.commit:
            return self.commit[:12]
        return self.version


# legacy meta keys importers wrote before `meta["production"]` (Langfuse: user, environment, release;
# OTLP: user, session, service)
_LEGACY = {"user": "user", "session": "session", "environment": "environment", "release": "version",
           "service": "service"}  # fmt: skip


def production(trace: Trace) -> Production:
    """The trace's production context: `meta["production"]`, then the older meta keys."""
    meta = trace.meta or {}
    stored = Production.from_dict(meta.get(KEY))
    legacy = Production.from_dict({field_: meta.get(k) for k, field_ in _LEGACY.items()})
    if legacy.user is not None and stored.user is None:
        legacy.user_id = "raw"  # written by an importer before ids were hashed
    return stored.merged(legacy)


def set_production(trace: Trace, context: Production | Mapping | None = None, **fields: Any) -> Production:
    """Record context on `trace` (fields given here win over what it has) and return the whole of it.
    `session` also sets `meta["session"]` and, when the trace has none, `meta["group"]`."""
    new = context if isinstance(context, Production) else Production.from_dict(dict(context or {}))
    if fields:
        new = Production.from_dict({**new.to_dict(), **{k: v for k, v in fields.items() if v is not None}})
    current = Production.from_dict((trace.meta or {}).get(KEY))
    merged = new.merged(current)
    merged.flags = {**current.flags, **new.flags}
    if merged.to_dict():
        trace.meta[KEY] = merged.to_dict()
    if merged.session and not trace.meta.get("session"):
        trace.meta["session"] = merged.session
        trace.meta.setdefault("group", f"session:{merged.session}")
    return merged


def normalize_flags(value: Any) -> dict[str, str]:
    """Feature flags as `{name: text}`: a mapping (values as text: `true`, `false`, numbers, variant
    names), or a list of names, each `"true"` (Raindrop's array form)."""
    value = plain(value)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            value = [value]
    if isinstance(value, Mapping):
        return {str(k): _flag_text(v) for k, v in value.items() if str(k).strip()}
    if isinstance(value, (list, tuple, set)):
        return {str(k): "true" for k in value if isinstance(k, (str, int)) and str(k).strip()}
    return {}


def _flag_text(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True, default=str)
    return str(v)


def _bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "1", "yes"):
        return True
    if isinstance(v, str) and v.strip().lower() in ("false", "0", "no"):
        return False
    return None


# -- user ids --------------------------------------------------------------------------------------


def hash_user(raw: str, salt: str | bytes | None = None) -> str:
    """`u_` and 16 hex characters of HMAC-SHA256(`salt`, the id): the same id gives the same key."""
    key = salt.encode() if isinstance(salt, str) else (salt or _DEFAULT_SALT)
    return _HASH_PREFIX + hmac.new(key, str(raw).encode(), hashlib.sha256).hexdigest()[:16]


@dataclass(frozen=True)
class UserIds:
    """How user ids are stored (`[privacy] user_ids`): `hash` (default), `keep` or `drop`, and the salt
    for hashing (`FIDEN_USER_ID_SALT`)."""

    mode: str = "hash"
    salt: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in USER_ID_MODES:
            raise ValueError(f"user_ids must be one of {', '.join(USER_ID_MODES)}, not {self.mode!r}")

    @classmethod
    def from_settings(cls, settings: Any = None, environ: Mapping[str, str] | None = None) -> UserIds:
        env = os.environ if environ is None else environ
        mode = getattr(settings, "user_ids", "hash") if settings is not None else "hash"
        return cls(mode, (env.get(SALT_ENV) or "").strip() or None)

    def store(self, raw: Any) -> tuple[str | None, str | None]:
        """(the stored form of a raw user id, how it is stored)."""
        if raw is None or not str(raw).strip() or self.mode == "drop":
            return None, None
        if self.mode == "keep":
            return str(raw).strip(), "raw"
        return hash_user(str(raw).strip(), self.salt), "hashed"


def apply_user_ids(traces: Iterable[Trace], policy: UserIds) -> int:
    """Store each trace's user id as `policy` says, in place: a raw id (in `meta["production"]` or
    an importer's `meta["user"]`) is hashed or dropped; an id stored hashed is left as it is. Returns
    how many traces changed."""
    changed = 0
    for t in traces:
        meta = t.meta if t.meta is not None else {}
        ctx = Production.from_dict(meta.get(KEY))
        legacy = meta.get("user")
        raw = ctx.user if ctx.user is not None and ctx.user_id != "hashed" else None
        if raw is None and legacy not in (None, "") and ctx.user is None:
            raw = legacy
        if raw is None and legacy in (None, ""):
            continue
        before = json.dumps([meta.get(KEY), legacy], sort_keys=True, default=str)
        meta.pop("user", None)  # the raw id an importer kept, now in the context as the policy says
        if raw is not None:
            ctx.user, ctx.user_id = policy.store(raw)
        if ctx.to_dict():
            meta[KEY] = ctx.to_dict()
        else:
            meta.pop(KEY, None)
        t.meta = meta
        changed += before != json.dumps([meta.get(KEY), meta.get("user")], sort_keys=True, default=str)
    return changed


# -- where the build comes from --------------------------------------------------------------------

# Environment variables that name the running build, by field, first found wins: fiden's own, then
# the CI and hosting platforms that set them (GitHub Actions, GitLab, Vercel, Render, Heroku, Fly,
# Railway, CircleCI, Buildkite), then Raindrop's.
ENV = {
    "commit": ("FIDEN_COMMIT_SHA", "GITHUB_SHA", "CI_COMMIT_SHA", "VERCEL_GIT_COMMIT_SHA", "RENDER_GIT_COMMIT",
               "HEROKU_SLUG_COMMIT", "SOURCE_VERSION", "RAILWAY_GIT_COMMIT_SHA", "CIRCLE_SHA1",
               "BUILDKITE_COMMIT", "RAINDROP_COMMIT_SHA"),
    "branch": ("FIDEN_BRANCH", "GITHUB_REF_NAME", "CI_COMMIT_REF_NAME", "VERCEL_GIT_COMMIT_REF",
               "RENDER_GIT_BRANCH", "RAILWAY_GIT_BRANCH", "CIRCLE_BRANCH", "BUILDKITE_BRANCH", "RAINDROP_BRANCH"),
    "deploy": ("FIDEN_DEPLOY_ID", "VERCEL_DEPLOYMENT_ID", "RENDER_DEPLOY_ID", "HEROKU_RELEASE_VERSION",
               "FLY_MACHINE_VERSION", "RAILWAY_DEPLOYMENT_ID"),
    "environment": ("FIDEN_ENVIRONMENT", "DEPLOYMENT_ENVIRONMENT", "VERCEL_ENV", "RAILWAY_ENVIRONMENT_NAME"),
    "service": ("FIDEN_SERVICE", "OTEL_SERVICE_NAME"),
    "version": ("FIDEN_VERSION", "SERVICE_VERSION"),
}  # fmt: skip


def discover(environ: Mapping[str, str] | None = None, cwd: str | Path | None = None) -> Production:
    """The running build, from the environment (`ENV`), else the commit and branch from the git
    checkout at `cwd` (read from `.git` directly: no subprocess), for `fiden.configure`."""
    env = os.environ if environ is None else environ
    found: dict[str, Any] = {}
    for name, keys in ENV.items():
        v = next(((env.get(k) or "").strip() for k in keys if (env.get(k) or "").strip()), None)
        if v:
            found[name] = v
    if "commit" not in found:
        commit, branch = _git_head(Path(cwd) if cwd is not None else Path.cwd())
        if commit:
            found["commit"] = commit
            if branch and "branch" not in found:
                found["branch"] = branch
    return Production.from_dict(found)


def _git_head(start: Path) -> tuple[str | None, str | None]:
    """(commit, branch) of the checkout containing `start`, from `.git/HEAD` and its ref; (None,
    None) when there is none or it cannot be read."""
    try:
        for d in [start.resolve(), *start.resolve().parents]:
            git = d / ".git"
            if git.is_file():  # a worktree or submodule: "gitdir: <path>"
                text = git.read_text().strip()
                if not text.startswith("gitdir:"):
                    return None, None
                git = (d / text.split(":", 1)[1].strip()).resolve()
            if not git.is_dir():
                continue
            head = (git / "HEAD").read_text().strip()
            if not head.startswith("ref:"):
                return (head if _sha(head) else None), None
            ref = head.split(":", 1)[1].strip()
            branch = ref.removeprefix("refs/heads/")
            common = git
            if (git / "commondir").is_file():
                common = (git / (git / "commondir").read_text().strip()).resolve()
            for base in (git, common):
                if (base / ref).is_file():
                    sha = (base / ref).read_text().strip()
                    return (sha if _sha(sha) else None), branch
            packed = common / "packed-refs"
            if packed.is_file():
                for line in packed.read_text().splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref and _sha(parts[0]):
                        return parts[0], branch
            return None, branch
    except OSError:
        return None, None
    return None, None


def _sha(s: str) -> bool:
    return 7 <= len(s) <= 64 and all(c in "0123456789abcdef" for c in s.lower())


# -- OpenTelemetry ---------------------------------------------------------------------------------

# attribute -> field, first found wins (span attributes, then the resource's). OTel semantic conventions:
# user (user.id; enduser.id is its deprecated name), session (session.id), deployment
# (deployment.environment.name, deployment.id), service (service.name, service.version), VCS
# (vcs.ref.head.revision, vcs.ref.head.name); then Raindrop's SDK properties; then OpenLLMetry's
# association properties (`Traceloop.set_association_properties({"user_id": ..., "session_id": ...})`)
# and the end-user id a model request was sent with (OpenAI's `user`, OpenLLMetry `gen_ai.user` /
# `llm.user`).
OTEL = {
    "user": ("user.id", "enduser.id", "raindrop.user_id", "traceloop.association.properties.user_id",
             "gen_ai.user", "llm.user"),
    "session": ("session.id", "gen_ai.conversation.id", "raindrop.convo_id",
                "traceloop.association.properties.session_id"),
    "environment": ("deployment.environment.name", "deployment.environment", "raindrop.environment"),
    "deploy": ("deployment.id", "fiden.deploy"),
    "service": ("service.name",),
    "version": ("service.version",),
    "commit": ("vcs.ref.head.revision", "raindrop.app.commit_sha", "fiden.commit"),
    "branch": ("vcs.ref.head.name", "raindrop.app.branch", "fiden.branch"),
    "dirty": ("raindrop.app.commit_dirty", "fiden.commit_dirty"),
}  # fmt: skip
FLAG_EVENT = "feature_flag.evaluation"


def from_otel(rows: Sequence[Mapping], resource: Mapping | None = None) -> Production:
    """Context from OTel spans (`attrs` and `events` of the rows `fiden.tracing.sources.otlp` reads,
    the root first) and their resource: `OTEL`'s attributes, feature flags from `feature_flag.*`
    attributes and `feature_flag.evaluation` events (`feature_flag.key` with
    `feature_flag.result.variant`, else `.value`), and fiden's own export (`fiden.flags`)."""
    found: dict[str, Any] = {}
    sources = [r.get("attrs") or {} for r in rows] + [dict(resource or {})]
    for name, keys in OTEL.items():
        for attrs in sources:
            v = next((attrs[k] for k in keys if attrs.get(k) not in (None, "")), None)
            if v is not None:
                found[name] = v
                break
    if found.get("user") is not None:  # fiden's export says when the id it carries is already hashed
        how = next((a.get("fiden.user_id") for a in sources if a.get("fiden.user_id")), None)
        found["user_id"] = "hashed" if how == "hashed" else "raw"
    flags: dict[str, str] = {}
    for r in reversed(rows):  # the root's say last, so it wins
        attrs = r.get("attrs") or {}
        if attrs.get("fiden.flags") is not None:
            flags.update(normalize_flags(attrs["fiden.flags"]))
        for e in r.get("events") or []:
            if isinstance(e, Mapping) and e.get("name") == FLAG_EVENT:
                flags.update(_flag_attr(e.get("attributes") or {}))
        flags.update(_flag_attr(attrs))
    found["flags"] = flags
    return Production.from_dict(found)


def _flag_attr(attrs: Mapping) -> dict[str, str]:
    key = attrs.get("feature_flag.key")
    if not isinstance(key, str) or not key.strip():
        return {}
    for k in ("feature_flag.result.variant", "feature_flag.result.value", "feature_flag.variant"):
        if attrs.get(k) is not None:
            return {key: _flag_text(attrs[k])}
    return {}


def otel_attributes(ctx: Production) -> dict[str, Any]:
    """The OTel attributes that carry `ctx` on an exported root span (`fiden.tracing.otel.to_otlp`):
    the inverse of `from_otel` for every field."""
    out: dict[str, Any] = {}
    names = {"user": "user.id", "session": "session.id", "environment": "deployment.environment.name",
             "deploy": "deployment.id", "service": "service.name", "version": "service.version",
             "commit": "vcs.ref.head.revision", "branch": "vcs.ref.head.name", "dirty": "fiden.commit_dirty"}  # fmt: skip
    for f, key in names.items():
        v = getattr(ctx, f)
        if v is not None:
            out[key] = v
    if ctx.user_id:
        out["fiden.user_id"] = ctx.user_id
    if ctx.flags:
        out["fiden.flags"] = json.dumps(ctx.flags, sort_keys=True)
    return out


# -- the tools a model call was given ---------------------------------------------------------------


def tool_definitions(value: Any) -> list[dict] | None:
    """Tool declarations in any common shape as `[{"name", "description"?, "input_schema"?, "type"?}]`:
    OpenAI (`{"type": "function", "function": {...}}` or the Responses API's flat form), Anthropic
    (`input_schema`), MCP (`inputSchema`), plain (`parameters`), Raindrop's `ai.prompt.tools` (a list
    of JSON strings), OTel `gen_ai.tool.definitions` (JSON text) and ATIF's `ToolDefinition`. None
    when `value` is no list (unknown); `[]` stays `[]` (the model was given none)."""
    value = plain(value)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if not isinstance(value, (list, tuple)):
        return None
    out = []
    for item in value:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except ValueError:
                item = {"name": item}
        if not isinstance(item, Mapping):
            continue
        fn: Mapping = item["function"] if isinstance(item.get("function"), Mapping) else item
        name = fn.get("name") or item.get("name") or item.get("id")
        if not name:
            continue
        tool: dict[str, Any] = {"name": str(name)}
        if fn.get("description"):
            tool["description"] = str(fn["description"])
        schema = next((fn[k] for k in ("input_schema", "inputSchema", "parameters", "json_schema")
                       if isinstance(fn.get(k), Mapping)), None)  # fmt: skip
        if schema is not None:
            tool["input_schema"] = dict(schema)
        kind = item.get("type")
        if isinstance(kind, str) and kind not in ("function",):
            tool["type"] = kind  # provider-defined (web search, code execution, ...)
        out.append(tool)
    return out


def otel_tools(attrs: Mapping) -> tuple[list[dict] | None, str | None]:
    """(the tools a model-call span was given, the catalog they came from) from OTel attributes: GenAI
    `gen_ai.tool.definitions`, Raindrop `ai.prompt.tools` (with `ai.prompt.tools.source`),
    OpenInference `llm.tools.N.tool.json_schema`, OpenLLMetry's `llm.request.functions.N.name` /
    `.description` / `.parameters` (before 0.50), and fiden's own export (`fiden.tools`)."""
    for key in ("fiden.tools", "gen_ai.tool.definitions", "ai.prompt.tools"):
        if key in attrs:
            tools = tool_definitions(attrs[key])
            if tools is not None:
                src = attrs.get("fiden.tools_source") or attrs.get("ai.prompt.tools.source")
                return tools, (str(src) if src else None)
    indexed = []
    i = 0
    while f"llm.tools.{i}.tool.json_schema" in attrs:
        indexed.append(attrs[f"llm.tools.{i}.tool.json_schema"])
        i += 1
    if indexed:
        return tool_definitions(indexed), None
    functions = []
    i = 0
    while f"llm.request.functions.{i}.name" in attrs:
        pre = f"llm.request.functions.{i}."
        fn: dict[str, Any] = {"name": attrs[pre + "name"]}
        if attrs.get(pre + "description"):
            fn["description"] = attrs[pre + "description"]
        params = attrs.get(pre + "parameters")
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except ValueError:
                params = None
        if isinstance(params, Mapping):
            fn["parameters"] = params
        functions.append(fn)
        i += 1
    if functions:
        return tool_definitions(functions), None
    return None, None


def set_tools(tools: Any, source: str | None = None, span: Span | None = None) -> None:
    """Record the tools a model call was given (`tool_definitions`: any common declaration shape;
    `[]`: none) on `span`, by default the innermost active one (call it inside an `@fd.llm`
    function). `source` names a catalog that may list more than this call was given."""
    found = tool_definitions(tools)
    if found is None:
        return
    if span is None:
        from fiden.tracing.recorder import set_attrs

        set_attrs(tools=found, **({"tools_source": str(source)} if source else {}))
        return
    span.attrs["tools"] = encode(found)
    if source:
        span.attrs["tools_source"] = str(source)


def tools_of(span: Span) -> list[dict] | None:
    """The tools a model call was given: a list (`[]`: none), or None when unknown."""
    return tool_definitions(span.attrs.get("tools")) if "tools" in span.attrs else None


# -- usage -----------------------------------------------------------------------------------------


@dataclass
class Usage:
    """A run's model usage, summed over its model calls. `input_tokens` includes cached tokens.
    `cost_usd` is the sum of the calls that carry a cost; `priced_calls` of `calls` carry one, so
    `complete` says whether it is the whole cost."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float | None = None
    priced_calls: int = 0
    cost_sources: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.calls > 0 and self.priced_calls == self.calls


def _n(v: Any) -> int:
    if isinstance(v, bool):
        return 0
    try:
        x = int(float(v))
    except (TypeError, ValueError):
        return 0
    return max(0, x)


def span_tokens(usage: Any) -> dict[str, int] | None:
    """A span's token counts in ATIF's inclusive form: `input_tokens` counts cached tokens,
    `output_tokens` counts reasoning tokens. Providers that report input without its cached part
    (Anthropic) are recognised by input being smaller than the cached parts, and corrected."""
    u = plain(usage)
    if not isinstance(u, Mapping):
        return None
    i = _n(u.get("input_tokens", u.get("prompt_tokens")))
    o = _n(u.get("output_tokens", u.get("completion_tokens")))
    cr = _n(u.get("cache_read_input_tokens", u.get("cache_read_tokens", u.get("cached_tokens"))))
    cw = _n(
        u.get("cache_write_input_tokens", u.get("cache_creation_input_tokens", u.get("cache_write_tokens")))
    )
    r = _n(u.get("reasoning_tokens", u.get("reasoning_output_tokens")))
    if not (i or o or cr or cw or r):
        return {"input_tokens": 0, "output_tokens": 0}
    if i < cr + cw:
        i += cr + cw
    if o < r:
        o += r
    out = {"input_tokens": i, "output_tokens": o}
    for k, v in (("cache_read_tokens", cr), ("cache_write_tokens", cw), ("reasoning_tokens", r)):
        if v:
            out[k] = v
    return out


def usage(trace: Trace) -> Usage:
    """The run's usage over its model-call spans (`llm` spans, and any span with token counts)."""
    out = Usage()
    costs: list[float] = []
    for s in trace.spans:
        tokens = span_tokens(s.usage)
        cost = s.attrs.get("cost_usd")
        if s.kind != "llm" and tokens is None and cost is None:
            continue
        out.calls += 1
        for k, v in (tokens or {}).items():
            setattr(out, k, getattr(out, k) + v)
        if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost >= 0:
            costs.append(float(cost))
            out.priced_calls += 1
            src = s.attrs.get("cost_source")
            if isinstance(src, str) and src not in out.cost_sources:
                out.cost_sources.append(src)
    out.cost_usd = round(sum(costs), 10) if costs else None
    return out


# -- across traces: what Issues count ---------------------------------------------------------------


def users(traces: Iterable[Trace]) -> set[str]:
    """The distinct users (as stored) behind `traces`."""
    return {u for t in traces if (u := production(t).user)}


def summary(traces: list[Trace]) -> dict[str, Any] | None:
    """Counts for reports: distinct users and sessions, and traffic by release, environment and flag
    (`fiden.monitor.run_stats`, cluster reports). None when no trace carries any context."""
    ctxs = [production(t) for t in traces]
    if not any(c.to_dict() for c in ctxs):
        return None
    out: dict[str, Any] = {
        "traces": len(traces),
        "with_user": sum(c.user is not None for c in ctxs),
        "users": len({c.user for c in ctxs if c.user}),
        "sessions": len({c.session for c in ctxs if c.session}),
    }
    for name, values in (
        ("releases", [c.release for c in ctxs]),
        ("environments", [c.environment for c in ctxs]),
    ):
        counted = Counter(v for v in values if v)
        if counted:
            out[name] = dict(counted.most_common(10))
    flags = Counter(f"{k}={v}" for c in ctxs for k, v in c.flags.items())
    if flags:
        out["flags"] = dict(flags.most_common(10))
    return out


# -- capture from fiden's SDK ----------------------------------------------------------------------

_defaults = Production()
_policy = UserIds()


def configure(
    environment: str | None = None,
    release: str | Mapping | Production | None = "auto",
    user_ids: str | None = None,
) -> None:
    """Defaults for production traces (`fiden.configure(store, ...)`): the environment, the build
    (`"auto"`: discovered once, from the environment and the git checkout; a mapping of
    `Production` fields; None: none) and how user ids are stored."""
    global _defaults, _policy
    found = discover() if release == "auto" else (
        release if isinstance(release, Production) else Production.from_dict(release if isinstance(release, Mapping) else None)
    )  # fmt: skip
    if environment:
        found.environment = environment
    found.user = found.user_id = found.session = None
    found.flags = {}
    _defaults = found
    _policy = UserIds(user_ids or "hash", (os.environ.get(SALT_ENV) or "").strip() or None)


def _stored(ctx: Production) -> Production:
    if ctx.user is not None and ctx.user_id != "hashed":
        ctx.user, ctx.user_id = _policy.store(ctx.user)
    return ctx


def set_context(
    *,
    user: str | None = None,
    session: str | None = None,
    flags: Mapping | Iterable[str] | None = None,
    environment: str | None = None,
    **fields: Any,
) -> None:
    """Record who, which conversation, which flags (and any other `Production` field) on the current
    trace; outside a trace it does nothing. Flags add to those set before. The user id is stored as
    `fiden.configure(user_ids=...)` says: hashed by default."""
    from fiden.tracing.recorder import current_trace

    t = current_trace()
    if t is None:
        return
    unknown = set(fields) - {f.name for f in dataclasses.fields(Production)} - {"user_id"}
    if unknown:
        raise TypeError(f"set_context: unknown fields {sorted(unknown)}")
    new = Production.from_dict({"user": user, "session": session, "environment": environment, **fields})
    new.flags = normalize_flags(flags) if flags is not None else {}
    set_production(t, _stored(new))


def finish(
    t: Trace, user: Any = None, session: Any = None, flags: Any = None, production_run: bool = False
) -> None:
    """At the end of a traced run: the context given to `fiden.trace(user=, session=, flags=)`, under
    what `set_context` recorded, over `configure`'s defaults, which apply to production runs (the
    `@fd.agent` traces `fiden.configure` stores) and to any run given context. fiden's own test runs
    get none."""
    explicit = Production.from_dict({"user": user, "session": session})
    explicit.flags = normalize_flags(flags) if flags is not None else {}
    has = bool(explicit.to_dict()) or KEY in (t.meta or {})
    if not (has or production_run):
        return
    current = Production.from_dict(t.meta.get(KEY))
    ctx = _stored(explicit).merged(current)
    ctx.flags = {**explicit.flags, **current.flags}
    t.meta.pop(KEY, None)
    set_production(t, ctx.merged(_defaults))
