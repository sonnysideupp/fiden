"""The built-in platforms: Langfuse, LangSmith and Phoenix, read through their importers' API clients
(`fiden.tracing.langfuse_api`, `langsmith_api`, `phoenix_api`). Experiments are read the way each
platform stores them:

- **Langfuse** (v4 API): `GET /api/public/experiment-items` gives each run of an experiment, with its
  dataset item (`experimentItemId`), input, output and trace id; `GET /api/public/v3/scores` gives
  the scores, read from the experiment's first item on and kept for its traces only.
- **LangSmith**: an experiment is a tracing project whose root runs name the dataset example they ran
  (`reference_example_id`); its runs and their feedback are read like any project's.
- **Phoenix**: `GET /v1/experiments/{id}/json` gives every run with its dataset example and its
  evaluations; an experiment is named by its id, or as DATASET/EXPERIMENT by name."""

from __future__ import annotations

import time
from collections.abc import Mapping

from fiden.onboard.platforms import Platform, PlatformError, Window, register
from fiden.tracing.span import Trace


def _newest(traces: list[Trace], limit: int, capped: bool) -> list[Trace]:
    """The `limit` newest traces. When the row cap stopped the read, the oldest trace read is likely
    cut (rows come newest first), so it is left out."""
    traces = sorted(traces, key=lambda t: t.start, reverse=True)
    if capped and len(traces) > 1:
        traces = traces[:-1]
    return sorted(traces[:limit], key=lambda t: t.start)


def _rows(window: Window) -> int:
    return window.max_rows or window.limit * 50


# -- Langfuse ---------------------------------------------------------------------------------------------


def _langfuse_api(window: Window):
    from fiden.tracing.langfuse_api import LangfuseAPI, LangfuseError

    try:
        return LangfuseAPI.from_env(window.env, per_minute=30 if window.rate is None else window.rate)
    except LangfuseError as exc:
        raise PlatformError(str(exc)) from None


def langfuse_recent(window: Window) -> list[Trace]:
    from fiden.tracing.importers import from_langfuse
    from fiden.tracing.langfuse_api import LangfuseError, fetch

    api = _langfuse_api(window)
    window.progress(f"reading {api.host} (Langfuse v4 API)")
    try:
        bundle = fetch(
            api, window.since, window.until, max_observations=_rows(window), progress=window.progress
        )
    except LangfuseError as exc:
        raise PlatformError(str(exc)) from None
    return _newest(from_langfuse([bundle]), window.limit, len(bundle["observations"]) >= _rows(window))


def langfuse_experiment(name: str, window: Window) -> list[Trace]:
    from fiden.tracing.http_api import iso
    from fiden.tracing.importers import _time, from_langfuse
    from fiden.tracing.langfuse_api import LangfuseError

    api = _langfuse_api(window)
    window.progress(f"reading experiment items from {api.host}")
    try:
        items, seen = [], set()
        for row in api.experiment_items(fromStartTime=iso(window.since), toStartTime=_iso(window.until)):
            seen.add(str(row.get("experimentName") or row.get("experimentId")))
            if name in (row.get("experimentName"), row.get("experimentId")):
                items.append(row)
        if not items:
            shown = ", ".join(sorted(seen)[:12]) or "none"
            raise PlatformError(f"no Langfuse experiment named {name!r} since {iso(window.since)[:10]} "
                                f"(--since to look further back); experiments seen: {shown}")  # fmt: skip
        traces = {str(i.get("traceId")) for i in items if i.get("traceId")}
        first = min(_time(i.get("startTime")) for i in items) - 60
        window.progress(f"{len(items)} runs of {name!r}; reading their scores")
        scores = [s for s in api.scores(fromTimestamp=iso(first)) if _score_trace(s) in traces]
    except LangfuseError as exc:
        raise PlatformError(str(exc)) from None
    window.progress(f"{len(scores)} scores")
    return from_langfuse([{"source": "langfuse", "scores": scores, "experimentItems": items}])


def _iso(t: float | None) -> str | None:
    from fiden.tracing.http_api import iso

    return iso(t) if t else None


def _score_trace(s: dict) -> str | None:
    subject = s.get("subject") if isinstance(s.get("subject"), dict) else {}
    if subject.get("kind") == "trace":
        return str(subject.get("id"))
    tid = subject.get("traceId") or s.get("traceId")
    return str(tid) if tid else None


def _langfuse_where(env: Mapping[str, str]) -> str:
    from fiden.tracing.langfuse_api import DEFAULT_HOST, ENV_HOST

    return (env.get(ENV_HOST) or "").strip() or DEFAULT_HOST


register(
    Platform(
        name="langfuse",
        title="Langfuse",
        secrets=("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"),
        settings=("LANGFUSE_HOST",),
        required=(("LANGFUSE_PUBLIC_KEY",), ("LANGFUSE_SECRET_KEY",)),
        setup="export LANGFUSE_PUBLIC_KEY=pk-lf-... LANGFUSE_SECRET_KEY=sk-lf-... [LANGFUSE_HOST=https://us.cloud.langfuse.com]",
        experiment_syntax="langfuse:<experiment name or id>",
        recent=langfuse_recent,
        experiment=langfuse_experiment,
        where=_langfuse_where,
    )
)


# -- LangSmith --------------------------------------------------------------------------------------------


def _langsmith_api(window: Window):
    from fiden.tracing.langsmith_api import LangSmithAPI, LangSmithError

    try:
        return LangSmithAPI.from_env(window.env, per_minute=60 if window.rate is None else window.rate)
    except LangSmithError as exc:
        raise PlatformError(str(exc)) from None


def _langsmith_project(env: Mapping[str, str]) -> str:
    from fiden.tracing.langsmith_api import DEFAULT_PROJECT, ENV_PROJECT, ENV_PROJECT_FALLBACK

    return (env.get(ENV_PROJECT) or env.get(ENV_PROJECT_FALLBACK) or "").strip() or DEFAULT_PROJECT


def _langsmith_read(project: str, window: Window, max_runs: int | None) -> tuple[list[Trace], int]:
    from fiden.tracing.importers import from_langsmith
    from fiden.tracing.langsmith_api import MAX_WINDOW_DAYS, LangSmithError, fetch

    api = _langsmith_api(window)
    since = max(window.since, (window.until or time.time()) - (MAX_WINDOW_DAYS - 1) * 86400)
    window.progress(f"reading {api.host} (LangSmith v2 API), project {project}")
    try:
        bundle = fetch(api, since, window.until, project=project, max_runs=max_runs, progress=window.progress)
    except LangSmithError as exc:
        raise PlatformError(str(exc)) from None
    return from_langsmith([bundle]), len(bundle["runs"])


def langsmith_recent(window: Window) -> list[Trace]:
    traces, rows = _langsmith_read(_langsmith_project(window.env), window, _rows(window))
    return _newest(traces, window.limit, rows >= _rows(window))


def langsmith_experiment(name: str, window: Window) -> list[Trace]:
    traces, _ = _langsmith_read(name, window, None)
    runs = [t for t in traces if t.meta.get("reference_example")]
    if not runs:
        raise PlatformError(f"LangSmith project {name!r} has no runs on dataset examples since the window's "
                            "start: is it an experiment? (--since to look further back)")  # fmt: skip
    return runs


def _langsmith_where(env: Mapping[str, str]) -> str:
    from fiden.tracing.langsmith_api import DEFAULT_ENDPOINT, ENV_ENDPOINT, ENV_ENDPOINT_FALLBACK

    host = (env.get(ENV_ENDPOINT) or env.get(ENV_ENDPOINT_FALLBACK) or "").strip() or DEFAULT_ENDPOINT
    return f"{host}, project {_langsmith_project(env)}"


register(
    Platform(
        name="langsmith",
        title="LangSmith",
        secrets=("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"),
        settings=("LANGSMITH_ENDPOINT", "LANGSMITH_PROJECT", "LANGSMITH_WORKSPACE_ID"),
        required=(("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"),),
        setup="export LANGSMITH_API_KEY=lsv2_... [LANGSMITH_PROJECT=my-project LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com]",
        experiment_syntax="langsmith:<experiment name or id>",
        recent=langsmith_recent,
        experiment=langsmith_experiment,
        where=_langsmith_where,
    )
)


# -- Phoenix ----------------------------------------------------------------------------------------------


def _phoenix_api(window: Window):
    from fiden.tracing.phoenix_api import PhoenixAPI, PhoenixError

    try:
        return PhoenixAPI.from_env(window.env, per_minute=60 if window.rate is None else window.rate)
    except PhoenixError as exc:
        raise PlatformError(str(exc)) from None


def phoenix_recent(window: Window) -> list[Trace]:
    from fiden.tracing.importers import from_phoenix
    from fiden.tracing.phoenix_api import PhoenixError, fetch, project_from_env

    api = _phoenix_api(window)
    project = project_from_env(window.env)
    window.progress(f"reading {api.host} (Phoenix), project {project}")
    try:
        bundle = fetch(
            api, project, window.since, window.until, max_spans=_rows(window), progress=window.progress
        )
    except PhoenixError as exc:
        raise PlatformError(str(exc)) from None
    return _newest(from_phoenix([bundle]), window.limit, len(bundle["spans"]) >= _rows(window))


def phoenix_experiment(name: str, window: Window) -> list[Trace]:
    from fiden.tracing.importers import from_phoenix
    from fiden.tracing.phoenix_api import PhoenixError

    api = _phoenix_api(window)
    try:
        if "/" in name:  # DATASET/EXPERIMENT, by name or id
            dataset_name, _, exp_name = name.partition("/")
            ds = api.dataset(dataset_name)
            found = [e for e in api.experiments(str(ds["id"])) if exp_name in (e.get("name"), e.get("id"))]
            if not found:
                raise PlatformError(f"Phoenix dataset {dataset_name!r} has no experiment {exp_name!r}")
            exp = max(found, key=lambda e: str(e.get("created_at") or ""))  # names may repeat: the newest
        else:  # an experiment id
            ds, exp = {}, {"id": name}
        window.progress(f"reading the runs of Phoenix experiment {exp.get('name') or exp['id']}")
        runs = api.experiment_runs(str(exp["id"]))
    except PhoenixError as exc:
        if exc.status == 404 and "/" not in name:
            raise PlatformError(f"Phoenix has no experiment with id {name!r}; to name one, use "
                                "phoenix:DATASET/EXPERIMENT") from None  # fmt: skip
        raise PlatformError(str(exc)) from None
    if not runs:
        raise PlatformError(f"Phoenix experiment {name!r} has no runs")
    bundle = {
        "source": "phoenix",
        "datasets": [{"dataset": ds, "experiments": [{"experiment": exp, "runs": runs}]}],
    }
    return [t for t in from_phoenix([bundle]) if t.meta.get("experiment")]


def _phoenix_where(env: Mapping[str, str]) -> str:
    from fiden.tracing.phoenix_api import DEFAULT_URL, ENV_URLS, project_from_env

    url = next(((env.get(k) or "").strip() for k in ENV_URLS if (env.get(k) or "").strip()), DEFAULT_URL)
    return f"{url}, project {project_from_env(env)}"


register(
    Platform(
        name="phoenix",
        title="Phoenix",
        secrets=("PHOENIX_API_KEY",),
        settings=("PHOENIX_ENDPOINT", "PHOENIX_COLLECTOR_ENDPOINT", "PHOENIX_BASE_URL", "PHOENIX_PROJECT"),
        required=(("PHOENIX_ENDPOINT", "PHOENIX_COLLECTOR_ENDPOINT", "PHOENIX_BASE_URL"),),
        setup="export PHOENIX_COLLECTOR_ENDPOINT=https://app.phoenix.arize.com/s/my-space [PHOENIX_API_KEY=... PHOENIX_PROJECT=...]",
        experiment_syntax="phoenix:<dataset>/<experiment> or phoenix:<experiment id>",
        recent=phoenix_recent,
        experiment=phoenix_experiment,
        where=_phoenix_where,
    )
)
