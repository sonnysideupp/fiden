"""Braintrust as a `fiden start` / `doctor` / `verify` platform. It is registered through the
`fiden.platforms` entry point (pyproject.toml), the way a package outside fiden adds one, so that path
is exercised by fiden's own install.

- Recent traces: the project's logs in the window, through the SQL endpoint
  (`fiden.tracing.braintrust_api.fetch`, as `fiden import braintrust`).
- Experiments: `POST /v1/experiment/{id}/fetch` gives an experiment's rows; each root names the dataset
  record it ran (`origin`), which pairs the runs of two experiments. An experiment is named in
  BRAINTRUST_PROJECT, or as PROJECT/EXPERIMENT."""

from __future__ import annotations

from collections.abc import Mapping

from fiden.onboard.platforms import Platform, PlatformError, Window
from fiden.tracing.span import Trace


def _braintrust_api(window: Window):
    from fiden.tracing.braintrust_api import BraintrustAPI, BraintrustError

    try:
        return BraintrustAPI.from_env(window.env, per_minute=20 if window.rate is None else window.rate)
    except BraintrustError as exc:
        raise PlatformError(str(exc)) from None


def _braintrust_project(window: Window) -> str:
    from fiden.tracing.braintrust_api import ENV_PROJECT, project_from_env

    project = project_from_env(window.env)
    if not project:
        raise PlatformError(f"set {ENV_PROJECT} to the Braintrust project to read (a name or an id)")
    return project


def braintrust_recent(window: Window) -> list[Trace]:
    from fiden.tracing.braintrust_api import BraintrustError, fetch
    from fiden.tracing.sources.braintrust import from_braintrust

    api, project = _braintrust_api(window), _braintrust_project(window)
    window.progress(f"reading {api.host}, project {project} (Braintrust logs)")
    try:
        bundle = fetch(
            api, project, window.since, window.until, max_spans=window.rows, progress=window.progress
        )
    except BraintrustError as exc:
        raise PlatformError(str(exc)) from None
    return window.newest(from_braintrust([bundle]), len(bundle["logs"]) >= window.rows)


def braintrust_experiment(name: str, window: Window) -> list[Trace]:
    from fiden.tracing.braintrust_api import BraintrustError, fetch
    from fiden.tracing.sources.braintrust import from_braintrust

    api = _braintrust_api(window)
    project, sep, exp = name.partition("/")
    if not sep:
        project, exp = _braintrust_project(window), name
    window.progress(f"reading Braintrust experiment {exp} in project {project}")
    try:
        bundle = fetch(api, project, window.since, logs=False, experiments=[exp], progress=window.progress)
    except BraintrustError as exc:
        raise PlatformError(str(exc)) from None
    return [t for t in from_braintrust([bundle]) if t.meta.get("experiment")]


def _braintrust_where(env: Mapping[str, str]) -> str:
    from fiden.tracing.braintrust_api import DEFAULT_URL, ENV_URL, project_from_env

    url = (env.get(ENV_URL) or "").strip() or DEFAULT_URL
    project = project_from_env(env)
    return f"{url}, project {project}" if project else url


PLATFORM = Platform(
    name="braintrust",
    title="Braintrust",
    secrets=("BRAINTRUST_API_KEY",),
    settings=("BRAINTRUST_API_URL", "BRAINTRUST_ORG_NAME", "BRAINTRUST_PROJECT"),
    required=(("BRAINTRUST_API_KEY",), ("BRAINTRUST_PROJECT",)),
    setup="export BRAINTRUST_API_KEY=sk-... BRAINTRUST_PROJECT=my-project [BRAINTRUST_API_URL=https://api-eu.braintrust.dev]",
    experiment_syntax="braintrust:<experiment> or braintrust:<project>/<experiment>",
    recent=braintrust_recent,
    experiment=braintrust_experiment,
    where=_braintrust_where,
)
