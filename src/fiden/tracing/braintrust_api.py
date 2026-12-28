"""Read logs, experiments and datasets out of Braintrust's REST API, for `fiden import braintrust` (and
write fiden's results back, for `fiden push braintrust`: `fiden.sinks.braintrust`).

Credentials come only from the environment, read as Braintrust's own SDK reads them
(py/src/braintrust/env.py in https://github.com/braintrustdata/braintrust-sdk-python):
BRAINTRUST_API_KEY, sent as `Authorization: Bearer <key>` (the spec's only security scheme), and
BRAINTRUST_API_URL (default https://api.braintrust.dev; EU https://api-eu.braintrust.dev; a BYOC data
plane is its own URL). BRAINTRUST_ORG_NAME picks the organization when a key belongs to several. The
project is `--project`, else BRAINTRUST_PROJECT (fiden's own variable), a name or an id. The key
appears in no message, log line, exception or repr.

Endpoints (https://github.com/braintrustdata/braintrust-openapi, openapi/spec.json, OpenAPI 3.1.1):

- GET /v1/project?project_name= (or /v1/project/{id}), GET /v1/experiment?project_id=&experiment_name=,
  GET /v1/dataset?project_id=&dataset_name=: `{objects: [...]}`, `limit` with `starting_after`
  (the last object's id) for the next page.
- POST /v1/experiment/{id}/fetch and POST /v1/dataset/{id}/fetch: `{events, cursor}`, newest
  transaction first, `cursor` sent back for the next page and absent once a page is empty. A later
  page can repeat a row with an older `_xact_id` (the fetch walks the version history), so rows are
  deduplicated by `id`, keeping the newest version.
- POST /btql (the SQL endpoint; documented at https://docs.braintrust.dev/api-reference/query, not in
  the OpenAPI spec, and what the SDK's own fetchers call): project logs in a time window. `/fetch`
  has no time filter, so reading a week of a busy project would walk its whole history. The query is
  `SELECT * FROM project_logs('<id>', shape => 'traces') WHERE created >= '...' AND created < '...'
  ORDER BY _trace_pagination_key DESC LIMIT n`: every span of each trace with a span in the window.
  The next page's cursor is the `x-bt-cursor` response header (`x-amz-meta-bt_cursor` when the result
  was redirected to object storage), sent back as `OFFSET '<cursor>'`.

Rate limits are per organization and per project in fixed windows; SQL queries and REST fetches
share a budget of 20 a minute (https://docs.braintrust.dev/kb/btql-rate-limits). Requests are spaced
to `per_minute` (default 20) and a 429 waits for its Retry-After, which the spec documents on every
endpoint, else backs off exponentially, as the spec recommends.
"""

from __future__ import annotations

import os
import re
import time
import urllib.error
import urllib.parse
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from fiden.tracing.http_api import JSONAPI, APIError, count, error_detail, iso, paginate
from fiden.tracing.own import FIDEN_EXPERIMENT_PREFIX, FIDEN_RUN_KEY

DEFAULT_URL = "https://api.braintrust.dev"
ENV_KEY, ENV_URL, ENV_ORG, ENV_PROJECT = (
    "BRAINTRUST_API_KEY",
    "BRAINTRUST_API_URL",
    "BRAINTRUST_ORG_NAME",
    "BRAINTRUST_PROJECT",
)
LIST_PAGE, FETCH_PAGE, TRACE_PAGE = 100, 1000, 100
CURSOR_HEADERS = ("x-bt-cursor", "x-amz-meta-bt_cursor")
# What fiden writes back (`fiden push braintrust`): scores named fiden_* (Braintrust scores are a flat
# map whose keys SQL reads as paths, so no dots), `metadata.fiden`, and experiments named fiden-gate-*.
# The importer skips all three.
FIDEN_SCORE_PREFIX = "fiden_"
FIDEN_METADATA_KEY = "fiden"
_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

__all__ = ["BraintrustAPI", "BraintrustError", "fetch", "project_from_env"]


class BraintrustError(APIError):
    pass


def sql_string(value: str) -> str:
    """A SQL string literal, quotes doubled (the docs' own `sql_string`)."""
    return "'" + str(value).replace("'", "''") + "'"


class BraintrustAPI(JSONAPI):
    """A client for the endpoints above, and through `send` for the ones `fiden.sinks.braintrust`
    writes to (pacing, retries and write safety: `fiden.tracing.http_api`)."""

    error = BraintrustError
    name = "Braintrust"

    def __init__(self, api_url: str, api_key: str, *, org_name: str | None = None, **kw: Any):
        if not api_key:
            raise BraintrustError(f"set {ENV_KEY}")
        kw.setdefault("per_minute", 20)
        super().__init__(api_url, {"Authorization": f"Bearer {api_key}"}, secrets=(api_key,), **kw)
        self.org_name = org_name

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, **kw: Any) -> BraintrustAPI:
        env = os.environ if environ is None else environ
        key = (env.get(ENV_KEY) or "").strip().strip("\"'")
        if not key:
            raise BraintrustError(
                f"set {ENV_KEY} (a Braintrust API key) and, unless you use {DEFAULT_URL}, {ENV_URL}"
            )
        url = (env.get(ENV_URL) or "").strip().strip("\"'") or DEFAULT_URL
        if not re.match(r"^https?://", url, re.IGNORECASE):
            raise BraintrustError(f"{ENV_URL} must be a URL such as {DEFAULT_URL}")
        return cls(url, key, org_name=(env.get(ENV_ORG) or "").strip() or None, **kw)

    def _http_message(self, path: str, exc: urllib.error.HTTPError) -> str:
        detail = error_detail(exc)
        hint = {
            400: "Braintrust refused the request as malformed",
            401: f"check {ENV_KEY}, and that {ENV_URL} is your organization's data plane "
            "(EU: https://api-eu.braintrust.dev)",
            403: "this API key may not read (or write) this project",
            404: "no such project, experiment, dataset or prompt here",
            429: "rate limited, and still after retrying: lower --rate or try later",
        }.get(exc.code)
        return (
            f"Braintrust {path}: HTTP {exc.code}"
            + (f": {detail[:300]}" if detail else "")
            + (f" ({hint})" if hint else "")
        )

    # -- objects --------------------------------------------------------------------------------------
    def objects(self, path: str, params: Mapping[str, Any]) -> Iterator[dict]:
        """Every object of a list endpoint, `starting_after` the last one until a short page."""
        params = {"limit": LIST_PAGE, **params, **({"org_name": self.org_name} if self.org_name else {})}

        def next_after(page, rows):  # a short page is the last
            return str(rows[-1].get("id") or "") if len(rows) >= params["limit"] else None

        return paginate(
            lambda last: self.get(path, {**params, **({"starting_after": last} if last else {})}),
            lambda page: [o for o in (page.get("objects") or []) if isinstance(o, dict)],
            next_after, error=self.error, what=f"Braintrust {path}",
        )  # fmt: skip

    def project(self, name_or_id: str) -> dict:
        """A project by id, else by its exact name."""
        if _UUID.match(name_or_id):
            return self.get(f"/v1/project/{urllib.parse.quote(name_or_id, safe='')}")
        for p in self.objects("/v1/project", {"project_name": name_or_id}):
            if p.get("name") == name_or_id:  # a server that ignores the filter lists them all
                return p
        raise BraintrustError(f"Braintrust has no project named {name_or_id!r}", 404)

    def _named(self, kind: str, project_id: str, name: str) -> dict | None:
        rows = self.objects(f"/v1/{kind}", {"project_id": project_id, f"{kind}_name": name})
        return next((o for o in rows if o.get("name") == name or o.get("id") == name), None)

    def experiment(self, project_id: str, name: str) -> dict | None:
        return self._named("experiment", project_id, name)

    def experiments(self, project_id: str) -> Iterator[dict]:
        return self.objects("/v1/experiment", {"project_id": project_id})

    def dataset(self, project_id: str, name: str) -> dict | None:
        return self._named("dataset", project_id, name)

    # -- events ---------------------------------------------------------------------------------------
    def events(self, kind: str, object_id: str, max_rows: int | None = None) -> list[dict]:
        """Every current row of an experiment or dataset (`kind`), via POST /v1/{kind}/{id}/fetch."""
        path = f"/v1/{kind}/{urllib.parse.quote(object_id, safe='')}/fetch"
        body: dict[str, Any] = {"limit": FETCH_PAGE}
        rows = list(
            paginate(
                lambda cursor: self.post(path, {**body, **({"cursor": cursor} if cursor else {})}),
                lambda page: [e for e in page.get("events") or [] if isinstance(e, dict)],
                lambda page, got: page.get("cursor") if got else None,  # an empty page is the last
                max_rows=max_rows, error=self.error, what=f"Braintrust {path}",
            )
        )  # fmt: skip
        return latest(rows)[:max_rows] if max_rows is not None else latest(rows)

    def sql(self, query: str, max_rows: int | None = None) -> Iterator[dict]:
        """Every row of a SQL query, page by page (`OFFSET '<cursor>'`, from the x-bt-cursor header)."""

        def fetch(cursor):
            q = query + (f" OFFSET {sql_string(cursor)}" if cursor else "")
            return self.send("POST", "/btql", body={"query": q, "fmt": "json"})

        def body(resp) -> dict:
            return resp.body if isinstance(resp.body, dict) else {}

        def next_cursor(resp, rows):
            if not rows:
                return None
            cursor = next((resp.headers[h] for h in CURSOR_HEADERS if resp.headers.get(h)), None)
            return cursor or body(resp).get("cursor")  # the structured-query form answers in the body

        return paginate(fetch, lambda resp: [r for r in body(resp).get("data") or [] if isinstance(r, dict)],
                        next_cursor, max_rows=max_rows, error=self.error, what="Braintrust /btql")  # fmt: skip

    def logs(
        self,
        project_id: str,
        since: float | None,
        until: float | None,
        *,
        trace: str | None = None,
        max_rows: int | None = None,
    ) -> list[dict]:
        """Every span of each trace in the project's logs with a span created in [since, until), or of
        the one trace whose root span is `trace`."""
        where = [f"root_span_id = {sql_string(trace)}"] if trace else []
        if since is not None and not trace:
            where.append(f"created >= {sql_string(iso(since))}")
        if until is not None and not trace:
            where.append(f"created < {sql_string(iso(until))}")
        query = (
            f"SELECT * FROM project_logs({sql_string(project_id)}, shape => 'traces')"  # noqa: S608 - only ? placeholders or sql_string-quoted values are interpolated
            + (f" WHERE {' AND '.join(where)}" if where else "")
            + f" ORDER BY _trace_pagination_key DESC LIMIT {TRACE_PAGE}"
        )
        return latest(self.sql(query, max_rows))


def _xact(row: dict) -> tuple[int, str]:
    x = str(row.get("_xact_id") or "")
    return (int(x), x) if x.isdigit() else (-1, x)


def latest(rows: Any) -> list[dict]:
    """One row per id, its newest version (`_xact_id`), in the order first seen."""
    out: dict[str, dict] = {}
    for r in rows:
        key = str(r.get("id"))
        if key not in out or _xact(r) >= _xact(out[key]):
            out[key] = r
    return list(out.values())


def is_fiden_experiment(exp: Mapping[str, Any]) -> bool:
    """An experiment `fiden push braintrust` wrote: a gate run's side, never the agent's own."""
    meta = exp.get("metadata") if isinstance(exp.get("metadata"), dict) else {}
    return str(exp.get("name") or "").startswith(FIDEN_EXPERIMENT_PREFIX) or FIDEN_RUN_KEY in meta


def project_from_env(environ: Mapping[str, str] | None = None) -> str | None:
    env = os.environ if environ is None else environ
    return (env.get(ENV_PROJECT) or "").strip() or None


def fetch(
    api: BraintrustAPI,
    project: str,
    since: float,
    until: float | None = None,
    *,
    trace: str | None = None,
    max_spans: int | None = None,
    logs: bool = True,
    experiments: list[str] | None = None,
    all_experiments: bool = False,
    dataset: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """The project's log traces with a span in [since, until) (or one trace), optionally experiments
    (by name, or every one created since `since`) and a dataset's records, as a bundle
    `from_braintrust` reads and `--save-raw` writes. fiden's own experiments are never read."""
    say = progress or (lambda m: None)
    proj = api.project(project)
    pid = str(proj["id"])
    bundle: dict[str, Any] = {
        "source": "braintrust",
        "api_url": api.host,
        "project": {"id": pid, "name": proj.get("name")},
        "fetched_at": iso(time.time()),
        "window": {"since": iso(since), **({"until": iso(until)} if until else {})},
        "logs": [],
        "experiments": [],
        "datasets": [],
    }
    if logs:
        rows = api.logs(
            pid, since, until if until is not None else time.time(), trace=trace, max_rows=max_spans
        )
        bundle["logs"] = rows
        say(
            f"logs: {count(len(rows), 'span')} from {count(len({r.get('root_span_id') for r in rows}), 'trace')}"
        )
    chosen: list[dict] = []
    for name in experiments or []:
        exp = api.experiment(pid, name)
        if exp is None:
            raise BraintrustError(f"Braintrust has no experiment named {name!r} in {proj.get('name')}", 404)
        chosen.append(exp)
    if all_experiments:
        from fiden.tracing.sources._common import parse_time

        have = {e.get("id") for e in chosen}
        chosen += [
            e
            for e in api.experiments(pid)
            if e.get("id") not in have and parse_time(e.get("created")) >= since and not e.get("deleted_at")
        ]
    skipped = [e for e in chosen if is_fiden_experiment(e)]
    for exp in (e for e in chosen if not is_fiden_experiment(e)):
        events = api.events("experiment", str(exp["id"]))
        bundle["experiments"].append({"experiment": exp, "events": events})
        say(f"experiment {exp.get('name')}: {count(len(events), 'span')}")
    if skipped:
        say(f"skipped {count(len(skipped), 'experiment')} fiden wrote (fiden push braintrust)")
    if dataset:
        ds = api.dataset(pid, dataset)
        if ds is None:
            raise BraintrustError(f"Braintrust has no dataset named {dataset!r} in {proj.get('name')}", 404)
        records = api.events("dataset", str(ds["id"]))
        bundle["datasets"].append({"dataset": ds, "events": records})
        say(f"dataset {ds.get('name')}: {count(len(records), 'record')}")
    return bundle
