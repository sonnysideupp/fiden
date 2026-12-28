"""Write fiden's results to Langfuse (v4 API), for `fiden push langfuse` and `fiden gate --push langfuse`.

Every endpoint and field is from https://cloud.langfuse.com/generated/api/openapi.yml (info.version
4) and the docs it links; requests go through `LangfuseAPI.request` (HTTP Basic auth, the spec's only
security scheme; pacing; 429 retried after Retry-After). Credentials come only from
LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST, and a dry run reads none of them.

- **Scores**: `POST /api/public/scores`, a JSON array of CreateScoreRequest. 202 means all were
  accepted; 207 returns `{accepted, rejected, errors}`, and the spec says not to retry it blindly, so
  the rejected ones are reported instead. Each score has a deterministic `id` and a fixed
  `timestamp`: "to update an existing score, send it again with the same id and timestamp", so a
  push run twice updates instead of duplicating. `source` is API (EVAL is refused on this endpoint).
  BOOLEAN values are sent as 1 or 0, CATEGORICAL ones as strings. A score on an experiment carries
  its id as `datasetRunId`.
- **Experiments**: v4 has no endpoint that creates one. Langfuse synthesizes an experiment from
  OpenTelemetry spans that carry its attributes
  (https://langfuse.com/integrations/native/opentelemetry/experiments), so each side of a gate run
  is sent to `POST /api/public/otel/v1/traces` (OTLP/JSON, with `x-langfuse-ingestion-version: 4`
  for real-time ingestion): one trace per item, a single root span carrying
  `langfuse.experiment.{id,name,dataset.id,description,metadata.*}` and
  `langfuse.experiment.item.{id,root_observation_id}`. Both sides share a dataset id, so Langfuse
  can compare them item by item. Item scores go on the root observation, as the docs say. The
  traces are in the `fiden` environment, which `fiden import langfuse` skips. Before sending,
  `GET /api/public/experiments?id=...` checks whether the experiment is already there.
- **Prompts**: `POST /api/public/v2/prompts` adds a version with `labels: ["fiden-certified"]`, a
  commit message naming the gate run, and `config.fiden` holding the evidence; the rest of `config`
  is carried over from the current version (`GET /api/public/v2/prompts/{name}`), so a version keeps
  its model settings. Labels are unique across versions: the label moves to the newest certified
  one. fiden never sets `production` (or the reserved `latest`): promotion stays a human step.
"""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Mapping

from fiden import __version__
from fiden.sinks.base import CERTIFIED_LABEL, PromptVersion, PushResult, Score, Scrub
from fiden.sinks.records import Experiment, experiment_scores, experiments
from fiden.tracing.langfuse_api import FIDEN_ENVIRONMENT, LangfuseAPI, LangfuseError, iso

SCORES = "/api/public/scores"
OTEL = "/api/public/otel/v1/traces"
EXPERIMENTS = "/api/public/experiments"
PROMPTS = "/api/public/v2/prompts"

DATA_TYPE = {"boolean": "BOOLEAN", "numeric": "NUMERIC", "categorical": "CATEGORICAL"}
SCORE_BATCH = 500  # scores per request (Langfuse caps a request at 5 MB)
SPAN_BATCH = 200  # experiment items per OTLP request
_MAX_BODY = 4_000_000


# -- payloads -------------------------------------------------------------------------------------------
def score_payload(s: Score) -> dict:
    """One CreateScoreRequest."""
    body: dict = {"id": s.id, "name": s.name, "dataType": DATA_TYPE[s.kind], "source": "API"}
    if s.trace_id:
        body["traceId"] = s.trace_id
    if s.observation_id:
        body["observationId"] = s.observation_id
    if s.experiment_id:
        body["datasetRunId"] = s.experiment_id
    if s.kind == "boolean":
        body["value"] = 1 if s.value else 0
    elif s.kind == "numeric":
        body["value"] = float(s.value)
    else:
        body["value"] = str(s.value)
    if s.comment:
        body["comment"] = s.comment
    if s.metadata:
        body["metadata"] = s.metadata
    if s.environment:
        body["environment"] = s.environment
    if s.at:
        body["timestamp"] = iso(s.at)
    return body


def _attr(key: str, value: str) -> dict:
    return {"key": key, "value": {"stringValue": value}}


def otel_payload(exp: Experiment, items: list | None = None) -> dict:
    """OTLP/JSON for one experiment's items: a root span per item, no children."""
    shared = [
        _attr("langfuse.experiment.id", exp.id),
        _attr("langfuse.experiment.name", exp.name),
        _attr("langfuse.experiment.dataset.id", exp.dataset_id),
        _attr("langfuse.environment", FIDEN_ENVIRONMENT),
        *(_attr(f"langfuse.experiment.metadata.{k}", v) for k, v in sorted(exp.metadata.items())),
    ]
    spans = []
    for it in exp.items if items is None else items:
        inp = it.input if it.input is not None else json.dumps({"case": it.case, "trial": it.trial})
        out = (
            it.output
            if it.output is not None
            else json.dumps(
                {"score": it.score, "passed": it.passed, **({"detail": it.detail} if it.detail else {})}
            )
        )
        attrs = [
            *shared,
            _attr("langfuse.experiment.description", exp.description),
            _attr("langfuse.experiment.item.id", it.item),
            _attr("langfuse.experiment.item.root_observation_id", it.span_id),
            _attr("langfuse.observation.input", inp),
            _attr("langfuse.observation.output", out),
        ]
        spans.append({
            "traceId": it.trace_id,
            "spanId": it.span_id,
            "name": f"fiden gate item {it.item}",
            "kind": 1,
            "startTimeUnixNano": str(int(it.start * 1e9)),
            "endTimeUnixNano": str(int(it.end * 1e9)),
            "attributes": attrs,
            "status": {"code": 2, "message": it.error} if it.error else {"code": 1},
        })  # fmt: skip
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        _attr("service.name", "fiden"),
                        _attr("langfuse.environment", FIDEN_ENVIRONMENT),
                    ]
                },
                "scopeSpans": [{"scope": {"name": "fiden", "version": __version__}, "spans": spans}],
            }
        ]
    }


def prompt_payload(v: PromptVersion, config: Mapping | None = None) -> dict:
    """One CreatePromptRequest (text or chat). `config` is the current version's, carried over."""
    return {
        "name": v.name,
        "type": v.kind,
        "prompt": v.prompt,
        "labels": list(v.labels),
        "config": {**dict(config or {}), "fiden": v.evidence},
        "commitMessage": v.commit_message,
    }


def _batches(rows: list, size: int) -> list[list]:
    out, cur, nbytes = [], [], 0
    for r in rows:
        n = len(json.dumps(r, default=str))
        if cur and (len(cur) >= size or nbytes + n > _MAX_BODY):
            out.append(cur)
            cur, nbytes = [], 0
        cur.append(r)
        nbytes += n
    return out + ([cur] if cur else [])


def describe_score(body: dict) -> str:
    """One score as a dry-run line: ids, name, type and value; a comment only by its length."""
    where = " ".join(
        f"{label} {body[k]}"
        for k, label in (
            ("traceId", "trace"),
            ("observationId", "observation"),
            ("datasetRunId", "experiment"),
        )
        if body.get(k)
    )
    extra = f"  comment: {len(body['comment'])} chars" if body.get("comment") else ""
    return f"  {body['id']}  {body['name']} {body['dataType']} = {body['value']}  {where}{extra}"


# -- the sink -------------------------------------------------------------------------------------------
class LangfuseSink:
    name = "langfuse"

    def __init__(self, api: LangfuseAPI | None, *, dry_run: bool = False, scrub: Scrub | None = None):
        if api is None and not dry_run:
            raise ValueError("a Langfuse sink needs an API client unless it is a dry run")
        self.api, self.dry_run, self.scrub = api, dry_run, scrub or Scrub()

    @classmethod
    def from_env(
        cls,
        *,
        dry_run: bool = False,
        scrub: Scrub | None = None,
        environ: Mapping[str, str] | None = None,
        **kw,
    ) -> LangfuseSink:
        """Keys from the environment; a dry run reads none."""
        return cls(None if dry_run else LangfuseAPI.from_env(environ, **kw), dry_run=dry_run, scrub=scrub)

    def __repr__(self) -> str:
        return f"LangfuseSink({self.api!r}, dry_run={self.dry_run})"

    # -- scores -------------------------------------------------------------------------------------------
    def post_scores(self, scores: list[Score]) -> PushResult:
        res = PushResult()
        bodies = list({b["id"]: b for b in map(score_payload, scores)}.values())  # one per id: the last wins
        for batch in _batches(bodies, SCORE_BATCH):
            summary = "\n".join([f"{len(batch)} scores", *map(describe_score, batch)])
            res.requests.append(("POST", SCORES, summary))
            res.ids += [b["id"] for b in batch]
            if self.dry_run:
                continue
            try:
                status, body = self.api.request("POST", SCORES, body=batch)  # ids make a retry safe
            except LangfuseError as exc:
                res.errors.append(str(exc))
                res.rejected += len(batch)
                continue
            if status == 207 or {"accepted", "rejected"} <= set(body):
                res.written += int(body.get("accepted") or 0)
                res.rejected += int(body.get("rejected") or 0)
                res.errors += [str(e.get("message", e))[:300] for e in body.get("errors") or []]
            else:
                res.written += len(batch)
        return res

    # -- experiments --------------------------------------------------------------------------------------
    def _exists(self, exp: Experiment) -> bool:
        since = min((it.start for it in exp.items), default=0) - 86400
        try:
            page = self.api.get(
                EXPERIMENTS, {"id": exp.id, "fromStartTime": iso(max(0.0, since)), "limit": 1}
            )
        except LangfuseError as exc:
            if exc.status in (404, 405):  # an older Langfuse without the experiments API: send anyway
                return False
            raise
        return any(e.get("id") == exp.id for e in page.get("data") or [])

    def post_experiment(self, record: dict, *, include_content: bool = False) -> PushResult:
        """The gate run's two experiments (baseline, candidate), their items' scores, and the verdict."""
        res = PushResult()
        exps = experiments(record, self.scrub, include_content)
        if not exps:
            res.notes.append("no runs to write: the gate decided before running a test case")
        for exp in exps:
            failed = False
            if not self.dry_run:
                try:
                    if self._exists(exp):
                        res.skipped += 1
                        res.notes.append(
                            f"experiment {exp.id} is already in Langfuse: its traces were not sent again"
                        )
                        continue
                except LangfuseError as exc:
                    res.errors.append(str(exc))
                    continue
            for chunk in [exp.items[i : i + SPAN_BATCH] for i in range(0, len(exp.items), SPAN_BATCH)]:
                summary = (
                    f"experiment {exp.id} ({exp.side}, dataset {exp.dataset_id}): {len(chunk)} item traces, "
                    f"trace ids {chunk[0].trace_id} .. {chunk[-1].trace_id}"
                    + ("; inputs and outputs included (scrubbed)" if include_content else "; no content")
                )
                res.requests.append(("POST", OTEL, summary))
                if self.dry_run:
                    continue
                try:
                    self.api.request("POST", OTEL, body=otel_payload(exp, chunk),
                                     headers={"x-langfuse-ingestion-version": "4"})  # fmt: skip
                except LangfuseError as exc:
                    res.errors.append(str(exc))
                    failed = True
            if not self.dry_run and not failed:
                res.written += 1
            res.ids.append(exp.id)
        return res.add(self.post_scores(experiment_scores(record, exps, self.scrub)))

    # -- prompts ------------------------------------------------------------------------------------------
    def _prompt(self, name: str, label: str) -> dict | None:
        path = f"{PROMPTS}/{urllib.parse.quote(name, safe='')}"
        try:
            return self.api.get(path, {"label": label, "resolve": False})
        except LangfuseError as exc:
            if exc.status == 404:
                return None
            raise

    def post_prompt_version(self, version: PromptVersion) -> PushResult:
        res = PushResult()
        kind = version.kind
        summary = (
            f"prompt {version.name}: a new {kind} version from {version.config_key or 'the candidate'} "
            f"(sha256 {version.digest}), labels {version.labels}, config carried over from the current "
            f"version plus config.fiden (run {version.run_id})"
        )
        res.requests.append(("POST", PROMPTS, summary))
        if self.dry_run:
            return res
        try:
            certified = self._prompt(version.name, CERTIFIED_LABEL)
            if (
                certified
                and ((certified.get("config") or {}).get("fiden") or {}).get("run") == version.run_id
            ):
                res.skipped += 1
                res.notes.append(f"prompt {version.name}: version {certified.get('version')} is already "
                                 f"certified by run {version.run_id}")  # fmt: skip
                return res
            current = self._prompt(version.name, "production") or self._prompt(version.name, "latest")
            if current is None:
                res.errors.append(f"prompt {version.name} is not in Langfuse: create it there first "
                                  "(fiden only adds versions to a prompt you manage)")  # fmt: skip
                return res
            if current.get("type") and current["type"] != kind:
                res.errors.append(f"prompt {version.name} is a {current['type']} prompt; "
                                  f"{version.config_key} holds a {kind} prompt")  # fmt: skip
                return res
            config = current.get("config") if isinstance(current.get("config"), dict) else {}
            _, made = self.api.request(
                "POST", PROMPTS, body=prompt_payload(version, config), idempotent=False
            )
        except LangfuseError as exc:
            res.errors.append(str(exc))
            return res
        res.written += 1
        res.ids.append(f"{version.name}@{made.get('version')}")
        res.notes.append(f"prompt {version.name}: version {made.get('version')} labeled "
                         f"{', '.join(version.labels)}; promote it to production in Langfuse when you choose")  # fmt: skip
        return res
