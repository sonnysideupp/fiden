"""Write fiden's results to Arize Phoenix, for `fiden push phoenix` and `fiden gate --push phoenix`.

Every endpoint and field is from Phoenix's REST API spec (schemas/openapi.json in
https://github.com/Arize-ai/phoenix); requests go through `PhoenixAPI.send` (`fiden.tracing.http_api`:
a bearer token when PHOENIX_API_KEY is set; pacing; 429 retried after Retry-After). The server comes
from PHOENIX_ENDPOINT, PHOENIX_COLLECTOR_ENDPOINT or PHOENIX_BASE_URL, as for `fiden import phoenix`,
and a dry run reads none of them. fiden only talks to a Phoenix you run over its public API.

- **Annotations**: `POST /v1/trace_annotations`, or `POST /v1/span_annotations` for a result about one
  span (`--component`), `annotator_kind: CODE`. Each carries an `identifier` derived from its subject
  and name: "if provided, the annotation will be updated if it already exists", so a push run twice
  updates instead of adding. A boolean is a score of 1 or 0 with the label `true` or `false`, a
  number a score, a categorical result a label; the short reason is the `explanation`.
- **Experiments**: the gate's test set is a dataset, `fiden-test-<fingerprint>`
  (`POST /v1/datasets/upload?sync=true`, JSON, one example per test case and trial with an
  `example_ids` entry derived from it and `metadata.fiden_item` naming it), shared by both sides. Each
  side is an experiment on it (`POST /v1/datasets/{id}/experiments`) with the verdict, CI and
  sign-test p in its metadata; each test run is an experiment run
  (`POST /v1/experiments/{id}/runs`; 409 means it is already there) with `fiden.score` and
  `fiden.verdict` as its evaluations (`POST /v1/experiment_evaluations`, "create or update"). An
  experiment of that name on the dataset (`GET /v1/datasets/{id}/experiments`) is not created again:
  it is completed. The runs it lacks (`GET /v1/experiments/{id}/runs`) are written and every run's
  evaluations sent again, so a push that failed part-way is repaired by pushing again.
  `fiden import phoenix` skips experiments with `fiden_run` in their metadata.
- **Prompts**: `POST /v1/prompts/{name}/versions` adds a version with the latest version's model,
  provider, invocation parameters, tools and format (`GET /v1/prompts/{name}/latest`) and the new
  template, `metadata.fiden` holding the evidence and the commit message as its description, tagged
  `fiden-certified` (tags are unique within a prompt, so the tag moves). fiden never tags
  `production`: promotion stays a human step.
"""

from __future__ import annotations

import urllib.parse
from collections.abc import Mapping
from typing import Any

from fiden.sinks.base import (
    CERTIFIED_LABEL,
    Certified,
    CertifiesPrompts,
    PromptVersion,
    PushResult,
    Score,
    Scrub,
    batches,
    stable_uuid,
)
from fiden.sinks.records import Experiment, ExperimentItem, experiment_scores, experiments
from fiden.tracing.http_api import iso
from fiden.tracing.phoenix_api import PhoenixAPI, PhoenixError

TRACE_ANNOTATIONS, SPAN_ANNOTATIONS = "/v1/trace_annotations", "/v1/span_annotations"
UPLOAD = "/v1/datasets/upload"
EVALUATIONS = "/v1/experiment_evaluations"
ANNOTATION_BATCH = 100
ANNOTATOR = "CODE"
# The fields of a prompt version that a new one is made of (PromptVersionData); the rest of what the
# server returns (id, version number, tag names, ...) is its own.
VERSION_FIELDS = ("description", "metadata", "model_provider", "model_name", "template", "template_type",
                  "template_format", "invocation_parameters", "tools", "response_format", "custom_provider_id")  # fmt: skip


def _q(s: str) -> str:
    return urllib.parse.quote(str(s), safe="")


def result_of(s: Score) -> dict:
    """An AnnotationResult."""
    if s.kind == "boolean":
        out: dict[str, Any] = {"score": 1.0 if s.value else 0.0, "label": "true" if s.value else "false"}
    elif s.kind == "numeric":
        out = {"score": float(s.value)}
    else:
        out = {"label": str(s.value)}
    if s.comment:
        out["explanation"] = s.comment
    return out


def annotation_payload(s: Score) -> dict:
    """One TraceAnnotationData, or SpanAnnotationData for a score on a span."""
    body: dict[str, Any] = {"name": s.name, "annotator_kind": ANNOTATOR, "result": result_of(s), "identifier": s.id,
                            "metadata": {"writer": "fiden", **s.metadata}}  # fmt: skip
    if s.observation_id:
        body["span_id"] = s.observation_id
    else:
        body["trace_id"] = s.trace_id
    return body


def example_id(dataset: str, item: str) -> str:
    return stable_uuid("phoenix-example", dataset, item)


def run_output(it: ExperimentItem, include_content: bool) -> Any:
    if include_content and it.output is not None:
        return it.output
    return {
        "score": it.score,
        "passed": it.passed,
        **({"detail": it.detail} if it.detail else {}),
        **({"error_class": it.error_class} if it.error_class else {}),
    }


def template_of(v: PromptVersion) -> dict:
    if v.kind == "chat":
        return {"type": "chat", "messages": [{"role": m["role"], "content": m["content"]} for m in v.prompt]}
    return {"type": "string", "template": v.prompt}


class PhoenixSink(CertifiesPrompts):
    name = "phoenix"
    default_rate = 300  # requests a minute; Phoenix documents no limit, and runs go one per request

    def __init__(self, api: PhoenixAPI | None, *, dry_run: bool = False, scrub: Scrub | None = None):
        if api is None and not dry_run:
            raise ValueError("a Phoenix sink needs an API client unless it is a dry run")
        self.api, self.dry_run, self.scrub = api, dry_run, scrub or Scrub()

    @classmethod
    def from_env(
        cls,
        *,
        dry_run: bool = False,
        scrub: Scrub | None = None,
        environ: Mapping[str, str] | None = None,
        **kw,
    ) -> PhoenixSink:
        return cls(None if dry_run else PhoenixAPI.from_env(environ, **kw), dry_run=dry_run, scrub=scrub)

    def __repr__(self) -> str:
        return f"PhoenixSink({self.api!r}, dry_run={self.dry_run})"

    # -- annotations --------------------------------------------------------------------------------------
    def post_scores(self, scores: list[Score]) -> PushResult:
        res = PushResult()
        bodies = list(
            {b["identifier"]: b for b in map(annotation_payload, [s for s in scores if s.trace_id])}.values()
        )
        for path, key in ((TRACE_ANNOTATIONS, "trace_id"), (SPAN_ANNOTATIONS, "span_id")):
            for batch in batches([b for b in bodies if key in b], ANNOTATION_BATCH):
                lines = [f"  {b['identifier']}  {b['name']} {b['result'].get('label', b['result'].get('score'))}  "
                         f"{key.removesuffix('_id')} {b[key]}"
                         + (f"  explanation: {len(b['result']['explanation'])} chars" if "explanation" in b["result"] else "")
                         for b in batch]  # fmt: skip
                res.requests.append(("POST", path, "\n".join([f"{len(batch)} annotations", *lines])))
                res.ids += [b["identifier"] for b in batch]
                if self.dry_run:
                    continue
                try:  # the identifiers make sending a batch again an update
                    self.api.send("POST", path, {"sync": True}, {"data": batch})
                except PhoenixError as exc:
                    res.errors.append(str(exc))
                    res.rejected += len(batch)
                    continue
                res.written += len(batch)
        return res

    # -- experiments --------------------------------------------------------------------------------------
    def _dataset(self, exps: list[Experiment], include_content: bool) -> tuple[str, dict[str, str]]:
        """The gate's test set as a Phoenix dataset (made, or completed with missing items), and each
        item's example id."""
        name = exps[0].dataset_id
        items: dict[str, ExperimentItem] = {}
        for e in exps:
            for it in e.items:
                items.setdefault(it.item, it)
        try:
            ds_id: str | None = str(self.api.dataset(name)["id"])
        except PhoenixError as exc:
            if exc.status not in (404, 422):  # `PhoenixAPI.dataset`: no dataset of that name
                raise
            ds_id = None
        have = self._examples(ds_id) if ds_id else {}
        missing = [it for key, it in items.items() if key not in have]
        if missing:
            body = {
                "action": "append" if ds_id else "create",
                "name": name,
                "description": "fiden's gate test set: one example per test case and trial",
                "inputs": [
                    {"input": it.input}
                    if include_content and it.input is not None
                    else {"case": it.case, "trial": it.trial}
                    for it in missing
                ],  # fmt: skip
                "outputs": [{} for _ in missing],
                "metadata": [{"fiden_item": it.item, "case": it.case, "trial": it.trial} for it in missing],
                "example_ids": [example_id(name, it.item) for it in missing],
            }
            made = self.api.send("POST", UPLOAD, {"sync": True}, body, idempotent=False).body or {}
            ds_id = str((made.get("data") or {}).get("dataset_id") or ds_id or "")
            if not ds_id:
                raise PhoenixError(f"Phoenix did not return the id of dataset {name}")
            have = self._examples(ds_id)
        gone = [k for k in items if k not in have]
        if gone:
            raise PhoenixError(f"dataset {name} has no example for {', '.join(gone[:3])}")
        return ds_id, have

    def _examples(self, dataset_id: str) -> dict[str, str]:
        out = {}
        for ex in self.api.examples(dataset_id):
            item = (ex.get("metadata") or {}).get("fiden_item")
            if item is not None:
                out[str(item)] = str(ex["id"])
        return out

    def post_experiment(self, record: dict, *, include_content: bool = False) -> PushResult:
        """The gate run's test set as a dataset, its two sides as experiments on it, one run per test
        run with its evaluations. The verdict is in each experiment's metadata."""
        res = PushResult()
        exps = experiments(record, self.scrub, include_content)
        if not exps:
            res.notes.append("no runs to write: the gate decided before running a test case")
            return res
        scores = {
            (s.observation_id, s.name): s
            for s in experiment_scores(record, exps, self.scrub)
            if s.observation_id
        }
        content = "; inputs and outputs included (scrubbed)" if include_content else "; no content"
        res.requests.append(("POST", UPLOAD, f"dataset {exps[0].dataset_id}: created, or completed with the items "
                             f"it lacks (example ids from the items){content}"))  # fmt: skip
        for exp in exps:
            res.requests.append(
                ("POST", "/v1/datasets/{id}/experiments", f"experiment {exp.id} ({exp.side})")
            )
            res.requests.append(
                ("POST", "/v1/experiments/{id}/runs", f"experiment {exp.id}: {len(exp.items)} runs")
            )
            n = sum((it.span_id, k) in scores for it in exp.items for k in ("fiden.score", "fiden.verdict"))
            res.requests.append(("POST", EVALUATIONS, f"experiment {exp.id}: {n} evaluations"))
            res.ids.append(exp.id)
        if self.dry_run:
            return res
        try:
            ds_id, examples = self._dataset(exps, include_content)
            have = {e.get("name"): e for e in self.api.experiments(ds_id)}
        except PhoenixError as exc:
            res.errors.append(str(exc))
            return res
        for exp in exps:
            # An experiment that is already there is completed, not skipped: its missing runs are
            # written and every run's evaluations sent again (create or update), so a push that failed
            # part-way is repaired by pushing again, as for every sink.
            found = have.get(exp.id)
            try:
                if found is not None:
                    eid = str(found["id"])
                    ran = {(str(r.get("dataset_example_id")), int(r.get("repetition_number") or 1)): str(r["id"])
                           for r in self.api.runs(eid) if r.get("id")}  # fmt: skip
                else:
                    body = {"name": exp.id, "description": exp.description, "metadata": dict(exp.metadata),
                            "repetitions": 1}  # fmt: skip
                    made = self.api.send(
                        "POST", f"/v1/datasets/{_q(ds_id)}/experiments", body=body, idempotent=False
                    )
                    eid, ran = str(made.body["data"]["id"]), {}
                added = sum(self._run(eid, examples[it.item], it, scores, include_content, res, ran)
                            for it in exp.items)  # fmt: skip
            except (PhoenixError, KeyError, TypeError) as exc:
                res.errors.append(f"experiment {exp.id}: {exc}")
                continue
            if found is None:
                res.written += 1
            elif added:
                res.written += 1
                res.notes.append(f"experiment {exp.id} was already in Phoenix with {len(exp.items) - added} of "
                                 f"{len(exp.items)} runs: the {added} missing were written")  # fmt: skip
            else:
                res.skipped += 1
                res.notes.append(
                    f"experiment {exp.id} is already in Phoenix with every run: not created again"
                )
        return res

    def _run(self, eid: str, example: str, it: ExperimentItem, scores: dict, include_content: bool,
             res: PushResult, ran: dict | None = None) -> bool:  # fmt: skip
        """One test run and its evaluations; `ran` maps (example, repetition) to the experiment's runs
        already there. Whether a run was added."""
        run_id = (ran or {}).get((example, 1))
        added = run_id is None
        if run_id is None:
            body: dict[str, Any] = {"dataset_example_id": example, "output": run_output(it, include_content),
                                    "repetition_number": 1, "start_time": iso(it.start), "end_time": iso(it.end)}  # fmt: skip
            if it.error:
                body["error"] = it.error
            try:  # one run per (experiment, example, repetition): Phoenix refuses a second with 409
                run_id = str(
                    self.api.send("POST", f"/v1/experiments/{_q(eid)}/runs", body=body).body["data"]["id"]
                )
            except PhoenixError as exc:
                if exc.status == 409:
                    res.notes.append(f"experiment {eid}: the run of {it.item} is already there")
                    return False
                raise
        for name in ("fiden.score", "fiden.verdict"):
            s = scores.get((it.span_id, name))
            if s is None:
                continue
            ev = {"experiment_run_id": run_id, "name": name, "annotator_kind": ANNOTATOR, "start_time": iso(it.start),
                  "end_time": iso(it.end), "result": result_of(s), "metadata": {"writer": "fiden", **s.metadata}}  # fmt: skip
            self.api.send("POST", EVALUATIONS, body=ev)  # create or update: safe to send again
        return added

    # -- prompts ------------------------------------------------------------------------------------------
    def _version(self, path: str) -> dict | None:
        try:
            return (self.api.get(path) or {}).get("data")
        except PhoenixError as exc:
            if exc.status == 404:
                return None
            raise

    def version_request(self, version: PromptVersion) -> tuple[str, str, str]:
        return ("POST", f"/v1/prompts/{_q(version.name)}/versions", f"prompt {version.name}: a new {version.kind} "
                f"version from {version.config_key or 'the candidate'} (sha256 {version.digest}), tagged "
                f"{CERTIFIED_LABEL}, model settings carried over from the latest version plus metadata.fiden "
                f"(run {version.run_id})")  # fmt: skip

    def certified(self, version: PromptVersion) -> Certified | None:
        held = self._version(f"/v1/prompts/{_q(version.name)}/tags/{CERTIFIED_LABEL}")
        if not held:
            return None
        return Certified.of(f"version {held.get('id')}", (held.get("metadata") or {}).get("fiden"),
                            held.get("created_at"), held)  # fmt: skip

    def put_version(self, version: PromptVersion, held: Certified | None, res: PushResult) -> None:
        kind, name = version.kind, _q(version.name)
        current = self._version(f"/v1/prompts/{name}/latest")
        if current is None:
            res.errors.append(f"prompt {version.name} is not in Phoenix: create it there first "
                              "(fiden only adds versions to a prompt you manage)")  # fmt: skip
            return
        have = str((current.get("template") or {}).get("type") or "")
        want = "chat" if kind == "chat" else "string"
        if have and have != want:
            res.errors.append(f"prompt {version.name} is a {have} prompt; {version.config_key} holds a {kind} "
                              "prompt")  # fmt: skip
            return
        body = {k: current[k] for k in VERSION_FIELDS if current.get(k) is not None}
        body.update(template=template_of(version), description=version.commit_message,
                    metadata={**(current.get("metadata") or {}), "fiden": version.evidence})  # fmt: skip
        tags = [{"name": t, "description": f"fiden gate {version.run_id}"} for t in version.labels]
        made = (
            self.api.send("POST", f"/v1/prompts/{name}/versions", body={"version": body, "tags": tags},
                          idempotent=False).body or {}
        )  # fmt: skip
        vid = (made.get("data") or {}).get("id")
        res.written += 1
        res.ids.append(f"{version.name}@{vid}")
        res.notes.append(f"prompt {version.name}: version {vid} tagged {', '.join(version.labels)}; tag it "
                         "production in Phoenix when you choose (code that loads the latest version gets it now)")  # fmt: skip
