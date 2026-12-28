"""Write fiden's results to LangSmith, for `fiden push langsmith` and `fiden gate --push langsmith`.

Every endpoint and field is from https://api.smith.langchain.com/openapi.json and the docs it links;
requests go through `LangSmithAPI.send` (`fiden.tracing.http_api`: the `X-API-Key` header, plus
`X-Tenant-Id` for an org-scoped key; pacing; 429 retried after Retry-After). Credentials come only
from LANGSMITH_API_KEY (or LANGCHAIN_API_KEY), LANGSMITH_ENDPOINT and LANGSMITH_WORKSPACE_ID, and a
dry run reads none of them.

- **Feedback**: `POST /api/v1/feedback` (FeedbackCreateSchema), one per result, on the run it is about
  (`run_id`: the trace's root run, or a component's run with `--component`), with its `trace_id` and
  the tracing project's id as `session_id` (required). Its `id` is derived from the subject and the
  name, and `created_at` is fixed to the trace's start, so the same result always has the same id; if
  LangSmith answers 409 for an id it already has, the feedback is replaced in place with
  `PATCH /api/v1/feedback/{id}` ("Replace an existing feedback entry"). Booleans and numbers are the
  `score`, categorical results the `value`; the short reason is the `comment`; `feedback_source` is
  `{type: api}`.
- **Experiments**: `POST /api/v1/datasets/upload-experiment` (ExperimentResultsUpload), once per side:
  LangSmith's documented way to upload "an experiment that has already been run"
  (https://docs.langchain.com/langsmith/upload-existing-experiments). Both sides name the same external
  dataset (`fiden-test-<fingerprint>`, with an id derived from it), so LangSmith groups them under one
  dataset and its comparison view lines them up; each test run is one row whose `row_id` is derived
  from the dataset and the item, the same on both sides. Each row carries `fiden.score` and
  `fiden.verdict` as evaluation scores, and the verdict is the candidate's summary score
  `fiden.gate`, with the CI and sign-test p in `experiment_metadata`. An experiment of that name
  that is already there (`GET /api/v2/sessions?name=`) is not uploaded again.
- **Prompts**: a new commit of the Prompt Hub repo (`POST /api/v1/commits/{owner}/{repo}`, with the
  latest commit as `parent_commit`) whose manifest is the latest one with only the template text
  replaced, so a `prompt | model` manifest keeps its model and settings, and fiden's evidence (the
  gate run and when it ran) in the template's `metadata.fiden`. Its `description` is the commit
  message naming the gate run and the evidence. The commit is tagged `fiden-certified`
  (`POST /api/v1/repos/{owner}/{repo}/tags`, or `PATCH .../tags/fiden-certified` to move it). fiden
  never sets `production` or any other tag: promotion stays a human step.
"""

from __future__ import annotations

import copy
import re
import string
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
    stable_uuid,
)
from fiden.sinks.records import Experiment, experiment_scores, experiments
from fiden.tracing.http_api import iso
from fiden.tracing.langsmith_api import LangSmithAPI, LangSmithError

FEEDBACK = "/api/v1/feedback"
UPLOAD = "/api/v1/datasets/upload-experiment"
SESSIONS = "/api/v2/sessions"
SOURCE = {"type": "api", "metadata": {"writer": "fiden"}}


# -- payloads -------------------------------------------------------------------------------------------
def _value(s: Score) -> dict:
    if s.kind == "boolean":
        return {"score": bool(s.value)}
    if s.kind == "numeric":
        return {"score": float(s.value)}
    return {"value": str(s.value)}


def feedback_payload(s: Score) -> dict:
    """One FeedbackCreateSchema, for a score on a trace or one of its runs."""
    body: dict[str, Any] = {"id": s.id, "key": s.name, **_value(s), "feedback_source": SOURCE}
    if s.trace_id:
        body["run_id"] = s.observation_id or s.trace_id
        body["trace_id"] = s.trace_id
    if s.container:
        body["session_id"] = s.container
    if s.comment:
        body["comment"] = s.comment
    if s.at:
        body["created_at"] = iso(s.at)
    if s.metadata:
        body["extra"] = dict(s.metadata)
    return body


def core_feedback(s: Score) -> dict:
    """One FeedbackCreateCoreSchema: a score inside an uploaded experiment."""
    body: dict[str, Any] = {"id": s.id, "key": s.name, **_value(s), "feedback_source": SOURCE}
    if s.comment:
        body["comment"] = s.comment
    return body


def upload_payload(exp: Experiment, scores: list[Score], include_content: bool) -> dict:
    """One ExperimentResultsUpload for one side of a gate run."""
    by_obs: dict[str, list[Score]] = {}
    summary = []
    for s in scores:
        if s.experiment_id == exp.id:
            summary.append(core_feedback(s))
        elif s.observation_id:
            by_obs.setdefault(s.observation_id, []).append(s)
    rows = []
    for it in exp.items:
        row: dict[str, Any] = {
            "row_id": stable_uuid("langsmith-row", exp.dataset_id, it.item),
            "inputs": {"input": it.input} if include_content and it.input is not None
            else {"case": it.case, "trial": it.trial},
            "actual_outputs": {"output": it.output} if include_content and it.output is not None
            else {"score": it.score, "passed": it.passed, **({"detail": it.detail} if it.detail else {}), **({"error_class": it.error_class} if it.error_class else {})},
            "evaluation_scores": [core_feedback(s) for s in by_obs.get(it.span_id, [])],
            "start_time": iso(it.start),
            "end_time": iso(it.end),
            "run_name": f"fiden gate item {it.item}",
            "run_metadata": {"fiden_run": exp.metadata["fiden_run"], "fiden_side": exp.side, "case": it.case,
                             "trial": it.trial},  # fmt: skip
        }  # fmt: skip
        if it.error:
            row["error"] = it.error
        rows.append(row)
    start = min((it.start for it in exp.items), default=0.0)
    end = max((it.end for it in exp.items), default=start)
    body: dict[str, Any] = {
        "experiment_name": exp.id,
        "experiment_description": exp.description,
        "dataset_id": stable_uuid("langsmith-dataset", exp.dataset_id),
        "dataset_name": exp.dataset_id,
        "dataset_description": "fiden's gate test set: one example per test case and trial",
        "experiment_start_time": iso(start),
        "experiment_end_time": iso(end),
        "experiment_metadata": dict(exp.metadata),
        "results": rows,
    }
    if summary:
        body["summary_experiment_scores"] = summary
    return body


# -- prompt manifests (LangChain's serialized prompts) -------------------------------------------------
_ROLE_CLASS = {
    "system": "SystemMessagePromptTemplate",
    "user": "HumanMessagePromptTemplate",
    "human": "HumanMessagePromptTemplate",
    "assistant": "AIMessagePromptTemplate",
    "ai": "AIMessagePromptTemplate",
}
_MUSTACHE = re.compile(r"\{\{\s*[#^/]?\s*([A-Za-z_][\w.]*)\s*\}\}")


def template_variables(text: str, fmt: str) -> list[str]:
    """The variables a template reads, in order of first use (f-string or mustache)."""
    names: list[str] = []
    if fmt == "mustache":
        found = [m.group(1).split(".")[0] for m in _MUSTACHE.finditer(text)]
    else:
        try:
            found = [f.split(".")[0].split("[")[0] for _, f, _, _ in string.Formatter().parse(text) if f]
        except ValueError:
            found = []
    for n in found:
        if n not in names:
            names.append(n)
    return names


def _ctor(kind: str, cls: str, **kwargs: Any) -> dict:
    mod = ["langchain", "prompts", kind] if kind else ["langchain", "prompts"]
    return {"lc": 1, "type": "constructor", "id": [*mod, cls], "kwargs": kwargs}


def _prompt_node(manifest: dict) -> dict | None:
    """The prompt template in a manifest: the manifest itself, or the first step of `prompt | model`."""
    cls = (manifest.get("id") or [""])[-1]
    if cls in ("PromptTemplate", "ChatPromptTemplate", "StructuredPrompt"):
        return manifest
    if cls == "RunnableSequence":
        first = (manifest.get("kwargs") or {}).get("first")
        return _prompt_node(first) if isinstance(first, dict) else None
    return None


def replace_prompt(manifest: Mapping, v: PromptVersion) -> dict:
    """The latest manifest with its template replaced by the version's text; everything else (the
    model a `prompt | model` binds, its settings, the template format) as it was."""
    out = copy.deepcopy(dict(manifest))
    node = _prompt_node(out)
    if node is None:
        raise ValueError(f"prompt {v.name}: its latest commit is not a prompt template fiden can update")
    cls, kw = node["id"][-1], node.setdefault("kwargs", {})
    if v.kind == "text":
        if cls != "PromptTemplate":
            raise ValueError(f"prompt {v.name} is a chat prompt; {v.config_key} holds a text prompt")
        fmt = kw.get("template_format") or "f-string"
        kw.update(template=v.prompt, input_variables=template_variables(v.prompt, fmt))
        return out
    if cls not in ("ChatPromptTemplate", "StructuredPrompt"):
        raise ValueError(f"prompt {v.name} is a text prompt; {v.config_key} holds a chat prompt")
    old = [m for m in kw.get("messages") or [] if isinstance(m, dict)]
    fmt = next((((m.get("kwargs") or {}).get("prompt") or {}).get("kwargs", {}).get("template_format")
                for m in old if ((m.get("kwargs") or {}).get("prompt") or {}).get("kwargs")), None) or "f-string"  # fmt: skip
    messages, names = [], []
    for m in v.prompt:
        role = str(m["role"]).lower()
        if role not in _ROLE_CLASS:
            raise ValueError(f"prompt {v.name}: LangSmith has no {m['role']!r} message template")
        found = template_variables(m["content"], fmt)
        names += [n for n in found if n not in names]
        inner = _ctor(
            "prompt", "PromptTemplate", input_variables=found, template=m["content"], template_format=fmt
        )
        messages.append(_ctor("chat", _ROLE_CLASS[role], prompt=inner))
    kw.update(messages=messages, input_variables=names)
    return out


def stamp(manifest: dict, v: PromptVersion) -> dict:
    """The manifest with fiden's evidence (the gate run and when it ran) in its prompt template's
    `metadata.fiden`: the only part of a commit LangSmith gives back (`GET /api/v1/commits/{owner}/
    {repo}/{commit}` returns the hash and the manifest), so it is where the next push reads which run
    certified it. LangChain keeps a template's `metadata` and adds it to the runs it traces."""
    out = copy.deepcopy(manifest)
    node = _prompt_node(out)
    if node is not None:
        kw = node.setdefault("kwargs", {})
        meta = kw.get("metadata") if isinstance(kw.get("metadata"), dict) else {}
        kw["metadata"] = {**meta, "fiden": {"run": v.run_id, "at": v.evidence.get("at")}}
    return out


def evidence_of(manifest: Any) -> dict:
    """fiden's evidence on a commit's manifest (`stamp`), else nothing."""
    node = _prompt_node(manifest) if isinstance(manifest, dict) else None
    meta = ((node or {}).get("kwargs") or {}).get("metadata")
    ev = meta.get("fiden") if isinstance(meta, dict) else None
    return ev if isinstance(ev, dict) else {}


def split_name(name: str) -> tuple[str, str]:
    """`owner/repo`, or a repo in the key's own workspace (`-`)."""
    owner, _, repo = name.rpartition("/")
    return owner or "-", repo


# -- the sink -------------------------------------------------------------------------------------------
class LangSmithSink(CertifiesPrompts):
    name = "langsmith"
    default_rate = 300  # requests a minute; LangSmith Cloud allows 1,000 per 10 s per key on most endpoints

    def __init__(self, api: LangSmithAPI | None, *, dry_run: bool = False, scrub: Scrub | None = None):
        if api is None and not dry_run:
            raise ValueError("a LangSmith sink needs an API client unless it is a dry run")
        self.api, self.dry_run, self.scrub = api, dry_run, scrub or Scrub()

    @classmethod
    def from_env(
        cls,
        *,
        dry_run: bool = False,
        scrub: Scrub | None = None,
        environ: Mapping[str, str] | None = None,
        **kw,
    ) -> LangSmithSink:
        return cls(None if dry_run else LangSmithAPI.from_env(environ, **kw), dry_run=dry_run, scrub=scrub)

    def __repr__(self) -> str:
        return f"LangSmithSink({self.api!r}, dry_run={self.dry_run})"

    # -- feedback -----------------------------------------------------------------------------------------
    def post_scores(self, scores: list[Score]) -> PushResult:
        res = PushResult()
        placed = [s for s in scores if s.container and s.trace_id]
        if len(placed) < len(scores):
            res.notes.append(f"{len(scores) - len(placed)} scores are on traces without a LangSmith project id "
                             "(fiden import langsmith reads it): not written")  # fmt: skip
        bodies = list({b["id"]: b for b in map(feedback_payload, placed)}.values())  # the last wins
        for b in bodies:
            extra = f"  comment: {len(b['comment'])} chars" if b.get("comment") else ""
            what = b.get("score", b.get("value"))
            res.requests.append(("POST", FEEDBACK, f"{b['id']}  {b['key']} = {what}  run {b['run_id']} "
                                 f"trace {b['trace_id']}{extra}"))  # fmt: skip
            res.ids.append(b["id"])
            if self.dry_run:
                continue
            try:  # the id makes sending it again safe
                self.api.send("POST", FEEDBACK, body=b)
            except LangSmithError as exc:
                if exc.status != 409:
                    res.errors.append(str(exc))
                    res.rejected += 1
                    continue
                try:  # already there: replace it in place
                    patch = {k: b[k] for k in ("score", "value", "comment") if k in b}
                    self.api.send("PATCH", f"{FEEDBACK}/{b['id']}", body=patch)
                except LangSmithError as exc2:
                    res.errors.append(str(exc2))
                    res.rejected += 1
                    continue
            res.written += 1
        return res

    # -- experiments --------------------------------------------------------------------------------------
    def _exists(self, name: str) -> bool:
        page = self.api.get(SESSIONS, {"name": name, "page_size": 1})
        return any(isinstance(p, dict) and p.get("name") == name for p in page.get("items") or [])

    def post_experiment(self, record: dict, *, include_content: bool = False) -> PushResult:
        """The gate run's two experiments (baseline, candidate), one row per test run with its scores,
        and the verdict as the candidate's summary score."""
        res = PushResult()
        exps = experiments(record, self.scrub, include_content)
        if not exps:
            res.notes.append("no runs to write: the gate decided before running a test case")
            return res
        scores = experiment_scores(record, exps, self.scrub)
        for exp in exps:
            body = upload_payload(exp, scores, include_content)
            content = "; inputs and outputs included (scrubbed)" if include_content else "; no content"
            res.requests.append(("POST", UPLOAD, f"experiment {exp.id} ({exp.side}, dataset {exp.dataset_id}): "
                                 f"{len(body['results'])} rows, "
                                 f"{sum(len(r['evaluation_scores']) for r in body['results'])} scores"
                                 + (", the verdict as a summary score" if body.get("summary_experiment_scores") else "")
                                 + content))  # fmt: skip
            res.ids.append(exp.id)
            if self.dry_run:
                continue
            try:
                if self._exists(exp.id):
                    res.skipped += 1
                    res.notes.append(f"experiment {exp.id} is already in LangSmith: not uploaded again")
                    continue
                self.api.send("POST", UPLOAD, body=body, idempotent=False)  # LangSmith makes the session
            except LangSmithError as exc:
                res.errors.append(f"experiment {exp.id}: {exc}")
                continue
            res.written += 1
        return res

    # -- prompts ------------------------------------------------------------------------------------------
    def _get(self, path: str) -> Any:
        try:
            return self.api.get(path)
        except LangSmithError as exc:
            if exc.status == 404:
                return None
            raise

    @staticmethod
    def _paths(version: PromptVersion) -> tuple[str, str, str]:
        owner, repo = split_name(version.name)
        base = f"{urllib.parse.quote(owner, safe='')}/{urllib.parse.quote(repo, safe='')}"
        return base, f"/api/v1/commits/{base}", f"/api/v1/repos/{base}/tags"

    def version_request(self, version: PromptVersion) -> tuple[str, str, str]:
        _, commits, _ = self._paths(version)
        return ("POST", commits, f"prompt {version.name}: a new {version.kind} commit from "
                f"{version.config_key or 'the candidate'} (sha256 {version.digest}), the latest manifest with "
                f"its template replaced, tagged {CERTIFIED_LABEL} (run {version.run_id})")  # fmt: skip

    def certified(self, version: PromptVersion) -> Certified | None:
        _, commits, tags = self._paths(version)
        tag = self._get(f"{tags}/{CERTIFIED_LABEL}")
        if not tag or not tag.get("commit_hash"):
            return None
        commit = self._get(f"{commits}/{urllib.parse.quote(str(tag['commit_hash']), safe='')}") or {}
        return Certified.of(f"commit {tag['commit_hash']}", evidence_of(commit.get("manifest")),
                            tag.get("updated_at") or tag.get("created_at"), tag)  # fmt: skip

    def put_version(self, version: PromptVersion, held: Certified | None, res: PushResult) -> None:
        base, commits, tags = self._paths(version)
        got = self._get(f"/api/v1/repos/{base}")
        if not got or not isinstance(got.get("repo"), dict):
            res.errors.append(f"prompt {version.name} is not in LangSmith: create it there first "
                              "(fiden only adds commits to a prompt you manage)")  # fmt: skip
            return
        info = got["repo"]
        latest = (info.get("latest_commit_manifest") or {}).get("manifest")
        if not isinstance(latest, dict):
            latest = (self._get(f"{commits}/latest") or {}).get("manifest")
        if not isinstance(latest, dict):
            res.errors.append(
                f"prompt {version.name} has no commit to build on: commit it in LangSmith first"
            )
            return
        if evidence_of(latest).get("run") == version.run_id:  # an earlier push committed it, then failed
            res.errors.append(f"prompt {version.name}: the latest commit {info.get('last_commit_hash')} already "
                              f"holds run {version.run_id}'s prompt but is not tagged {CERTIFIED_LABEL}: tag it "
                              "in LangSmith (fiden does not commit the same prompt twice)")  # fmt: skip
            return
        try:
            manifest = stamp(replace_prompt(latest, version), version)
        except ValueError as exc:
            res.errors.append(str(exc))
            return
        body: dict[str, Any] = {"manifest": manifest, "description": version.commit_message}
        if info.get("last_commit_hash"):
            body["parent_commit"] = info["last_commit_hash"]
        made = (self.api.send("POST", commits, body=body, idempotent=False).body or {}).get("commit") or {}
        if not made.get("id"):
            res.errors.append(f"prompt {version.name}: LangSmith did not return the new commit's id")
            return
        move = {"commit_id": made["id"]}
        if held is not None:
            self.api.send("PATCH", f"{tags}/{CERTIFIED_LABEL}", body=move)
        else:
            self.api.send("POST", tags, body={"tag_name": CERTIFIED_LABEL, **move})
        res.written += 1
        res.ids.append(f"{version.name}:{made.get('commit_hash')}")
        res.notes.append(f"prompt {version.name}: commit {made.get('commit_hash')} tagged {CERTIFIED_LABEL}; tag it "
                         "production in LangSmith when you choose (code that pulls the prompt without a tag gets "
                         "the latest commit, this one, now)")  # fmt: skip
