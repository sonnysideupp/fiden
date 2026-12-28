"""Write fiden's results to Braintrust, for `fiden push braintrust` and `fiden gate --push braintrust`.

Every endpoint and field is from Braintrust's OpenAPI spec
(https://github.com/braintrustdata/braintrust-openapi, openapi/spec.json); requests go through
`BraintrustAPI.send` (`fiden.tracing.http_api`: bearer auth, the spec's only scheme; pacing; 429
retried after Retry-After). Credentials come only from BRAINTRUST_API_KEY and BRAINTRUST_API_URL, and
experiments and prompts go to the project in BRAINTRUST_PROJECT (a name or an id). A dry run reads
none of them.

- **Scores** on imported traces: `POST /v1/project_logs/{project_id}/insert` (an experiment's rows:
  `POST /v1/experiment/{id}/insert`) with one merge row per span, `{id, _is_merge: true, scores,
  metadata: {fiden: ...}}`. This is what the SDK's `log_feedback` sends for scores
  (py/src/braintrust/logger.py, `_log_feedback_impl`): a merge touches only the keys given, so the
  trace's own data, scores and metadata stay, and sending it again sets the same values. A
  Braintrust score is a number in [0, 1], so a boolean is 1 or 0 and goes in `scores` as
  `fiden_verdict`, `fiden_judge_disagrees`, ... (no dots: SQL reads a score name as a path). Every
  result, with its short reason, is also in `metadata.fiden.<name>` (`{value, reason}`), which is
  where categorical ones (failure type, audit flags, blame) live. No comment is written: the SDK
  files a comment as a new row under a random id, so pushing twice would add it twice.
- **Experiments**: `POST /v1/experiment` per side, named `fiden-gate-<run>-<side>` ("creating an
  experiment with the same name as an existing experiment will return the existing one
  un-modified"), the candidate's `base_exp_id` set to the baseline's so Braintrust's comparison view
  opens on the pair. The verdict, CI and sign-test p are each experiment's `metadata`. Each test run is
  one row (`POST /v1/experiment/{id}/insert`) under an id derived from the run and the item (an
  insert with an existing id replaces that row), with `fiden_score` and `fiden_verdict` in `scores`.
  Both sides' rows carry the same `input` for an item, which is what Braintrust matches rows on.
- **Prompts**: `POST /v1/prompt` with the prompt's slug "appends a new version" of a prompt that
  exists. Its `prompt_data` is the current version's with the prompt block replaced (so model,
  parameters, tools and parser stay), and its `description` names the gate run and the evidence,
  starting `[fiden-certified]` and ending with fiden's evidence as JSON (`fiden-evidence {"run", "at"}`),
  which the next push reads back to keep the current version from going back to an older run's. Braintrust prompts have no version labels; `environment_slugs` (which
  assigns an environment such as production) is never sent: promotion stays a human step.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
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
from fiden.sinks.records import Experiment, ExperimentItem, experiments
from fiden.tracing.braintrust_api import (
    ENV_PROJECT,
    FIDEN_METADATA_KEY,
    FIDEN_SCORE_PREFIX,
    BraintrustAPI,
    BraintrustError,
)
from fiden.tracing.http_api import iso

EXPERIMENT = "/v1/experiment"
PROMPT = "/v1/prompt"
ROW_BATCH = 200  # rows per insert request
CERTIFIED_MARK = f"[{CERTIFIED_LABEL}]"
EVIDENCE_MARK = "fiden-evidence "  # the description's last part: {"run": ..., "at": ...} as JSON
_EVIDENCE = re.compile(re.escape(EVIDENCE_MARK) + r"(\{[^{}]*\})\s*$")
_LEGACY_RUN = re.compile(re.escape(CERTIFIED_MARK) + r" fiden gate (\S+?):")


def describe(v: PromptVersion) -> str:
    """A certified version's description: the mark, the commit message, and fiden's evidence (the gate
    run and when it ran) as JSON at the end, where the next push reads it back. A Braintrust prompt
    has no labels and takes no metadata, so the description is where this lives."""
    tail = EVIDENCE_MARK + json.dumps({"run": v.run_id, "at": v.evidence.get("at")})
    return f"{CERTIFIED_MARK} {v.commit_message}"[: 3990 - len(tail)] + " " + tail


def evidence_of(description: Any) -> dict:
    """fiden's evidence on a prompt version (`describe`), else nothing; a version described before the
    evidence was written names its run only."""
    text = str(description or "")
    m = _EVIDENCE.search(text)
    if m:
        try:
            ev = json.loads(m.group(1))
        except ValueError:
            ev = None
        if isinstance(ev, dict):
            return ev
    m = _LEGACY_RUN.match(text)
    return {"run": m.group(1)} if m else {}


def score_key(name: str) -> str:
    """`fiden.verdict` -> `fiden_verdict`: a Braintrust score name."""
    return FIDEN_SCORE_PREFIX + name.removeprefix("fiden.").replace(".", "_")


def insert_path(container: str) -> str:
    """`project_logs:<id>` or `experiment:<id>` -> its insert endpoint."""
    kind, _, oid = container.partition(":")
    if kind not in ("project_logs", "experiment") or not oid:
        raise ValueError(f"not a Braintrust log or experiment: {container!r}")
    return f"/v1/{kind}/{oid}/insert"


def merge_rows(scores: list[Score]) -> dict[str, list[dict]]:
    """Scores as merge rows, by the insert endpoint they go to: one row per span, the last value of a
    score winning."""
    rows: dict[str, dict[str, dict]] = defaultdict(dict)
    for s in scores:
        row_id = s.observation_id or s.trace_id
        if not (s.container and row_id):  # push_gate only makes scores with both; never write a row nowhere
            raise ValueError(f"a Braintrust score without a container or row id: {s.name}")
        row = rows[insert_path(s.container)].setdefault(
            row_id, {"id": row_id, "_is_merge": True, "metadata": {FIDEN_METADATA_KEY: {}}}
        )
        value = s.value
        if s.kind == "boolean":
            value = bool(s.value)
            row.setdefault("scores", {})[score_key(s.name)] = 1 if value else 0
        elif s.kind == "numeric":
            value = float(s.value)
            if 0.0 <= value <= 1.0:
                row.setdefault("scores", {})[score_key(s.name)] = value
        else:
            value = str(s.value)
        entry = {"value": value, **({"reason": s.comment} if s.comment else {})}
        fid = row["metadata"][FIDEN_METADATA_KEY]
        if s.key:
            fid.setdefault(s.short_name, {})[s.key] = entry
        else:
            fid[s.short_name] = entry
    return {path: list(by.values()) for path, by in rows.items()}


def item_row(exp: Experiment, it: ExperimentItem, include_content: bool) -> dict:
    """One test run as an experiment row (InsertExperimentEvent)."""
    scores: dict[str, float] = {}
    if it.score is not None and 0.0 <= float(it.score) <= 1.0:
        scores[score_key("fiden.score")] = float(it.score)
    if it.passed is not None:
        scores[score_key("fiden.verdict")] = 1 if it.passed else 0
    plain_out = {
        "score": it.score,
        "passed": it.passed,
        **({"detail": it.detail} if it.detail else {}),
        **({"error_class": it.error_class} if it.error_class else {}),
    }
    row: dict[str, Any] = {
        "id": stable_uuid("braintrust-row", exp.id, it.item),
        "span_id": it.trace_id,
        "root_span_id": it.trace_id,
        "span_parents": [],
        "created": iso(it.start),
        "input": it.input
        if include_content and it.input is not None
        else {"case": it.case, "trial": it.trial},
        "output": it.output if include_content and it.output is not None else plain_out,
        "metadata": {
            "fiden_run": exp.metadata["fiden_run"],
            "fiden_side": exp.side,
            "case": it.case,
            "trial": it.trial,
            "fiden_item": it.item,
        },  # fmt: skip
        "metrics": {"start": it.start, "end": it.end},
        "span_attributes": {"name": f"fiden gate item {it.item}", "type": "eval"},
    }
    if scores:
        row["scores"] = scores
    if (
        it.detail
    ):  # only with include_content (`experiments`); the other sinks carry it as the verdict's comment
        row["metadata"]["fiden_detail"] = it.detail
    if it.error:
        row["error"] = it.error
    return row


def prompt_block(v: PromptVersion, current: Mapping | None) -> dict:
    """The prompt block of a new version: chat messages, or a completion's text. A chat block's other
    fields (its tools) are carried over."""
    if v.kind == "chat":
        keep = {k: x for k, x in dict(current or {}).items() if k not in ("type", "messages")}
        return {
            **keep,
            "type": "chat",
            "messages": [{"role": m["role"], "content": m["content"]} for m in v.prompt],
        }
    return {"type": "completion", "content": v.prompt}


class BraintrustSink(CertifiesPrompts):
    name = "braintrust"
    default_rate = 60  # requests a minute; the inserts are batched

    def __init__(
        self,
        api: BraintrustAPI | None,
        *,
        project: str | None = None,
        dry_run: bool = False,
        scrub: Scrub | None = None,
    ):
        if api is None and not dry_run:
            raise ValueError("a Braintrust sink needs an API client unless it is a dry run")
        self.api, self.dry_run, self.scrub = api, dry_run, scrub or Scrub()
        self.project = project
        self._project_id: str | None = None

    @classmethod
    def from_env(
        cls,
        *,
        dry_run: bool = False,
        scrub: Scrub | None = None,
        environ: Mapping[str, str] | None = None,
        **kw,
    ) -> BraintrustSink:
        env = os.environ if environ is None else environ
        project = (env.get(ENV_PROJECT) or "").strip() or None
        api = None if dry_run else BraintrustAPI.from_env(environ, **kw)
        return cls(api, project=project, dry_run=dry_run, scrub=scrub)

    def __repr__(self) -> str:
        return f"BraintrustSink({self.api!r}, dry_run={self.dry_run})"

    def check_runs(self) -> None:
        """A gate run's experiments and prompts go to a project: fail before the gate runs without one."""
        if not self.project:
            raise BraintrustError(
                f"set {ENV_PROJECT} (the Braintrust project to write experiments and prompts to)"
            )

    def _pid(self) -> str:
        self.check_runs()
        if self._project_id is None:
            self._project_id = str(self.api.project(self.project)["id"])
        return self._project_id

    # -- scores -------------------------------------------------------------------------------------------
    def post_scores(self, scores: list[Score]) -> PushResult:
        res = PushResult()
        placed = [s for s in scores if s.container]
        if len(placed) < len(scores):
            res.notes.append(f"{len(scores) - len(placed)} scores are on traces whose root row was not read from "
                             "Braintrust (fiden import braintrust): not written")  # fmt: skip
        by_id = {s.id: s for s in placed}  # one per id: the last wins
        for path, rows in merge_rows(list(by_id.values())).items():
            for batch in batches(rows, ROW_BATCH):
                n = sum(len(r["metadata"][FIDEN_METADATA_KEY]) for r in batch)
                lines = [f"  {r['id']}  " + ", ".join(sorted(r["metadata"][FIDEN_METADATA_KEY]))
                         + (f"  scores {sorted(r['scores'])}" if r.get("scores") else "") for r in batch]  # fmt: skip
                res.requests.append(
                    ("POST", path, "\n".join([f"{len(batch)} merge rows ({n} results)", *lines]))
                )
                res.ids += [r["id"] for r in batch]
                if self.dry_run:
                    continue
                try:  # a merge with the same values sets the same values: safe to send again
                    self.api.send("POST", path, body={"events": batch})
                except BraintrustError as exc:
                    res.errors.append(str(exc))
                    res.rejected += n
                    continue
                res.written += n
        return res

    # -- experiments --------------------------------------------------------------------------------------
    def post_experiment(self, record: dict, *, include_content: bool = False) -> PushResult:
        """The gate run's two experiments (baseline, candidate) and one row per test run. The verdict
        is in each experiment's metadata."""
        res = PushResult()
        exps = experiments(record, self.scrub, include_content)
        if not exps:
            res.notes.append("no runs to write: the gate decided before running a test case")
            return res
        try:
            pid = "<project>" if self.dry_run else self._pid()
        except BraintrustError as exc:
            res.errors.append(str(exc))
            return res
        base_id = None
        for exp in exps:
            body: dict[str, Any] = {"project_id": pid, "name": exp.id, "description": exp.description,
                                    "metadata": {**exp.metadata, "fiden_dataset": exp.dataset_id}, "tags": ["fiden"]}  # fmt: skip
            if exp.side == "candidate" and base_id:
                body["base_exp_id"] = base_id
            res.requests.append(("POST", EXPERIMENT, f"experiment {exp.id} ({exp.side}): created, or the existing one "
                                 f"of that name returned unchanged"))  # fmt: skip
            rows = [item_row(exp, it, include_content) for it in exp.items]
            content = "; inputs and outputs included (scrubbed)" if include_content else "; no content"
            for chunk in batches(rows, ROW_BATCH):
                res.requests.append(("POST", "/v1/experiment/{id}/insert", f"experiment {exp.id}: {len(chunk)} rows, "
                                     f"ids {chunk[0]['id']} .. {chunk[-1]['id']}{content}"))  # fmt: skip
            res.ids.append(exp.id)
            if self.dry_run:
                continue
            try:
                existed = self.api.experiment(pid, exp.id) is not None
                made = self.api.send("POST", EXPERIMENT, body=body).body
                eid = str(made["id"])
                for chunk in batches(rows, ROW_BATCH):  # the ids make sending them again replace, not add
                    self.api.send("POST", f"{EXPERIMENT}/{eid}/insert", body={"events": chunk})
            except (BraintrustError, KeyError, TypeError) as exc:
                res.errors.append(f"experiment {exp.id}: {exc}")
                continue
            if exp.side == "baseline":
                base_id = eid
            if existed:
                res.skipped += 1
                res.notes.append(f"experiment {exp.id} is already in Braintrust: its rows were written again "
                                 "under the same ids, which adds nothing")  # fmt: skip
            else:
                res.written += 1
        return res

    # -- prompts ------------------------------------------------------------------------------------------
    def version_request(self, version: PromptVersion) -> tuple[str, str, str]:
        return ("POST", PROMPT, f"prompt {version.name}: a new {version.kind} version from "
                f"{version.config_key or 'the candidate'} (sha256 {version.digest}), described {CERTIFIED_MARK}, "
                f"prompt data carried over from the current version (run {version.run_id})")  # fmt: skip

    def certified(self, version: PromptVersion) -> Certified | None:
        """The current version: a Braintrust prompt has no labels, so the version code loads without an
        environment is the one fiden certifies."""
        current = next(
            iter(self.api.objects(PROMPT, {"project_id": self._pid(), "slug": version.name})), None
        )
        if current is None:
            return None
        return Certified.of(f"current version {current.get('_xact_id') or ''}".rstrip(),
                            evidence_of(current.get("description")), current.get("created"), current)  # fmt: skip

    def put_version(self, version: PromptVersion, held: Certified | None, res: PushResult) -> None:
        kind = version.kind
        current = held.raw if held is not None else None
        if current is None:
            res.errors.append(f"prompt {version.name} is not in Braintrust project {self.project}: create it "
                              "there first (fiden only adds versions to a prompt you manage)")  # fmt: skip
            return
        data = dict(current.get("prompt_data") or {})
        block = data.get("prompt") if isinstance(data.get("prompt"), dict) else {}
        want = "chat" if kind == "chat" else "completion"
        if block.get("type") and block["type"] != want:
            res.errors.append(f"prompt {version.name} is a {block['type']} prompt; "
                              f"{version.config_key} holds a {kind} prompt")  # fmt: skip
            return
        data.pop("origin", None)  # where the current version came from, not this one
        body = {"project_id": self._pid(), "name": current.get("name") or version.name, "slug": version.name,
                "description": describe(version), "prompt_data": {**data, "prompt": prompt_block(version, block)}}  # fmt: skip
        if current.get("tags"):
            body["tags"] = list(current["tags"])
        if current.get("function_type"):
            body["function_type"] = current["function_type"]
        made = self.api.send("POST", PROMPT, body=body, idempotent=False).body
        res.written += 1
        res.ids.append(f"{version.name}@{made.get('_xact_id')}")
        res.notes.append(f"prompt {version.name}: a new version {made.get('_xact_id')} described {CERTIFIED_MARK}; "
                         "assign it to an environment in Braintrust when you choose (code that loads the latest "
                         "version without an environment gets it now)")  # fmt: skip
