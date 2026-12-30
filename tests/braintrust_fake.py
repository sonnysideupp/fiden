"""A local fake of Braintrust's REST API, built from its published OpenAPI spec (cut to the operations
fiden calls in fixtures/braintrust/openapi.json), and the rows it serves.

Rows have the spec's ProjectLogsEvent, ExperimentEvent and DatasetEvent shapes (a test checks them
against the spec). The fake keeps every version of a row (`_xact_id`), so `/fetch` pages repeat a
row's older versions as the real one does; inserts replace a row by id, or deep-merge it with
`_is_merge`; `POST /v1/experiment` returns the existing experiment of a name unchanged; `POST
/v1/prompt` appends a version to a slug. `POST /btql` (documented, not in the spec) answers the one
query shape fiden sends, pages by trace and hands the cursor over in the `x-bt-cursor` header."""

from __future__ import annotations

import copy
import itertools
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from spec_check import Spec
from writeback_support import FakeAPI

from fiden.tracing.importers import parse_time

ORG = "0f000000-0000-4000-8000-0000000000aa"
PROJECT = "0b000000-0000-4000-8000-000000000001"
PROJECT_NAME = "support-bot"
EXPERIMENT = "0e000000-0000-4000-8000-000000000001"
FIDEN_EXPERIMENT = "0e000000-0000-4000-8000-0000000000ff"
DATASET = "0d000000-0000-4000-8000-000000000001"
KEY = "bt-sk-test-SECRET-do-not-print"
SPEC = Spec("braintrust", "openapi.json")
# Midnight UTC yesterday: recent, so `fiden start`'s default --since 7d sees the logs on any day (a fixed date
# aged out of it), and whole seconds, so timestamps print the same way every run.
T0 = float(int(time.time()) // 86400 * 86400 - 86400)


def when(offset: float) -> str:
    from fiden.tracing.http_api import iso

    return iso(T0 + offset)


def row(rid, span, root, parents=(), *, t=0.0, dur=1.0, xact=100, kind=None, name=None, **fields):
    """One project-logs row (ProjectLogsEvent)."""
    r = {
        "id": rid,
        "_xact_id": str(1000192656880881000 + xact),
        "created": when(t),
        "org_id": ORG,
        "project_id": PROJECT,
        "log_id": "g",
        "span_id": span,
        "root_span_id": root,
        "span_parents": list(parents),
        "span_attributes": {"name": name or kind or "span", "type": kind},
        "metrics": {"start": T0 + t, "end": T0 + t + dur},
    }
    r.update(fields)
    return r


def exp_row(rid, span, root, parents=(), **kw):
    r = row(rid, span, root, parents, **kw)
    for k in ("org_id", "log_id"):
        del r[k]
    r["experiment_id"] = kw.get("experiment_id", EXPERIMENT)
    return r


# trace A: a support run with a model call, a failing tool call and a scorer's span; trace B: a bare
# model call; trace C: started a month before the window; plus older versions and a scoring automation.
LOGS = [
    row("a0", "sA", "sA", kind="task", name="support", t=0, dur=4, input={"question": "refund order 7"},
        output={"answer": "Refund issued."}, scores={"thumbs": 0, "fiden_verdict": 1},
        metadata={"thread_id": "conv-1", "plan": "pro", "fiden": {"verdict": {"value": True}}}, tags=["prod"]),
    row("a1", "sA1", "sA", ["sA"], kind="llm", name="chat", t=0.5, dur=0.9, xact=101,
        input=[{"role": "user", "content": "refund order 7"}], output={"role": "assistant", "content": "..."},
        metadata={"model": "claude-x"},
        metrics={"start": T0 + 0.5, "end": T0 + 1.4, "prompt_tokens": 120, "completion_tokens": 30, "tokens": 150,
                 "prompt_cached_tokens": 100, "time_to_first_token": 0.25, "estimated_cost": 0.0021}),
    row("a1", "sA1", "sA", ["sA"], kind="llm", name="chat-draft", t=0.5, dur=0.1, xact=50),  # older version
    row("a2", "sA2", "sA", ["sA1"], kind="tool", name="refund", t=1.5, dur=1.0, xact=102,
        input={"order": 7}, error="order 7 already refunded"),
    row("a3", "sA3", "sA", ["sA"], kind="score", name="Factuality", t=3.0, dur=0.5, xact=103,
        scores={"Factuality": 0.4}),
    row("a4", "sA4", "sA", ["sA"], kind="score", name="online scorer", t=3.5, xact=104,
        span_attributes={"name": "online scorer", "type": "score", "purpose": "scorer"}, scores={"Helpful": 0.1}),
    row("b0", "sB", "sB", kind="llm", name="classify", t=60, dur=0.5, xact=105, input="spam?", output="no",
        scores={"thumbs": 1}, metrics={"start": T0 + 60, "end": T0 + 60.5, "prompt_tokens": 20, "completion_tokens": 1}),
    row("c0", "sC", "sC", kind="task", name="old run", t=-30 * 86400, xact=10, scores={"thumbs": 1}),
    row("d0", "sD", "sD", kind="function", name="turn 2", t=120, dur=2, xact=106, input={"q": "and order 8?"},
        output={"a": "done"}, metadata={"thread_id": "conv-1"}),
]  # fmt: skip

EXPERIMENTS = [
    {"id": EXPERIMENT, "project_id": PROJECT, "name": "prompt-v2", "created": when(10), "public": False,
     "metadata": {"model": "claude-x"}, "dataset_id": DATASET},
    {"id": FIDEN_EXPERIMENT, "project_id": PROJECT, "name": "fiden-gate-g1-candidate", "created": when(20),
     "public": False, "metadata": {"fiden_run": "g1"}},
]  # fmt: skip
EXPERIMENT_ROWS = [
    exp_row("e0", "sE", "sE", kind="eval", name="eval", t=10, input={"question": "refund order 9"},
            output={"answer": "No."}, expected={"answer": "Refunded."}, scores={"accuracy": 0},
            origin={"object_type": "dataset", "object_id": DATASET, "id": "rec1"}),
    exp_row("e1", "sE1", "sE", ["sE"], kind="task", name="task", t=10.1, xact=101),
    exp_row("e1", "sE1", "sE", ["sE"], kind="task", name="task", t=10.1, xact=99),  # older version
    exp_row("e2", "sF", "sF", kind="eval", name="eval", t=11, xact=102, input={"question": "hi"}, output="hello",
            scores={"accuracy": 1}, origin={"object_type": "dataset", "object_id": DATASET, "id": "rec2"}),
]  # fmt: skip
FIDEN_ROWS = [
    exp_row("f0", "sG", "sG", kind="eval", t=20, experiment_id=FIDEN_EXPERIMENT, input={"case": "c0", "trial": 0},
            scores={"fiden_verdict": 1}, metadata={"fiden_run": "g1"}),
]  # fmt: skip
DATASETS = [
    {"id": DATASET, "project_id": PROJECT, "name": "refunds", "created": when(5), "url_slug": "refunds"}
]
DATASET_ROWS = [
    {"id": "rec1", "_xact_id": "1000192656880881001", "created": when(5), "project_id": PROJECT, "dataset_id": DATASET,
     "span_id": "dr1", "root_span_id": "dr1", "input": {"question": "refund order 9"}, "expected": {"answer": "Refunded."}},
    {"id": "rec2", "_xact_id": "1000192656880881002", "created": when(5), "project_id": PROJECT, "dataset_id": DATASET,
     "span_id": "dr2", "root_span_id": "dr2", "input": {"question": "hi"}, "expected": "hello"},
    {"id": "rec3", "_xact_id": "1000192656880881003", "created": when(61), "project_id": PROJECT, "dataset_id": DATASET,
     "span_id": "dr3", "root_span_id": "dr3", "input": "spam?", "expected": "no",
     "origin": {"object_type": "project_logs", "object_id": PROJECT, "id": "b0"}},
]  # fmt: skip
PROMPT_ID = "0c000000-0000-4000-8000-000000000001"
PROMPT = {
    "id": PROMPT_ID, "_xact_id": "1000192656880881500", "project_id": PROJECT, "log_id": "p", "org_id": ORG,
    "name": "Support system", "slug": "support-system", "description": "the support agent's system prompt",
    "created": when(0), "tags": ["support"], "function_type": None,
    "prompt_data": {"prompt": {"type": "completion", "content": "You are terse."},
                    "options": {"model": "claude-x", "params": {"temperature": 0.2}},
                    "origin": {"prompt_id": PROMPT_ID, "project_id": PROJECT, "prompt_version": "1000192656880881499"}},
}  # fmt: skip

BTQL = re.compile(
    r"SELECT \* FROM project_logs\('(?P<pid>[^']+)', shape => 'traces'\)(?: WHERE (?P<where>.+?))?"
    r" ORDER BY _trace_pagination_key DESC LIMIT (?P<limit>\d+)(?: OFFSET '(?P<cursor>[^']*)')?"
)


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class FakeBraintrust(FakeAPI):
    spec = SPEC
    operations = [
        ("POST", r"/v1/experiment", "/v1/experiment"),
        ("POST", r"/v1/experiment/[^/]+/fetch", "/v1/experiment/{experiment_id}/fetch"),
        ("POST", r"/v1/experiment/[^/]+/insert", "/v1/experiment/{experiment_id}/insert"),
        ("POST", r"/v1/dataset/[^/]+/fetch", "/v1/dataset/{dataset_id}/fetch"),
        ("POST", r"/v1/project_logs/[^/]+/insert", "/v1/project_logs/{project_id}/insert"),
        ("POST", r"/v1/prompt", "/v1/prompt"),
    ]

    def __init__(self, *, fetch_page: int = 2, redirect_to: str | None = None):
        super().__init__()
        self.fetch_page, self.redirect_to = fetch_page, redirect_to
        self.projects = [{"id": PROJECT, "org_id": ORG, "name": PROJECT_NAME, "created": when(0)}]
        self.experiments = copy.deepcopy(EXPERIMENTS)
        self.datasets = copy.deepcopy(DATASETS)
        self.versions: dict[
            str, list[dict]
        ] = {}  # "<object>:<id>" -> every version of each row, oldest first
        self._xact = itertools.count(1000192656880882000)
        for r in LOGS:
            self.versions.setdefault(f"project_logs:{PROJECT}", []).append(copy.deepcopy(r))
        for r in EXPERIMENT_ROWS:
            self.versions.setdefault(f"experiment:{EXPERIMENT}", []).append(copy.deepcopy(r))
        for r in FIDEN_ROWS:
            self.versions.setdefault(f"experiment:{FIDEN_EXPERIMENT}", []).append(copy.deepcopy(r))
        self.versions[f"dataset:{DATASET}"] = copy.deepcopy(DATASET_ROWS)
        self.prompts: dict[str, list[dict]] = {"support-system": [copy.deepcopy(PROMPT)]}

    # -- state ------------------------------------------------------------------------------------------
    def current(self, obj: str) -> dict[str, dict]:
        """Each row's newest version."""
        out: dict[str, dict] = {}
        for r in sorted(self.versions.get(obj, []), key=lambda r: int(r["_xact_id"])):
            out[r["id"]] = r
        return out

    def insert(self, obj: str, events: list[dict]) -> list[str]:
        have = self.current(obj)
        for e in events:
            e = dict(e)
            is_merge = e.pop("_is_merge", False)
            base = have.get(e["id"], {}) if is_merge else {}
            new = merge(base, e) if is_merge else e
            new["_xact_id"] = str(next(self._xact))
            new.setdefault("created", when(0))
            self.versions.setdefault(obj, []).append(new)
            have[e["id"]] = new
        return [e["id"] for e in events]

    # -- routes -----------------------------------------------------------------------------------------
    def route(self, req):
        if req["headers"].get("authorization") != f"Bearer {KEY}":
            return 401, {"message": "Invalid API key"}
        m, path, q, body = req["method"], req["path"], req["query"], req["body"]
        one = {k: v[0] for k, v in q.items()}
        if m == "GET" and path == "/v1/project":
            rows = [p for p in self.projects if "project_name" not in one or p["name"] == one["project_name"]]
            return {"objects": self._page(rows, one)}
        if m == "GET" and path.startswith("/v1/project/"):
            return next((p for p in self.projects if p["id"] == path.rsplit("/", 1)[1]), None)
        if m == "GET" and path in ("/v1/experiment", "/v1/dataset"):
            kind = path.rsplit("/", 1)[1]
            rows = [o for o in (self.experiments if kind == "experiment" else self.datasets)
                    if o["project_id"] == one.get("project_id")
                    and (f"{kind}_name" not in one or o["name"] == one[f"{kind}_name"])]  # fmt: skip
            return {"objects": self._page(rows, one)}
        if m == "POST" and path == "/v1/experiment":
            found = next((e for e in self.experiments if e["name"] == body["name"]
                          and e["project_id"] == body["project_id"]), None)  # fmt: skip
            if found is None:
                found = {"id": f"0e000000-0000-4000-8000-{len(self.experiments) + 1:012x}", "public": False,
                         "created": when(30), **body}  # fmt: skip
                self.experiments.append(found)
            return found
        if m == "POST" and (hit := re.fullmatch(r"/v1/(experiment|dataset)/([^/]+)/fetch", path)):
            return self._fetch(f"{hit[1]}:{hit[2]}", body or {})
        if m == "POST" and (hit := re.fullmatch(r"/v1/(experiment|project_logs)/([^/]+)/insert", path)):
            obj = f"{hit[1]}:{hit[2]}"
            if hit[1] == "experiment" and not any(e["id"] == hit[2] for e in self.experiments):
                return None
            return {"row_ids": self.insert(obj, body["events"])}
        if m == "GET" and path == "/v1/prompt":
            hits = [v[-1] for slug, v in self.prompts.items() if slug == one.get("slug")
                    and v[-1]["project_id"] == one.get("project_id")]  # fmt: skip
            return {"objects": hits}
        if m == "POST" and path == "/v1/prompt":
            versions = self.prompts.setdefault(body["slug"], [])
            pid = versions[0]["id"] if versions else "0c000000-0000-4000-8000-0000000000ee"
            made = {**body, "id": pid, "_xact_id": str(next(self._xact)), "log_id": "p", "org_id": ORG,
                    "created": when(40)}  # fmt: skip
            versions.append(made)
            return made
        if m == "POST" and path == "/btql":
            return self._btql(body)
        return None

    def _page(self, rows, one):
        if "starting_after" in one:
            ids = [r["id"] for r in rows]
            rows = rows[ids.index(one["starting_after"]) + 1 :] if one["starting_after"] in ids else []
        return rows[: int(one.get("limit") or 100)]

    def _fetch(self, obj: str, body: dict):
        versions = sorted(self.versions.get(obj, []), key=lambda r: -int(r["_xact_id"]))  # newest first
        start = int(body.get("cursor") or 0)
        page = versions[start : start + self.fetch_page]
        nxt = start + self.fetch_page
        return {"events": page, **({"cursor": str(nxt)} if page else {})}

    def _btql(self, body):
        if set(body) - {"query", "fmt"} or body.get("fmt") != "json":
            return 400, {"message": f"unexpected body keys {sorted(body)}"}
        hit = BTQL.fullmatch(body["query"])
        if not hit:
            return 400, {"message": "fake: unsupported query"}
        rows = list(self.current(f"project_logs:{hit['pid']}").values())
        conds = [c.strip() for c in (hit["where"] or "").split(" AND ") if c.strip()]
        traces: dict[str, list[dict]] = {}
        for r in rows:
            traces.setdefault(r["root_span_id"], []).append(r)

        def matches(r):
            for c in conds:
                col, op, lit = re.fullmatch(r"(\w+) (>=|<|=) '(.*)'", c).groups()
                lit = lit.replace("''", "'")
                if col == "created":
                    t, v = parse_time(r["created"]), parse_time(lit)
                    if not (t >= v if op == ">=" else t < v):
                        return False
                elif str(r.get(col)) != lit:
                    return False
            return True

        keep = sorted((k for k, rs in traces.items() if any(matches(r) for r in rs)),
                      key=lambda k: max(parse_time(r["created"]) for r in traces[k]), reverse=True)  # fmt: skip
        start, limit = int(hit["cursor"] or 0), int(hit["limit"])
        if self.fetch_page:
            limit = min(limit, self.fetch_page)
        chosen = keep[start : start + limit]
        data = [r for k in chosen for r in traces[k]]
        headers = {"x-bt-cursor": str(start + limit)} if chosen and start + limit < len(keep) else {}
        if self.redirect_to:  # a large result: handed over from object storage
            ref = json.dumps({"data": data, "headers": headers})
            self.stored = ref
            return 303, {}, {"Location": f"{self.redirect_to}/stored-result"}
        return 200, {"data": data, "schema": {}}, headers


class Storage:
    """A second host standing in for object storage: it serves what the fake stored and records the
    headers it was sent (an API key must never reach it)."""

    def __init__(self, source: FakeBraintrust):
        self.seen: list[dict] = []
        store = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                store.seen.append({k.lower(): v for k, v in self.headers.items()})
                doc = json.loads(source.stored)
                data = json.dumps({"data": doc["data"]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                for k, v in doc["headers"].items():
                    self.send_header("x-amz-meta-bt_cursor" if k == "x-bt-cursor" else k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
