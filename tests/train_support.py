"""A two-agent crew whose reviewer is a model call (`@fd.llm`), so its rows can be exported and a
local model can stand in for it; and fakes for the trainer and the local server (an
OpenAI-compatible endpoint on 127.0.0.1 that answers like a well-trained reviewer)."""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import fiden as fd
from fiden.evals import Case
from fiden.llm import make_llm
from fiden.optimize import Param, SearchSpace
from fiden.train.backends import TrainedAdapter

BASE = {"drafter_model": "small", "reviewer_model": "small", "reviewer_prompt": "review it"}


@fd.llm(name="model")
def call_model(model: str, messages: list[dict]) -> str:
    if model.startswith("local:"):
        return make_llm(model).complete(messages)
    user = messages[-1]["content"]
    draft = user.split("DRAFT: ", 1)[1]
    weak = model != "strong" and messages[0]["content"] != "final only"
    return f"NOTES: unverified. {draft}" if "picky" in user and weak else draft


class Crew:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    @fd.agent(name="drafter")
    def draft(self, question: str) -> str:
        if "hard" in question and self.cfg["drafter_model"] != "strong":
            return "answer: a guess"
        return f"answer: {question.split()[-1]}"

    @fd.agent(name="reviewer")
    def review(self, question: str, draft: str) -> str:
        msgs = [{"role": "system", "content": self.cfg["reviewer_prompt"]},
                {"role": "user", "content": f"Q: {question}\nDRAFT: {draft}"}]  # fmt: skip
        return call_model(self.cfg["reviewer_model"], msgs)

    def run(self, question: str) -> str:
        return self.review(question, self.draft(question))


def build(cfg: dict):
    return Crew(cfg).run


def score(case: Case, output, trace=None) -> fd.Score:
    if output == case.expected:
        return fd.Score(1.0, True)
    return fd.Score(0.0, False, labels={"failure": "notes leaked" if "NOTES" in output else "wrong answer"})


def ticket(i: int) -> str:
    kind = ["plain", "hard", "picky", "picky", "hard picky"][i % 5]
    return f"{kind} ticket {i} about w{i}"


def split_of(i: int) -> str:
    return ["train", "train", "val", "test", "test"][(i // 5) % 5]


def cases(n: int = 60) -> list[Case]:
    return [
        Case(f"t{i}", {"question": ticket(i)}, f"answer: w{i}", meta={"split": split_of(i)}) for i in range(n)
    ]


SPACE = SearchSpace(
    [
        Param("drafter_model", ["small", "strong"], model=True, component="drafter"),
        Param("reviewer_model", None, model=True, component="reviewer"),  # any model id, local ones too
        Param("reviewer_prompt", ["review it", "final only"], component="reviewer", text=False),
    ]
)


def project(workdir, **kw) -> fd.Project:
    return fd.Project("crew", build, dict(BASE), cases(), score, SPACE, code_version="test",
                      workdir=str(workdir), case_text=None, **kw)  # fmt: skip


def record(p: fd.Project, cfg: dict | None = None):
    from fiden.evals.runner import evaluate

    return evaluate(p.build, cfg or p.base_config, p.cases, p.scorer).traces


# -- fakes ---------------------------------------------------------------------------------------------
class FakeTrainer:
    """Writes an adapter file instead of training; remembers the jobs it got."""

    name = "fake"
    jobs: list = []

    def __init__(self, **_):
        pass

    def train(self, job, out: Path) -> TrainedAdapter:
        FakeTrainer.jobs.append(job)
        rows = (Path(job.data) / "train.jsonl").read_text().splitlines()
        adapters = Path(out) / "adapters"
        adapters.mkdir(parents=True, exist_ok=True)
        (adapters / "adapters.safetensors").write_bytes(b"fake weights " + str(len(rows)).encode())
        (adapters / "adapter_config.json").write_text(json.dumps({"rank": job.rank}))
        meta = {"seconds": 61.0, "steps": job.iters, "peak_memory_gb": 9.5, "train_loss": [[job.iters, 0.4]],
                "val_loss": [[job.iters, 0.5]], "examples": len(rows)}  # fmt: skip
        return TrainedAdapter(str(adapters), job.base_model, "mlx", meta)


class FakeOpenAIServer:
    """An OpenAI-compatible /v1 on 127.0.0.1: the reply is the draft (a reviewer that learned to pass
    it on), after a thinking block the client must strip."""

    def __init__(self, redirect_to: str | None = None):
        """`redirect_to`: answer every request with a 307 to this base URL instead."""
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _redirected(self) -> bool:
                if redirect_to is None:
                    return False
                outer.requests.append({"redirected": self.path})
                self.send_response(307)
                self.send_header("location", redirect_to + self.path.removeprefix("/v1"))
                self.send_header("content-length", "0")
                self.end_headers()
                return True

            def do_GET(self):
                if self._redirected():
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data": []}')

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if self._redirected():
                    return
                outer.requests.append({"body": body, "auth": self.headers.get("authorization")})
                user = body["messages"][-1]["content"]
                m = re.search(r"DRAFT: (.*)", user, re.DOTALL)
                text = "<think>\nok\n</think>\n\n" + (m.group(1) if m else "hello")
                out = {"choices": [{"message": {"role": "assistant", "content": text}}],
                       "usage": {"prompt_tokens": 40, "completion_tokens": 8}}  # fmt: skip
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeLocalServer:
    """Stands in for `LocalServer` (which would start mlx_lm.server): points at a FakeOpenAIServer."""

    started: list = []
    url = ""

    def __init__(self, model):
        self.model, self.proc = model, None

    def start(self) -> str:
        FakeLocalServer.started.append(self.model.name)
        return self.url

    def stop(self) -> None:
        pass
