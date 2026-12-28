"""Open models served on this machine: a registry of local models (a base model plus, for a trained
one, its adapter and what it was trained on) and the `local:` model spec agents and roles use.

    local:<name>                    the registered model <name>, served on demand
    local:<name>@<digest>           the same, pinned: refused if <name> has been retrained since
    local:<name>@http://127.0.0.1:8080/v1   a server you already started for it (`fiden train serve`)

A model is registered by `fiden train run` (base + adapter, with its training record) or `fiden train
register NAME --base MODEL` (a base model, no adapter). Records live in `<workdir>/models/<name>/
model.json` (the project's `.fiden`; `$FIDEN_MODELS` overrides).

Serving: the first call to a `local:` model starts `mlx_lm.server` for it on 127.0.0.1 (a free port),
waits until it answers, and stops it when the process exits; every adapter of one process sharing a
base and adapter shares one server. Only loopback endpoints are accepted, so a `local:` model can never
send a prompt off the machine, and no API key is ever sent. Cost is zero API dollars; calls, tokens and
generation time are recorded on the active trace (`trace.meta["local_models"]`), so a gate reports
throughput for runs it made and for runs it read from the cache alike.

Qwen3-style thinking is off by default (`enable_thinking: false` in the chat template), and any
`<think>...</think>` block a model still writes is removed from its reply."""

from __future__ import annotations

import atexit
import hashlib
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fiden.errors import Unavailable
from fiden.llm import OpenAICompatChat, _Usage, cut_at_stop
from fiden.tracing.http_api import safe_urlopen

_ROOT: Path | None = None


def set_root(path: str | Path) -> None:
    """Where the registry lives (the project's work dir + `models`); `$FIDEN_MODELS` wins."""
    global _ROOT
    _ROOT = Path(path)


def root() -> Path:
    env = os.environ.get("FIDEN_MODELS")
    if env:
        return Path(env)
    return _ROOT if _ROOT is not None else Path(".fiden") / "models"


# -- the registry ----------------------------------------------------------------------------------
@dataclass
class LocalModel:
    name: str
    base_model: str  # a Hugging Face repo id (from the local cache) or a local directory
    adapter_path: str | None = None  # a directory holding adapters.safetensors + adapter_config.json
    backend: str = "mlx"
    digest: str = ""  # of the base model's name and the adapter's bytes: what `@<digest>` pins
    created: str = ""
    serve: dict = field(default_factory=lambda: json.loads(json.dumps(DEFAULT_SERVE)))
    training: dict | None = None  # the trainer's record: job, metrics, and the data manifest

    @property
    def spec(self) -> str:
        """The pinned model id to put in a config: `local:<name>@<digest>`."""
        return f"local:{self.name}@{self.digest}"

    def summary(self) -> str:
        what = f"{self.base_model} + {self.backend} adapter" if self.adapter_path else self.base_model
        return f"{self.spec}: {what}"


def _name_ok(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", name or ""):
        raise ValueError(f"local model name {name!r}: use letters, digits, '.', '_' and '-'")
    return name


_DIGESTS: dict[tuple, str] = {}
_DIGESTS_LOCK = threading.Lock()


def adapter_digest(base_model: str, adapter_path: str | None) -> str:
    """Of the base model's name and the adapter files' bytes as they are on disk now. Remembered per
    file state (name, size, modification time), so asking again is cheap until a file changes."""
    files = []
    if adapter_path:
        files = sorted(
            p for p in Path(adapter_path).glob("*") if p.is_file() and p.name.startswith("adapter")
        )
        if not files:
            raise ValueError(f"{adapter_path}: no adapter files (adapters.safetensors, adapter_config.json)")
    state = (base_model, *((str(p), st.st_size, st.st_mtime_ns) for p in files for st in [p.stat()]))
    with _DIGESTS_LOCK:
        if state in _DIGESTS:
            return _DIGESTS[state]
    h = hashlib.sha256(base_model.encode())
    for p in files:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    digest = h.hexdigest()[:12]
    with _DIGESTS_LOCK:
        _DIGESTS[state] = digest
    return digest


DEFAULT_SERVE = {"chat_template_args": {"enable_thinking": False}}


def serve_digest(serve: dict | None) -> str | None:
    """Of the serve options, when they are not the default: they change what the model answers (a
    chat template with thinking on), so a model served otherwise is another model. None: default."""
    if not serve or serve == DEFAULT_SERVE:
        return None
    return hashlib.sha256(json.dumps(serve, sort_keys=True).encode()).hexdigest()[:8]


def check_weights(model: LocalModel) -> LocalModel:
    """`model` when its adapter files on disk are still the ones registered under its digest; a
    ValueError otherwise (retrained or edited in place without registering again), so fiden never
    runs, or keys runs on, weights other than the ones the digest names."""
    now = adapter_digest(model.base_model, model.adapter_path)
    if now != model.digest:
        raise ValueError(
            f"local:{model.name}: the adapter at {model.adapter_path} is now {now}, not the registered "
            f"{model.digest} (changed on disk since it was registered). Register it again "
            f"(fiden train register {model.name} ...) so its runs are keyed on the weights served"
        )
    return model


def register_model(
    name: str,
    base_model: str,
    adapter_path: str | None = None,
    *,
    backend: str = "mlx",
    training: dict | None = None,
    serve: dict | None = None,
    where: str | Path | None = None,
) -> LocalModel:
    """Record a local model under `name` (replacing an earlier record of that name)."""
    model = LocalModel(
        _name_ok(name),
        base_model,
        str(Path(adapter_path).resolve()) if adapter_path else None,
        backend,
        adapter_digest(base_model, adapter_path),
        time.strftime("%Y-%m-%dT%H:%M:%S"),
        **({"serve": serve} if serve is not None else {}),
        training=training,
    )
    path = Path(where or root()) / name / "model.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(model), indent=2, default=str))
    return model


def load_model(name: str, where: str | Path | None = None) -> LocalModel:
    path = Path(where or root()) / _name_ok(name) / "model.json"
    if not path.exists():
        raise ValueError(
            f"no local model {name!r} in {path.parent.parent} (register it: fiden train register "
            f"{name} --base MODEL, or train it: fiden train run ... --name {name})"
        )
    return LocalModel(**json.loads(path.read_text()))


def registered(where: str | Path | None = None) -> list[LocalModel]:
    base = Path(where or root())
    if not base.is_dir():
        return []
    return [LocalModel(**json.loads(p.read_text())) for p in sorted(base.glob("*/model.json"))]


def parse_spec(spec: str) -> tuple[str, str | None, str | None]:
    """`local:<name>[@<digest>|@<url>]` (or the part after `local:`) -> (name, digest, url)."""
    rest = spec[len("local:") :] if spec.startswith("local:") else spec
    name, _, pin = rest.partition("@")
    if "://" in pin:
        return name, None, check_loopback(pin)
    return name, pin or None, None


def resolve(spec: str, where: str | Path | None = None) -> LocalModel:
    """The registered model a spec names; a pinned digest must still match, and so must the adapter
    files on disk (`check_weights`)."""
    name, digest, _ = parse_spec(spec)
    model = load_model(name, where)
    if digest and digest != model.digest:
        raise ValueError(
            f"local:{name}@{digest}: {name!r} is now {model.digest} (retrained or re-registered); "
            f"a gate on the old digest says nothing about the new weights"
        )
    return check_weights(model)


def identity(spec: str, where: str | Path | None = None) -> str:
    """What a `local:` spec runs, for the result cache and a gate's identity: `local:<name>@<digest>`
    of the weights registered now, so a retrained or re-registered adapter is a different config
    even when the config names it without a digest. A spec that pins a digest no longer registered,
    names no registered model, or names a server URL (whose weights fiden can't see) is kept as
    written: its runs fail, or are keyed on that server."""
    name, digest, url = parse_spec(spec)
    if url is not None:
        return spec
    try:
        model = load_model(name, where)
    except (ValueError, OSError):
        return spec
    if digest and digest != model.digest:
        return spec
    try:  # the weights that would be served: the files on disk (a mismatch refuses to run anyway)
        served = adapter_digest(model.base_model, model.adapter_path)
    except (ValueError, OSError):
        return spec
    extra = serve_digest(model.serve)
    if served != model.digest:
        return f"local:{name}@{served}!unregistered"
    return f"local:{name}@{model.digest}" + (f"+serve-{extra}" if extra else "")


def is_local(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("local:")


def check_loopback(url: str) -> str:
    """`url` if it points at this machine (127.0.0.0/8, ::1, localhost); a ValueError otherwise."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    ok = host == "localhost"
    if not ok:
        try:
            ok = ipaddress.ip_address(host).is_loopback
        except ValueError:
            ok = False
    if parts.scheme not in ("http", "https") or not ok:
        raise ValueError(
            f"{url}: a local model must be served on this machine (http://127.0.0.1:PORT/v1); "
            "remote endpoints are not accepted for local: models"
        )
    return url.rstrip("/")


# -- serving -----------------------------------------------------------------------------------------
def mlx_python() -> str:
    """The Python with `mlx-lm` installed that trains and serves (`$FIDEN_MLX_PYTHON`, else this one):
    the agent's own environment need not have it."""
    return os.environ.get("FIDEN_MLX_PYTHON") or sys.executable


def offline_env() -> dict:
    """The environment for a trainer or server: Hugging Face offline unless you say otherwise, so a
    model that is not in the local cache fails at once instead of starting a multi-GB download."""
    return {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1")}


def serve_command(model: LocalModel, port: int, python: str | None = None) -> list[str]:
    if model.backend != "mlx":
        raise ValueError(f"local:{model.name}: no local server for backend {model.backend!r} (only mlx)")
    cmd = [python or mlx_python(), "-m", "mlx_lm", "server", "--model", model.base_model,
           "--host", "127.0.0.1", "--port", str(port)]  # fmt: skip
    if model.adapter_path:
        cmd += ["--adapter-path", model.adapter_path]
    args = (model.serve or {}).get("chat_template_args")
    if args:
        cmd += ["--chat-template-args", json.dumps(args)]
    return cmd


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _alive(url: str, timeout: float = 2.0) -> bool:
    try:
        with safe_urlopen(f"{url}/models", timeout=timeout, follow_redirects=False) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


class LocalServer:
    """One `mlx_lm.server` process for one (base model, adapter), on a free loopback port."""

    def __init__(
        self,
        model: LocalModel,
        *,
        port: int | None = None,
        log: str | Path | None = None,
        popen: Callable[..., Any] = subprocess.Popen,
        ready_timeout: float = 600.0,
    ):
        self.model, self.port = model, port or free_port()
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.log = Path(log) if log else Path(root()) / model.name / "server.log"
        self._popen, self.ready_timeout, self.proc = popen, ready_timeout, None

    def start(self, alive: Callable[[str], bool] = _alive) -> str:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        out = open(self.log, "ab")  # noqa: SIM115 - the server writes here for as long as it runs
        self.proc = self._popen(
            serve_command(self.model, self.port), stdout=out, stderr=subprocess.STDOUT, env=offline_env()
        )
        deadline = time.time() + self.ready_timeout
        while time.time() < deadline:
            if alive(self.url):
                return self.url
            if self.proc.poll() is not None:
                tail = self.log.read_text(errors="replace")[-1500:] if self.log.exists() else ""
                raise RuntimeError(f"the local server for {self.model.spec} exited:\n{tail}")
            time.sleep(1.0)
        self.stop()
        raise RuntimeError(
            f"the local server for {self.model.spec} did not answer in {self.ready_timeout:.0f}s"
        )

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


_SERVERS: dict[tuple[str, str | None], LocalServer] = {}
_SERVERS_LOCK = threading.Lock()
SERVER_FACTORY: Callable[[LocalModel], LocalServer] = LocalServer  # tests swap in a fake


def ensure_server(model: LocalModel) -> str:
    """The URL of a running server for `model`, starting one on first use. Servers are keyed on the
    weights and serve options they serve: a model retrained into the same directory and registered
    again gets a new server, never the old one's answers. The adapter on disk must still be the one
    registered (`check_weights`), now and whenever a server is reused."""
    check_weights(model)
    key = (model.base_model, model.adapter_path, model.digest, json.dumps(model.serve or {}, sort_keys=True))
    with _SERVERS_LOCK:
        server = _SERVERS.get(key)
        if server is None or (server.proc is not None and server.proc.poll() is not None):
            server = SERVER_FACTORY(model)
            server.start()
            _SERVERS[key] = server
        return server.url


@atexit.register
def stop_servers() -> None:
    with _SERVERS_LOCK:
        for server in _SERVERS.values():
            server.stop()
        _SERVERS.clear()


# -- the chat model ----------------------------------------------------------------------------------
_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_think(text: str) -> str:
    """The reply without reasoning blocks (`<think>...</think>`, or an unclosed one at the start)."""
    text = _THINK.sub("", text or "")
    if text.lstrip().startswith("<think>"):  # cut off mid-thought: nothing after it is the answer
        return ""
    return text


class LocalChat(_Usage):
    """A fiden ChatModel for a `local:` spec: OpenAI-compatible calls to a loopback server, with no
    API key, zero cost, and the reasoning blocks removed."""

    def __init__(
        self,
        spec: str,
        *,
        max_tokens: int = 4096,
        timeout: float = 900,
        temperature: float = 0.0,
        where: str | Path | None = None,
    ):
        self.spec = spec if spec.startswith("local:") else f"local:{spec}"
        name, _, url = parse_spec(self.spec)
        self.model = name
        self._where, self._url = where, url
        self.max_tokens, self.timeout, self.temperature = max_tokens, timeout, temperature
        self._local: LocalModel | None = None
        self._lock = threading.Lock()
        if url is None:
            self._local = resolve(self.spec, where)  # fail now, not at the first call

    @property
    def record(self) -> LocalModel | None:
        return self._local

    def url(self) -> str:
        with self._lock:
            if self._url is None:
                self._url = check_loopback(ensure_server(self._local))
            return self._url

    def complete(
        self, messages: list[dict], *, stop: list[str] | None = None, max_tokens: int | None = None
    ) -> str:
        inner = OpenAICompatChat("default_model", self.url(), api_key_env="", timeout=self.timeout)
        inner.max_tokens = max_tokens or self.max_tokens
        inner.follow_redirects = False  # loopback only, whatever the server answers
        t0 = time.time()
        try:
            text = inner.complete(messages, stop=stop)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            # the server went away or hung: the run could not be made, which is not a failed run
            raise Unavailable(f"{self.spec}: the local server at {self._url} did not answer: {exc}") from exc
        seconds = time.time() - t0
        u = inner.usage if hasattr(inner, "usage") else {}
        tin, tout = int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
        self._count(tin, tout, 0.0)
        _note_on_trace(self.spec, tin, tout, seconds)
        return cut_at_stop(strip_think(text), stop)


def _note_on_trace(spec: str, input_tokens: int, output_tokens: int, seconds: float) -> None:
    from fiden.tracing.recorder import current_trace

    trace = current_trace()
    if trace is None:
        return
    with _TRACE_LOCK:
        row = trace.meta.setdefault("local_models", {}).setdefault(
            spec, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
        )
        row["calls"] += 1
        row["input_tokens"] += input_tokens
        row["output_tokens"] += output_tokens
        row["seconds"] = round(row["seconds"] + seconds, 3)


_TRACE_LOCK = threading.Lock()


def make_local_chat(rest: str) -> LocalChat:
    """The `local:` provider for `fiden.llm.make_llm`."""
    if not rest:
        raise ValueError("local: needs a model name: local:<name> (see fiden train register / run)")
    return LocalChat(rest)
