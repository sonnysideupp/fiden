"""Generate tests/fixtures/traceloop/*.json by running the real Traceloop SDK (OpenLLMetry) with its
OpenAI instrumentation against a local fake OpenAI server (no key), then encoding the finished
spans as an OTLP/JSON export request (hex ids, as the OTLP/JSON spec requires).

    python generate.py openllmetry_0.64.json     # in a venv with traceloop-sdk 0.64.2 (or 0.40.14)

It never contacts Traceloop's cloud or any other host. An earlier run of it (traceloop-sdk 0.40.14)
did: given a span processor but no span exporter, that SDK still builds a metrics exporter pointed
at https://api.traceloop.com, and its push was refused (401, no key was sent). Now:
- every Traceloop and OTLP endpoint, header and key variable is cleared, metrics, logging,
  telemetry and Traceloop sync are switched off, and `api_endpoint` is a loopback address, so
  nothing the SDK builds points anywhere else;
- spans go only to an in-memory exporter;
- after `Traceloop.init`, the script checks that no metrics or logging pipeline was built;
- every socket connection and DNS lookup is checked, and one for a host that is not loopback
  stops the script before it is made (NetworkGuard below), whatever library makes it."""

import contextlib
import ipaddress
import json
import os
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOOPBACK_ENDPOINT = "http://127.0.0.1:9"  # the discard port: an export that slipped through would fail here


def _is_loopback(host) -> bool:
    if isinstance(host, (bytes, bytearray)):
        host = host.decode()
    if host in ("localhost", "ip6-localhost"):
        return True
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


class NetworkGuard(RuntimeError):
    pass


def _guard(address) -> None:
    if isinstance(address, tuple) and not _is_loopback(address[0]):
        raise NetworkGuard(
            f"refused a connection to {address[0]}:{address[1]}: this script talks to loopback only"
        )


_connect, _connect_ex, _create = socket.socket.connect, socket.socket.connect_ex, socket.create_connection


def _guarded_connect(self, address):
    _guard(address)
    return _connect(self, address)


def _guarded_connect_ex(self, address):
    _guard(address)
    return _connect_ex(self, address)


def _guarded_create(address, *args, **kwargs):
    _guard(address)
    return _create(address, *args, **kwargs)


def _guarded_getaddrinfo(host, *args, **kwargs):  # not even a DNS lookup for another host
    if host is not None and not _is_loopback(host):
        raise NetworkGuard(f"refused to resolve {host}: this script talks to loopback only")
    return _getaddrinfo(host, *args, **kwargs)


_getaddrinfo = socket.getaddrinfo
socket.socket.connect, socket.socket.connect_ex = _guarded_connect, _guarded_connect_ex
socket.create_connection, socket.getaddrinfo = _guarded_create, _guarded_getaddrinfo

for name in list(os.environ):  # no endpoint, header or key from the shell reaches the SDK
    if name.startswith(("TRACELOOP_", "OTEL_EXPORTER_")) or name in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        del os.environ[name]
os.environ.update({
    "TRACELOOP_TELEMETRY": "false", "TRACELOOP_METRICS_ENABLED": "false", "TRACELOOP_LOGGING_ENABLED": "false",
    "TRACELOOP_SYNC_ENABLED": "false", "TRACELOOP_BASE_URL": LOOPBACK_ENDPOINT,
    "OTEL_SDK_DISABLED": "false", "OTEL_METRICS_EXPORTER": "none", "OTEL_LOGS_EXPORTER": "none",
    "OTEL_TRACES_EXPORTER": "none",
})  # fmt: skip

from google.protobuf.json_format import MessageToDict  # noqa: E402 - after the guard and the environment
from openai import OpenAI  # noqa: E402
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from traceloop.sdk import Traceloop  # noqa: E402
from traceloop.sdk.decorators import agent, task, tool, workflow  # noqa: E402

OUT = sys.argv[1]
REPLIES = [
    {
        "id": "chatcmpl-a",
        "object": "chat.completion",
        "created": 1766224800,
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup_order", "arguments": '{"order_id": "7"}'},
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 82,
            "completion_tokens": 17,
            "total_tokens": 99,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
    },
    {
        "id": "chatcmpl-b",
        "object": "chat.completion",
        "created": 1766224801,
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Order 7 was already refunded on Dec 3."},
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 11, "total_tokens": 131},
    },
]


class Fake(BaseHTTPRequestHandler):
    i = 0

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        data = json.dumps(REPLIES[Fake.i]).encode()
        Fake.i += 1
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
threading.Thread(target=srv.serve_forever, daemon=True).start()
mem = InMemorySpanExporter()
Traceloop.init(
    app_name="support-bot",
    processor=SimpleSpanProcessor(mem),
    api_endpoint=LOOPBACK_ENDPOINT,
    api_key=None,
    telemetry_enabled=False,
    traceloop_sync_enabled=False,
    should_enrich_metrics=False,
    disable_batch=True,
    resource_attributes={"service.version": "2.3.1", "deployment.environment.name": "production"},
)
for wrapper in ("metrics", "logger"):  # nothing but the in-memory span exporter was built
    built = getattr(Traceloop, f"_Traceloop__{wrapper}_wrapper", None)
    if built is not None:
        raise NetworkGuard(f"Traceloop built a {wrapper} pipeline; this script must export nothing")
client = OpenAI(base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="sk-fake-not-a-key")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}},
        },
    }
]


@tool(name="lookup_order")
def lookup_order(order_id: str) -> dict:
    return {"order_id": order_id, "status": "refunded", "refunded_at": "2025-12-03"}


@task(name="refund_policy")
def refund_policy(order: dict) -> str:
    raise ValueError(f"no policy for status {order['status']}")


@agent(name="refunds")
def refunds(question: str) -> str:
    messages = [{"role": "system", "content": "Handle refunds."}, {"role": "user", "content": question}]
    r = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=TOOLS)
    call = r.choices[0].message.tool_calls[0]
    order = lookup_order(**json.loads(call.function.arguments))
    with contextlib.suppress(ValueError):
        refund_policy(order)
    messages += [
        r.choices[0].message.model_dump(exclude_none=True),
        {"role": "tool", "tool_call_id": call.id, "content": json.dumps(order)},
    ]
    return (
        client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=TOOLS)
        .choices[0]
        .message.content
    )


@workflow(name="support")
def support(question: str) -> dict:
    Traceloop.set_association_properties({"user_id": "cust-981", "session_id": "conv-42"})
    return {"answer": refunds(question)}


support("Please refund order 7")
req = encode_spans(mem.get_finished_spans())
doc = MessageToDict(req)


def hexify(node):
    import base64

    if isinstance(node, dict):
        for k in ("traceId", "spanId", "parentSpanId"):
            if k in node and node[k]:
                node[k] = base64.b64decode(node[k]).hex()
        for v in node.values():
            hexify(v)
    elif isinstance(node, list):
        for v in node:
            hexify(v)


hexify(doc)
Path(OUT).write_text(json.dumps(doc, indent=1))
srv.shutdown()
