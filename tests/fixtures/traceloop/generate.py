"""Generate tests/fixtures/traceloop/*.json by running the real Traceloop SDK (OpenLLMetry) with its
OpenAI instrumentation against a local fake OpenAI server (no network, no key), then encoding the
finished spans as an OTLP/JSON export request (hex ids, as the OTLP/JSON spec requires)."""

import contextlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from google.protobuf.json_format import MessageToDict
from openai import OpenAI
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from traceloop.sdk import Traceloop
from traceloop.sdk.decorators import agent, task, tool, workflow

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
    telemetry_enabled=False,
    disable_batch=True,
    resource_attributes={"service.version": "2.3.1", "deployment.environment.name": "production"},
)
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
