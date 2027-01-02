"""Generate tests/fixtures/openai_agents/*.jsonl by running the real OpenAI Agents SDK against a
local fake OpenAI server (no network, no key). Writes what a JSONL-dumping TracingProcessor writes:
`trace.export()` and `span.export()` per line, exactly as the SDK builds them."""

import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agents import (
    Agent,
    GuardrailFunctionOutput,
    RunConfig,
    Runner,
    function_tool,
    input_guardrail,
    set_trace_processors,
    trace,
)
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from agents.models.openai_responses import OpenAIResponsesModel
from agents.tracing import TracingProcessor
from openai import AsyncOpenAI

OUT = sys.argv[1]

CHAT = [  # triage agent (chat completions): hand off to refunds
    {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1766224800,
        "model": "gpt-4.1-mini",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_h1",
                            "type": "function",
                            "function": {"name": "transfer_to_refunds", "arguments": "{}"},
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 91,
            "completion_tokens": 12,
            "total_tokens": 103,
            "prompt_tokens_details": {"cached_tokens": 64},
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    },
]
RESP = [  # refunds agent (responses): look up the order, refund it (fails), then answer
    {
        "output": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_l1",
                "name": "lookup_order",
                "arguments": '{"order_id": "7"}',
                "status": "completed",
            }
        ],
        "usage": (140, 18, 96, 0),
    },
    {
        "output": [
            {
                "type": "function_call",
                "id": "fc_2",
                "call_id": "call_r1",
                "name": "issue_refund",
                "arguments": '{"order_id": "7", "amount": 54.04}',
                "status": "completed",
            }
        ],
        "usage": (190, 22, 128, 0),
    },
    {
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [],
                        "text": "Order 7 was already refunded on Dec 3, so there is nothing more to refund.",
                    }
                ],
            }
        ],
        "usage": (240, 30, 128, 12),
    },
]


def response_body(i: int, model: str) -> dict:
    r = RESP[i]
    inp, out, cached, reasoning = r["usage"]
    return {
        "id": f"resp_{i + 1}",
        "object": "response",
        "created_at": 1766224801 + i,
        "model": model,
        "status": "completed",
        "output": r["output"],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "temperature": 1.0,
        "top_p": 1.0,
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "usage": {
            "input_tokens": inp,
            "output_tokens": out,
            "total_tokens": inp + out,
            "input_tokens_details": {"cached_tokens": cached},
            "output_tokens_details": {"reasoning_tokens": reasoning},
        },
    }


class Fake(BaseHTTPRequestHandler):
    chat_i = 0
    resp_i = 0

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if self.path.endswith("/chat/completions"):
            out = CHAT[Fake.chat_i]
            Fake.chat_i += 1
        else:
            out = response_body(Fake.resp_i, body.get("model", "gpt-5-mini"))
            Fake.resp_i += 1
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class JsonlDump(TracingProcessor):
    """The processor a team adds to keep the SDK's own export on disk: one JSON object per line."""

    def __init__(self, path):
        self.f = open(path, "w")  # noqa: SIM115 - closed in shutdown(), as the SDK calls it

    def on_trace_start(self, trace):
        pass

    def on_trace_end(self, trace):
        self.f.write(json.dumps(trace.export()) + "\n")

    def on_span_start(self, span):
        pass

    def on_span_end(self, span):
        self.f.write(json.dumps(span.export(), default=str) + "\n")

    def shutdown(self):
        self.f.close()

    def force_flush(self):
        self.f.flush()


@function_tool
def lookup_order(order_id: str) -> dict:
    """Look up an order by id."""
    return {"order_id": order_id, "status": "refunded", "refunded_at": "2025-12-03"}


@function_tool
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    raise RuntimeError(f"order {order_id} already refunded")


@input_guardrail
async def no_pii(ctx, agent, input):
    return GuardrailFunctionOutput(output_info={"pii": False}, tripwire_triggered=False)


async def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    client = AsyncOpenAI(base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="sk-fake-not-a-key")
    dump = JsonlDump(OUT)
    set_trace_processors([dump])  # replaces the default exporter: nothing goes to OpenAI
    refunds = Agent(
        name="refunds",
        instructions="Handle refunds.",
        tools=[lookup_order, issue_refund],
        model=OpenAIResponsesModel("gpt-5-mini", client),
    )
    triage = Agent(
        name="triage",
        instructions="Route the customer.",
        handoffs=[refunds],
        input_guardrails=[no_pii],
        model=OpenAIChatCompletionsModel("gpt-4.1-mini", client),
    )
    with trace(
        "support",
        group_id="conv-42",
        metadata={"user_id": "cust-981", "release": "v2.3.1", "environment": "production"},
    ):
        result = await Runner.run(triage, "Please refund order 7", run_config=RunConfig())
    print(result.final_output)
    dump.shutdown()
    srv.shutdown()


asyncio.run(main())
time.sleep(0.1)
