import Anthropic from "@anthropic-ai/sdk";
import OpenAI from "openai";
import { afterEach, describe, expect, it } from "vitest";
import * as fd from "../../src/index.js";
import { wrapAnthropic } from "../../src/integrations/anthropic.js";
import { wrapOpenAI } from "../../src/integrations/openai.js";
import { fakeKey, setup, tick } from "../helpers.js";

afterEach(async () => {
  await fd.shutdown();
});

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

function sse(events: Array<Record<string, unknown>>, named = false): Response {
  const text = events.map((e) => (named ? `event: ${String(e["type"])}\n` : "") + `data: ${JSON.stringify(e)}\n\n`).join("") + (named ? "" : "data: [DONE]\n\n");
  return new Response(text, { status: 200, headers: { "content-type": "text/event-stream" } });
}

const TOOLS = [{ type: "function" as const, function: { name: "lookup", description: "find an order", parameters: { type: "object", properties: { id: { type: "string" } } } } }];

describe("wrapOpenAI", () => {
  it("records a chat completion with tools, tool calls, usage; the SDK's promise is unchanged", async () => {
    const mem = setup();
    const fetch = async () =>
      json({
        id: "chatcmpl-1", object: "chat.completion", created: 1, model: "gpt-4o-2024",
        choices: [{ index: 0, finish_reason: "tool_calls", message: { role: "assistant", content: null, tool_calls: [{ id: "call_1", type: "function", function: { name: "lookup", arguments: '{"id":"42"}' } }] } }],
        usage: { prompt_tokens: 20, completion_tokens: 5, total_tokens: 25, prompt_tokens_details: { cached_tokens: 8 } },
      });
    const client = wrapOpenAI(new OpenAI({ apiKey: fakeKey(), fetch, maxRetries: 0 }));
    const { data, response } = await client.chat.completions.create({ model: "gpt-4o", messages: [{ role: "user", content: "where is 42" }], tools: TOOLS }).withResponse();
    expect(response.status).toBe(200);
    expect(data.choices[0]!.message.tool_calls?.[0]?.id).toBe("call_1");
    await tick();
    const [t] = mem.traces;
    const s = t!.spans[0]!;
    expect(s.kind).toBe("llm");
    expect(s.model).toBe("gpt-4o-2024");
    expect(s.provider).toBe("openai");
    expect(s.usage).toMatchObject({ input_tokens: 20, output_tokens: 5, cache_read_input_tokens: 8 });
    expect(s.finishReason).toBe("tool_calls");
    expect(s.tools?.map((x) => x.name)).toEqual(["lookup"]);
    expect(s.toolCalls?.[0]).toMatchObject({ id: "call_1", name: "lookup" });
  });

  it("records a streamed chat completion as the caller reads it", async () => {
    const mem = setup();
    const chunk = (delta: Record<string, unknown>, finish: string | null = null, usage?: unknown) => ({ id: "c", object: "chat.completion.chunk", created: 1, model: "gpt-4o", choices: [{ index: 0, delta, finish_reason: finish }], ...(usage ? { usage } : {}) });
    const fetch = async () => sse([chunk({ role: "assistant", content: "Hel" }), chunk({ content: "lo" }), chunk({}, "stop"), { id: "c", object: "chat.completion.chunk", created: 1, model: "gpt-4o", choices: [], usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 } }]);
    const client = wrapOpenAI(new OpenAI({ apiKey: fakeKey(), fetch, maxRetries: 0 }));
    const stream = await client.chat.completions.create({ model: "gpt-4o", messages: [{ role: "user", content: "hi" }], stream: true, stream_options: { include_usage: true } });
    let text = "";
    for await (const c of stream) text += c.choices[0]?.delta.content ?? "";
    expect(text).toBe("Hello");
    await tick();
    const s = mem.traces[0]!.spans[0]!;
    expect(s.output).toMatchObject({ role: "assistant", content: "Hello" });
    expect(s.usage).toMatchObject({ input_tokens: 3, output_tokens: 2 });
    expect(s.finishReason).toBe("stop");
    expect(s.tools).toEqual([]);
  });

  it("records a Responses call and an API error with its type", async () => {
    const mem = setup();
    let n = 0;
    const fetch = async () =>
      n++ === 0
        ? json({ id: "resp_1", object: "response", model: "gpt-5", status: "completed", output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "hi there" }] }], usage: { input_tokens: 4, output_tokens: 2, total_tokens: 6, output_tokens_details: { reasoning_tokens: 1 } } })
        : json({ error: { message: "slow down", type: "rate_limit" } }, 429);
    const client = wrapOpenAI(new OpenAI({ apiKey: fakeKey(), fetch, maxRetries: 0 }));
    await fd.trace("run", async () => {
      const r = await client.responses.create({ model: "gpt-5", input: "hi" });
      expect(r.output_text).toBe("hi there");
      await expect(client.responses.create({ model: "gpt-5", input: "again" })).rejects.toThrow();
    });
    await tick();
    const [ok, bad] = mem.traces[0]!.spans.slice(1);
    expect(ok!.output).toMatchObject({ content: "hi there" });
    expect(ok!.usage).toMatchObject({ input_tokens: 4, reasoning_tokens: 1 });
    expect(bad!.errorType).toBe("openai.RateLimitError");
    expect(bad!.error).toContain("429");
  });
});

describe("wrapAnthropic", () => {
  const message = { id: "msg_1", type: "message", role: "assistant", model: "claude-x", stop_reason: "tool_use", stop_sequence: null, content: [{ type: "text", text: "Let me look." }, { type: "tool_use", id: "toolu_1", name: "lookup", input: { id: "42" } }], usage: { input_tokens: 10, output_tokens: 7, cache_read_input_tokens: 90, cache_creation_input_tokens: 0 } };
  const tools = [{ name: "lookup", description: "find an order", input_schema: { type: "object" as const, properties: { id: { type: "string" } } } }];

  it("records a message with tools, tool use, inclusive input tokens", async () => {
    const mem = setup();
    const client = wrapAnthropic(new Anthropic({ apiKey: fakeKey("sk-ant"), fetch: async () => json(message), maxRetries: 0 }));
    const m = await client.messages.create({ model: "claude-x", max_tokens: 100, system: "be brief", messages: [{ role: "user", content: "where is 42" }], tools });
    expect(m.id).toBe("msg_1");
    await tick();
    const s = mem.traces[0]!.spans[0]!;
    expect(s.usage).toMatchObject({ input_tokens: 100, output_tokens: 7, cache_read_input_tokens: 90 });
    expect(s.finishReason).toBe("tool_use");
    expect(s.tools?.[0]).toMatchObject({ name: "lookup", description: "find an order" });
    expect(s.toolCalls?.[0]).toMatchObject({ id: "toolu_1", name: "lookup" });
    expect(s.inputs).toMatchObject({ system: "be brief" });
  });

  it("records messages.stream() (built on create) as it is read", async () => {
    const mem = setup();
    const events = [
      { type: "message_start", message: { ...message, content: [], stop_reason: null, usage: { input_tokens: 10, output_tokens: 1 } } },
      { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Hi " } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "there" } },
      { type: "content_block_stop", index: 0 },
      { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 4 } },
      { type: "message_stop" },
    ];
    const client = wrapAnthropic(new Anthropic({ apiKey: fakeKey("sk-ant"), fetch: async () => sse(events, true), maxRetries: 0 }));
    const final = await client.messages.stream({ model: "claude-x", max_tokens: 100, messages: [{ role: "user", content: "hi" }] }).finalMessage();
    expect(final.content[0]).toMatchObject({ text: "Hi there" });
    await tick();
    const s = mem.traces[0]!.spans[0]!;
    expect(s.output).toMatchObject({ content: "Hi there" });
    expect(s.usage).toMatchObject({ input_tokens: 10, output_tokens: 4 });
    expect(s.finishReason).toBe("end_turn");
  });
});
