import { Agent, run, Runner, setTraceProcessors, setTracingDisabled, tool, Usage, withGenerationSpan, type Model, type ModelRequest, type ModelResponse } from "@openai/agents";
import { BasicTracerProvider } from "@opentelemetry/sdk-trace-base";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";
import { z } from "zod";
import * as fd from "../../src/index.js";
import { FidenTracingProcessor } from "../../src/integrations/openai-agents.js";
import { FidenSpanProcessor } from "../../src/integrations/otel.js";
import { setup, tick } from "../helpers.js";

afterEach(async () => {
  await fd.shutdown();
});

class FakeModel implements Model {
  calls = 0;
  async getResponse(request: ModelRequest): Promise<ModelResponse> {
    return withGenerationSpan(async (span) => {
      this.calls++;
      const output: ModelResponse["output"] =
        this.calls === 1
          ? [{ type: "function_call", callId: "call_1", name: "lookup", arguments: '{"id":"42"}', status: "completed" }]
          : [{ type: "message", role: "assistant", status: "completed", content: [{ type: "output_text", text: "Order 42 shipped." }] }];
      span.spanData.input = [{ role: "user", content: JSON.stringify(request.input) }];
      span.spanData.output = output;
      span.spanData.usage = { input_tokens: 10, output_tokens: 3 };
      return { usage: new Usage({ requests: 1, inputTokens: 10, outputTokens: 3, totalTokens: 13 }), output };
    }, { data: { model: "fake-model" } });
  }
  // eslint-disable-next-line require-yield
  async *getStreamedResponse(): AsyncIterable<never> {
    throw new Error("not used");
  }
}

describe("FidenTracingProcessor (OpenAI Agents SDK)", () => {
  beforeAll(() => {
    setTracingDisabled(false);
    setTraceProcessors([new FidenTracingProcessor()]);
  });
  afterAll(() => setTracingDisabled(true));

  it("maps a run to agent > llm, tool, llm spans", async () => {
    const mem = setup();
    const lookup = tool({ name: "lookup", description: "find an order", parameters: z.object({ id: z.string() }), execute: async ({ id }) => `order ${id}: shipped` });
    const agent = new Agent({ name: "support", instructions: "help", model: new FakeModel(), tools: [lookup] });
    const result = await new Runner({ groupId: "conv-9" }).run(agent, "where is 42?");
    expect(result.finalOutput).toBe("Order 42 shipped.");
    await tick(10);
    expect(mem.traces).toHaveLength(1);
    const t = mem.traces[0]!;
    expect(t.context.session).toBe("conv-9");
    const kinds = t.spans.map((s) => [s.kind, s.name]);
    expect(kinds).toEqual(expect.arrayContaining([["agent", "support"], ["llm", "fake-model"], ["tool", "lookup"]]));
    const tl = t.spans.find((s) => s.kind === "tool")!;
    expect(tl.inputs).toEqual({ id: "42" });
    expect(tl.output).toBe("order 42: shipped");
    const agentSpan = t.spans.find((s) => s.kind === "agent" && s.name === "support")!;
    expect(tl.parentId).toBe(agentSpan.spanId);
    expect(t.spans.find((s) => s.kind === "llm")!.usage).toMatchObject({ input_tokens: 10, output_tokens: 3 });
    expect(t.spans.every((s) => s.ended)).toBe(true);
  });

  it("a run inside fd.trace lands in that trace", async () => {
    const mem = setup();
    const agent = new Agent({ name: "helper", model: new FakeModel() });
    await fd.trace("outer", async () => {
      (agent.model as FakeModel).calls = 1; // answer at once
      await run(agent, "hi");
    });
    await tick(10);
    expect(mem.traces).toHaveLength(1);
    expect(mem.traces[0]!.spans.some((s) => s.kind === "agent" && s.name === "helper")).toBe(true);
  });
});

describe("FidenSpanProcessor (OpenTelemetry)", () => {
  it("joins the active fiden trace, or starts its own, keeping GenAI attributes", async () => {
    const mem = setup();
    const provider = new BasicTracerProvider({ spanProcessors: [new FidenSpanProcessor()] });
    const tracer = provider.getTracer("test");
    await fd.trace("outer", async () => {
      const s = tracer.startSpan("chat claude", { attributes: { "gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-x", "gen_ai.usage.input_tokens": 5, "gen_ai.usage.output_tokens": 2 } });
      s.end();
    });
    const lone = tracer.startSpan("execute_tool lookup", { attributes: { "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup" } });
    lone.setStatus({ code: 2, message: "not found" });
    lone.end();
    await tick();
    expect(mem.traces).toHaveLength(2);
    const llm = mem.traces[0]!.spans.find((s) => s.kind === "llm")!;
    expect(llm.model).toBe("claude-x");
    expect(llm.usage).toMatchObject({ input_tokens: 5, output_tokens: 2 });
    const t2 = mem.traces[1]!;
    expect(t2.root.kind).toBe("tool");
    expect(t2.root.name).toBe("lookup");
    expect(t2.root.error).toBe("not found");
    expect(t2.traceId).toBe(lone.spanContext().traceId);
  });
});
