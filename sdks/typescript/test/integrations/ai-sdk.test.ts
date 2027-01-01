import { generateText, isStepCount, streamText, tool } from "ai";
import { convertArrayToReadableStream, MockLanguageModelV4 } from "ai/test";
import { afterEach, describe, expect, it } from "vitest";
import { z } from "zod";
import * as fd from "../../src/index.js";
import { fidenTelemetry } from "../../src/integrations/ai-sdk.js";
import { setup, tick } from "../helpers.js";

afterEach(async () => {
  await fd.shutdown();
});

const usage = (input: number, output: number) => ({
  inputTokens: { total: input, noCache: input - 2, cacheRead: 2, cacheWrite: undefined },
  outputTokens: { total: output, text: output, reasoning: undefined },
});
const finish = (unified: "stop" | "tool-calls") => ({ unified, raw: unified });

describe("fidenTelemetry (AI SDK)", () => {
  it("records a tool-using generateText as agent > llm, tool, llm, with a nested call inside the tool", async () => {
    const mem = setup();
    const model = new MockLanguageModelV4({
      modelId: "mock-model",
      doGenerate: [
        { content: [{ type: "tool-call", toolCallId: "call-1", toolName: "lookup", input: '{"id":"42"}' }], finishReason: finish("tool-calls"), usage: usage(10, 3), warnings: [] },
        { content: [{ type: "text", text: "Order 42 shipped." }], finishReason: finish("stop"), usage: usage(20, 5), warnings: [] },
      ],
    });
    const inner = new MockLanguageModelV4({ modelId: "inner", doGenerate: { content: [{ type: "text", text: "shipped" }], finishReason: finish("stop"), usage: usage(1, 1), warnings: [] } });
    const telemetry = fidenTelemetry();
    const result = await generateText({
      model,
      prompt: "where is order 42?",
      stopWhen: isStepCount(3),
      tools: {
        lookup: tool({
          description: "find an order",
          inputSchema: z.object({ id: z.string() }),
          execute: async ({ id }) => (await generateText({ model: inner, prompt: `status of ${id}`, telemetry: { integrations: telemetry } })).text,
        }),
      },
      telemetry: { integrations: telemetry, functionId: "support-agent" },
    });
    expect(result.text).toBe("Order 42 shipped.");
    await tick();
    expect(mem.traces).toHaveLength(1);
    const t = mem.traces[0]!;
    const by = (name: string) => t.spans.filter((s) => s.name === name);
    const root = t.root;
    expect(root.kind).toBe("agent");
    expect(root.name).toBe("support-agent");
    expect(root.output).toBe("Order 42 shipped.");
    const llms = by("mock-model");
    expect(llms).toHaveLength(2);
    expect(llms[0]!.parentId).toBe(root.spanId);
    expect(llms[0]!.tools?.map((x) => x.name)).toEqual(["lookup"]);
    expect(llms[0]!.toolCalls?.[0]).toMatchObject({ id: "call-1", name: "lookup" });
    expect(llms[0]!.finishReason).toBe("tool-calls");
    expect(llms[1]!.usage).toMatchObject({ input_tokens: 20, output_tokens: 5, cache_read_input_tokens: 2 });
    const [lookup] = by("lookup");
    expect(lookup!.kind).toBe("tool");
    expect(lookup!.toolCallId).toBe("call-1");
    expect(lookup!.inputs).toEqual({ id: "42" });
    expect(lookup!.output).toBe("shipped");
    // the inner generateText ran inside the tool: its spans nest under the tool span
    const innerOp = t.spans.find((s) => s.kind === "agent" && s !== root)!;
    expect(innerOp.parentId).toBe(lookup!.spanId);
    expect(t.spans.every((s) => s.ended)).toBe(true);
  });

  it("records streamText, honoring recordInputs: false", async () => {
    const mem = setup();
    const model = new MockLanguageModelV4({
      modelId: "mock-stream",
      doStream: {
        stream: convertArrayToReadableStream([
          { type: "stream-start", warnings: [] },
          { type: "text-start", id: "1" },
          { type: "text-delta", id: "1", delta: "Hel" },
          { type: "text-delta", id: "1", delta: "lo" },
          { type: "text-end", id: "1" },
          { type: "finish", finishReason: finish("stop"), usage: usage(4, 2) },
        ]),
      },
    });
    await fd.trace("chat", async () => {
      const r = streamText({ model, prompt: "secret prompt", telemetry: { integrations: fidenTelemetry(), recordInputs: false } });
      expect(await r.text).toBe("Hello");
    });
    await tick();
    const t = mem.traces[0]!;
    const llm = t.spans.find((s) => s.kind === "llm")!;
    expect(llm.output).toMatchObject({ content: "Hello" });
    expect(llm.inputs).toBeNull();
    expect(JSON.stringify(t.toDict())).not.toContain("secret prompt");
  });

  it("records a failed call as an error, without throwing anything else", async () => {
    const mem = setup();
    const model = new MockLanguageModelV4({
      doGenerate: async () => {
        throw new Error("provider down");
      },
    });
    await expect(generateText({ model, prompt: "hi", maxRetries: 0, telemetry: { integrations: fidenTelemetry() } })).rejects.toThrow("provider down");
    await tick();
    const t = mem.traces[0]!;
    expect(t.root.error).toContain("provider down");
    expect(t.spans.every((s) => s.ended)).toBe(true);
  });
});
