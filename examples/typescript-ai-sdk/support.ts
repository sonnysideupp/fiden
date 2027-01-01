// A small support agent: it looks an order up with a tool, then answers.
import { trace } from "@opentelemetry/api";
import { generateText, stepCountIs, tool } from "ai";
import { MockLanguageModelV4 } from "ai/test";
import { z } from "zod";

const ORDERS: Record<string, string> = { "1": "shipped", "2": "refunded", "3": "processing", "4": "shipped" };

export const lookupOrder = tool({
  description: "Look up an order's status by its id",
  inputSchema: z.object({ orderId: z.string() }),
  execute: async ({ orderId }) => {
    const status = ORDERS[orderId];
    if (!status) throw new Error(`order ${orderId} not found`);
    return status;
  },
});

const usage = {
  inputTokens: { total: 120, noCache: 120, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 20, text: 20, reasoning: 0 },
};

// A scripted stand-in for a model, so this runs without an API key. It calls the tool once, then
// answers from what the tool returned. Use a real one instead, e.g. openai("gpt-5") from @ai-sdk/openai.
function scriptedModel(modelId: string) {
  return new MockLanguageModelV4({
    modelId,
    doGenerate: async ({ prompt }) => {
      const tools = prompt.filter((m) => m.role === "tool");
      const user = JSON.stringify(prompt.filter((m) => m.role === "user"));
      const orderId = (user.match(/order (\d+)/) ?? [])[1] ?? "?";
      if (tools.length === 0) {
        const input = JSON.stringify({ orderId });
        return { content: [{ type: "tool-call", toolCallId: "call-1", toolName: "lookupOrder", input }], finishReason: { unified: "tool-calls", raw: "tool_calls" }, usage, warnings: [] };
      }
      const result = JSON.stringify(tools.at(-1)?.content ?? "");
      const text = /not found/.test(result)
        ? `Your order ${orderId} is on its way!` // the bug fiden finds: it answers even when the lookup failed
        : `Order ${orderId}: ${/refunded/.test(result) ? "refunded" : /processing/.test(result) ? "being packed" : "on its way"}.`;
      return { content: [{ type: "text", text }], finishReason: { unified: "stop", raw: "stop" }, usage, warnings: [] };
    },
  });
}

export interface Options {
  system?: string; // the config a fix may change: fiden's "instructions" and "model"
  model?: string;
  replayRunId?: string; // set by fiden (or Workshop) when it runs the agent: ties the trace to the run
  feedback?: (reply: string) => number; // the user's verdict on the reply, 0 to 1, when there is one
}

// One run of the agent. The span around it is the run fiden sees: its name, input and output, and
// any user feedback as a `fiden.feedback.<name>` attribute (0 to 1).
export async function answer(question: string, opts: Options = {}): Promise<string> {
  const tracer = trace.getTracer("support-agent");
  return tracer.startActiveSpan("support-agent", async (span) => {
    span.setAttribute("input.value", question);
    if (opts.replayRunId) span.setAttribute("replayRunId", opts.replayRunId);
    try {
      const r = await generateText({
        model: scriptedModel(opts.model ?? "scripted-model"),
        system: opts.system ?? "You are a support agent. Answer from the order system only.",
        tools: { lookupOrder },
        stopWhen: stepCountIs(4),
        prompt: question,
        telemetry: { functionId: "support-agent" },
      });
      span.setAttribute("output.value", r.text);
      if (opts.feedback) span.setAttribute("fiden.feedback.thumbs", opts.feedback(r.text));
      return r.text;
    } finally {
      span.end();
    }
  });
}
