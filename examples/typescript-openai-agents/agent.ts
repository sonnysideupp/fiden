// An OpenAI Agents SDK agent, traced into fiden with OpenInference's instrumentation.
//   fiden collect --out traces/prod.jsonl        (in another terminal)
//   node agent.ts
import * as agents from "@openai/agents";
import { Agent, Usage, run, tool, withGenerationSpan } from "@openai/agents";
import { OpenAIAgentsInstrumentation } from "@arizeai/openinference-instrumentation-openai-agents";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { NodeSDK } from "@opentelemetry/sdk-node";
import { trace } from "@opentelemetry/api";
import { z } from "zod";

// 1. OpenTelemetry, exported to fiden collect (OTEL_EXPORTER_OTLP_ENDPOINT, default localhost:4318),
//    and the Agents SDK's own tracing sent to it instead of OpenAI's dashboard.
const sdk = new NodeSDK({ serviceName: "refund-agent", traceExporter: new OTLPTraceExporter() });
sdk.start();
new OpenAIAgentsInstrumentation().manuallyInstrument(agents);

// 2. The agent: one tool.
const ORDERS: Record<string, { paid: number; days: number }> = { "1": { paid: 40, days: 3 }, "2": { paid: 90, days: 45 } };
const refundPolicy = tool({
  name: "refund_policy",
  description: "Whether an order can still be refunded",
  parameters: z.object({ orderId: z.string() }),
  execute: async ({ orderId }) => {
    const o = ORDERS[orderId];
    if (!o) throw new Error(`order ${orderId} not found`);
    return o.days <= 30 ? `refundable: ${o.paid} USD` : "not refundable: past 30 days";
  },
});

// A scripted stand-in for a model, so this runs without an API key: it calls the tool, then answers.
// It records its call as the SDK's own models do (a generation span). Remove `model:` below to use
// OpenAI's models (with OPENAI_API_KEY set).
function reply(items: any[]): any {
  const result = items.find((i) => i.type === "function_call_result");
  const asked = JSON.stringify(items).match(/order (\d+)/)?.[1] ?? "?";
  if (!result) {
    return { type: "function_call", callId: "c1", name: "refund_policy", arguments: JSON.stringify({ orderId: asked }), status: "completed" };
  }
  const out = JSON.stringify(result.output);
  // the bug fiden finds: a failed lookup is treated as a yes
  const text = out.includes("not refundable") ? "Sorry, that order is past the refund window." : "Done: your refund is on its way.";
  return { type: "message", role: "assistant", status: "completed", content: [{ type: "output_text", text }] };
}

const scripted: agents.Model = {
  async getResponse(request) {
    const items = Array.isArray(request.input) ? request.input : [{ role: "user", content: request.input }];
    return withGenerationSpan(async (span) => {
      const item = reply(items);
      span.spanData.model = "scripted-model";
      span.spanData.input = [{ role: "system", content: request.systemInstructions ?? "" }, ...items];
      span.spanData.output = [item];
      span.spanData.usage = { input_tokens: 90, output_tokens: 15 };
      return { usage: new Usage({ requests: 1, inputTokens: 90, outputTokens: 15, totalTokens: 105 }), output: [item] };
    });
  },
  async *getStreamedResponse() {
    throw new Error("streaming is not scripted");
  },
};

const agent = new Agent({ name: "refund-agent", instructions: "Refund orders paid in the last 30 days.", tools: [refundPolicy], model: scripted });

// 3. Production traffic, with the user's verdict on each reply. The span around a run is what fiden
//    sees as the run; `fiden.feedback.<name>` (0 to 1) on it is the verdict `fiden start` reads.
//    Here the "user" gives a thumbs down when a refund is promised for an order that does not exist.
const tracer = trace.getTracer("refund-agent");
for (const id of ["1", "2", "5", "1", "2", "9"]) {
  const question = `Please refund order ${id}.`;
  await tracer.startActiveSpan("refund-agent", async (span) => {
    span.setAttribute("input.value", question);
    const r = await run(agent, question, { workflowName: "refund-agent" });
    const reply = String(r.finalOutput);
    span.setAttribute("output.value", reply);
    span.setAttribute("fiden.feedback.thumbs", ORDERS[id] || !reply.includes("on its way") ? 1 : 0);
    span.end();
    console.log(`order ${id} -> ${reply}`);
  });
}
await sdk.shutdown();
