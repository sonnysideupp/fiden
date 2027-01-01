// The refund agent traced with OpenTelemetry instead, through OpenInference's instrumentation of the
// Agents SDK (an app that already has OpenTelemetry, or to see the contract fiden collect reads).
//   fiden collect --out traces/prod.jsonl        (in another terminal)
//   node agent-otel.ts
import * as agents from "@openai/agents";
import { run } from "@openai/agents";
import { OpenAIAgentsInstrumentation } from "@arizeai/openinference-instrumentation-openai-agents";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { NodeSDK } from "@opentelemetry/sdk-node";
import { trace } from "@opentelemetry/api";
import { ORDER_IDS, agent, thumbs } from "./refund.ts";

// OpenTelemetry, exported to fiden collect (OTEL_EXPORTER_OTLP_ENDPOINT, default localhost:4318),
// and the Agents SDK's own tracing sent to it instead of OpenAI's dashboard.
const sdk = new NodeSDK({ serviceName: "refund-agent", traceExporter: new OTLPTraceExporter() });
sdk.start();
new OpenAIAgentsInstrumentation().manuallyInstrument(agents);

// Production traffic, with the user's verdict on each reply. The span around a run is what fiden
// sees as the run; `fiden.feedback.<name>` (0 to 1) on it is the verdict `fiden start` reads.
const tracer = trace.getTracer("refund-agent");
for (const id of ORDER_IDS) {
  const question = `Please refund order ${id}.`;
  await tracer.startActiveSpan("refund-agent", async (span) => {
    span.setAttribute("input.value", question);
    const r = await run(agent, question, { workflowName: "refund-agent" });
    const reply = String(r.finalOutput);
    span.setAttribute("output.value", reply);
    span.setAttribute("fiden.feedback.thumbs", thumbs(id, reply));
    span.end();
    console.log(`order ${id} -> ${reply}`);
  });
}
await sdk.shutdown();
