// The same agent traced with OpenTelemetry instead (an app that already has it, or to see the
// contract fiden collect reads): @ai-sdk/otel and the OTLP/HTTP exporter, into fiden collect.
//   fiden collect --out traces/prod.jsonl        (in another terminal)
//   node agent-otel.ts
import { trace } from "@opentelemetry/api";
import { startTracing, stopTracing } from "./otel-tracing.ts";
import { QUESTIONS, reply, thumbs } from "./support.ts";

startTracing();
const tracer = trace.getTracer("support-agent");
for (const question of QUESTIONS) {
  // The span around a run is the run fiden sees: its name, input and output, and the user's
  // feedback as a `fiden.feedback.<name>` attribute (0 to 1).
  const text = await tracer.startActiveSpan("support-agent", async (span) => {
    span.setAttribute("input.value", question);
    try {
      const text = await reply(question);
      span.setAttribute("output.value", text);
      span.setAttribute("fiden.feedback.thumbs", thumbs(text));
      return text;
    } finally {
      span.end();
    }
  });
  console.log(`${question} -> ${text}`);
}
await stopTracing();
