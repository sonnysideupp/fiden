// OpenTelemetry for the agent, exported to fiden's collector (`fiden collect`, port 4318).
// The exporter reads OTEL_EXPORTER_OTLP_ENDPOINT (default http://localhost:4318) and the service
// name OTEL_SERVICE_NAME. AI SDK 7 emits its spans through @ai-sdk/otel once registered.
import { OpenTelemetry } from "@ai-sdk/otel";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { NodeSDK } from "@opentelemetry/sdk-node";
import { registerTelemetry } from "ai";

const sdk = new NodeSDK({ serviceName: process.env.OTEL_SERVICE_NAME ?? "support-agent", traceExporter: new OTLPTraceExporter() });

export function startTracing(): void {
  sdk.start();
  registerTelemetry(new OpenTelemetry());
}

// A short-lived process must flush its spans before it exits.
export async function stopTracing(): Promise<void> {
  await sdk.shutdown();
}
