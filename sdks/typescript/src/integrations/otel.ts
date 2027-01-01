/**
 * OpenTelemetry, both ways.
 *
 * `FidenSpanProcessor` takes the spans of anything OpenTelemetry-instrumented in this process (the
 * Anthropic SDK's own spans, OpenInference or OpenLLMetry instrumentations, the AI SDK's OTel
 * integration, your own `tracer.startActiveSpan`) into fiden: add it to your tracer provider, next to
 * whatever exporters you already have (Datadog, Honeycomb, Sentry keep working):
 *
 *     import { BasicTracerProvider } from "@opentelemetry/sdk-trace-base";
 *     import { FidenSpanProcessor } from "fiden/otel";
 *
 *     const provider = new BasicTracerProvider({ spanProcessors: [new FidenSpanProcessor()] });
 *
 * A root OTel span started inside `fd.trace` joins that trace, under the active fiden span; its
 * children follow OTel's parent links. One started outside any fiden trace is a trace of its own
 * (with tracing on), under its own trace id. Each span keeps its attributes, so fiden reads them with
 * the same rules as `fiden import` uses for OTLP (GenAI conventions, OpenInference, OpenLLMetry).
 *
 * The other way needs nothing from this module: fiden sends OTLP/JSON, so pointing `init({ endpoint })`
 * at any OpenTelemetry collector puts fiden's spans next to the rest of your telemetry. Neither
 * direction imports `@opentelemetry/*`: the processor is structural, for the SDK's 1.x and 2.x.
 */
import type { Span as FidenSpan, SpanKind } from "../span.js";
import { flush, internals } from "../tracing.js";
import { capture, type Json, maybeJson } from "../values.js";

type HrTime = [number, number];
type Attributes = Record<string, unknown>;

/** The parts of an OTel SDK span (`ReadableSpan`, 1.x or 2.x) this processor reads. */
export interface OtelSpan {
  name: string;
  spanContext(): { traceId: string; spanId: string };
  parentSpanId?: string; // 1.x
  parentSpanContext?: { spanId: string } | undefined; // 2.x
  startTime: HrTime;
  endTime: HrTime;
  attributes: Attributes;
  status: { code: number; message?: string };
  events: ReadonlyArray<{ name: string; time: HrTime; attributes?: Attributes }>;
}

function ms(t: HrTime | undefined): number | undefined {
  return t ? t[0] * 1000 + t[1] / 1e6 : undefined;
}

// How a span says what it is, as fiden's Python reads OTLP (fiden.tracing.sources.otlp)
const OPENINFERENCE: Record<string, SpanKind> = {
  LLM: "llm", DECISION: "llm", TOOL: "tool", AGENT: "agent", RETRIEVER: "retriever", RERANKER: "retriever",
  EMBEDDING: "retriever", CHAIN: "component", PROMPT: "component", GUARDRAIL: "component", EVALUATOR: "component",
};
const GENAI: Record<string, SpanKind> = {
  chat: "llm", text_completion: "llm", generate_content: "llm", completion: "llm", realtime_inference: "llm",
  embeddings: "retriever", retrieval: "retriever", retrieve: "retriever", search_memory: "retriever",
  execute_tool: "tool", invoke_agent: "agent", create_agent: "agent", plan: "agent", invoke_runner: "agent",
  invoke_workflow: "component",
};

export function otelKind(a: Attributes, name: string): SpanKind {
  const fk = a["fiden.kind"];
  if (typeof fk === "string" && ["agent", "llm", "tool", "retriever", "component"].includes(fk)) return fk as SpanKind;
  const oi = OPENINFERENCE[String(a["openinference.span.kind"] ?? "").toUpperCase()];
  if (oi) return oi;
  const op = a["gen_ai.operation.name"];
  if (typeof op === "string") return GENAI[op] ?? "component";
  if ("gen_ai.tool.name" in a || "tool.name" in a) return "tool";
  if ("gen_ai.request.model" in a || "llm.model_name" in a || "gen_ai.system" in a || name.startsWith("chat ")) return "llm";
  if ("gen_ai.agent.name" in a || "agent.name" in a) return "agent";
  return "component";
}

function first(a: Attributes, keys: readonly string[]): unknown {
  for (const k of keys) if (a[k] !== undefined && a[k] !== null && a[k] !== "") return a[k];
  return undefined;
}

function num(v: unknown): number | undefined {
  const x = typeof v === "string" ? Number(v) : v;
  return typeof x === "number" && Number.isFinite(x) ? x : undefined;
}

/** Inputs and output as fiden's Python reads them (its `_otel_io`, the common keys). */
function io(a: Attributes): [unknown, unknown] {
  if ("fiden.inputs" in a || "fiden.output" in a) return [maybeJson(a["fiden.inputs"]), maybeJson(a["fiden.output"])];
  const input = first(a, ["input.value", "gen_ai.input.messages", "gen_ai.tool.call.arguments", "gen_ai.prompt", "ai.prompt.messages", "ai.prompt"]);
  const output = first(a, ["output.value", "gen_ai.output.messages", "gen_ai.tool.call.result", "gen_ai.completion", "ai.response.text", "ai.result.text"]);
  return [maybeJson(input), maybeJson(output)];
}

function usage(a: Attributes): Record<string, number | undefined> | undefined {
  const u = {
    input_tokens: num(first(a, ["gen_ai.usage.input_tokens", "llm.token_count.prompt", "gen_ai.usage.prompt_tokens", "ai.usage.inputTokens", "ai.usage.promptTokens"])),
    output_tokens: num(first(a, ["gen_ai.usage.output_tokens", "llm.token_count.completion", "gen_ai.usage.completion_tokens", "ai.usage.outputTokens", "ai.usage.completionTokens"])),
    cache_read_input_tokens: num(first(a, ["gen_ai.usage.cache_read.input_tokens", "llm.token_count.prompt_details.cache_read"])),
    cache_write_input_tokens: num(first(a, ["gen_ai.usage.cache_write.input_tokens", "llm.token_count.prompt_details.cache_write"])),
    reasoning_tokens: num(first(a, ["gen_ai.usage.reasoning.output_tokens", "llm.token_count.completion_details.reasoning"])),
  };
  return Object.values(u).some((v) => v !== undefined) ? u : undefined;
}

function toJson(v: unknown): Json {
  return capture(v);
}

/**
 * An OpenTelemetry `SpanProcessor` that records every span it sees into fiden (see the module
 * comment). Add it to a tracer provider; `forceFlush` and `shutdown` flush fiden too.
 */
export class FidenSpanProcessor {
  private readonly open = new Map<string, FidenSpan>(); // OTel span id -> fiden span

  constructor(private readonly options: { autoTrace?: boolean } = {}) {}

  onStart(span: OtelSpan, _parentContext?: unknown): void {
    try {
      const ctx = span.spanContext();
      const parentId = span.parentSpanContext?.spanId ?? span.parentSpanId;
      const parent = parentId ? this.open.get(parentId) : undefined;
      const a = span.attributes ?? {};
      const kind = otelKind(a, span.name);
      const name = String(first(a, ["gen_ai.tool.name", "tool.name", "gen_ai.agent.name", "agent.name"]) ?? span.name);
      let s: FidenSpan | undefined;
      if (parent) {
        s = internals.openSpan(kind, name, { parent, start: ms(span.startTime) });
      } else if (internals.state().als.getStore()) {
        s = internals.openSpan(kind, name, { start: ms(span.startTime) }); // joins the active fiden trace
      } else if (this.options.autoTrace !== false && internals.initialized()) {
        const t = internals.newTrace({ traceId: ctx.traceId });
        s = internals.openSpan(kind, name, { trace: t, parent: null, start: ms(span.startTime) });
      }
      if (!s) return;
      this.open.set(ctx.spanId, s);
    } catch {
      // never into the instrumented code
    }
  }

  onEnd(span: OtelSpan): void {
    try {
      const id = span.spanContext().spanId;
      const s = this.open.get(id);
      if (!s) return;
      this.open.delete(id);
      const a = span.attributes ?? {};
      const [inputs, output] = io(a);
      if (inputs !== undefined) s.inputs = internals.captureValue(inputs, "inputs", s.trace);
      const model = first(a, ["gen_ai.response.model", "gen_ai.request.model", "llm.model_name", "ai.model.id"]);
      const provider = first(a, ["gen_ai.provider.name", "gen_ai.system", "llm.provider", "llm.system", "ai.model.provider"]);
      const reasons = maybeJson(a["gen_ai.response.finish_reasons"]);
      // the span's own attributes, kept as they are: fiden reads the conventions it knows from them
      for (const [k, v] of Object.entries(a)) {
        if (k === "fiden.inputs" || k === "fiden.output" || k === "fiden.kind") continue;
        if (k.startsWith("gen_ai.input.messages") || k.startsWith("gen_ai.output.messages") || k === "input.value" || k === "output.value") continue;
        s.attrs[k] = toJson(v);
      }
      let error: string | undefined;
      if (span.status?.code === 2) {
        const ex = span.events?.find((e) => e.name === "exception");
        const type = ex?.attributes?.["exception.type"];
        const message = ex?.attributes?.["exception.message"];
        error = span.status.message || (type || message ? `${String(type ?? "Error")}: ${String(message ?? "")}` : String(a["error.type"] ?? "error"));
        if (typeof type === "string") s.errorType = type;
        else if (typeof a["error.type"] === "string") s.errorType = a["error.type"];
      }
      internals.closeSpan(s, {
        output,
        error,
        end: ms(span.endTime),
        attrs: {
          ...(s.kind === "llm" || s.kind === "retriever" ? { usage: usage(a) } : {}),
          ...(typeof model === "string" ? { model } : {}),
          ...(typeof provider === "string" ? { provider } : {}),
          ...(Array.isArray(reasons) && typeof reasons[0] === "string" ? { finishReason: reasons[0] } : {}),
          ...(typeof a["gen_ai.tool.call.id"] === "string" ? { toolCallId: a["gen_ai.tool.call.id"] } : {}),
        },
      });
    } catch {
      // never into the instrumented code
    }
  }

  async forceFlush(): Promise<void> {
    await flush();
  }

  async shutdown(): Promise<void> {
    await this.forceFlush();
  }
}
