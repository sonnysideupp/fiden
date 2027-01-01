/**
 * Spans as OTLP/JSON, the wire format `fiden collect` (and any OpenTelemetry collector) accepts.
 *
 * Attribute names are those fiden's Python `fiden.tracing.sources.otlp` reads back: fiden's own
 * (`fiden.kind`, `fiden.inputs`, `fiden.output`, `fiden.component`, `fiden.attempt`, `fiden.tools`,
 * `fiden.flags`, `fiden.feedback.<name>`) for what OpenTelemetry has no field for, and the GenAI
 * semantic conventions (`gen_ai.*`) and general ones (`user.id`, `session.id`,
 * `deployment.environment.name`, `vcs.ref.head.revision`, ...) where they exist, so the same spans are
 * readable by any other OTel backend too.
 */
import { stableJson } from "./production.js";
import type { Redactor } from "./redact.js";
import type { Span, Trace } from "./span.js";
import { type Json, mapStrings } from "./values.js";

export type AnyValue =
  | { stringValue: string }
  | { boolValue: boolean }
  | { intValue: string }
  | { doubleValue: number }
  | { arrayValue: { values: AnyValue[] } };

export interface KeyValue {
  key: string;
  value: AnyValue;
}

export interface OtlpSpan {
  traceId: string;
  spanId: string;
  parentSpanId?: string;
  name: string;
  kind: number;
  startTimeUnixNano: string;
  endTimeUnixNano: string;
  attributes: KeyValue[];
  events: Array<{ name: string; timeUnixNano: string; attributes: KeyValue[] }>;
  status: { code: number; message?: string };
}

export interface ExportRequest {
  resourceSpans: Array<{
    resource: { attributes: KeyValue[] };
    scopeSpans: Array<{ scope: { name: string; version: string }; spans: OtlpSpan[] }>;
  }>;
}

const OPERATION: Partial<Record<Span["kind"], string>> = {
  llm: "chat",
  tool: "execute_tool",
  agent: "invoke_agent",
  retriever: "retrieve",
};

// OTel SpanKind: INTERNAL for the agent's own steps, CLIENT for calls out to a model provider
const SPAN_KIND_INTERNAL = 1;
const SPAN_KIND_CLIENT = 3;

/** A value as OTLP's AnyValue, as Python's `fiden.tracing.otel._attr`: text as it is, objects as JSON. */
export function anyValue(value: Json): AnyValue {
  if (typeof value === "boolean") return { boolValue: value };
  if (typeof value === "number") {
    return Number.isInteger(value) ? { intValue: String(value) } : { doubleValue: value };
  }
  if (typeof value === "string") return { stringValue: value };
  return { stringValue: JSON.stringify(value) };
}

function kv(out: KeyValue[], key: string, value: Json | undefined): void {
  if (value === undefined || value === null) return;
  out.push({ key, value: anyValue(value) });
}

function strings(out: KeyValue[], key: string, values: readonly string[]): void {
  out.push({ key, value: { arrayValue: { values: values.map((stringValue) => ({ stringValue })) } } });
}

/** Milliseconds since the epoch as OTLP's nanoseconds (a decimal string: past 2^53, so BigInt). */
export function nanos(ms: number): string {
  const whole = Math.floor(ms);
  return (BigInt(whole) * 1_000_000n + BigInt(Math.round((ms - whole) * 1e6))).toString();
}

function clean(value: Json, redactor: Redactor | undefined): Json {
  return redactor ? mapStrings(value, (s) => redactor.redact(s)) : value;
}

/** One span as OTLP/JSON. The trace's root also carries the trace's context, tags and feedback. */
export function toOtlpSpan(span: Span, trace: Trace): OtlpSpan {
  const redactor = trace.redactor;
  const a: KeyValue[] = [];
  kv(a, "fiden.kind", span.kind);
  kv(a, "gen_ai.operation.name", OPERATION[span.kind]);
  kv(a, "fiden.inputs", clean(span.inputs, redactor));
  kv(a, "fiden.output", clean(span.output, redactor));
  if (span.kind === "tool") kv(a, "gen_ai.tool.name", span.name);
  kv(a, "gen_ai.tool.call.id", span.toolCallId);
  kv(a, "gen_ai.request.model", span.model);
  kv(a, "gen_ai.provider.name", span.provider);
  const u = span.usage;
  if (u) {
    kv(a, "gen_ai.usage.input_tokens", u.input_tokens);
    kv(a, "gen_ai.usage.output_tokens", u.output_tokens);
    kv(a, "gen_ai.usage.cache_read.input_tokens", u.cache_read_input_tokens);
    kv(a, "gen_ai.usage.cache_write.input_tokens", u.cache_write_input_tokens);
    kv(a, "gen_ai.usage.reasoning.output_tokens", u.reasoning_tokens);
  }
  if (span.finishReason) strings(a, "gen_ai.response.finish_reasons", [span.finishReason]);
  if (span.toolCalls?.length) {
    const parts = span.toolCalls.map((c) => ({
      type: "tool_call",
      ...(c.id !== undefined ? { id: c.id } : {}),
      name: c.name,
      ...(c.arguments !== undefined ? { arguments: clean(c.arguments, redactor) } : {}),
    }));
    kv(a, "gen_ai.output.messages", [{ role: "assistant", parts }]);
  }
  if (span.costUsd !== undefined) {
    // llm.cost.total is OpenInference's: the GenAI conventions have no cost
    a.push({ key: "llm.cost.total", value: { doubleValue: span.costUsd } });
    kv(a, "fiden.cost_source", span.costSource);
  }
  if (span.tools !== undefined) {
    kv(a, "fiden.tools", JSON.stringify(span.tools));
    kv(a, "fiden.tools_source", span.toolsSource);
  }
  kv(a, "fiden.component", span.component);
  if (span.attempt) kv(a, "fiden.attempt", span.attempt);
  kv(a, "fiden.status", span.status);
  kv(a, "error.type", span.errorType);
  for (const [k, v] of Object.entries(span.attrs)) {
    // names in OTel's dotted style pass as they are (graph.node.id, ...); the rest under fiden.attr.
    kv(a, k.includes(".") ? k : `fiden.attr.${k}`, clean(v, redactor));
  }
  if (span === trace.root) rootAttributes(a, trace);

  const events = span.events.map((e) => {
    const attrs: KeyValue[] = [];
    for (const [k, v] of Object.entries(e.attributes)) kv(attrs, k, clean(v, redactor));
    return { name: e.name, timeUnixNano: nanos(e.time), attributes: attrs };
  });
  const error = span.error !== undefined ? (redactor ? redactor.redact(span.error) : span.error) : undefined;
  if (error !== undefined) {
    const attrs: KeyValue[] = [];
    kv(attrs, "exception.type", span.errorType);
    kv(attrs, "exception.message", error);
    kv(attrs, "exception.stacktrace", span.stack && redactor ? redactor.redact(span.stack) : span.stack);
    events.push({ name: "exception", timeUnixNano: nanos(span.end ?? span.start), attributes: attrs });
  }
  const out: OtlpSpan = {
    traceId: trace.traceId,
    spanId: span.spanId,
    name: span.name,
    kind: span.kind === "llm" ? SPAN_KIND_CLIENT : SPAN_KIND_INTERNAL,
    startTimeUnixNano: nanos(span.start),
    endTimeUnixNano: nanos(Math.max(span.end ?? span.start, span.start)),
    attributes: a,
    events,
    status: error !== undefined ? { code: 2, message: error } : { code: 1 },
  };
  if (span.parentId) out.parentSpanId = span.parentId;
  return out;
}

/** The trace-level context on the root span (the inverse of Python's `production.from_otel`). */
function rootAttributes(a: KeyValue[], trace: Trace): void {
  const c = trace.context;
  if (c.user !== undefined) {
    kv(a, "user.id", c.user);
    kv(a, "fiden.user_id", c.userId);
  }
  if (c.session !== undefined) {
    kv(a, "session.id", c.session);
    kv(a, "gen_ai.conversation.id", c.session);
  }
  // build fields set on this trace (the process-wide ones are on the resource)
  kv(a, "deployment.environment.name", c.environment);
  kv(a, "deployment.id", c.deploy);
  kv(a, "vcs.ref.head.revision", c.commit);
  kv(a, "vcs.ref.head.name", c.branch);
  kv(a, "fiden.commit_dirty", c.dirty);
  kv(a, "service.version", c.version);
  if (Object.keys(c.flags).length) kv(a, "fiden.flags", stableJson(c.flags));
  if (c.tags.length) strings(a, "tag.tags", c.tags);
  if (Object.keys(c.properties).length) kv(a, "fiden.properties", clean(c.properties, trace.redactor));
  kv(a, "fiden.case_id", trace.caseId);
  for (const [name, score] of Object.entries(trace.feedback)) {
    a.push({ key: `fiden.feedback.${name}`, value: { doubleValue: score } });
  }
}

/** The resource every span of this process is sent with. */
export function resourceAttributes(info: {
  service?: string | undefined;
  version?: string | undefined;
  environment?: string | undefined;
  deploy?: string | undefined;
  commit?: string | undefined;
  branch?: string | undefined;
  dirty?: boolean | undefined;
  sdkVersion: string;
}): KeyValue[] {
  const a: KeyValue[] = [];
  kv(a, "service.name", info.service);
  kv(a, "service.version", info.version);
  kv(a, "deployment.environment.name", info.environment);
  kv(a, "deployment.id", info.deploy);
  kv(a, "vcs.ref.head.revision", info.commit);
  kv(a, "vcs.ref.head.name", info.branch);
  kv(a, "fiden.commit_dirty", info.dirty);
  kv(a, "telemetry.sdk.name", "fiden");
  kv(a, "telemetry.sdk.language", "nodejs");
  kv(a, "telemetry.sdk.version", info.sdkVersion);
  return a;
}

export function exportRequest(resource: KeyValue[], spans: OtlpSpan[], sdkVersion: string): ExportRequest {
  return {
    resourceSpans: [{ resource: { attributes: resource }, scopeSpans: [{ scope: { name: "fiden", version: sdkVersion }, spans }] }],
  };
}
