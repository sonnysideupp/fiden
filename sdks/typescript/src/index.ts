/**
 * fiden for TypeScript: record what your agent does (traces of agents, model calls, tools and
 * retrievers, with users, conversations, flags, builds, tokens and cost) into fiden, and let fiden's
 * eval, gate and blame run it.
 *
 *     import * as fd from "fiden";
 *
 *     fd.init();                                   // to `fiden collect` on this machine, by default
 *     const search = fd.retriever(async function search(q: string) { ... });
 *     await fd.trace("support", { inputs: { question }, user, session }, () => agent(question));
 *
 * Integrations: `fiden/ai-sdk`, `fiden/openai`, `fiden/anthropic`, `fiden/openai-agents`, `fiden/otel`.
 * Letting fiden run the agent: `fiden/server`.
 */
export {
  agent,
  component,
  configure,
  currentSpan,
  currentTrace,
  endSpan,
  feedback,
  flush,
  init,
  instrument,
  llm,
  record,
  retriever,
  setAttrs,
  setContext,
  setFeatureFlag,
  setFeatureFlags,
  setOutput,
  setTools,
  shutdown,
  span,
  startSpan,
  streamText,
  tool,
  trace,
  withSpan,
} from "./tracing.js";
export type { ComponentOptions, ContextFields, SpanAttributes, StartSpanOptions, TraceOptions } from "./tracing.js";
export { Span, Trace, SPAN_KINDS } from "./span.js";
export type { SpanKind, SpanStatus, TokenUsage, ToolCall, TraceContext } from "./span.js";
export { FileExporter, MemoryExporter, OtlpExporter } from "./exporters.js";
export type { SpanExporter } from "./exporters.js";
export type { FidenOptions } from "./config.js";
export { DEFAULT_ENDPOINT } from "./config.js";
export { hashUser, normalizeFlags, toolDefinitions } from "./production.js";
export type { BuildInfo, Flags, ToolDefinition, UserIdMode } from "./production.js";
export { PII_KINDS, RedactionRules, Redactor } from "./redact.js";
export type { PiiKind } from "./redact.js";
export type { Logger, LogLevel } from "./internal.js";
export { disableLive, enableLive, LIVE_ENV, LiveSender } from "./live.js";
export { VERSION } from "./version.js";
