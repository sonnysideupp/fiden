/**
 * The OpenAI Agents SDK for JavaScript (`@openai/agents`): its traces become fiden traces, with the
 * same span mapping as fiden's Python `fiden.integrations.openai_agents`: agents are agent spans,
 * generations and responses model calls, function tools tools, handoffs, guardrails and custom spans
 * components; task and turn spans are plumbing, and their children attach to the nearest recorded
 * parent.
 *
 *     import { addTraceProcessor } from "@openai/agents";      // or setTraceProcessors([...]) to
 *     import { FidenTracingProcessor } from "fiden/openai-agents"; // send nothing to OpenAI
 *
 *     addTraceProcessor(new FidenTracingProcessor());
 *
 * A run started inside `fd.trace` lands in that trace, under the active span; a run started outside
 * one is a trace of its own (with tracing on), its `groupId` the conversation. Model inputs and
 * outputs are what the SDK records: with `traceIncludeSensitiveData: false` it records none.
 */
import type { Span as FidenSpan, SpanKind } from "../span.js";
import { internals } from "../tracing.js";
import { toolDefinitions } from "../production.js";
import { parseArgs } from "./shared.js";

/** The parts of the SDK's `Trace` this processor reads. */
export interface AgentsTrace {
  traceId: string;
  name: string;
  groupId?: string | null;
  metadata?: Record<string, unknown>;
}

/** The parts of the SDK's `Span` this processor reads. */
export interface AgentsSpan {
  spanId: string;
  traceId: string;
  parentId: string | null;
  spanData: { type: string; [key: string]: unknown };
  startedAt?: string | null;
  endedAt?: string | null;
  error?: { message: string; data?: Record<string, unknown> } | null;
}

const KIND: Record<string, SpanKind | undefined> = {
  agent: "agent",
  generation: "llm",
  response: "llm",
  function: "tool",
  handoff: "component",
  guardrail: "component",
  custom: "component",
  mcp_tools: "component",
  transcription: "llm",
  speech: "llm",
  speech_group: "component",
};

function time(iso: string | null | undefined): number | undefined {
  if (!iso) return undefined;
  const t = Date.parse(iso);
  return Number.isFinite(t) ? t : undefined;
}

function nameOf(data: AgentsSpan["spanData"]): string {
  switch (data.type) {
    case "agent":
      return String(data["name"] ?? "agent");
    case "generation":
      return String(data["model"] ?? "llm");
    case "response":
      return "llm";
    case "function":
      return String(data["name"] ?? "tool");
    case "handoff":
      return "handoff";
    case "guardrail":
      return `guardrail:${String(data["name"] ?? "")}`;
    default:
      return String(data["name"] ?? data.type);
  }
}

/** A `TracingProcessor` for the OpenAI Agents SDK that records into fiden. */
export class FidenTracingProcessor {
  private readonly traces = new Map<string, { root: FidenSpan | undefined; parent: FidenSpan | undefined; own: boolean }>();
  private readonly spans = new Map<string, FidenSpan>(); // SDK span id -> open fiden span
  private readonly attach = new Map<string, FidenSpan | undefined>(); // SDK span id -> fiden parent for its children

  constructor(private readonly options: { autoTrace?: boolean } = {}) {}

  start(): void {}

  async onTraceStart(trace: AgentsTrace): Promise<void> {
    try {
      const active = internals.state().als.getStore();
      if (active) {
        this.traces.set(trace.traceId, { root: undefined, parent: active.span, own: false });
        return;
      }
      if (this.options.autoTrace === false) return;
      const root = internals.openSpan("agent", trace.name || "agent workflow", { autoTrace: true, attrs: { source: "openai-agents" } });
      if (!root) return;
      if (trace.groupId) root.trace.context.session = String(trace.groupId);
      for (const [k, v] of Object.entries(trace.metadata ?? {})) root.trace.context.properties[k] = internals.captureValue(v, "inputs", root.trace);
      this.traces.set(trace.traceId, { root, parent: root, own: true });
    } catch {
      // never into the SDK's run
    }
  }

  async onTraceEnd(trace: AgentsTrace): Promise<void> {
    try {
      const t = this.traces.get(trace.traceId);
      this.traces.delete(trace.traceId);
      if (t?.own && t.root) {
        // a run's grouping can be set after its trace started (the runner's overrides)
        if (trace.groupId && !t.root.trace.context.session) t.root.trace.context.session = String(trace.groupId);
        internals.closeSpan(t.root, {});
      }
    } catch {
      // never into the SDK's run
    }
  }

  async onSpanStart(span: AgentsSpan): Promise<void> {
    try {
      let parent: FidenSpan | undefined;
      if (span.parentId && this.attach.has(span.parentId)) parent = this.attach.get(span.parentId);
      else {
        const t = this.traces.get(span.traceId);
        if (!t) return;
        parent = t.parent;
      }
      if (!parent) return;
      const kind = KIND[span.spanData.type];
      if (kind === undefined) {
        this.attach.set(span.spanId, parent); // task / turn: plumbing
        return;
      }
      const s = internals.openSpan(kind, nameOf(span.spanData), {
        parent,
        start: time(span.startedAt),
        attrs: { source: "openai-agents", sdk_type: span.spanData.type },
      });
      if (!s) return;
      if (kind === "agent") {
        s.component = s.name;
        if (Array.isArray(span.spanData["tools"])) s.attrs["tools"] = span.spanData["tools"] as string[];
        if (Array.isArray(span.spanData["handoffs"])) s.attrs["handoffs"] = span.spanData["handoffs"] as string[];
      }
      this.spans.set(span.spanId, s);
      this.attach.set(span.spanId, s);
    } catch {
      // never into the SDK's run
    }
  }

  async onSpanEnd(span: AgentsSpan): Promise<void> {
    try {
      const s = this.spans.get(span.spanId);
      this.spans.delete(span.spanId);
      this.attach.delete(span.spanId);
      if (!s) return;
      const d = span.spanData;
      const error = span.error ? `${span.error.message}${span.error.data ? `: ${JSON.stringify(span.error.data)}` : ""}` : undefined;
      const end = time(span.endedAt);
      const t = s.trace;
      switch (d.type) {
        case "generation": {
          s.inputs = internals.captureValue({ messages: d["input"] }, "inputs", t);
          const tools = d["tools"];
          if (tools !== undefined) internals.setTools(s, toolDefinitions(tools));
          internals.closeSpan(s, { output: d["output"], error, end, attrs: { model: d["model"] as string | undefined, usage: d["usage"] as Record<string, unknown> | undefined } });
          return;
        }
        case "response": {
          const r = (d["_response"] ?? {}) as Record<string, unknown>;
          if (d["_input"] !== undefined) s.inputs = internals.captureValue({ input: d["_input"] }, "inputs", t);
          if (typeof r["model"] === "string") s.name = r["model"];
          if (r["tools"] !== undefined) internals.setTools(s, toolDefinitions(r["tools"]));
          internals.closeSpan(s, {
            output: r["output"],
            error,
            end,
            attrs: { model: r["model"] as string | undefined, usage: usageOf(r["usage"]), response_id: d["response_id"] },
          });
          return;
        }
        case "function":
          s.inputs = internals.captureValue(parseArgs(d["input"] ?? "{}"), "inputs", t);
          internals.closeSpan(s, { output: d["output"], error, end, attrs: d["mcp_data"] ? { mcp_data: d["mcp_data"] } : undefined });
          return;
        case "handoff":
          s.name = `handoff:${String(d["from_agent"])}->${String(d["to_agent"])}`;
          s.inputs = internals.captureValue({ from: d["from_agent"] }, "inputs", t);
          internals.closeSpan(s, { output: { to: d["to_agent"] }, error, end });
          return;
        case "guardrail":
          internals.closeSpan(s, { output: { triggered: d["triggered"] }, error, end });
          return;
        default: {
          const rest: Record<string, unknown> = {};
          for (const [k, v] of Object.entries(d)) if (k !== "type" && k !== "name") rest[k] = v;
          internals.closeSpan(s, { error, end, attrs: rest });
        }
      }
    } catch {
      // never into the SDK's run
    }
  }

  async shutdown(): Promise<void> {}

  async forceFlush(): Promise<void> {}
}

function usageOf(u: unknown): Record<string, unknown> | undefined {
  if (u === null || typeof u !== "object") return undefined;
  const r = u as Record<string, unknown>;
  const inD = (r["input_tokens_details"] ?? {}) as Record<string, unknown>;
  const outD = (r["output_tokens_details"] ?? {}) as Record<string, unknown>;
  return {
    input_tokens: r["input_tokens"],
    output_tokens: r["output_tokens"],
    total_tokens: r["total_tokens"],
    cache_read_input_tokens: inD["cached_tokens"],
    reasoning_tokens: outD["reasoning_tokens"],
  };
}
