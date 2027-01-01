/**
 * The trace data model, the same as fiden's Python `fiden.tracing.span`: a trace is a tree of spans,
 * one per component call (the agent, a sub-agent, a model call, a tool, a retriever), each with its
 * boundary inputs and outputs, timing, error, and for model calls the model, tokens, cost, the tools it
 * was given and the tool calls it asked for.
 */
import { newSpanId, now } from "./internal.js";
import type { ToolDefinition } from "./production.js";
import type { Redactor } from "./redact.js";
import { encode, type Json, mapStrings } from "./values.js";

export const SPAN_KINDS = ["agent", "llm", "tool", "retriever", "component"] as const;
export type SpanKind = (typeof SPAN_KINDS)[number];

/** A model call's token counts, in fiden's names (Python `Span.usage`). */
export interface TokenUsage {
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  cache_read_input_tokens?: number;
  cache_write_input_tokens?: number;
  reasoning_tokens?: number;
}

/** How a step ended, where its source says (Python `Span.status`). */
export type SpanStatus = "ok" | "error" | "cancelled" | "interrupted" | "pending";

/** A tool call a model asked for. */
export interface ToolCall {
  id?: string;
  name: string;
  arguments?: Json;
}

export interface SpanEvent {
  name: string;
  time: number; // ms since the epoch
  attributes: Record<string, Json>;
}

/** What a trace says about who, which conversation and which build (Python `Production`). */
export interface TraceContext {
  user?: string; // as stored: hashed unless userIds says otherwise
  userId?: "hashed" | "raw";
  session?: string;
  environment?: string;
  service?: string;
  version?: string;
  commit?: string;
  branch?: string;
  dirty?: boolean;
  deploy?: string;
  flags: Record<string, string>;
  tags: string[];
  properties: Record<string, Json>;
}

export class Span {
  readonly spanId: string = newSpanId();
  readonly start: number;
  end: number | undefined;
  inputs: Json = null;
  output: Json = null;
  error: string | undefined;
  errorType: string | undefined;
  stack: string | undefined;
  status: SpanStatus | undefined;
  /** Free-form attributes (Python `Span.attrs`); typed ones have their own fields below. */
  readonly attrs: Record<string, Json> = {};
  model: string | undefined;
  provider: string | undefined;
  usage: TokenUsage | undefined;
  costUsd: number | undefined;
  costSource: "reported" | "estimated" | undefined;
  finishReason: string | undefined;
  /** The tools a model call was given: `undefined` unknown, `[]` none, else the list. */
  tools: ToolDefinition[] | undefined;
  toolsSource: string | undefined;
  toolCalls: ToolCall[] | undefined;
  toolCallId: string | undefined;
  /** The logical agent or role the span belongs to in a multi-agent system. */
  component: string | undefined;
  /** The retry index: 0 for a first try. */
  attempt = 0;
  readonly events: SpanEvent[] = [];

  constructor(
    readonly trace: Trace,
    public parentId: string | null,
    public name: string,
    public kind: SpanKind,
    start?: number,
  ) {
    this.start = start ?? now();
  }

  get traceId(): string {
    return this.trace.traceId;
  }

  get ended(): boolean {
    return this.end !== undefined;
  }

  /** The span as fiden's Python `Span.to_dict` stores it (values encoded, times in seconds). */
  toDict(redactor?: Redactor): Record<string, unknown> {
    const r = (v: Json): unknown => encode(redactor ? mapStrings(v, (s) => redactor.redact(s)) : v);
    const attrs: Record<string, unknown> = { replayable: false, observed: true };
    for (const [k, v] of Object.entries(this.attrs)) attrs[k] = r(v);
    if (this.provider) attrs["provider"] = this.provider;
    if (this.costUsd !== undefined) attrs["cost_usd"] = this.costUsd;
    if (this.costSource) attrs["cost_source"] = this.costSource;
    if (this.tools !== undefined) attrs["tools"] = r(this.tools as unknown as Json);
    if (this.toolsSource) attrs["tools_source"] = this.toolsSource;
    if (this.toolCalls?.length) attrs["tool_calls"] = r(this.toolCalls as unknown as Json);
    if (this.toolCallId) attrs["tool_call_id"] = this.toolCallId;
    const d: Record<string, unknown> = {
      span_id: this.spanId,
      parent_id: this.parentId,
      name: this.name,
      kind: this.kind,
      inputs: r(this.inputs),
      output: r(this.output),
      error: this.error !== undefined && redactor ? redactor.redact(this.error) : (this.error ?? null),
      start: this.start / 1000,
      end: (this.end ?? this.start) / 1000,
      attrs,
      replay: null,
    };
    if (this.status) d["status"] = this.status;
    if (this.errorType) d["error_type"] = this.errorType;
    if (this.finishReason) d["finish_reason"] = this.finishReason;
    if (this.model) d["model"] = this.model;
    if (this.usage) d["usage"] = encode(this.usage as Json);
    if (this.component) d["component"] = this.component;
    if (this.attempt) d["attempt"] = this.attempt;
    return d;
  }
}

export class Trace {
  readonly spans: Span[] = [];
  readonly context: TraceContext = { flags: {}, tags: [], properties: {} };
  /** Numeric feedback by name (`fiden.feedback.<name>`): thumbs up is 1, down is 0. */
  readonly feedback: Record<string, number> = {};
  readonly feedbackDetail: Record<string, { label?: string; explanation?: string; annotator?: string }> = {};
  caseId: string | undefined;
  readonly meta: Record<string, Json> = {};
  root!: Span;
  outputSet = false;
  /** Spans not ended yet, the root included. */
  open = 0;

  constructor(
    readonly traceId: string,
    /** Whether this trace's spans are recorded and exported (sampling, `disabled`). */
    readonly recording: boolean,
    /** Whether this trace is sent to the configured exporters (fiden's own eval runs are not). */
    readonly exported: boolean,
    readonly redactor: Redactor | undefined,
  ) {}

  get name(): string {
    return this.root.name;
  }

  /**
   * The trace as fiden's Python `Trace.to_dict` stores it (the JSONL `fiden collect` and
   * `fd.configure` write). A root that is an agent or a component is the run itself, not a span of it,
   * as `fiden.tracing.tree.detach_root` reads OTLP; a bare model or tool call as the root stays a span.
   */
  /** A span as `toDict` lists it; undefined for a root that is the run itself (detached). */
  spanDict(span: Span, live = false): Record<string, unknown> | undefined {
    const root = this.root;
    const detach = root.kind === "agent" || root.kind === "component";
    if (detach && span === root) return undefined;
    const d = span.toDict(this.redactor);
    if (live && !span.ended) d["end"] = 0; // running, as Python's open span (end 0.0)
    if (detach && span.parentId === root.spanId) d["parent_id"] = null;
    return d;
  }

  toDict(): Record<string, unknown> {
    const root = this.root;
    const r = (v: Json): unknown => encode(this.redactor ? mapStrings(v, (s) => this.redactor!.redact(s)) : v);
    const spans = this.spans
      .map((s) => this.spanDict(s))
      .filter((d): d is Record<string, unknown> => d !== undefined)
      .sort((a, b) => (a["start"] as number) - (b["start"] as number));
    const meta: Record<string, unknown> = { source: "fiden-ts" };
    for (const [k, v] of Object.entries(this.meta)) meta[k] = v;
    const production = productionDict(this.context);
    if (Object.keys(production).length) meta["production"] = production;
    if (this.context.session) {
      meta["session"] = this.context.session;
      meta["group"] = `session:${this.context.session}`;
    }
    if (this.context.service) meta["service"] = this.context.service;
    if (this.context.tags.length) meta["tags"] = [...this.context.tags];
    if (Object.keys(this.context.properties).length) meta["properties"] = r(this.context.properties);
    const costs = this.spans.map((s) => s.costUsd).filter((c): c is number => c !== undefined);
    if (costs.length) meta["cost_usd"] = costs.reduce((a, b) => a + b, 0);
    const outcome: Record<string, unknown> = {};
    if (Object.keys(this.feedback).length) outcome["feedback"] = { ...this.feedback };
    const labels = Object.fromEntries(
      Object.entries(this.feedbackDetail).filter(([, d]) => d.label).map(([k, d]) => [k, d.label]),
    );
    if (Object.keys(labels).length) outcome["feedback_labels"] = labels;
    if (root.error) Object.assign(outcome, { passed: false, score: 0, detail: `crashed: ${root.error}`.slice(0, 500) });
    const end = Math.max(root.end ?? root.start, ...this.spans.map((s) => s.end ?? s.start));
    return {
      trace_id: this.traceId,
      name: root.name,
      inputs: r(root.inputs),
      output: r(root.output),
      error: root.error !== undefined && this.redactor ? this.redactor.redact(root.error) : (root.error ?? null),
      start: root.start / 1000,
      end: end / 1000,
      spans,
      case_id: this.caseId ?? null,
      outcome,
      meta,
    };
  }
}

/** The context as fiden's Python `Production.to_dict` stores it: unknown fields left out. */
export function productionDict(c: TraceContext): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  const put = (k: string, v: unknown): void => {
    if (v !== undefined && v !== "") out[k] = v;
  };
  put("user", c.user);
  put("user_id", c.user !== undefined ? c.userId : undefined);
  put("session", c.session);
  put("environment", c.environment);
  put("service", c.service);
  put("version", c.version);
  put("commit", c.commit);
  put("branch", c.branch);
  put("dirty", c.dirty);
  put("deploy", c.deploy);
  if (Object.keys(c.flags).length) out["flags"] = { ...c.flags };
  return out;
}

export function isSpanKind(value: unknown): value is SpanKind {
  return typeof value === "string" && (SPAN_KINDS as readonly string[]).includes(value);
}

