/**
 * Recording traces: `init`, `trace`, the component wrappers (`agent`, `llm`, `tool`, `retriever`,
 * `component`), manual spans, and the production context (user, session, flags, tools, feedback).
 *
 * The active trace and span follow the async call chain (AsyncLocalStorage), so a span opened inside
 * an awaited call, a timer or a promise chain nests under the span that was active when it started.
 * Nothing here throws into the application: a wrapped function is always called exactly once with its
 * own arguments, its result or exception passes through unchanged, and a problem inside the SDK is
 * logged and skipped.
 */
import * as live from "./live.js";
import { AsyncLocalStorage } from "node:async_hooks";
import { type Config, type FidenOptions, resolveConfig } from "./config.js";
import { FileExporter, OtlpExporter, type SpanExporter } from "./exporters.js";
import { describeError, environ, guard, isPlainObject, log, newTraceId, now, setLogging } from "./internal.js";
import { resourceAttributes } from "./otlp.js";
import {
  type BuildInfo,
  discoverBuild,
  type Flags,
  normalizeFlags,
  storeUser,
  type ToolDefinition,
  toolDefinitions,
} from "./production.js";
import { RedactionRules, Redactor } from "./redact.js";
import { isSpanKind, Span, type SpanKind, type SpanStatus, type TokenUsage, type ToolCall, Trace } from "./span.js";
import { capture, type Json } from "./values.js";
import { VERSION } from "./version.js";

// -- process-wide state -----------------------------------------------------------------------------

interface Active {
  trace: Trace;
  span: Span;
}

interface State {
  config: Config | undefined;
  chosen: boolean; // init() was called: recording in memory only is then what was asked for
  exporters: SpanExporter[];
  build: BuildInfo;
  rules: RedactionRules;
  als: AsyncLocalStorage<Active>;
  recent: Map<string, Trace>; // finished traces, newest last: feedback given just after a run ends
  exitHooked: boolean;
  exitFlushes: number;
}

// One state per process, even when both the ESM and the CommonJS build of this package are loaded.
const STATE_KEY = Symbol.for("fiden.sdk.state.v1");
const RECENT = 1000;

function state(): State {
  const g = globalThis as unknown as Record<symbol, State | undefined>;
  let s = g[STATE_KEY];
  if (!s) {
    s = {
      config: undefined,
      chosen: false,
      exporters: [],
      build: {},
      rules: new RedactionRules(["secret"]),
      als: new AsyncLocalStorage<Active>(),
      recent: new Map(),
      exitHooked: false,
      exitFlushes: 0,
    };
    g[STATE_KEY] = s;
  }
  return s;
}

function config(): Config {
  const s = state();
  if (!s.config) {
    // not initialized: configured from the environment when it names a destination, else in memory only
    const env = environ();
    const named = ["FIDEN_ENDPOINT", "FIDEN_TRACES_FILE", "FIDEN_API_KEY"].some((k) => (env[k] ?? "").trim());
    if (named) guard("init from the environment", () => init(), undefined);
    else s.config = { ...resolveConfig({ endpoint: false }), exporters: [] };
  }
  return s.config as Config;
}

function initialized(): boolean {
  const s = state();
  return s.chosen || s.exporters.length > 0;
}

/**
 * Turn tracing on: where traces go, who they are for, what is redacted. Every option can also be
 * given in the environment (see `FidenOptions`). Without `init` (and without FIDEN_ENDPOINT or
 * FIDEN_TRACES_FILE set), traces are recorded in memory only. Calling it again replaces the setup.
 */
export function init(options: FidenOptions = {}): void {
  const s = state();
  const previous = s.exporters;
  const cfg = resolveConfig(options);
  setLogging({ level: cfg.logLevel, logger: cfg.logger });
  let build: BuildInfo = {};
  if (cfg.release === "auto") {
    build = guard("reading the build", () => discoverBuild(environ(), processCwd()), {});
  } else if (cfg.release) {
    build = { ...cfg.release };
  }
  const env = environ();
  build = {
    ...build,
    ...(cfg.environment ? { environment: cfg.environment } : {}),
    ...(cfg.service ? { service: cfg.service } : {}),
    ...(cfg.version ? { version: cfg.version } : {}),
  };
  if (!build.service && env["OTEL_SERVICE_NAME"]) build.service = env["OTEL_SERVICE_NAME"];
  const exporters: SpanExporter[] = [];
  if (!cfg.disabled) {
    if (cfg.endpoint) {
      exporters.push(
        new OtlpExporter({
          url: cfg.endpoint,
          headers: cfg.headers,
          resource: resourceAttributes({ ...build, sdkVersion: VERSION }),
          sdkVersion: VERSION,
          flushIntervalMs: cfg.flushIntervalMs,
          maxBatchSize: cfg.maxBatchSize,
          maxQueueSize: cfg.maxQueueSize,
          timeoutMs: cfg.timeoutMs,
          maxRetries: cfg.maxRetries,
          ...(cfg.fetch ? { fetch: cfg.fetch } : {}),
        }),
      );
    }
    if (cfg.tracesFile) exporters.push(new FileExporter(cfg.tracesFile));
    exporters.push(...cfg.exporters);
  }
  s.config = cfg;
  s.chosen = true;
  s.build = build;
  s.rules = new RedactionRules(cfg.pii, cfg.patterns);
  s.exporters = exporters;
  for (const e of previous) void e.shutdown?.().catch(() => undefined);
  if (cfg.flushOnExit) hookExit();
  log("debug", `tracing to ${[cfg.endpoint, cfg.tracesFile].filter(Boolean).join(" and ") || "your exporters"}`);
}

/** Python parity: `fd.configure(...)` is `init(...)`. */
export const configure = init;

function processCwd(): string | undefined {
  const p = (globalThis as { process?: { cwd?: () => string } }).process;
  try {
    return p?.cwd?.();
  } catch {
    return undefined;
  }
}

function hookExit(): void {
  const s = state();
  const p = (globalThis as { process?: NodeJS.Process }).process;
  if (s.exitHooked || !p?.once) return;
  s.exitHooked = true;
  const onBeforeExit = (): void => {
    // the event loop is empty: send what is queued, each batch tried once; at most a few rounds, so a
    // dead endpoint cannot keep a finished process alive
    const pending = state().exporters.some((e) => (e as { pending?: number }).pending);
    if (!pending || state().exitFlushes >= 3) return;
    state().exitFlushes++;
    void flushFinal();
  };
  p.on("beforeExit", onBeforeExit);
}

async function flushFinal(): Promise<void> {
  await Promise.all(
    state().exporters.map((e) =>
      ((e as { flushFinal?: () => Promise<void> }).flushFinal?.() ?? e.flush?.() ?? Promise.resolve()).catch(() => undefined),
    ),
  );
}

/**
 * Send everything recorded so far. Call it before a serverless function returns (or pass it to
 * `waitUntil`). Resolves when sent or after `timeoutMs` (default 10 s); never rejects.
 */
export async function flush(options: { timeoutMs?: number } = {}): Promise<void> {
  const all = Promise.all([
    ...state().exporters.map((e) => (e.flush?.() ?? Promise.resolve()).catch(() => undefined)),
    live.liveSender()?.flush(options.timeoutMs ?? 10_000),
  ]);
  await Promise.race([all, delay(options.timeoutMs ?? 10_000)]);
}

/** Flush and stop every exporter. Tracing records in memory only afterwards, until `init` again. */
export async function shutdown(): Promise<void> {
  const s = state();
  const exporters = s.exporters;
  s.exporters = [];
  await Promise.all(exporters.map((e) => (e.shutdown?.() ?? Promise.resolve()).catch(() => undefined)));
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => {
    const t = setTimeout(resolve, ms);
    (t as { unref?: () => void }).unref?.();
  });
}

// -- traces and spans -------------------------------------------------------------------------------

function sampled(traceId: string, rate: number): boolean {
  if (rate >= 1) return true;
  if (rate <= 0) return false;
  return parseInt(traceId.slice(0, 8), 16) / 0x1_0000_0000 < rate; // the same decision for the same id
}

interface NewTrace {
  traceId?: string | undefined;
  export?: boolean | undefined;
}

function newTrace(options: NewTrace = {}): Trace {
  const cfg = config();
  const s = state();
  const id = options.traceId && /^[0-9a-f]{32}$/i.test(options.traceId) ? options.traceId.toLowerCase() : newTraceId();
  // a trace kept out of the exporters (fiden's own runs) is always recorded: it is returned, not sampled
  const recording = options.export === false || (!cfg.disabled && sampled(id, cfg.sampleRate));
  const redactor = s.rules.empty ? undefined : new Redactor(s.rules);
  const t = new Trace(id, recording, options.export ?? true, redactor);
  const b = s.build;
  Object.assign(t.context, {
    ...(b.environment ? { environment: b.environment } : {}),
    ...(b.service ? { service: b.service } : {}),
    ...(b.version ? { version: b.version } : {}),
    ...(b.commit ? { commit: b.commit } : {}),
    ...(b.branch ? { branch: b.branch } : {}),
    ...(b.dirty !== undefined ? { dirty: b.dirty } : {}),
    ...(b.deploy ? { deploy: b.deploy } : {}),
  });
  return t;
}

function captureValue(value: unknown, which: "inputs" | "outputs", t: Trace): Json {
  if (!t.recording) return null;
  const cfg = config();
  if (which === "inputs" ? !cfg.recordInputs : !cfg.recordOutputs) return null;
  return capture(value, { maxString: cfg.maxStringLength });
}

interface OpenOptions {
  inputs?: unknown;
  parent?: Span | null | undefined; // undefined: the active span
  trace?: Trace | undefined;
  start?: number | undefined;
  attrs?: SpanAttributes | undefined;
  /** Outside any trace, start one with this span as its root (integrations, when tracing is on). */
  autoTrace?: boolean | undefined;
  captured?: boolean | undefined; // inputs are already plain JSON
}

function openSpan(kind: SpanKind, name: string, options: OpenOptions = {}): Span | undefined {
  const active = state().als.getStore();
  let t = options.trace;
  let parent: Span | null;
  if (options.parent !== undefined) {
    parent = options.parent;
    t ??= parent?.trace;
  } else {
    parent = t === undefined || active?.trace === t ? (active?.span ?? null) : t.root;
  }
  t ??= active?.trace;
  if (t === undefined) {
    if (!options.autoTrace || !initialized()) return undefined;
    t = newTrace();
    parent = null;
  }
  const span = new Span(t, parent?.spanId ?? null, name, kind, options.start);
  if (t.spans.length === 0) t.root = span;
  span.inputs = options.captured ? (options.inputs as Json) : captureValue(options.inputs, "inputs", t);
  if (options.attrs) applyAttrs(span, options.attrs);
  t.spans.push(span);
  t.open++;
  if (span === t.root) live.traceStarted(t);
  live.spanEvent(t, span);
  return span;
}

function errorText(error: unknown): [string, string | undefined, string | undefined] {
  if (error instanceof Error) {
    const type = error.constructor?.name && error.constructor.name !== "Error" ? error.constructor.name : error.name;
    return [`${type}: ${error.message}`, type, error.stack];
  }
  if (typeof error === "string") return [error, undefined, undefined];
  return [`${typeof error}: ${describeError(error)}`, undefined, undefined];
}

interface CloseOptions {
  output?: unknown;
  error?: unknown;
  attrs?: SpanAttributes | undefined;
  end?: number | undefined;
  captured?: boolean | undefined;
}

function closeSpan(span: Span, options: CloseOptions = {}): void {
  if (span.ended) return;
  const t = span.trace;
  if ("output" in options && options.output !== undefined) {
    span.output = options.captured ? (options.output as Json) : captureValue(options.output, "outputs", t);
  }
  if ("error" in options && options.error !== undefined && options.error !== null) {
    const [text, type, stack] = errorText(options.error);
    span.error = text;
    span.errorType ??= type;
    span.stack = stack;
    span.status ??= "error";
  }
  if (options.attrs) applyAttrs(span, options.attrs);
  span.end = Math.max(options.end ?? now(), span.start);
  t.open--;
  live.spanEvent(t, span);
  if (t.recording && t.exported) {
    for (const e of state().exporters) guard("exporting a span", () => e.onSpanEnd?.(span, t), undefined);
  }
  if (span === t.root) finishTrace(t);
}

function finishTrace(t: Trace): void {
  const s = state();
  s.recent.set(t.traceId, t);
  if (s.recent.size > RECENT) s.recent.delete(s.recent.keys().next().value as string);
  live.traceEnded(t);
  if (!t.recording || !t.exported) return;
  if (!initialized()) {
    log("warn", "a trace ended but fiden is not initialized: call init() (or set FIDEN_ENDPOINT) to send traces", "not-initialized");
    return;
  }
  for (const e of s.exporters) guard("exporting a trace", () => e.onTraceEnd?.(t), undefined);
}

/** Runs `fn` with `span` active, and closes the span when `fn` returns, throws, settles or finishes iterating. */
function runIn<T>(span: Span, fn: () => T, output?: (value: T) => unknown): T {
  const s = state();
  let result: T;
  try {
    result = s.als.run({ trace: span.trace, span }, fn);
  } catch (error) {
    guard("closing a span", () => closeSpan(span, { error }), undefined);
    throw error;
  }
  return guard("tracing a result", () => settle(span, result, output), result);
}

function settle<T>(span: Span, result: T, output?: (value: T) => unknown): T {
  const out = (v: T): unknown => (output ? output(v) : v);
  if (isThenable(result)) {
    // observe without replacing: the caller keeps the very promise the function returned (an SDK's
    // APIPromise keeps its methods)
    result.then(
      (v) => guard("closing a span", () => closeSpan(span, { output: out(v as T) }), undefined),
      (error: unknown) => guard("closing a span", () => closeSpan(span, { error }), undefined),
    );
    return result;
  }
  const tag = Object.prototype.toString.call(result);
  if (tag === "[object AsyncGenerator]") return traceAsyncIterator(span, result as AsyncGenerator) as T;
  if (tag === "[object Generator]") return traceIterator(span, result as Generator) as T;
  closeSpan(span, { output: out(result) });
  return result;
}

function isThenable(value: unknown): value is PromiseLike<unknown> {
  return (
    value !== null &&
    (typeof value === "object" || typeof value === "function") &&
    typeof (value as { then?: unknown }).then === "function"
  );
}

const MAX_YIELDS = 1000;

function yielded(items: unknown[]): unknown {
  return items.every((x) => typeof x === "string") ? (items).join("") : items;
}

/** A generator's items, each step run with the span active; the span ends when iteration does. */
function traceIterator<T, R, N>(span: Span, gen: Generator<T, R, N>): Generator<T, R, N> {
  const s = state();
  const items: unknown[] = [];
  const step = (fn: () => IteratorResult<T, R>): IteratorResult<T, R> => {
    let r: IteratorResult<T, R>;
    try {
      r = s.als.run({ trace: span.trace, span }, fn);
    } catch (error) {
      guard("closing a span", () => closeSpan(span, { error }), undefined);
      throw error;
    }
    if (r.done) guard("closing a span", () => closeSpan(span, { output: yielded(items) }), undefined);
    else if (items.length < MAX_YIELDS) items.push(r.value);
    return r;
  };
  const wrapped = {
    next: (...args: [] | [N]) => step(() => gen.next(...args)),
    return: (value: R) => step(() => gen.return(value)),
    throw: (error: unknown) => step(() => gen.throw(error)),
    [Symbol.iterator]() {
      return wrapped;
    },
  };
  Object.setPrototypeOf(wrapped, Object.getPrototypeOf(gen) as object);
  return wrapped as unknown as Generator<T, R, N>;
}

function traceAsyncIterator<T, R, N>(span: Span, gen: AsyncGenerator<T, R, N>): AsyncGenerator<T, R, N> {
  const s = state();
  const items: unknown[] = [];
  const step = async (fn: () => Promise<IteratorResult<T, R>>): Promise<IteratorResult<T, R>> => {
    let r: IteratorResult<T, R>;
    try {
      r = await s.als.run({ trace: span.trace, span }, fn);
    } catch (error) {
      guard("closing a span", () => closeSpan(span, { error }), undefined);
      throw error;
    }
    if (r.done) guard("closing a span", () => closeSpan(span, { output: yielded(items) }), undefined);
    else if (items.length < MAX_YIELDS) items.push(r.value);
    return r;
  };
  const wrapped = {
    next: (...args: [] | [N]) => step(() => gen.next(...args)),
    return: (value: R | PromiseLike<R>) => step(() => gen.return(value)),
    throw: (error: unknown) => step(() => gen.throw(error)),
    [Symbol.asyncIterator]() {
      return wrapped;
    },
  };
  Object.setPrototypeOf(wrapped, Object.getPrototypeOf(gen) as object);
  return wrapped as unknown as AsyncGenerator<T, R, N>;
}

// -- span attributes --------------------------------------------------------------------------------

/**
 * Attributes for a span. The typed ones fill the span's own fields (as Python's `fd.set_attrs` routes
 * `model`, `usage`, ... out of the free-form attributes); anything else is kept as given.
 */
export interface SpanAttributes {
  model?: string | undefined;
  provider?: string | undefined;
  /** Token counts, in fiden's names or the provider's (`prompt_tokens`, `inputTokens`, ...). */
  usage?: TokenUsage | Record<string, unknown> | undefined;
  status?: SpanStatus | undefined;
  finishReason?: string | undefined;
  costUsd?: number | undefined;
  costSource?: "reported" | "estimated" | undefined;
  component?: string | undefined;
  attempt?: number | undefined;
  toolCallId?: string | undefined;
  /** The tool calls a model asked for (`{id, name, arguments}`, or a provider's shape). */
  toolCalls?: ReadonlyArray<Record<string, unknown> | ToolCall> | undefined;
  errorType?: string | undefined;
  [key: string]: unknown;
}

const TYPED = new Set(["model", "provider", "usage", "status", "finishReason", "finish_reason", "costUsd", "cost_usd",
  "costSource", "cost_source", "component", "attempt", "toolCallId", "tool_call_id", "toolCalls", "tool_calls", "errorType"]);

function nonNegative(v: unknown): number | undefined {
  return typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : undefined;
}

export function normalizeUsage(u: unknown): TokenUsage | undefined {
  if (u === null || typeof u !== "object") return undefined;
  const r = u as Record<string, unknown>;
  const pick = (...keys: string[]): number | undefined => {
    for (const k of keys) {
      const v = nonNegative(r[k]);
      if (v !== undefined) return Math.round(v);
    }
    return undefined;
  };
  const out: TokenUsage = {};
  const set = (k: keyof TokenUsage, v: number | undefined): void => {
    if (v !== undefined) out[k] = v;
  };
  set("input_tokens", pick("input_tokens", "inputTokens", "prompt_tokens", "promptTokens"));
  set("output_tokens", pick("output_tokens", "outputTokens", "completion_tokens", "completionTokens"));
  set("total_tokens", pick("total_tokens", "totalTokens"));
  set("cache_read_input_tokens", pick("cache_read_input_tokens", "cacheReadInputTokens", "cached_tokens", "cache_read_tokens"));
  set("cache_write_input_tokens", pick("cache_write_input_tokens", "cache_creation_input_tokens", "cacheWriteInputTokens", "cache_write_tokens"));
  set("reasoning_tokens", pick("reasoning_tokens", "reasoningTokens"));
  return Object.keys(out).length ? out : undefined;
}

function applyAttrs(span: Span, attrs: SpanAttributes): void {
  const get = (...keys: string[]): unknown => keys.map((k) => attrs[k]).find((v) => v !== undefined && v !== null);
  const text = (v: unknown): string | undefined => (typeof v === "string" && v.trim() ? v.trim() : typeof v === "number" ? String(v) : undefined);
  const model = text(get("model"));
  if (model) span.model = model;
  const provider = text(get("provider"));
  if (provider) span.provider = provider;
  const usage = normalizeUsage(get("usage"));
  if (usage) span.usage = { ...(span.usage ?? {}), ...usage };
  const status = text(get("status"));
  if (status) span.status = ({ success: "ok", completed: "ok", canceled: "cancelled" } as Record<string, SpanStatus>)[status] ?? (status as SpanStatus);
  const reason = text(get("finishReason", "finish_reason"));
  if (reason) span.finishReason = reason;
  const cost = nonNegative(get("costUsd", "cost_usd"));
  if (cost !== undefined) span.costUsd = cost;
  const costSource = get("costSource", "cost_source");
  if (costSource === "reported" || costSource === "estimated") span.costSource = costSource;
  else if (cost !== undefined) span.costSource ??= "reported";
  const component = text(get("component"));
  if (component) span.component = component;
  const attempt = get("attempt");
  if (typeof attempt === "number" && Number.isInteger(attempt) && attempt >= 0) span.attempt = attempt;
  const callId = text(get("toolCallId", "tool_call_id"));
  if (callId) span.toolCallId = callId;
  const calls = get("toolCalls", "tool_calls");
  if (Array.isArray(calls)) span.toolCalls = toolCallList(calls);
  const errorType = text(get("errorType"));
  if (errorType) span.errorType = errorType;
  for (const [k, v] of Object.entries(attrs)) {
    if (TYPED.has(k) || v === undefined) continue;
    span.attrs[k] = capture(v, { maxString: config().maxStringLength });
  }
}

function toolCallList(calls: readonly unknown[]): ToolCall[] {
  const out: ToolCall[] = [];
  for (const c of calls) {
    if (c === null || typeof c !== "object") continue;
    const r = c as Record<string, unknown>;
    const fn = (r["function"] ?? r) as Record<string, unknown>;
    const name = fn["name"] ?? r["toolName"] ?? r["name"];
    if (typeof name !== "string" || !name) continue;
    const id = r["id"] ?? r["toolCallId"] ?? r["call_id"];
    const args = fn["arguments"] ?? r["input"] ?? r["args"] ?? r["arguments"];
    const call: ToolCall = { name };
    if (typeof id === "string") call.id = id;
    if (args !== undefined) call.arguments = capture(typeof args === "string" ? parseMaybe(args) : args);
    out.push(call);
  }
  return out;
}

function parseMaybe(text: string): unknown {
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

// -- the public API: traces --------------------------------------------------------------------------

export interface ContextFields {
  /** The end user: stored hashed unless `init({ userIds })` says otherwise. */
  user?: string | number | null;
  /** The conversation (OTel `session.id`): one conversation is one statistical unit in fiden's gates. */
  session?: string | null;
  /** Feature flags: names (each `"true"`) or names with values. Added to those set before. */
  flags?: Flags;
  environment?: string;
  /** Tags (`tag.tags`). Added to those set before. */
  tags?: readonly string[];
  /** Anything else about the run, kept with it (`fiden.properties`). */
  properties?: Record<string, unknown>;
  version?: string;
  commit?: string;
  branch?: string;
  dirty?: boolean;
  deploy?: string;
}

export interface TraceOptions extends ContextFields {
  /** The run's inputs (the trace's and its root span's). */
  inputs?: unknown;
  /** The test case this run is for, when fiden runs it. */
  caseId?: string;
  /** Anything else for `trace.meta`. */
  meta?: Record<string, unknown>;
  /** Continue a trace started elsewhere (another process): its 32-hex-character id ... */
  traceId?: string;
  /** ... and the span there that this run is part of. */
  parentSpanId?: string;
  /** Send this trace to the configured exporters (default true; fiden's own eval runs are not). */
  export?: boolean;
  /** The root span's kind (default `component`: the run itself, not a step of it). */
  kind?: SpanKind;
}

type Fn<A extends unknown[], R> = (...args: A) => R;

/**
 * One run, recorded: every span opened while `fn` runs (however deep, across awaits) lands in this
 * trace. Returns what `fn` returns (the same promise, for an async `fn`); that value is the run's
 * output unless `setOutput` gives another.
 *
 *     const answer = await fd.trace("support", { inputs: { question }, user, session }, async () => {
 *       return agent.answer(question);
 *     });
 */
export function trace<R>(name: string, fn: (trace: Trace) => R): R;
export function trace<R>(name: string, options: TraceOptions, fn: (trace: Trace) => R): R;
export function trace<R>(name: string, a: TraceOptions | ((trace: Trace) => R), b?: (trace: Trace) => R): R {
  const options: TraceOptions = typeof a === "function" ? {} : a;
  const fn = (typeof a === "function" ? a : b) as (trace: Trace) => R;
  let t: Trace;
  let root: Span;
  try {
    t = newTrace({ traceId: options.traceId, export: options.export });
    root = new Span(t, options.parentSpanId && /^[0-9a-f]{16}$/i.test(options.parentSpanId) ? options.parentSpanId : null, name, isSpanKind(options.kind) ? options.kind : "component");
    t.root = root;
    root.inputs = captureValue(options.inputs, "inputs", t);
    t.spans.push(root);
    t.open++;
    if (options.caseId) t.caseId = options.caseId;
    for (const [k, v] of Object.entries(options.meta ?? {})) t.meta[k] = capture(v);
    applyContext(t, options);
    live.traceStarted(t);
    live.spanEvent(t, root);
  } catch (error) {
    log("debug", `starting a trace failed: ${describeError(error)}`);
    return fn(undefined as unknown as Trace);
  }
  return runIn(root, () => fn(t), (v) => (t.outputSet ? undefined : v));
}

function applyContext(t: Trace, c: ContextFields): void {
  const cfg = config();
  const ctx = t.context;
  if (c.user !== undefined && c.user !== null) {
    const [user, how] = storeUser(c.user, cfg.userIds, cfg.userIdSalt);
    if (user !== undefined && how !== undefined) {
      ctx.user = user;
      ctx.userId = how;
    } else {
      delete ctx.user;
      delete ctx.userId;
    }
  }
  if (c.session !== undefined && c.session !== null && String(c.session).trim()) ctx.session = String(c.session).trim();
  if (c.flags !== undefined) Object.assign(ctx.flags, normalizeFlags(c.flags));
  for (const k of ["environment", "version", "commit", "branch", "deploy"] as const) {
    const v = c[k];
    if (typeof v === "string" && v.trim()) ctx[k] = v.trim();
  }
  if (typeof c.dirty === "boolean") ctx.dirty = c.dirty;
  for (const tag of c.tags ?? []) if (typeof tag === "string" && tag && !ctx.tags.includes(tag)) ctx.tags.push(tag);
  for (const [k, v] of Object.entries(c.properties ?? {})) ctx.properties[k] = capture(v);
}

function activeTrace(): Trace | undefined {
  return state().als.getStore()?.trace;
}

/** The trace active here, or undefined outside any. */
export function currentTrace(): Trace | undefined {
  return activeTrace();
}

/** The innermost span active here, or undefined outside any trace. */
export function currentSpan(): Span | undefined {
  return state().als.getStore()?.span;
}

/** Record who, which conversation, which flags, ... on the current trace. Outside a trace it does nothing. */
export function setContext(fields: ContextFields): void {
  const t = activeTrace();
  if (t) guard("setContext", () => applyContext(t, fields), undefined);
}

/** One feature flag's value for the current trace (OpenFeature's evaluation, Raindrop's `setFeatureFlag`). */
export function setFeatureFlag(name: string, value: unknown = true): void {
  setContext({ flags: { [name]: value } });
}

/** Several feature flags for the current trace. */
export function setFeatureFlags(flags: Flags): void {
  setContext({ flags });
}

/** The run's output, when it is not what the traced function returns. */
export function setOutput(value: unknown): void {
  const t = activeTrace();
  if (!t) return;
  guard(
    "setOutput",
    () => {
      t.root.output = captureValue(value, "outputs", t);
      t.outputSet = true;
    },
    undefined,
  );
}

/**
 * Feedback on a run: a thumbs up or down (true/false), or a score from 0 to 1, by name
 * (`fiden.feedback.<name>`; `fiden collect --feedback NAME` turns it into verdicts). Without `traceId`
 * it is for the current trace. Give it before the run ends, or within about a second after: the root
 * span is sent then.
 */
export function feedback(
  name: string,
  score: number | boolean,
  options: { traceId?: string; label?: string; explanation?: string; annotator?: string } = {},
): void {
  guard(
    "feedback",
    () => {
      const t = options.traceId ? (state().recent.get(options.traceId) ?? findOpen(options.traceId)) : activeTrace();
      if (!t) {
        log("warn", `feedback ${JSON.stringify(name)}: no trace ${options.traceId ?? "is active"} here`, `feedback-${name}`);
        return;
      }
      const key = name.trim().replace(/[^A-Za-z0-9_-]+/g, "_");
      if (!key) return;
      const value = typeof score === "boolean" ? (score ? 1 : 0) : score;
      if (!Number.isFinite(value)) return;
      t.feedback[key] = value;
      const d: { label?: string; explanation?: string; annotator?: string } = {};
      if (options.label) d.label = options.label;
      if (options.explanation) d.explanation = options.explanation;
      if (options.annotator) d.annotator = options.annotator;
      t.feedbackDetail[key] = d;
    },
    undefined,
  );
}

function findOpen(traceId: string): Trace | undefined {
  const t = activeTrace();
  return t?.traceId === traceId ? t : undefined;
}

/**
 * The tools a model call was given (any common declaration shape; `[]`: none), on the innermost
 * active span or `span`. `source` names a catalog that may list more than this call was given.
 */
export function setTools(tools: unknown, source?: string, span?: Span): void {
  const target = span ?? currentSpan();
  if (!target) return;
  guard(
    "setTools",
    () => {
      const found = toolDefinitions(tools);
      if (found === undefined) return;
      target.tools = found;
      if (source) target.toolsSource = source;
    },
    undefined,
  );
}

/** Annotate the innermost active span: `model`, `usage`, `finishReason`, `costUsd`, ... or anything else. */
export function setAttrs(attrs: SpanAttributes): void {
  const span = currentSpan();
  if (span) guard("setAttrs", () => applyAttrs(span, attrs), undefined);
}

// -- the public API: spans --------------------------------------------------------------------------

export interface ComponentOptions {
  /** The span's name (default: the function's name, or `Class.method`). */
  name?: string;
  kind?: SpanKind;
  /** Name the arguments in the recorded inputs (default: read from the function's parameter list). */
  argNames?: readonly string[];
  /** Attributes every call's span starts with. */
  attrs?: SpanAttributes;
  /** The recorded inputs, from the arguments (default: the arguments by name). */
  inputs?: (...args: never[]) => unknown;
  /** The recorded output, from the return value (default: the value itself). */
  output?: (value: never) => unknown;
}

const PARAMS = /^(?:async\s+)?(?:function\b\s*\*?\s*[\w$]*\s*)?\(([^)]*)\)|^(?:async\s+)?([\w$]+)\s*=>/;

/** The parameter names of a function, when its source lists plain identifiers; else undefined. */
export function parameterNames(fn: (...args: never[]) => unknown): string[] | undefined {
  let src: string;
  try {
    src = Function.prototype.toString.call(fn).trim();
  } catch {
    return undefined;
  }
  const method = /^(?:async\s+)?\*?\s*[\w$]+\s*\(([^)]*)\)\s*\{/.exec(src); // a method: name(a, b) { ... }
  const m = PARAMS.exec(src);
  const list = m?.[1] ?? m?.[2] ?? method?.[1];
  if (list === undefined) return undefined;
  const names = list
    .replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, "")
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean);
  return names.every((n) => /^[A-Za-z_$][\w$]*$/.test(n)) ? names : undefined;
}

/** Inputs from call arguments, by name as Python records them (`{"q": ..., "k": ...}`). */
export function argumentsAsInputs(args: readonly unknown[], names: readonly string[] | undefined): unknown {
  if (names && names.length >= args.length && args.length > 0) {
    const out: Record<string, unknown> = {};
    args.forEach((a, i) => {
      out[names[i] as string] = a;
    });
    return out;
  }
  if (args.length === 0) return {};
  if (args.length === 1 && isPlainObject(args[0])) return args[0]; // a destructured parameter object
  return { args: [...args] };
}

function wrap<A extends unknown[], R>(fn: Fn<A, R>, options: ComponentOptions, methodName?: string): Fn<A, R> {
  const kind: SpanKind = isSpanKind(options.kind) ? options.kind : "component";
  const names = options.argNames ? [...options.argNames] : guard("reading parameter names", () => parameterNames(fn), undefined);
  const fixedName = options.name;
  const wrapped = function (this: unknown, ...args: A): R {
    const name = fixedName ?? (methodName ? `${className(this)}${methodName}` : fn.name || "anonymous");
    const call = (): R => fn.apply(this, args);
    const started = guard(
      "starting a span",
      () => {
        const inputs = options.inputs ? (options.inputs as (...a: unknown[]) => unknown)(...args) : argumentsAsInputs(args, names);
        const active = state().als.getStore();
        if (!active && kind === "agent" && initialized()) {
          // an agent entry point outside any trace is a run of its own (Python's `fd.configure` mode)
          return { root: true as const, inputs, name };
        }
        const span = openSpan(kind, name, { inputs, attrs: options.attrs });
        if (span && (kind === "agent" || kind === "component")) span.component ??= name;
        return span ? { root: false as const, span } : undefined;
      },
      undefined,
    );
    if (started === undefined) return call();
    if (started.root) {
      return trace(started.name, { inputs: started.inputs }, () => wrapped.apply(this, args));
    }
    const out = options.output as ((v: R) => unknown) | undefined;
    return runIn(started.span, call, out);
  };
  Object.defineProperty(wrapped, "name", { value: fn.name, configurable: true });
  Object.defineProperty(wrapped, "length", { value: fn.length, configurable: true });
  (wrapped as { __fiden__?: unknown }).__fiden__ = { kind, name: fixedName ?? fn.name };
  return wrapped;
}

function className(self: unknown): string {
  if (self === null || self === undefined) return "";
  const ctor = typeof self === "function" ? (self as { name?: string }) : (self as { constructor?: { name?: string } }).constructor;
  return ctor?.name ? `${ctor.name}.` : "";
}

interface MethodContext {
  kind: "method";
  name: string | symbol;
  addInitializer?: unknown;
}

function isMethodContext(v: unknown): v is MethodContext {
  return v !== null && typeof v === "object" && (v as { kind?: unknown }).kind === "method" && "name" in v;
}

function isDescriptor(v: unknown): v is PropertyDescriptor {
  return v !== null && typeof v === "object" && typeof (v as PropertyDescriptor).value === "function";
}

type Method<This, A extends unknown[], R> = (this: This, ...args: A) => R;

/** A method decorator, for both TC39 decorators and TypeScript's `experimentalDecorators`. */
export type MethodDecorator = {
  <This, A extends unknown[], R>(fn: Method<This, A, R>, context: ClassMethodDecoratorContext<This, Method<This, A, R>>): Method<This, A, R>;
  (target: object, key: string | symbol, descriptor: PropertyDescriptor): PropertyDescriptor;
};

export type Wrapper = {
  /** `@fd.tool` on a method (TC39 decorators). */
  <This, A extends unknown[], R>(fn: Method<This, A, R>, context: ClassMethodDecoratorContext<This, Method<This, A, R>>): Method<This, A, R>;
  /** `@fd.tool` on a method (TypeScript's `experimentalDecorators`). */
  (target: object, key: string | symbol, descriptor: PropertyDescriptor): PropertyDescriptor;
  /** `fd.tool(fn)`: the function, traced. */
  <A extends unknown[], R>(fn: Fn<A, R>, options?: ComponentOptions): Fn<A, R>;
  /** `fd.tool({ name })`: a wrapper or decorator with these options. */
  (options?: ComponentOptions): MethodDecorator & (<A extends unknown[], R>(fn: Fn<A, R>) => Fn<A, R>);
};

function wrapperFor(kind: SpanKind): Wrapper {
  const w = (a?: unknown, b?: unknown, c?: unknown): unknown => {
    if (typeof a === "function") {
      if (isMethodContext(b)) return wrap(a as Fn<unknown[], unknown>, { kind }, String(b.name)); // @fd.tool (TC39 decorator)
      return wrap(a as Fn<unknown[], unknown>, { ...((b as ComponentOptions | undefined) ?? {}), kind: (b as ComponentOptions | undefined)?.kind ?? kind });
    }
    if (isDescriptor(c) && typeof b !== "undefined") {
      // @fd.tool with TypeScript's experimentalDecorators: (prototype, key, descriptor)
      c.value = wrap(c.value as Fn<unknown[], unknown>, { kind }, String(b));
      return c;
    }
    const options = { ...((a as ComponentOptions | undefined) ?? {}), kind: (a as ComponentOptions | undefined)?.kind ?? kind };
    return (fn: Fn<unknown[], unknown>, context?: unknown, descriptor?: unknown): unknown => {
      if (isDescriptor(descriptor)) {
        descriptor.value = wrap(descriptor.value as Fn<unknown[], unknown>, options, String(context));
        return descriptor;
      }
      return wrap(fn, options, isMethodContext(context) ? String(context.name) : undefined);
    };
  };
  return w as Wrapper;
}

/**
 * Mark a function as a component boundary: each call is a span with its arguments as inputs and its
 * result as output (sync, async, or a generator, whose span ends when iteration does). Works as a
 * wrapper, `fd.tool(fn)`, and as a method decorator, `@fd.tool` or `@fd.tool({ name: "search" })`.
 */
export const component: Wrapper = wrapperFor("component");
/** A sub-agent or the agent itself. Outside any trace, with tracing on, a call is a run of its own. */
export const agent: Wrapper = wrapperFor("agent");
/** A model call. Set the model and tokens with `setAttrs` inside it, or use an integration. */
export const llm: Wrapper = wrapperFor("llm");
/** A tool the agent calls. */
export const tool: Wrapper = wrapperFor("tool");
/** A retriever: search, embeddings, reranking. */
export const retriever: Wrapper = wrapperFor("retriever");

/**
 * Wrap a method of an existing object or class in place, without editing its source. Returns a
 * function that undoes the wrapping.
 */
export function instrument(target: object, method: string, options: ComponentOptions = {}): () => void {
  const holder = target as Record<string, unknown>;
  const isClass = typeof target === "function";
  const host = isClass ? ((target as { prototype: Record<string, unknown> }).prototype) : holder;
  const own = Object.prototype.hasOwnProperty.call(host, method);
  const original = host[method];
  if (typeof original !== "function") throw new TypeError(`${method} is not a method of the target`);
  const owner = isClass ? (target as { name?: string }).name : (target as { constructor?: { name?: string } }).constructor?.name;
  const name = options.name ?? `${owner && owner !== "Object" ? `${owner}.` : ""}${method}`;
  host[method] = wrap(original as Fn<unknown[], unknown>, { ...options, name });
  return () => {
    if (own) host[method] = original;
    else delete host[method];
  };
}

/**
 * Run `fn` as a span of its own (an inline step, without wrapping a function):
 *
 *     const docs = await fd.span("search", { kind: "retriever", inputs: { q } }, () => index.search(q));
 */
export function span<R>(name: string, fn: (span: Span | undefined) => R): R;
export function span<R>(name: string, options: { kind?: SpanKind; inputs?: unknown; attrs?: SpanAttributes }, fn: (span: Span | undefined) => R): R;
export function span<R>(
  name: string,
  a: { kind?: SpanKind; inputs?: unknown; attrs?: SpanAttributes } | ((span: Span | undefined) => R),
  b?: (span: Span | undefined) => R,
): R {
  const options = typeof a === "function" ? {} : a;
  const fn = (typeof a === "function" ? a : b) as (span: Span | undefined) => R;
  const kind = isSpanKind(options.kind) ? options.kind : "component";
  const s = guard("starting a span", () => openSpan(kind, name, { inputs: options.inputs, attrs: options.attrs }), undefined);
  if (!s) return fn(undefined);
  return runIn(s, () => fn(s));
}

export interface StartSpanOptions {
  inputs?: unknown;
  /** The parent span (default: the active one; `null`: the trace's top level). */
  parent?: Span | null;
  /** The trace to record into (default: the active one). */
  trace?: Trace;
  attrs?: SpanAttributes;
  /** The start time, in ms since the epoch (default: now). */
  start?: number;
  /** Outside any trace, with tracing on, start a trace with this span as its root (default false). */
  autoTrace?: boolean;
}

/**
 * Open a span that `endSpan` closes later, for integrations whose callbacks see a step start and end
 * separately. It does not become the active span: run code inside it with `withSpan`. Returns
 * undefined when there is no trace to record into.
 */
export function startSpan(kind: SpanKind, name: string, options: StartSpanOptions = {}): Span | undefined {
  return guard(
    "startSpan",
    () =>
      openSpan(isSpanKind(kind) ? kind : "component", name, {
        inputs: options.inputs,
        parent: options.parent,
        trace: options.trace,
        attrs: options.attrs,
        start: options.start,
        autoTrace: options.autoTrace,
      }),
    undefined,
  );
}

/** Close a span opened with `startSpan`: its output or error, and any further attributes. */
export function endSpan(
  span: Span | undefined,
  options: { output?: unknown; error?: unknown; attrs?: SpanAttributes; end?: number } = {},
): void {
  if (!span) return;
  guard("endSpan", () => closeSpan(span, options), undefined);
}

/** Run `fn` with `span` as the active span (children nest under it); the span is not closed. */
export function withSpan<R>(span: Span | undefined, fn: () => R): R {
  if (!span) return fn();
  return state().als.run({ trace: span.trace, span }, fn);
}

/**
 * Add a step you observed rather than called, to the current trace: a tool call read from an agent
 * SDK's messages, a step a remote agent reports back. Outside a trace it does nothing.
 */
export function record(
  kind: SpanKind,
  name: string,
  data: { inputs?: unknown; output?: unknown; error?: unknown; start?: number; end?: number; attrs?: SpanAttributes } = {},
): Span | undefined {
  return guard(
    "record",
    () => {
      const s = openSpan(isSpanKind(kind) ? kind : "component", name, { inputs: data.inputs, start: data.start, attrs: data.attrs });
      if (s) closeSpan(s, { output: data.output, error: data.error, end: data.end });
      return s;
    },
    undefined,
  );
}

/**
 * Show `text`, the next chunk of a streamed model reply, on the active span in `fiden ui` as it
 * arrives. Call it inside an `fd.llm` call, once per chunk. Without live tracing on (`FIDEN_LIVE`),
 * it does nothing; the recorded trace is not changed either way.
 */
export function streamText(text: string): void {
  const a = state().als.getStore();
  if (a && typeof text === "string" && text) live.delta(a.span, text);
}

// -- for integrations ---------------------------------------------------------------------------------

/** @internal The SDK's own span plumbing, shared by the integrations in this package. */
export const internals = {
  openSpan,
  closeSpan,
  applyAttrs,
  newTrace,
  captureValue,
  initialized,
  config,
  state,
  runIn,
  liveOn: (): boolean => live.liveSender() !== undefined,
  streamText: (span: Span, text: unknown): void => {
    if (typeof text === "string" && text) live.delta(span, text);
  },
  setTools: (span: Span, tools: ToolDefinition[] | undefined, source?: string): void => {
    if (tools === undefined) return;
    span.tools = tools;
    if (source) span.toolsSource = source;
  },
};
