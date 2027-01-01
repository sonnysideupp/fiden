/**
 * The Vercel AI SDK (`ai`, v7 and later), through its telemetry integrations: every `generateText`,
 * `streamText`, `generateObject`, `streamObject`, `embed`, `embedMany` and `rerank` call, the model
 * calls in it (with the tools each was given, token counts and why it stopped) and the tools it ran,
 * nested as they happened.
 *
 *     import { registerTelemetry } from "ai";
 *     import { fidenTelemetry } from "fiden/ai-sdk";
 *
 *     registerTelemetry(fidenTelemetry());                       // every call
 *     await generateText({ model, prompt, telemetry: { functionId: "support-agent" } });
 *
 *     // or per call: telemetry: { integrations: fidenTelemetry(), functionId: "support-agent" }
 *
 * `functionId` names the run (and the agent it is, in fiden's multi-agent views). A tool's `execute`
 * runs with its span active, so a `generateText` (or any fiden span) inside a tool nests under it.
 * `recordInputs: false` / `recordOutputs: false` in the call's telemetry options are honored. The
 * package is not imported here: the integration is a plain object of the SDK's telemetry hooks.
 */
import type { Span, SpanKind } from "../span.js";
import { internals } from "../tracing.js";
import { toolDefinitions } from "../production.js";
import { num } from "./shared.js";

export interface FidenTelemetryOptions {
  /** Outside any trace, make each call a trace of its own (default true, when tracing is on). */
  autoTrace?: boolean;
}

type Event = Record<string, unknown> & { callId?: string; recordInputs?: boolean; recordOutputs?: boolean };

interface Operation {
  span: Span;
  llm: Span | undefined;
  tools: Map<string, Span>;
  recordInputs: boolean;
  recordOutputs: boolean;
}

/** The telemetry hooks fiden implements (the AI SDK's `Telemetry` interface). */
export interface FidenTelemetry {
  onStart(event: unknown): void;
  onLanguageModelCallStart(event: unknown): void;
  onLanguageModelCallEnd(event: unknown): void;
  onToolExecutionStart(event: unknown): void;
  onToolExecutionEnd(event: unknown): void;
  onEnd(event: unknown): void;
  onError(event: unknown): void;
  onAbort(event: unknown): void;
  executeLanguageModelCall<T>(options: { callId: string; execute: () => PromiseLike<T> }): PromiseLike<T>;
  executeTool<T>(options: { callId: string; toolCallId: string; execute: () => PromiseLike<T> }): PromiseLike<T>;
}

const OPERATION_KIND: Record<string, SpanKind> = {
  "ai.embed": "retriever",
  "ai.embedMany": "retriever",
  "ai.rerank": "retriever",
};

function usageOf(u: unknown): Record<string, number | undefined> | undefined {
  if (u === null || typeof u !== "object") return undefined;
  const r = u as Record<string, unknown>;
  const inD = (r["inputTokenDetails"] ?? {}) as Record<string, unknown>;
  const outD = (r["outputTokenDetails"] ?? {}) as Record<string, unknown>;
  const tokens = num(r["tokens"]); // embedding usage: { tokens }
  return {
    input_tokens: num(r["inputTokens"]) ?? tokens,
    output_tokens: num(r["outputTokens"]),
    total_tokens: num(r["totalTokens"]),
    cache_read_input_tokens: num(inD["cacheReadTokens"]),
    cache_write_input_tokens: num(inD["cacheWriteTokens"]),
    reasoning_tokens: num(outD["reasoningTokens"]),
  };
}

function prompt(e: Event): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  if (e["instructions"] !== undefined) out["instructions"] = e["instructions"];
  if (e["messages"] !== undefined) out["messages"] = e["messages"];
  if (e["value"] !== undefined) out["value"] = e["value"]; // embed
  if (e["values"] !== undefined) out["values"] = e["values"]; // embedMany
  if (e["query"] !== undefined) out["query"] = e["query"]; // rerank
  return out;
}

const SETTINGS = ["maxOutputTokens", "temperature", "topP", "topK", "presencePenalty", "frequencyPenalty", "stopSequences", "seed", "toolChoice", "reasoning"];

function settings(e: Event): Record<string, unknown> | undefined {
  const out: Record<string, unknown> = {};
  for (const k of SETTINGS) if (e[k] !== undefined) out[k] = e[k];
  return Object.keys(out).length ? out : undefined;
}

interface Part {
  type?: string;
  text?: string;
  toolCallId?: string;
  toolName?: string;
  input?: unknown;
}

function assistant(content: unknown): { output: Record<string, unknown>; calls: Array<{ id?: string; name?: string; input?: unknown }> } {
  const parts = (Array.isArray(content) ? content : []) as Part[];
  const text = parts.filter((p) => p.type === "text" && typeof p.text === "string").map((p) => p.text).join("");
  const reasoning = parts.filter((p) => p.type === "reasoning" && typeof p.text === "string").map((p) => p.text).join("");
  const calls = parts
    .filter((p) => p.type === "tool-call")
    .map((p) => ({ ...(p.toolCallId ? { id: p.toolCallId } : {}), ...(p.toolName ? { name: p.toolName } : {}), input: p.input }));
  const output: Record<string, unknown> = { role: "assistant", content: text || null };
  if (calls.length) output["tool_calls"] = calls.map((c) => ({ id: c.id, name: c.name, arguments: c.input }));
  if (reasoning) output["reasoning"] = reasoning;
  return { output, calls };
}

/**
 * A streamed model call's result, its text shown in `fiden ui` as it arrives (live tracing on): the
 * model's stream is read through a pass-through that leaves every part as it was.
 */
function liveText<T>(span: Span, result: T): T {
  const stream = (result as { stream?: unknown } | null)?.stream;
  if (!internals.liveOn() || typeof TransformStream === "undefined" || !(stream instanceof ReadableStream)) return result;
  try {
    const seen = new TransformStream<unknown, unknown>({
      transform(part, controller) {
        const p = part as { type?: string; delta?: unknown };
        if (p?.type === "text-delta") internals.streamText(span, p.delta);
        controller.enqueue(part);
      },
    });
    return { ...(result as object), stream: stream.pipeThrough(seen) } as T;
  } catch {
    return result;
  }
}

/** fiden's AI SDK telemetry integration (pass it to `registerTelemetry`, or to a call's `telemetry.integrations`). */
export function fidenTelemetry(options: FidenTelemetryOptions = {}): FidenTelemetry {
  const ops = new Map<string, Operation>();
  const autoTrace = options.autoTrace ?? true;
  const safe = (fn: () => void): void => {
    try {
      fn();
    } catch {
      // never into the AI SDK's call
    }
  };

  const closeAll = (op: Operation, error?: unknown, status?: "cancelled"): void => {
    for (const s of op.tools.values()) internals.closeSpan(s, { error, attrs: status ? { status } : undefined });
    if (op.llm) internals.closeSpan(op.llm, { error, attrs: status ? { status } : undefined });
    internals.closeSpan(op.span, { error, attrs: status ? { status } : undefined });
  };

  return {
    onStart(event: unknown) {
      safe(() => {
        const e = event as Event;
        if (!e.callId) return;
        const operation = typeof e["operationId"] === "string" ? e["operationId"] : "ai.generateText";
        const functionId = typeof e["functionId"] === "string" && e["functionId"] ? e["functionId"] : undefined;
        const kind = OPERATION_KIND[operation] ?? "agent";
        const recordInputs = e.recordInputs !== false;
        const span = internals.openSpan(kind, functionId ?? operation, {
          inputs: recordInputs ? prompt(e) : undefined,
          autoTrace,
          attrs: {
            "ai.operationId": operation,
            ...(typeof e["provider"] === "string" ? { "ai.model.provider": e["provider"] } : {}),
            ...(typeof e["modelId"] === "string" ? { "ai.model.id": e["modelId"] } : {}),
          },
        });
        if (!span) return;
        if (functionId && kind === "agent") span.component = functionId;
        ops.set(e.callId, { span, llm: undefined, tools: new Map(), recordInputs, recordOutputs: e.recordOutputs !== false });
      });
    },

    onLanguageModelCallStart(event: unknown) {
      safe(() => {
        const e = event as Event;
        const op = e.callId ? ops.get(e.callId) : undefined;
        if (!op) return;
        const model = typeof e["modelId"] === "string" ? e["modelId"] : "model";
        const inputs = op.recordInputs ? { ...prompt(e), ...(settings(e) ? { settings: settings(e) } : {}) } : undefined;
        const llm = internals.openSpan("llm", model, {
          inputs,
          parent: op.span,
          attrs: { model, ...(typeof e["provider"] === "string" ? { provider: e["provider"] } : {}) },
        });
        if (!llm) return;
        // the prepared definitions this call was sent; none at all is "given no tools"
        internals.setTools(llm, e["tools"] === undefined ? [] : toolDefinitions(e["tools"]));
        op.llm = llm;
      });
    },

    onLanguageModelCallEnd(event: unknown) {
      safe(() => {
        const e = event as Event;
        const op = e.callId ? ops.get(e.callId) : undefined;
        const llm = op?.llm;
        if (!op || !llm) return;
        op.llm = undefined;
        const { output, calls } = assistant(e["content"]);
        const perf = (e["performance"] ?? {}) as Record<string, unknown>;
        internals.closeSpan(llm, {
          output: op.recordOutputs ? output : undefined,
          attrs: {
            usage: usageOf(e["usage"]),
            finishReason: typeof e["finishReason"] === "string" ? e["finishReason"] : undefined,
            toolCalls: calls.map((c) => ({ id: c.id, name: c.name, input: c.input })),
            ...(typeof e["responseId"] === "string" ? { response_id: e["responseId"] } : {}),
            ...(num(perf["timeToFirstOutputMs"]) !== undefined ? { time_to_first_output_ms: perf["timeToFirstOutputMs"] } : {}),
          },
        });
      });
    },

    onToolExecutionStart(event: unknown) {
      safe(() => {
        const e = event as Event;
        const op = e.callId ? ops.get(e.callId) : undefined;
        const call = (e["toolCall"] ?? {}) as { toolCallId?: string; toolName?: string; input?: unknown };
        if (!op || !call.toolCallId || op.tools.has(call.toolCallId)) return;
        const span = internals.openSpan("tool", call.toolName ?? "tool", {
          inputs: op.recordInputs ? call.input : undefined,
          parent: op.span,
          attrs: { toolCallId: call.toolCallId },
        });
        if (span) op.tools.set(call.toolCallId, span);
      });
    },

    onToolExecutionEnd(event: unknown) {
      safe(() => {
        const e = event as Event;
        const op = e.callId ? ops.get(e.callId) : undefined;
        const call = (e["toolCall"] ?? {}) as { toolCallId?: string };
        const span = call.toolCallId ? op?.tools.get(call.toolCallId) : undefined;
        if (!op || !span || !call.toolCallId) return;
        op.tools.delete(call.toolCallId);
        const out = (e["toolOutput"] ?? {}) as { type?: string; output?: unknown; error?: unknown };
        if (out.type === "tool-error") internals.closeSpan(span, { error: out.error ?? "tool error" });
        else internals.closeSpan(span, { output: op.recordOutputs ? out.output : undefined });
      });
    },

    onEnd(event: unknown) {
      safe(() => {
        const e = event as Event;
        const op = e.callId ? ops.get(e.callId) : undefined;
        if (!op || !e.callId) return;
        ops.delete(e.callId);
        let output: unknown;
        if (typeof e["text"] === "string") output = e["text"];
        else if (e["object"] !== undefined) output = e["object"];
        else if (e["embedding"] !== undefined) output = "<1 embedding>";
        else if (Array.isArray(e["embeddings"])) output = `<${(e["embeddings"] as unknown[]).length} embeddings>`;
        else if (e["ranking"] !== undefined) output = e["ranking"];
        if (op.span.kind === "retriever" && e["usage"] !== undefined) {
          // an embedding or reranking call is its own model call: its tokens are on it
          internals.applyAttrs(op.span, { usage: usageOf(e["usage"]) });
        }
        for (const s of op.tools.values()) internals.closeSpan(s, {});
        if (op.llm) internals.closeSpan(op.llm, {});
        internals.closeSpan(op.span, {
          output: op.recordOutputs ? output : undefined,
          attrs: {
            ...(typeof e["finishReason"] === "string" ? { finishReason: e["finishReason"] } : {}),
          },
        });
      });
    },

    onError(event: unknown) {
      safe(() => {
        const e = (event ?? {}) as Event;
        const op = e.callId ? ops.get(e.callId) : undefined;
        if (!op || !e.callId) return;
        ops.delete(e.callId);
        closeAll(op, e["error"] ?? "error");
      });
    },

    onAbort(event: unknown) {
      safe(() => {
        const e = (event ?? {}) as Event;
        const op = e.callId ? ops.get(e.callId) : undefined;
        if (!op || !e.callId) return;
        ops.delete(e.callId);
        closeAll(op, undefined, "cancelled");
      });
    },

    executeLanguageModelCall<T>(o: { callId: string; execute: () => PromiseLike<T> }): PromiseLike<T> {
      const op = ops.get(o.callId);
      const span = op?.llm ?? op?.span;
      if (!span) return o.execute();
      const llm = op?.llm;
      return Promise.resolve(internals.state().als.run({ trace: span.trace, span }, o.execute)).then((result) =>
        llm ? liveText(llm, result) : result,
      );
    },

    executeTool<T>(o: { callId: string; toolCallId: string; execute: () => PromiseLike<T> }): PromiseLike<T> {
      const op = ops.get(o.callId);
      const span = op?.tools.get(o.toolCallId) ?? op?.span;
      if (!span) return o.execute();
      return internals.state().als.run({ trace: span.trace, span }, o.execute);
    },
  };
}
