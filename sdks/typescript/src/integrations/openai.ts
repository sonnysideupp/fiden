/**
 * The OpenAI Node SDK (`openai`, v4 and later): every Chat Completions, Responses and Embeddings call a
 * client makes becomes a span, streamed or not, with its messages, the tools it was given, the tool
 * calls it asked for, the model, token counts (cached and reasoning tokens too) and why it stopped.
 *
 *     import OpenAI from "openai";
 *     import { wrapOpenAI } from "fiden/openai";
 *
 *     const openai = wrapOpenAI(new OpenAI());
 *
 * The client is instrumented in place and returned; what it returns is unchanged (the SDK's own
 * promise, with `.withResponse()`; its `Stream`, with `.tee()`), so `parse`, `stream` and `runTools`
 * are covered too. Outside any `fd.trace`, with tracing on, each call is a trace of its own. The
 * package is not imported here: any version with these methods works.
 */
import type { Span } from "../span.js";
import { internals } from "../tracing.js";
import { toolDefinitions } from "../production.js";
import { num, observe, omit, parseArgs, patch, sdkErrorType } from "./shared.js";

export interface WrapOpenAIOptions {
  /** Outside any trace, make each call a trace of its own (default true, when tracing is on). */
  autoTrace?: boolean;
  /** The provider recorded on spans (default `openai`; an OpenAI-compatible server may be another). */
  provider?: string;
}

type Body = Record<string, unknown>;

function isStream(value: unknown): boolean {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { [Symbol.asyncIterator]?: unknown })[Symbol.asyncIterator] === "function" &&
    !Array.isArray(value)
  );
}

function errorType(error: unknown): string | undefined {
  return sdkErrorType("openai", error);
}

function usageOf(u: unknown): Record<string, number | undefined> | undefined {
  if (u === null || typeof u !== "object") return undefined;
  const r = u as Record<string, unknown>;
  const pd = (r["prompt_tokens_details"] ?? r["input_tokens_details"]) as Record<string, unknown> | undefined;
  const cd = (r["completion_tokens_details"] ?? r["output_tokens_details"]) as Record<string, unknown> | undefined;
  return {
    input_tokens: num(r["prompt_tokens"]) ?? num(r["input_tokens"]),
    output_tokens: num(r["completion_tokens"]) ?? num(r["output_tokens"]),
    total_tokens: num(r["total_tokens"]),
    cache_read_input_tokens: num(pd?.["cached_tokens"]),
    reasoning_tokens: num(cd?.["reasoning_tokens"]),
  };
}

function start(kind: "llm" | "retriever", body: Body, inputs: unknown, o: WrapOpenAIOptions): Span | undefined {
  const model = typeof body["model"] === "string" ? body["model"] : undefined;
  const span = internals.openSpan(kind, model ?? "openai", {
    inputs,
    autoTrace: o.autoTrace ?? true,
    attrs: { provider: o.provider ?? "openai", ...(model ? { model } : {}) },
  });
  if (span && kind === "llm") {
    // the request says what the model was given: no tools at all is "none", not "unknown"
    internals.setTools(span, body["tools"] === undefined ? [] : toolDefinitions(body["tools"]));
  }
  return span;
}

// -- Chat Completions -------------------------------------------------------------------------------

interface ChatMessage {
  role?: string | undefined;
  content?: unknown;
  refusal?: unknown;
  tool_calls?: Array<{ id?: string | undefined; type?: string | undefined; function?: { name?: string | undefined; arguments?: string | undefined } | undefined }> | undefined;
}

function chatOutput(message: ChatMessage | undefined): Record<string, unknown> {
  const out: Record<string, unknown> = { role: message?.role ?? "assistant", content: message?.content ?? null };
  if (message?.refusal) out["refusal"] = message.refusal;
  if (message?.tool_calls?.length) {
    out["tool_calls"] = message.tool_calls.map((c) => ({
      id: c.id,
      name: c.function?.name,
      arguments: parseArgs(c.function?.arguments),
    }));
  }
  return out;
}

function chatCalls(message: ChatMessage | undefined) {
  return (message?.tool_calls ?? []).map((c) => ({ id: c.id, name: c.function?.name, arguments: c.function?.arguments }));
}

/** Chat Completions: the response, or the stream's chunks put back together. */
function chatHandlers(span: Span) {
  const choices: Array<{ content: string; role?: string; calls: Map<number, { id?: string; name: string; args: string }>; finish?: string }> = [];
  let model: string | undefined;
  let usage: unknown;
  let id: string | undefined;
  return {
    isStream,
    errorType,
    done(value: Record<string, unknown>) {
      const cs = (value?.["choices"] ?? []) as Array<{ message?: ChatMessage; finish_reason?: string }>;
      const first = cs[0];
      return {
        output: cs.length > 1 ? cs.map((c) => chatOutput(c.message)) : chatOutput(first?.message),
        attrs: {
          model: (value?.["model"] as string | undefined) ?? span.model,
          usage: usageOf(value?.["usage"]),
          finishReason: first?.finish_reason,
          toolCalls: chatCalls(first?.message),
          response_id: value?.["id"],
        },
      };
    },
    chunk(item: unknown) {
      const c = item as { id?: string; model?: string; usage?: unknown; choices?: Array<{ index?: number; delta?: ChatMessage & { tool_calls?: Array<{ index?: number; id?: string; function?: { name?: string; arguments?: string } }> }; finish_reason?: string | null }> };
      id ??= c.id;
      model ??= c.model;
      if (c.usage) usage = c.usage;
      for (const ch of c.choices ?? []) {
        const i = ch.index ?? 0;
        const acc = (choices[i] ??= { content: "", calls: new Map() });
        const d = ch.delta;
        if (d?.role) acc.role = d.role;
        if (typeof d?.content === "string") {
          acc.content += d.content;
          if (i === 0) internals.streamText(span, d.content);
        }
        for (const tc of d?.tool_calls ?? []) {
          const k = tc.index ?? 0;
          const call = acc.calls.get(k) ?? { name: "", args: "" };
          if (tc.id) call.id = tc.id;
          if (tc.function?.name) call.name += tc.function.name;
          if (tc.function?.arguments) call.args += tc.function.arguments;
          acc.calls.set(k, call);
        }
        if (ch.finish_reason) acc.finish = ch.finish_reason;
      }
    },
    streamed() {
      const messages = choices.map((c) => ({
        role: c.role ?? "assistant",
        content: c.content || null,
        tool_calls: [...c.calls.values()].map((t) => ({ id: t.id, type: "function", function: { name: t.name, arguments: t.args } })),
      }));
      const first = messages[0];
      return {
        output: messages.length > 1 ? messages.map((m) => chatOutput(m)) : chatOutput(first),
        attrs: {
          model: model ?? span.model,
          usage: usageOf(usage),
          finishReason: choices[0]?.finish,
          toolCalls: chatCalls(first),
          response_id: id,
        },
      };
    },
  };
}

// -- Responses ----------------------------------------------------------------------------------------

interface ResponseItem {
  type?: string;
  role?: string;
  content?: Array<{ type?: string; text?: string; refusal?: string }>;
  call_id?: string;
  id?: string;
  name?: string;
  arguments?: string;
}

function responseView(r: Record<string, unknown>) {
  const items = (r["output"] ?? []) as ResponseItem[];
  const text = items
    .filter((i) => i.type === "message")
    .flatMap((i) => i.content ?? [])
    .filter((c) => c.type === "output_text" && typeof c.text === "string")
    .map((c) => c.text)
    .join("");
  const calls = items.filter((i) => i.type === "function_call" || i.type === "custom_tool_call");
  const output: Record<string, unknown> = { role: "assistant", content: text || null };
  if (calls.length) output["tool_calls"] = calls.map((c) => ({ id: c.call_id ?? c.id, name: c.name, arguments: parseArgs(c.arguments) }));
  const incomplete = (r["incomplete_details"] as { reason?: string } | null | undefined)?.reason;
  return {
    output,
    attrs: {
      model: r["model"] as string | undefined,
      usage: usageOf(r["usage"]),
      finishReason: incomplete ?? (r["status"] as string | undefined),
      toolCalls: calls.map((c) => ({ id: c.call_id ?? c.id, name: c.name, arguments: c.arguments })),
      response_id: r["id"],
    },
  };
}

function responsesHandlers(span: Span) {
  let final: Record<string, unknown> | undefined;
  let text = "";
  return {
    isStream,
    errorType,
    done: (value: Record<string, unknown>) => responseView(value ?? {}),
    chunk(item: unknown) {
      const e = item as { type?: string; response?: Record<string, unknown>; delta?: string };
      if (e.type === "response.output_text.delta" && typeof e.delta === "string") {
        text += e.delta;
        internals.streamText(span, e.delta);
      }
      if (e.response && (e.type === "response.completed" || e.type === "response.incomplete" || e.type === "response.failed")) {
        final = e.response;
      }
    },
    streamed() {
      if (final) return responseView(final);
      return { output: { role: "assistant", content: text || null }, attrs: { model: span.model } };
    },
  };
}

// -- Embeddings ---------------------------------------------------------------------------------------

function embeddingsHandlers() {
  return {
    errorType,
    done(value: Record<string, unknown>) {
      const data = (value?.["data"] ?? []) as unknown[];
      return {
        output: `<${data.length} embeddings>`, // vectors are bulk, not behavior
        attrs: { model: value?.["model"] as string | undefined, usage: usageOf(value?.["usage"]) },
      };
    },
  };
}

// -- the client -----------------------------------------------------------------------------------------

function instrumentMethod(
  resource: unknown,
  kind: "chat" | "responses" | "embeddings",
  o: WrapOpenAIOptions,
): void {
  patch(resource as object, "create", (original) =>
    function (this: unknown, ...args: unknown[]) {
      const body = (args[0] ?? {}) as Body;
      const span =
        kind === "embeddings"
          ? start("retriever", body, { input: body["input"], model: body["model"] }, o)
          : start("llm", body, omit(body, ["tools", "stream", "stream_options"]), o);
      if (!span) return original.apply(this, args);
      let result: unknown;
      try {
        result = internals.state().als.run({ trace: span.trace, span }, () => original.apply(this, args));
      } catch (error) {
        internals.closeSpan(span, { error, attrs: errorType(error) ? { errorType: errorType(error) as string } : undefined });
        throw error;
      }
      const h = kind === "chat" ? chatHandlers(span) : kind === "responses" ? responsesHandlers(span) : embeddingsHandlers();
      observe(span, result, h as never);
      return result;
    },
  );
}

/**
 * Instrument an OpenAI client (or an `AzureOpenAI`, or any client with the same resources) in place,
 * and return it.
 */
export function wrapOpenAI<T extends object>(client: T, options: WrapOpenAIOptions = {}): T {
  const c = client as Record<string, Record<string, unknown> | undefined>;
  instrumentMethod(c["chat"]?.["completions"], "chat", options);
  instrumentMethod(c["responses"], "responses", options);
  instrumentMethod(c["embeddings"], "embeddings", options);
  const beta = c["beta"] as Record<string, Record<string, unknown> | undefined> | undefined;
  instrumentMethod(beta?.["chat"]?.["completions"], "chat", options);
  return client;
}

