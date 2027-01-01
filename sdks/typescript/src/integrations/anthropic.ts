/**
 * The Anthropic TypeScript SDK (`@anthropic-ai/sdk`): every Messages call a client makes (`create`,
 * streamed or not, and the `stream()`, `parse()` and tool-runner helpers built on it, in `messages`
 * and `beta.messages`) becomes a span with its system prompt and messages, the tools it was given,
 * the tool calls it asked for, the model, token counts and the stop reason.
 *
 *     import Anthropic from "@anthropic-ai/sdk";
 *     import { wrapAnthropic } from "fiden/anthropic";
 *
 *     const anthropic = wrapAnthropic(new Anthropic());
 *
 * Input tokens are recorded inclusive of cached ones (`input_tokens` + cache reads + cache writes), as
 * fiden and OpenTelemetry count them; the cached parts are kept beside it. The SDK also emits its own
 * OpenTelemetry spans when a tracer provider is registered: use this wrapper or `fiden/otel` for a
 * client, not both, or each call is recorded twice.
 */
import type { Span } from "../span.js";
import { internals } from "../tracing.js";
import { toolDefinitions } from "../production.js";
import { num, observe, omit, patch, sdkErrorType } from "./shared.js";

export interface WrapAnthropicOptions {
  /** Outside any trace, make each call a trace of its own (default true, when tracing is on). */
  autoTrace?: boolean;
  /** The provider recorded on spans (default `anthropic`). */
  provider?: string;
}

type Body = Record<string, unknown>;

interface Block {
  type?: string;
  text?: string;
  id?: string;
  name?: string;
  input?: unknown;
  thinking?: string;
}

function usageOf(u: unknown): Record<string, number | undefined> | undefined {
  if (u === null || typeof u !== "object") return undefined;
  const r = u as Record<string, unknown>;
  const input = num(r["input_tokens"]);
  const read = num(r["cache_read_input_tokens"]);
  const write = num(r["cache_creation_input_tokens"]);
  return {
    input_tokens: input === undefined ? undefined : input + (read ?? 0) + (write ?? 0),
    output_tokens: num(r["output_tokens"]),
    cache_read_input_tokens: read,
    cache_write_input_tokens: write,
  };
}

function view(content: Block[], model: unknown, usage: unknown, stop: unknown, id: unknown) {
  const text = content
    .filter((b) => b.type === "text" && typeof b.text === "string")
    .map((b) => b.text)
    .join("");
  const uses = content.filter((b) => b.type === "tool_use" || b.type === "server_tool_use");
  const output: Record<string, unknown> = { role: "assistant", content: text || null };
  if (uses.length) output["tool_calls"] = uses.map((b) => ({ id: b.id, name: b.name, arguments: b.input }));
  const thinking = content.filter((b) => b.type === "thinking" && b.thinking).map((b) => b.thinking);
  if (thinking.length) output["thinking"] = thinking.join("\n");
  return {
    output,
    attrs: {
      model: typeof model === "string" ? model : undefined,
      usage: usageOf(usage),
      finishReason: typeof stop === "string" ? stop : undefined,
      toolCalls: uses.map((b) => ({ id: b.id, name: b.name, input: b.input })),
      response_id: id,
    },
  };
}

function isStream(value: unknown): boolean {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { [Symbol.asyncIterator]?: unknown })[Symbol.asyncIterator] === "function"
  );
}

function handlers(span: Span) {
  const blocks: Array<Block & { json?: string }> = [];
  let model: unknown = span.model;
  let usage: Record<string, unknown> = {};
  let stop: unknown;
  let id: unknown;
  return {
    isStream,
    errorType: (error: unknown) => sdkErrorType("anthropic", error),
    done: (m: Record<string, unknown>) => view((m?.["content"] ?? []) as Block[], m?.["model"], m?.["usage"], m?.["stop_reason"], m?.["id"]),
    chunk(item: unknown) {
      const e = item as {
        type?: string;
        index?: number;
        message?: { id?: string; model?: string; usage?: Record<string, unknown> };
        content_block?: Block;
        delta?: { type?: string; text?: string; partial_json?: string; thinking?: string; stop_reason?: string };
        usage?: Record<string, unknown>;
      };
      switch (e.type) {
        case "message_start":
          id = e.message?.id;
          model = e.message?.model ?? model;
          usage = { ...usage, ...(e.message?.usage ?? {}) };
          break;
        case "content_block_start":
          blocks[e.index ?? blocks.length] = { ...(e.content_block ?? {}) };
          break;
        case "content_block_delta": {
          const b = (blocks[e.index ?? 0] ??= { type: "text", text: "" });
          if (e.delta?.type === "text_delta") {
            b.text = (b.text ?? "") + (e.delta.text ?? "");
            internals.streamText(span, e.delta.text);
          }
          if (e.delta?.type === "input_json_delta") b.json = (b.json ?? "") + (e.delta.partial_json ?? "");
          if (e.delta?.type === "thinking_delta") b.thinking = (b.thinking ?? "") + (e.delta.thinking ?? "");
          break;
        }
        case "message_delta":
          stop = e.delta?.stop_reason ?? stop;
          // the final counts: output tokens, and (for server tools) updated input counts
          for (const [k, v] of Object.entries(e.usage ?? {})) if (v !== null && v !== undefined) usage[k] = v;
          break;
        default:
          break;
      }
    },
    streamed() {
      const content = blocks.filter(Boolean).map((b) => {
        if (b.json !== undefined) {
          try {
            return { ...b, input: JSON.parse(b.json || "{}") as unknown };
          } catch {
            return { ...b, input: b.json };
          }
        }
        return b;
      });
      return view(content, model, usage, stop, id);
    },
  };
}

function instrument(resource: unknown, o: WrapAnthropicOptions): void {
  patch(resource as object, "create", (original) =>
    function (this: unknown, ...args: unknown[]) {
      const body = (args[0] ?? {}) as Body;
      const model = typeof body["model"] === "string" ? body["model"] : undefined;
      const span = internals.openSpan("llm", model ?? "anthropic", {
        inputs: omit(body, ["tools", "stream"]),
        autoTrace: o.autoTrace ?? true,
        attrs: { provider: o.provider ?? "anthropic", ...(model ? { model } : {}) },
      });
      if (!span) return original.apply(this, args);
      internals.setTools(span, body["tools"] === undefined ? [] : toolDefinitions(body["tools"]));
      let result: unknown;
      try {
        result = internals.state().als.run({ trace: span.trace, span }, () => original.apply(this, args));
      } catch (error) {
        const type = sdkErrorType("anthropic", error);
        internals.closeSpan(span, { error, attrs: type ? { errorType: type } : undefined });
        throw error;
      }
      observe(span, result, handlers(span) as never);
      return result;
    },
  );
}

/** Instrument an Anthropic client (or `AnthropicBedrock`, `AnthropicVertex`, ...) in place, and return it. */
export function wrapAnthropic<T extends object>(client: T, options: WrapAnthropicOptions = {}): T {
  const c = client as Record<string, Record<string, unknown> | undefined>;
  instrument(c["messages"], options);
  instrument((c["beta"])?.["messages"], options);
  return client;
}
