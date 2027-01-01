/**
 * Plumbing shared by the provider integrations: observing an SDK call without changing what it
 * returns, and reading a streamed response as it is consumed.
 */
import { guard } from "../internal.js";
import type { Span } from "../span.js";
import { internals, type SpanAttributes } from "../tracing.js";

/** Replace `obj[key]` (a method) with `make(original)`; a no-op when it is missing. Returns an undo. */
export function patch<T extends object>(
  obj: T | undefined | null,
  key: string,
  make: (original: (...args: unknown[]) => unknown) => (...args: unknown[]) => unknown,
): () => void {
  if (!obj) return () => undefined;
  const holder = obj as Record<string, unknown>;
  const original = holder[key];
  if (typeof original !== "function") return () => undefined;
  if ((original as { __fidenWrapped__?: boolean }).__fidenWrapped__) return () => undefined; // wrapped already
  const had = Object.prototype.hasOwnProperty.call(holder, key);
  const wrapped = make(original as (...args: unknown[]) => unknown);
  Object.defineProperty(wrapped, "__fidenWrapped__", { value: true });
  holder[key] = wrapped;
  return () => {
    if (had) holder[key] = original;
    else delete holder[key];
  };
}

export interface CallHandlers<T> {
  /** The call's (non-streamed) result: what to record. */
  done(value: T): { output?: unknown; attrs?: SpanAttributes };
  /** A streamed result: called for each item as the caller reads it. */
  chunk?(item: unknown): void;
  /** The stream ended: what to record. */
  streamed?(): { output?: unknown; attrs?: SpanAttributes };
  /** Whether `value` is a stream to read item by item. */
  isStream?(value: unknown): boolean;
  /** The recorded error type for a failure (`openai.RateLimitError`). */
  errorType?(error: unknown): string | undefined;
}

/**
 * Observe an SDK call's promise without replacing it (the caller keeps the SDK's own promise type and
 * its helpers), closing `span` when it settles, or, for a stream, when the caller finishes reading it.
 */
export function observe<T>(span: Span, result: unknown, h: CallHandlers<T>): void {
  const fail = (error: unknown): void =>
    guard("closing a span", () => internals.closeSpan(span, { error, attrs: errorAttrs(h, error) }), undefined);
  const settle = (value: unknown): void =>
    guard(
      "closing a span",
      () => {
        if (h.isStream?.(value)) {
          readStream(span, value as AsyncIterable<unknown>, h, fail);
          return;
        }
        const { output, attrs } = h.done(value as T);
        internals.closeSpan(span, { output, attrs });
      },
      undefined,
    );
  if (result !== null && typeof result === "object" && typeof (result as PromiseLike<unknown>).then === "function") {
    (result as PromiseLike<unknown>).then(settle, fail);
  } else {
    settle(result);
  }
}

function errorAttrs<T>(h: CallHandlers<T>, error: unknown): SpanAttributes | undefined {
  const type = h.errorType?.(error);
  return type ? { errorType: type } : undefined;
}

/**
 * Read a stream as the caller consumes it: its async iterator is replaced on the object itself, so
 * the caller's `for await`, `tee()` and the SDK's own helpers all go through it.
 */
function readStream<T>(span: Span, stream: AsyncIterable<unknown>, h: CallHandlers<T>, fail: (e: unknown) => void): void {
  const original = (stream as { [Symbol.asyncIterator]: () => AsyncIterator<unknown> })[Symbol.asyncIterator];
  let ended = false;
  const end = (): void => {
    if (ended) return;
    ended = true;
    guard(
      "closing a span",
      () => {
        const { output, attrs } = h.streamed?.() ?? {};
        internals.closeSpan(span, { output, attrs });
      },
      undefined,
    );
  };
  Object.defineProperty(stream, Symbol.asyncIterator, {
    configurable: true,
    writable: true,
    value: function (this: unknown) {
      const it = original.call(this);
      const wrapped: AsyncIterator<unknown> = {
        async next(...args: [] | [unknown]) {
          let r: IteratorResult<unknown>;
          try {
            r = await it.next(...args);
          } catch (error) {
            if (!ended) {
              ended = true;
              fail(error);
            }
            throw error;
          }
          if (r.done) end();
          else guard("reading a stream", () => h.chunk?.(r.value), undefined);
          return r;
        },
        async return(value?: unknown) {
          end(); // the caller stopped reading: what arrived so far is the output
          return it.return ? it.return(value) : { done: true, value };
        },
        async throw(error?: unknown) {
          if (!ended) {
            ended = true;
            fail(error);
          }
          if (it.throw) return it.throw(error);
          throw error;
        },
      };
      return wrapped;
    },
  });
}

/** An SDK error's type as fiden's Python SDK records provider errors: `openai.RateLimitError`. */
export function sdkErrorType(prefix: string, error: unknown): string | undefined {
  if (!(error instanceof Error)) return undefined;
  const name = error.constructor?.name && error.constructor.name !== "Error" ? error.constructor.name : error.name;
  return name ? `${prefix}.${name}` : undefined;
}

/** `obj` without `keys` (request bodies without the tools, which are recorded apart). */
export function omit(obj: Record<string, unknown>, keys: readonly string[]): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(obj)) if (!keys.includes(k) && v !== undefined) out[k] = v;
  return out;
}

export function num(v: unknown): number | undefined {
  return typeof v === "number" && Number.isFinite(v) ? v : undefined;
}

export function parseArgs(text: unknown): unknown {
  if (typeof text !== "string") return text;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}
