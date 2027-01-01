/**
 * Where finished spans go. Each exporter is told when a span ends (the root last) and when a trace
 * ends. None of them throws into the application or blocks it: sending happens in the background, a
 * delivery problem is logged, and a full queue drops new spans (counted) rather than growing without
 * bound.
 */
import { appendFile, mkdir, stat } from "node:fs/promises";
import { dirname, extname, join } from "node:path";
import { promisify } from "node:util";
import { gzip as gzipCallback } from "node:zlib";
import { describeError, log } from "./internal.js";
import { exportRequest, type KeyValue, type OtlpSpan, toOtlpSpan } from "./otlp.js";
import type { Span, Trace } from "./span.js";

const gzip = promisify(gzipCallback);

export interface SpanExporter {
  /** A span of a recorded, exported trace ended (the trace's root ends last). */
  onSpanEnd?(span: Span, trace: Trace): void;
  /** A recorded, exported trace's root ended. */
  onTraceEnd?(trace: Trace): void;
  /** Send everything queued; resolves when done or given up (never rejects). */
  flush?(): Promise<void>;
  /** Flush, then stop. */
  shutdown?(): Promise<void>;
}

// -- OTLP/HTTP --------------------------------------------------------------------------------------

/** HTTP statuses a batch is sent again for: rate limited, or the server's (or a gateway's) failure. */
export const RETRY_STATUSES = new Set([408, 429, 500, 502, 503, 504, 529]);
const MAX_RETRY_AFTER_MS = 30_000;
const GZIP_OVER = 64 * 1024; // bytes: smaller bodies are sent as they are

export interface OtlpExporterOptions {
  url: string;
  headers?: Record<string, string>;
  resource: KeyValue[];
  sdkVersion: string;
  flushIntervalMs?: number;
  maxBatchSize?: number;
  maxQueueSize?: number;
  timeoutMs?: number;
  maxRetries?: number;
  fetch?: typeof fetch;
}

interface Pending {
  span: Span;
  trace: Trace;
}

/** How long a response asks to wait: `retry-after-ms`, else `retry-after` in seconds or as an HTTP date. */
export function retryAfterMs(headers: Headers, nowMs: number = Date.now()): number | undefined {
  const ms = Number(headers.get("retry-after-ms"));
  if (headers.has("retry-after-ms") && Number.isFinite(ms) && ms >= 0) return ms;
  const value = headers.get("retry-after");
  if (value === null) return undefined;
  const s = Number(value.trim());
  if (value.trim() !== "" && Number.isFinite(s)) return s >= 0 ? s * 1000 : undefined;
  const when = Date.parse(value);
  return Number.isFinite(when) ? Math.max(0, when - nowMs) : undefined;
}

/**
 * Sends spans as OTLP/JSON to an OTLP/HTTP endpoint (`fiden collect`, or any OpenTelemetry
 * collector), in batches. Spans are converted when they are sent, so feedback given just after a
 * trace ends still reaches its root span. 408, 429, 5xx and network errors are retried with backoff
 * (honoring Retry-After, at most 30 s; a 429 or 503 pauses all sending); any other refusal drops the
 * batch and says why once.
 */
export class OtlpExporter implements SpanExporter {
  readonly url: string;
  private readonly queue: Pending[] = [];
  private readonly headers: Record<string, string>;
  private readonly fetchFn: typeof fetch | undefined;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private sending: Promise<void> | undefined;
  private pausedUntil = 0;
  private stopped = false;
  /** Spans dropped: queue full, refused, or out of retries. */
  dropped = 0;
  /** Spans the endpoint accepted. */
  sent = 0;

  constructor(private readonly options: OtlpExporterOptions) {
    this.url = options.url;
    this.headers = { "content-type": "application/json", ...(options.headers ?? {}) };
    this.fetchFn = options.fetch;
  }

  private get maxBatch(): number {
    return this.options.maxBatchSize ?? 512;
  }

  onSpanEnd(span: Span, trace: Trace): void {
    if (this.stopped) return;
    if (this.queue.length >= (this.options.maxQueueSize ?? 20_000)) {
      this.dropped++;
      log("warn", `the span queue is full (${this.queue.length} spans): new spans are dropped until ${this.url} takes them`, "queue-full");
      return;
    }
    this.queue.push({ span, trace });
    if (this.queue.length >= this.maxBatch) this.schedule(0);
    else this.schedule(this.options.flushIntervalMs ?? 1000);
  }

  private schedule(delayMs: number): void {
    if (this.stopped || this.sending) return;
    const wait = Math.max(delayMs, this.pausedUntil - Date.now());
    if (this.timer !== undefined) {
      if (wait > 0) return; // a send is already scheduled
      clearTimeout(this.timer);
    }
    this.timer = setTimeout(() => {
      this.timer = undefined;
      void this.drain(false);
    }, wait);
    unref(this.timer);
  }

  /** Sends queued batches until the queue is empty or a batch has to wait (retry, pause). */
  private drain(finalFlush: boolean): Promise<void> {
    if (this.sending) return this.sending;
    this.sending = (async () => {
      try {
        while (this.queue.length) {
          const wait = this.pausedUntil - Date.now();
          if (wait > 0 && !finalFlush) break;
          if (wait > 0) await sleep(Math.min(wait, MAX_RETRY_AFTER_MS));
          const batch = this.queue.splice(0, this.maxBatch);
          const ok = await this.sendBatch(batch, finalFlush);
          if (!ok) break;
        }
      } catch (error) {
        log("debug", `sending spans failed: ${describeError(error)}`);
      } finally {
        this.sending = undefined;
      }
      if (this.queue.length && !this.stopped && !finalFlush) this.schedule(this.options.flushIntervalMs ?? 1000);
    })();
    return this.sending;
  }

  /** One batch, with its retries. False when it is put back to wait for a pause to end. */
  private async sendBatch(batch: Pending[], finalFlush: boolean): Promise<boolean> {
    let spans: OtlpSpan[];
    try {
      spans = batch.map(({ span, trace }) => toOtlpSpan(span, trace));
    } catch (error) {
      this.dropped += batch.length;
      log("warn", `spans could not be converted and were dropped: ${describeError(error)}`, "convert");
      return true;
    }
    const json = JSON.stringify(exportRequest(this.options.resource, spans, this.options.sdkVersion));
    let body: BodyInit = json;
    const headers: Record<string, string> = { ...this.headers };
    if (json.length > GZIP_OVER) {
      body = new Uint8Array(await gzip(json));
      headers["content-encoding"] = "gzip";
    }
    const retries = finalFlush ? 0 : (this.options.maxRetries ?? 3);
    for (let attempt = 0; ; attempt++) {
      const f = this.fetchFn ?? globalThis.fetch;
      let status: number | undefined;
      let wait: number | undefined;
      let reason: string;
      try {
        const res = await f(this.url, {
          method: "POST",
          headers,
          body,
          signal: AbortSignal.timeout(this.options.timeoutMs ?? 10_000),
        });
        status = res.status;
        const text = await res.text().catch(() => "");
        if (res.ok) {
          this.accepted(spans.length, text);
          return true;
        }
        wait = retryAfterMs(res.headers);
        reason = `HTTP ${res.status}${detail(text)}`;
        if ((res.status === 429 || res.status === 503) && wait !== undefined) {
          this.pausedUntil = Date.now() + Math.min(wait, MAX_RETRY_AFTER_MS); // pauses all sending
        }
        if (!RETRY_STATUSES.has(res.status)) {
          this.dropped += spans.length;
          log("warn", `${this.url} refused ${spans.length} spans (${reason}); they were dropped`, `refused-${res.status}`);
          return true;
        }
      } catch (error) {
        reason = describeNetwork(error);
        if (reason.includes("ECONNREFUSED")) {
          log("warn", `nothing is listening at ${this.url}: start \`fiden collect\` there, or set FIDEN_ENDPOINT`, "refused");
        }
      }
      if (attempt >= retries) {
        this.dropped += spans.length;
        log("warn", `could not send ${spans.length} spans to ${this.url} (${reason}); they were dropped`, `gave-up-${status ?? "network"}`);
        return true;
      }
      const backoff = Math.min(30_000, 1000 * 2 ** attempt) * (0.5 + Math.random() / 2);
      const delay = Math.min(MAX_RETRY_AFTER_MS, Math.max(backoff, wait ?? 0));
      log("debug", `sending spans: ${reason}; retrying in ${Math.round(delay)} ms`);
      await sleep(delay);
      if (this.stopped && !finalFlush) return true;
    }
  }

  private accepted(n: number, text: string): void {
    let rejected = 0;
    try {
      const body = JSON.parse(text || "{}") as { partialSuccess?: { rejectedSpans?: string | number; errorMessage?: string } };
      rejected = Number(body.partialSuccess?.rejectedSpans ?? 0) || 0;
      if (rejected) {
        log("warn", `${this.url} kept ${n - rejected} of ${n} spans: ${body.partialSuccess?.errorMessage ?? "partial success"}`, "partial");
      }
    } catch {
      // a body that is not JSON: the status said it was accepted
    }
    this.sent += n - rejected;
    this.dropped += rejected;
  }

  get pending(): number {
    return this.queue.length;
  }

  async flush(): Promise<void> {
    if (this.timer !== undefined) {
      clearTimeout(this.timer);
      this.timer = undefined;
    }
    if (this.sending) await this.sending;
    await this.drain(false);
    if (this.queue.length && !this.stopped) this.schedule(this.options.flushIntervalMs ?? 1000);
  }

  /** Sends what is queued, each batch tried once (the process is exiting: no retry waits). */
  async flushFinal(): Promise<void> {
    if (this.timer !== undefined) {
      clearTimeout(this.timer);
      this.timer = undefined;
    }
    if (this.sending) await this.sending;
    await this.drain(true);
  }

  async shutdown(): Promise<void> {
    await this.flush();
    this.stopped = true;
    if (this.timer !== undefined) clearTimeout(this.timer);
  }
}

function detail(text: string): string {
  try {
    const body = JSON.parse(text) as { error?: unknown; message?: unknown };
    const m = body.error ?? body.message;
    return typeof m === "string" && m ? `: ${m.slice(0, 300)}` : "";
  } catch {
    return text && !text.trimStart().startsWith("<") ? `: ${text.slice(0, 300)}` : "";
  }
}

function describeNetwork(error: unknown): string {
  const cause = (error as { cause?: { code?: string; message?: string } } | undefined)?.cause;
  if (cause?.code) return `${cause.code}${cause.message ? `: ${cause.message}` : ""}`;
  if (error instanceof Error && error.name === "TimeoutError") return "timed out";
  return describeError(error);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    const t = setTimeout(resolve, ms);
    unref(t);
  });
}

function unref(timer: unknown): void {
  (timer as { unref?: () => void }).unref?.();
}

// -- fiden's own JSONL ------------------------------------------------------------------------------

/**
 * Appends each finished trace to a JSONL file in fiden's own format (`fiden.tracing.store.TraceStore`):
 * a path with no extension, or an existing directory, holds `traces.jsonl`, as in Python.
 */
export class FileExporter implements SpanExporter {
  private chain: Promise<void> = Promise.resolve();
  private resolved: Promise<string> | undefined;
  written = 0;

  constructor(readonly path: string) {}

  private target(): Promise<string> {
    this.resolved ??= (async () => {
      let p = this.path;
      const isDir = await stat(p).then((s) => s.isDirectory(), () => false);
      if (isDir || extname(p) === "") p = join(p, "traces.jsonl");
      await mkdir(dirname(p), { recursive: true });
      return p;
    })();
    return this.resolved;
  }

  onTraceEnd(trace: Trace): void {
    let line: string;
    try {
      line = JSON.stringify(trace.toDict()) + "\n";
    } catch (error) {
      log("warn", `a trace could not be written: ${describeError(error)}`, "file-convert");
      return;
    }
    this.chain = this.chain
      .then(async () => {
        await appendFile(await this.target(), line, "utf8");
        this.written++;
      })
      .catch((error: unknown) => {
        this.resolved = undefined;
        log("warn", `could not write traces to ${this.path}: ${describeError(error)}`, "file-write");
      });
  }

  flush(): Promise<void> {
    return this.chain;
  }

  shutdown(): Promise<void> {
    return this.chain;
  }
}

// -- in memory --------------------------------------------------------------------------------------

/** Keeps finished traces in memory: for tests, and for handing a run's trace back (fiden's HTTP runs). */
export class MemoryExporter implements SpanExporter {
  readonly traces: Trace[] = [];
  readonly spans: Span[] = [];

  onSpanEnd(span: Span): void {
    this.spans.push(span);
  }

  onTraceEnd(trace: Trace): void {
    this.traces.push(trace);
  }

  /** The finished traces in fiden's own format (as the JSONL file holds them). */
  dicts(): Array<Record<string, unknown>> {
    return this.traces.map((t) => t.toDict());
  }

  clear(): void {
    this.traces.length = 0;
    this.spans.length = 0;
  }
}
