/**
 * Live tracing: every span sent to `fiden ui` the moment it starts and ends, and a model's streamed
 * text as it arrives, so a run can be watched while it happens. The same protocol and the same
 * switch as fiden's Python SDK (`fiden.tracing.live`).
 *
 * Off unless asked for: set `FIDEN_LIVE` to the address `fiden ui` prints (it is read when the first
 * trace starts), or call `enableLive(url)`:
 *
 *     FIDEN_LIVE=http://127.0.0.1:4318 node agent.js
 *
 * Inside a model call that streams, `streamText(chunk)` shows each chunk on that span as it arrives
 * (the OpenAI and Anthropic wrappers and the AI SDK integration do it for you). The recorded trace is
 * not changed by any of this: it goes where it always went, whole, when the run ends.
 *
 * Sending never slows or breaks the agent. Events go on a bounded queue that is posted in batches in
 * the background (`POST {url}/v1/live`, JSON `{"events": [...]}`); when the queue is full, or
 * `fiden ui` is not running, events are dropped and counted (`dropped`), and the run goes on. Only a
 * loopback address is accepted: nothing is sent off the machine.
 */
import { environ, log } from "./internal.js";
import type { Span, Trace } from "./span.js";

export const LIVE_ENV = "FIDEN_LIVE";
export const LIVE_PATH = "/v1/live";
const BATCH = 256; // events per POST, at most
const QUEUE = 20_000; // events waiting, at most: past it they are dropped
const RETRY_MS = 2_000; // after a failed POST, events are dropped (not queued) for this long
const LOOPBACK = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

/** `url` without a trailing slash (or `/v1/live`); throws when it is not an http URL on this machine. */
export function liveUrl(url: string): string {
  let u: URL;
  try {
    u = new URL(url.trim());
  } catch {
    throw new Error(`${LIVE_ENV} must be an http:// address on this machine, like http://127.0.0.1:4318`);
  }
  if (u.protocol !== "http:" || !u.hostname) {
    throw new Error(`${LIVE_ENV} must be an http:// address on this machine, like http://127.0.0.1:4318`);
  }
  const host = u.hostname.toLowerCase();
  if (!LOOPBACK.has(host) && !host.startsWith("127.")) {
    throw new Error(`${LIVE_ENV}: ${u.hostname} is not this machine; fiden ui only listens on 127.0.0.1`);
  }
  let path = u.pathname.replace(/\/+$/, "");
  if (path.endsWith(LIVE_PATH)) path = path.slice(0, -LIVE_PATH.length);
  return `http://${u.host}${path}`;
}

type Event = Record<string, unknown>;

/** Posts live events to a `fiden ui` in the background. `send` never blocks and never throws. */
export class LiveSender {
  readonly url: string;
  sent = 0;
  dropped = 0;
  private queue: Event[] = [];
  private downUntil = 0;
  private posting: Promise<void> | undefined;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private readonly fetchImpl: typeof fetch;
  private readonly timeoutMs: number;

  constructor(url: string, options: { timeoutMs?: number; fetch?: typeof fetch } = {}) {
    this.url = liveUrl(url);
    this.timeoutMs = options.timeoutMs ?? 2_000;
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  /** Events waiting to be posted. */
  get pending(): number {
    return this.queue.length;
  }

  send(event: Event): void {
    if (Date.now() < this.downUntil || this.queue.length >= QUEUE) {
      this.dropped++;
      return;
    }
    this.queue.push(event);
    this.schedule();
  }

  private schedule(): void {
    if (this.timer || this.posting) return;
    // the next turn of the event loop: a burst of events (a span's start and its children) goes in one POST
    this.timer = setTimeout(() => {
      this.timer = undefined;
      void this.drain();
    }, 0);
    (this.timer as { unref?: () => void }).unref?.();
  }

  private drain(): Promise<void> {
    if (this.posting) return this.posting;
    this.posting = (async () => {
      while (this.queue.length) {
        const batch = this.queue.splice(0, BATCH);
        await this.post(batch);
      }
    })().finally(() => {
      this.posting = undefined;
    });
    return this.posting;
  }

  private async post(batch: Event[]): Promise<void> {
    if (Date.now() < this.downUntil) {
      this.dropped += batch.length;
      return;
    }
    let body: string;
    try {
      body = JSON.stringify({ events: batch });
    } catch {
      this.dropped += batch.length;
      return;
    }
    try {
      const res = await this.fetchImpl(this.url + LIVE_PATH, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body,
        signal: AbortSignal.timeout(this.timeoutMs),
      });
      await res.arrayBuffer().catch(() => undefined);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      this.sent += batch.length;
    } catch {
      this.dropped += batch.length;
      this.downUntil = Date.now() + RETRY_MS;
      this.dropped += this.queue.splice(0).length; // fiden ui is not there: drop, do not pile up
    }
  }

  /** Wait up to `timeoutMs` for queued events to be posted. True when none are left. */
  async flush(timeoutMs = 2_000): Promise<boolean> {
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = undefined;
    }
    let timer: ReturnType<typeof setTimeout> | undefined;
    const late = new Promise<void>((resolve) => {
      timer = setTimeout(resolve, timeoutMs);
      (timer as { unref?: () => void }).unref?.();
    });
    await Promise.race([this.drain(), late]);
    clearTimeout(timer);
    return this.queue.length === 0 && !this.posting;
  }

  close(): Promise<boolean> {
    return this.flush();
  }
}

// -- the process's sender ------------------------------------------------------------------------------

interface LiveState {
  sender: LiveSender | undefined;
  checked: boolean;
  hooked: boolean;
}

const KEY = Symbol.for("fiden.sdk.live.v1");

function st(): LiveState {
  const g = globalThis as unknown as Record<symbol, LiveState | undefined>;
  return (g[KEY] ??= { sender: undefined, checked: false, hooked: false });
}

function hookExit(): void {
  const s = st();
  const p = (globalThis as { process?: NodeJS.Process }).process;
  if (s.hooked || !p?.on) return;
  s.hooked = true;
  let rounds = 0;
  // a short script's last spans still reach the page (once the event loop is empty, a few tries at most)
  p.on("beforeExit", () => {
    const sender = st().sender;
    if (!sender?.pending || rounds >= 3) return;
    rounds++;
    void sender.flush(1_000);
  });
}

/** Send live events to the `fiden ui` at `url` (default: `FIDEN_LIVE`). Throws on an address off this machine. */
export function enableLive(url?: string, options: { fetch?: typeof fetch } = {}): LiveSender {
  const target = url || environ()[LIVE_ENV] || "";
  if (!target) throw new Error(`give the address fiden ui printed, or set ${LIVE_ENV}`);
  const s = st();
  const sender = new LiveSender(target, options);
  void s.sender?.close();
  s.sender = sender;
  s.checked = true;
  hookExit();
  return sender;
}

/** Stop sending live events. */
export function disableLive(): void {
  const s = st();
  void s.sender?.close();
  s.sender = undefined;
  s.checked = true;
}

/** The active sender; the first call reads `FIDEN_LIVE`. */
export function liveSender(): LiveSender | undefined {
  const s = st();
  if (s.checked) return s.sender;
  s.checked = true;
  const url = (environ()[LIVE_ENV] ?? "").trim();
  if (url) {
    try {
      s.sender = new LiveSender(url);
      hookExit();
    } catch (error) {
      log("warn", `live tracing off: ${(error as Error).message}`, "live-off");
    }
  }
  return s.sender;
}

/** @internal Forget the sender and read `FIDEN_LIVE` again on next use (tests). */
export function resetLive(): void {
  const s = st();
  s.sender = undefined;
  s.checked = false;
}

// -- what the recorder sends -----------------------------------------------------------------------------

function safe(fn: () => void): void {
  try {
    fn();
  } catch {
    // live tracing never breaks a run
  }
}

export function traceStarted(t: Trace): void {
  const s = liveSender();
  if (!s || !t.recording) return;
  safe(() => {
    const d = t.toDict();
    s.send({
      type: "trace",
      trace: { trace_id: d["trace_id"], name: d["name"], inputs: d["inputs"], start: d["start"], case_id: d["case_id"], meta: d["meta"] },
    });
  });
}

/** A span started, or ended (its `end` is set). The root of a run is the run, not a span: not sent. */
export function spanEvent(t: Trace, span: Span): void {
  const s = liveSender();
  if (!s || !t.recording) return;
  safe(() => {
    const d = t.spanDict(span, true);
    if (d) s.send({ type: "span", trace_id: t.traceId, span: d });
  });
}

export function traceEnded(t: Trace): void {
  const s = liveSender();
  if (!s || !t.recording) return;
  safe(() => s.send({ type: "end", trace: t.toDict() }));
}

/** @internal The next chunk of `span`'s streamed reply. */
export function delta(span: Span, text: string): void {
  const s = liveSender();
  if (!s || !text || !span.trace.recording || span.ended) return;
  const r = span.trace.redactor;
  safe(() => s.send({ type: "delta", trace_id: span.trace.traceId, span_id: span.spanId, text: r ? r.redact(String(text)) : String(text) }));
}
