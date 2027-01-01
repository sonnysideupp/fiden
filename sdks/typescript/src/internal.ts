/**
 * Small pieces every module uses: ids, the clock, and the SDK's own logger. Nothing here throws into
 * the host application.
 */

/** Wall-clock time in milliseconds since the Unix epoch, with sub-millisecond precision. */
export function now(): number {
  return performance.timeOrigin + performance.now();
}

function hex(bytes: number): string {
  const buf = new Uint8Array(bytes);
  globalThis.crypto.getRandomValues(buf);
  let out = "";
  for (const b of buf) out += b.toString(16).padStart(2, "0");
  return out;
}

/** A trace id: 32 hex characters (16 bytes), as OpenTelemetry's. */
export function newTraceId(): string {
  return hex(16);
}

/** A span id: 16 hex characters (8 bytes), as OpenTelemetry's and fiden's own. */
export function newSpanId(): string {
  return hex(8);
}

export type LogLevel = "debug" | "info" | "warn" | "error" | "silent";

const LEVELS: Record<LogLevel, number> = { debug: 10, info: 20, warn: 30, error: 40, silent: 100 };

/** Where the SDK's own messages go: a delivery failure is logged, never raised into the caller. */
export interface Logger {
  debug(message: string): void;
  info(message: string): void;
  warn(message: string): void;
  error(message: string): void;
}

let level: LogLevel = "warn";
let sink: Logger = {
  debug: (m) => console.debug(m),
  info: (m) => console.info(m),
  warn: (m) => console.warn(m),
  error: (m) => console.error(m),
};
const once = new Set<string>();

export function setLogging(options: { level?: LogLevel | undefined; logger?: Logger | undefined }): void {
  if (options.level) level = options.level;
  if (options.logger) sink = options.logger;
}

export function log(at: Exclude<LogLevel, "silent">, message: string, key?: string): void {
  if (LEVELS[at] < LEVELS[level]) return;
  if (key !== undefined) {
    if (once.has(key)) return;
    once.add(key);
  }
  try {
    sink[at](`[fiden] ${message}`);
  } catch {
    // a logger that throws must not break the application either
  }
}

/** Forget which one-time messages were shown (tests). */
export function resetLogOnce(): void {
  once.clear();
}

/** Runs `fn`; an exception from the SDK's own code is logged and `fallback` returned instead. */
export function guard<T>(what: string, fn: () => T, fallback: T): T {
  try {
    return fn();
  } catch (error) {
    log("debug", `${what} failed: ${describeError(error)}`);
    return fallback;
  }
}

export function describeError(error: unknown): string {
  if (error instanceof Error) return `${error.name}: ${error.message}`;
  return String(error);
}

export function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (value === null || typeof value !== "object") return false;
  const proto = Object.getPrototypeOf(value) as unknown;
  return proto === Object.prototype || proto === null;
}

/** The environment: `process.env` where there is one (Node, Bun, Deno's Node mode), else empty. */
export function environ(): Record<string, string | undefined> {
  const p = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  return p?.env ?? {};
}
