/**
 * Configuration: `init(options)`, with every option also readable from the environment, so a
 * deployment can be configured without a code change. Options given in code win.
 */
import { environ, type Logger, type LogLevel } from "./internal.js";
import { type BuildInfo, USER_ID_MODES, USER_ID_SALT_ENV, type UserIdMode } from "./production.js";
import { PII_KINDS, type PiiKind } from "./redact.js";
import type { SpanExporter } from "./exporters.js";

/** `fiden collect`'s default address (OTLP/HTTP's port), on this machine only. */
export const DEFAULT_ENDPOINT = "http://127.0.0.1:4318";

export interface FidenOptions {
  /**
   * Where traces go: an OTLP/HTTP endpoint such as `fiden collect` (`FIDEN_ENDPOINT`; default
   * `http://127.0.0.1:4318`). `/v1/traces` is added when the URL has no path. `false` sends nothing
   * (with `tracesFile`, or your own `exporters`).
   */
  endpoint?: string | false;
  /** Extra request headers (`FIDEN_HEADERS`, as `k=v,k2=v2`). */
  headers?: Record<string, string>;
  /** Sent as `Authorization: Bearer <key>` (`FIDEN_API_KEY`). Never logged. */
  apiKey?: string;
  /**
   * Also append each finished trace to this file in fiden's own JSONL format (`FIDEN_TRACES_FILE`),
   * the file `fd.configure("traces/prod.jsonl")` writes in Python: no collector needed.
   */
  tracesFile?: string;
  /** More exporters (your own, or `MemoryExporter` in tests). */
  exporters?: SpanExporter[];
  /** Record nothing and send nothing (`FIDEN_DISABLED=1`). Wrapped functions still run as usual. */
  disabled?: boolean;
  /** The share of traces recorded, 0 to 1 (`FIDEN_SAMPLE_RATE`; default 1). Decided once per trace. */
  sampleRate?: number;

  /** The service's name (`FIDEN_SERVICE`, `OTEL_SERVICE_NAME`). */
  service?: string;
  /** The service's release (`FIDEN_VERSION`, `SERVICE_VERSION`). */
  version?: string;
  /** `production`, `staging`, ... (`FIDEN_ENVIRONMENT`, `DEPLOYMENT_ENVIRONMENT`, `VERCEL_ENV`, ...). */
  environment?: string;
  /**
   * The build traffic runs on: `"auto"` (the default) reads the commit, branch and deploy id from the
   * environment (GitHub Actions, Vercel, Render, Heroku, Fly, Railway, CircleCI, Buildkite, ...), else
   * from the git checkout; an object gives them; `null` records none.
   */
  release?: "auto" | BuildInfo | null;

  /** How user ids are stored (`FIDEN_USER_IDS`): `hash` (the default), `keep` or `drop`. */
  userIds?: UserIdMode;
  /** The key user ids are hashed with (`FIDEN_USER_ID_SALT`; recommended: a secret per deployment). */
  userIdSalt?: string;

  /**
   * What is redacted from every recorded value before it leaves the process (`FIDEN_PII`, comma
   * separated, or `none`): any of `secret`, `email`, `card`, `ssn`, `phone`, `ip`. Default `["secret"]`.
   */
  pii?: readonly PiiKind[];
  /** Your own formats to redact, by name: `{ account: "ACC-\\d{8}" }`. */
  patterns?: Record<string, string>;
  /** Record inputs (`FIDEN_RECORD_INPUTS`; default true). */
  recordInputs?: boolean;
  /** Record outputs (`FIDEN_RECORD_OUTPUTS`; default true). */
  recordOutputs?: boolean;
  /** Longest string kept in a recorded value (default 20,000, as fiden's Python codec). */
  maxStringLength?: number;

  /** How often queued spans are sent, in ms (default 1000). */
  flushIntervalMs?: number;
  /** Spans per request at most (default 512). */
  maxBatchSize?: number;
  /** Spans held at most while the endpoint is unreachable; newer ones are dropped and counted (default 20,000). */
  maxQueueSize?: number;
  /** One request's timeout, in ms (default 10,000). */
  timeoutMs?: number;
  /** Retries of a request that failed with 408, 429, 5xx or a network error (default 3). */
  maxRetries?: number;
  /** Send what is queued when the process is about to exit (default true). */
  flushOnExit?: boolean;
  /** The `fetch` to send with (default `globalThis.fetch`). */
  fetch?: typeof fetch;

  /** The SDK's own messages (`FIDEN_LOG_LEVEL`; `FIDEN_DEBUG=1` is `debug`). Default `warn`. */
  logLevel?: LogLevel;
  logger?: Logger;
}

export interface Config {
  endpoint: string | undefined; // the full /v1/traces URL, or undefined for none
  headers: Record<string, string>;
  tracesFile: string | undefined;
  exporters: SpanExporter[];
  disabled: boolean;
  sampleRate: number;
  service: string | undefined;
  version: string | undefined;
  environment: string | undefined;
  release: "auto" | BuildInfo | null;
  userIds: UserIdMode;
  userIdSalt: string | undefined;
  pii: PiiKind[];
  patterns: Record<string, string>;
  recordInputs: boolean;
  recordOutputs: boolean;
  maxStringLength: number;
  flushIntervalMs: number;
  maxBatchSize: number;
  maxQueueSize: number;
  timeoutMs: number;
  maxRetries: number;
  flushOnExit: boolean;
  fetch: typeof fetch | undefined;
  logLevel: LogLevel;
  logger: Logger | undefined;
}

function bool(v: string | undefined): boolean | undefined {
  if (v === undefined) return undefined;
  const t = v.trim().toLowerCase();
  if (["1", "true", "yes", "on"].includes(t)) return true;
  if (["0", "false", "no", "off", ""].includes(t)) return false;
  return undefined;
}

function num(v: string | undefined): number | undefined {
  if (v === undefined || v.trim() === "") return undefined;
  const x = Number(v);
  return Number.isFinite(x) ? x : undefined;
}

/** `k=v,k2=v2` (values URL-decoded), as OTEL_EXPORTER_OTLP_HEADERS. */
export function parseHeaders(text: string | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  for (const part of (text ?? "").split(",")) {
    const at = part.indexOf("=");
    if (at <= 0) continue;
    const k = part.slice(0, at).trim();
    const raw = part.slice(at + 1).trim();
    let v = raw;
    try {
      v = decodeURIComponent(raw);
    } catch {
      // not URL-encoded: kept as it is
    }
    if (k) out[k] = v;
  }
  return out;
}

/** The OTLP traces URL for an endpoint: `/v1/traces` added when it has no path. */
export function tracesUrl(endpoint: string): string {
  const u = new URL(endpoint);
  if (u.protocol !== "http:" && u.protocol !== "https:") {
    throw new Error(`fiden sends traces over http or https, not ${u.protocol}`);
  }
  if (u.pathname === "" || u.pathname === "/") u.pathname = "/v1/traces";
  return u.toString();
}

function piiFrom(text: string | undefined): PiiKind[] | undefined {
  if (text === undefined) return undefined;
  const t = text.trim().toLowerCase();
  if (t === "none" || t === "off" || t === "") return [];
  if (t === "all") return [...PII_KINDS];
  return t.split(",").map((k) => k.trim()).filter(Boolean) as PiiKind[];
}

function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

export function resolveConfig(options: FidenOptions = {}, env = environ()): Config {
  const e = (k: string): string | undefined => {
    const v = env[k];
    return v === undefined || v.trim() === "" ? undefined : v.trim();
  };
  const endpointOpt = options.endpoint ?? e("FIDEN_ENDPOINT") ?? DEFAULT_ENDPOINT;
  const headers = { ...parseHeaders(e("FIDEN_HEADERS")), ...(options.headers ?? {}) };
  const apiKey = options.apiKey ?? e("FIDEN_API_KEY");
  if (apiKey) headers["authorization"] = `Bearer ${apiKey}`;
  const userIds = (options.userIds ?? e("FIDEN_USER_IDS") ?? "hash") as UserIdMode;
  if (!USER_ID_MODES.includes(userIds)) {
    throw new Error(`userIds must be one of ${USER_ID_MODES.join(", ")}, not ${JSON.stringify(userIds)}`);
  }
  const debug = bool(e("FIDEN_DEBUG"));
  const logLevel = options.logLevel ?? (e("FIDEN_LOG_LEVEL") as LogLevel | undefined) ?? (debug ? "debug" : "warn");
  return {
    endpoint: endpointOpt === false || endpointOpt === "none" ? undefined : tracesUrl(endpointOpt),
    headers,
    tracesFile: options.tracesFile ?? e("FIDEN_TRACES_FILE"),
    exporters: options.exporters ?? [],
    disabled: options.disabled ?? bool(e("FIDEN_DISABLED")) ?? false,
    sampleRate: clamp(options.sampleRate ?? num(e("FIDEN_SAMPLE_RATE")) ?? 1, 0, 1),
    service: options.service,
    version: options.version,
    environment: options.environment,
    release: options.release === undefined ? "auto" : options.release,
    userIds,
    userIdSalt: options.userIdSalt ?? e(USER_ID_SALT_ENV),
    pii: [...(options.pii ?? piiFrom(e("FIDEN_PII")) ?? ["secret"])],
    patterns: options.patterns ?? {},
    recordInputs: options.recordInputs ?? bool(e("FIDEN_RECORD_INPUTS")) ?? true,
    recordOutputs: options.recordOutputs ?? bool(e("FIDEN_RECORD_OUTPUTS")) ?? true,
    maxStringLength: Math.max(16, options.maxStringLength ?? 20_000),
    flushIntervalMs: Math.max(10, options.flushIntervalMs ?? 1000),
    maxBatchSize: Math.max(1, options.maxBatchSize ?? 512),
    maxQueueSize: Math.max(1, options.maxQueueSize ?? 20_000),
    timeoutMs: Math.max(100, options.timeoutMs ?? 10_000),
    maxRetries: Math.max(0, options.maxRetries ?? 3),
    flushOnExit: options.flushOnExit ?? true,
    fetch: options.fetch,
    logLevel,
    logger: options.logger,
  };
}
