/**
 * Let fiden run your TypeScript agent: `fiden eval`, `gate`, `optimize` and `blame` call it over
 * HTTP, with a test case's inputs and the config to run it with.
 *
 * This implements both of fiden's HTTP clients: `fd.http_agent(url)` in a project (the contract
 * Raindrop Workshop's replay servers use too: `GET <url>/health`, `POST <url>/replay`), and the
 * `http` project template (`fiden init --template http`, which posts to `AGENT_URL`). Either way:
 *
 *     POST   {"input": {...}, "config": {...}, ...}   header X-Fiden-Test: <FIDEN_TEST_SECRET>
 *     -> 200 {"output": ..., "steps": [{"tool", "input", "output", "error"}], "trace": {...}}
 *
 * `steps` are the tool calls the run made (so a judge can check the agent's actions, not only its
 * words), read from the run's trace; `trace` is the whole run in fiden's own trace format. The run is
 * recorded but never sent to your production traces: fiden keeps its own runs apart.
 *
 *     import { serve } from "fiden/server";
 *
 *     await serve(async (input, config) => runAgent(input.question, config), { port: 8000 });
 *     // fd.http_agent("http://127.0.0.1:8000"), or AGENT_URL=http://127.0.0.1:8000/agent
 *
 * Or mount the handler in your own server: `fidenHandler(fn)` is a fetch-style `(Request) =>
 * Response` (Next.js route handlers, Hono, Bun, Deno), `fidenNodeHandler(fn)` a Node
 * `(req, res)` listener (node:http, Express).
 *
 * The config override is for test environments only: requests must carry the shared secret
 * (`FIDEN_TEST_SECRET`, or `secret`). Without one configured, only `serve` on a loopback address
 * answers (this machine only); a mounted handler refuses unless `allowWithoutSecret` is set.
 */
import { timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { environ } from "./internal.js";
import type { Trace } from "./span.js";
import { trace } from "./tracing.js";
import { capture, type Json } from "./values.js";

/** The HTTP run contract's version, answered on GET. */
export const PROTOCOL = "fiden-http-run/1";
const MAX_BODY = 10 * 1024 * 1024;

export interface RunContext {
  /** The run's trace (its id, and the spans recorded so far). */
  trace: Trace;
  /** The request's headers, lower-cased. */
  headers: Record<string, string>;
}

/** Runs the agent once: the case's inputs and the config fiden is trying. Its return value is the output. */
export type AgentRun = (input: Record<string, unknown>, config: Record<string, unknown>, context: RunContext) => unknown;

export interface HandlerOptions {
  /** The shared secret requests must carry in `X-Fiden-Test` (default: `FIDEN_TEST_SECRET`). */
  secret?: string;
  /** Answer requests without a secret configured (only for a server nobody else can reach). */
  allowWithoutSecret?: boolean;
  /** The run's trace name (default `run`). */
  name?: string;
}

export interface Reply {
  status: number;
  body: Record<string, unknown>;
}

interface Step {
  tool: string;
  input: Json;
  output: Json;
  error: string | null;
}

/** The tool calls of a finished run, in the order they started (the contract's `steps`). */
export function steps(t: Trace): Step[] {
  return t.spans
    .filter((s) => s.kind === "tool")
    .sort((a, b) => a.start - b.start)
    .map((s) => ({ tool: s.name, input: s.inputs, output: s.output, error: s.error ?? null }));
}

function secretOf(options: HandlerOptions): string | undefined {
  const s = options.secret ?? environ()["FIDEN_TEST_SECRET"];
  return s ? s : undefined;
}

function sameSecret(given: string | undefined, expected: string): boolean {
  if (given === undefined) return false;
  const a = Buffer.from(given);
  const b = Buffer.from(expected);
  return a.length === b.length && timingSafeEqual(a, b);
}

/**
 * The contract, independent of any server: a request's method, headers and body text in, the reply
 * out. Never throws: the agent's own failure is a 500 carrying the error, the steps and the trace.
 */
export async function handleRun(
  run: AgentRun,
  request: { method: string; headers: Record<string, string>; body: string },
  options: HandlerOptions & { loopback?: boolean } = {},
): Promise<Reply> {
  const method = request.method.toUpperCase();
  if (method === "GET") {
    return { status: 200, body: { ok: true, protocol: PROTOCOL, ...(options.name ? { eventName: options.name } : {}) } };
  }
  if (method !== "POST") return { status: 405, body: { error: "POST a run: {\"input\": {...}, \"config\": {...}}" } };
  const secret = secretOf(options);
  if (secret !== undefined) {
    if (!sameSecret(request.headers["x-fiden-test"], secret)) {
      return { status: 403, body: { error: "the X-Fiden-Test header does not match FIDEN_TEST_SECRET" } };
    }
  } else if (!options.allowWithoutSecret && !options.loopback) {
    return {
      status: 403,
      body: { error: "set FIDEN_TEST_SECRET here and where fiden runs (a config override is for test environments only)" },
    };
  }
  const type = (request.headers["content-type"] ?? "").split(";")[0]?.trim().toLowerCase();
  if (type !== "application/json") return { status: 415, body: { error: "send application/json" } };
  let doc: unknown;
  try {
    doc = JSON.parse(request.body || "{}");
  } catch {
    return { status: 400, body: { error: "the body is not JSON" } };
  }
  if (doc === null || typeof doc !== "object" || Array.isArray(doc)) {
    return { status: 400, body: { error: "the body is an object: {\"input\": {...}, \"config\": {...}}" } };
  }
  const input = (doc as { input?: unknown }).input ?? {};
  const config = (doc as { config?: unknown }).config ?? {};
  if (typeof input !== "object" || input === null || Array.isArray(input)) return { status: 400, body: { error: "input is an object" } };
  if (typeof config !== "object" || config === null || Array.isArray(config)) return { status: 400, body: { error: "config is an object" } };

  let recorded: Trace | undefined;
  try {
    const output = await trace(
      options.name ?? "run",
      { inputs: input, export: false, meta: { config } },
      async (t) => {
        recorded = t;
        return run(input as Record<string, unknown>, config as Record<string, unknown>, { trace: t, headers: request.headers });
      },
    );
    const t = recorded;
    return {
      status: 200,
      body: { output: capture(output), steps: t ? steps(t) : [], ...(t ? { trace: t.toDict() } : {}) },
    };
  } catch (error) {
    const t = recorded;
    const message = error instanceof Error ? `${error.constructor?.name ?? error.name}: ${error.message}` : String(error);
    return { status: 500, body: { error: message, steps: t ? steps(t) : [], ...(t ? { trace: t.toDict() } : {}) } };
  }
}

function lowerHeaders(h: Headers | IncomingMessage["headers"]): Record<string, string> {
  const out: Record<string, string> = {};
  if (typeof (h as Headers).forEach === "function" && typeof (h as Headers).get === "function") {
    (h as Headers).forEach((v, k) => {
      out[k.toLowerCase()] = v;
    });
    return out;
  }
  for (const [k, v] of Object.entries(h as IncomingMessage["headers"])) {
    if (v !== undefined) out[k.toLowerCase()] = Array.isArray(v) ? v.join(", ") : v;
  }
  return out;
}

/** A fetch-style handler, `(Request) => Promise<Response>` (Next.js route handlers, Hono, Bun, Deno). */
export function fidenHandler(run: AgentRun, options: HandlerOptions = {}): (request: Request) => Promise<Response> {
  return async (request) => {
    let body: string;
    try {
      body = await request.text();
    } catch {
      body = "";
    }
    if (body.length > MAX_BODY) return Response.json({ error: "the body is too large" }, { status: 413 });
    const reply = await handleRun(run, { method: request.method, headers: lowerHeaders(request.headers), body }, options);
    return Response.json(reply.body, { status: reply.status });
  };
}

function isLoopback(address: string | undefined): boolean {
  if (!address) return false;
  return address === "::1" || address.startsWith("127.") || address === "::ffff:127.0.0.1" || address === "localhost";
}

/** A Node `(req, res)` listener (node:http, Express). */
export function fidenNodeHandler(
  run: AgentRun,
  options: HandlerOptions = {},
): (req: IncomingMessage, res: ServerResponse) => void {
  return (req, res) => {
    const chunks: Buffer[] = [];
    let size = 0;
    let refused = false;
    const send = (status: number, body: Record<string, unknown>): void => {
      if (res.headersSent) return;
      const data = JSON.stringify(body);
      res.writeHead(status, { "content-type": "application/json", "content-length": Buffer.byteLength(data) });
      res.end(data);
    };
    req.on("data", (c: Buffer) => {
      size += c.length;
      if (size > MAX_BODY && !refused) {
        refused = true;
        send(413, { error: "the body is too large" });
        req.destroy();
        return;
      }
      if (!refused) chunks.push(c);
    });
    req.on("end", () => {
      if (refused) return;
      const loopback = isLoopback(req.socket.localAddress) && isLoopback(req.socket.remoteAddress);
      void handleRun(
        run,
        { method: req.method ?? "GET", headers: lowerHeaders(req.headers), body: Buffer.concat(chunks).toString("utf8") },
        { ...options, loopback: options.allowWithoutSecret || loopback },
      ).then((r) => send(r.status, r.body));
    });
    req.on("error", () => send(400, { error: "the request could not be read" }));
  };
}

export interface ServeOptions extends HandlerOptions {
  /** The port (default 8000; 0 picks a free one). */
  port?: number;
  /** The address to listen on (default 127.0.0.1: this machine only). */
  host?: string;
  /** The path the http template posts runs to (default `/agent`, as its AGENT_URL). */
  path?: string;
}

/** The routes `fd.http_agent(url)` uses, besides the template's path. */
const HTTP_AGENT_ROUTES = ["/health", "/replay"];

/**
 * Serve the contract. Resolves once listening, with `url`, the template's AGENT_URL, and `origin`,
 * the URL `fd.http_agent` takes (it calls `GET /health` and `POST /replay` there).
 */
export async function serve(run: AgentRun, options: ServeOptions = {}): Promise<{ url: string; origin: string; server: Server; close: () => Promise<void> }> {
  const path = options.path ?? "/agent";
  const handler = fidenNodeHandler(run, options);
  const routes = new Set([path, ...HTTP_AGENT_ROUTES].map((p) => p.replace(/\/+$/, "")));
  const server = createServer((req, res) => {
    const url = new URL(req.url ?? "/", "http://localhost");
    if (!routes.has(url.pathname.replace(/\/+$/, ""))) {
      const data = JSON.stringify({ error: `fiden runs are posted to ${path} (or /replay, with GET /health)` });
      res.writeHead(404, { "content-type": "application/json", "content-length": Buffer.byteLength(data) });
      res.end(data);
      return;
    }
    handler(req, res);
  });
  const host = options.host ?? "127.0.0.1";
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(options.port ?? 8000, host, () => resolve());
  });
  const address = server.address() as AddressInfo;
  const shown = address.family === "IPv6" ? `[${address.address}]` : address.address;
  return {
    url: `http://${shown}:${address.port}${path}`,
    origin: `http://${shown}:${address.port}`,
    server,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}
